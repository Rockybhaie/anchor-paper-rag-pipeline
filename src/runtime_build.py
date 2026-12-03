"""Build a search index for any arXiv paper while the service runs.

A build is a background job with these steps, each reported to the frontend as it finishes:
  fetch    the 200 most cited papers that cite it (OpenAlex), keeping those on arXiv
  score    an LLM scores the top 60 abstracts for how closely each builds on the paper
  select   the 15 best that pass the PDF checks, in the same category mix as Milestone 1
  prepare  download, clean and validate the text
  index    split, embed and upload to Pinecone with the served setup
  quality  answer and judge a few generated questions (src/quality.py)
  save     record the paper in the registry, so it survives a restart

Only one build runs at a time and at most DAILY_CAP a day, which keeps the cost bounded.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime

from src import collect_citations as collect
from src.build_index import build
from src.config import RAW
from src.observability import log_event
from src.prepare_data import prepare_anchor

TARGET_PAPERS = 15
SCORED_CANDIDATES = 60
MIN_PAPERS = 5
# PDFs fetched at once before choosing. A few extra cover papers that fail the checks.
PDF_WORKERS = 4
PREFETCH_EXTRA = 5
DAILY_CAP = int(os.environ.get("BUILD_DAILY_CAP", "10"))
SCORER = {"provider": "gemini", "model": "gemini-3.5-flash-lite"}
FALLBACK_SCORER = {"provider": "openai", "model": "gpt-4o-mini"}
STEPS = {
    "fetch": "Finding citing papers",
    "score": "Scoring relevance",
    "select": "Choosing and downloading papers",
    "prepare": "Extracting text",
    "index": "Embedding and indexing",
    "quality": "Checking answer quality",
    "save": "Saving",
}


class BuildRefused(Exception):
    """A build cannot start now. status is the HTTP status the API returns."""

    def __init__(self, message: str, status: int, job: Job | None = None):
        super().__init__(message)
        self.status = status
        self.job = job


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Job:
    paper: dict
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = "queued"
    step: str | None = None
    steps: list[dict] = field(
        default_factory=lambda: [
            {"name": name, "label": label, "status": "waiting"} for name, label in STEPS.items()
        ]
    )
    error: str | None = None
    started_at: str = field(default_factory=now)
    finished_at: str | None = None
    # What the frontend draws while the build runs: candidates, then scores, then the chosen.
    graph: dict = field(default_factory=lambda: {"candidates": [], "scores": {}, "chosen": []})

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "paper_id": self.paper["id"],
            "paper": {k: self.paper.get(k) for k in ("arxiv", "title", "authors", "year")},
            "status": self.status,
            "step": self.step,
            "steps": self.steps,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "graph": self.graph,
        }

    def mark(self, name: str, status: str, detail: str | None = None, seconds: float | None = None):
        for step in self.steps:
            if step["name"] == name:
                step["status"] = status
                if detail is not None:
                    step["detail"] = detail
                if seconds is not None:
                    step["seconds"] = round(seconds, 1)


def prefetch_pdf(arxiv: str, path) -> None:
    """Download the latest version of a PDF if it is not on disk. Failures are left to the
    checks that follow, which try again and skip the paper."""
    try:
        collect.inspect_pdf(f"https://arxiv.org/pdf/{arxiv}", path, pause=0)
    except Exception:  # noqa: BLE001 - a bad download is handled by the later checks
        path.unlink(missing_ok=True)


class Pipeline:
    """The steps of one build. Each calls the same code the offline pipeline uses."""

    def __init__(self, config: dict, store, quality: Callable[[dict], dict] | None = None):
        self.config = config
        self.store = store
        self.quality_report = quality

    def fetch(self, paper: dict) -> list[dict]:
        return collect.openalex_candidates(paper["openalex"], paper["arxiv"])

    def score(self, paper: dict, candidates: list[dict]) -> tuple[list[dict], float]:
        top = collect.top_candidates(candidates, SCORED_CANDIDATES)
        scores, cost = collect.score_batches(paper["title"], top, **SCORER)
        missing = [c for c in top if c["arxiv"] not in scores]
        if len(missing) > len(top) // 2:
            # The free tier can refuse a burst of requests, so fall back to a cheap paid model.
            extra, extra_cost = collect.score_batches(paper["title"], missing, **FALLBACK_SCORER)
            scores, cost = scores | extra, cost + extra_cost
        return collect.rank_candidates(top, scores), cost

    def select(self, paper: dict, ranked: list[dict]) -> list[dict]:
        used = {collect.title_key(paper["title"])}
        pdf_dir = RAW / paper["id"] / "pdf"
        # Choosing checks papers one by one; downloading the likely ones in parallel first makes
        # this step several times faster, since each check then reads the file from disk.
        wanted = [(paper["arxiv"], "00_anchor")] + [
            (c["arxiv"], collect.paper_id_for(c["arxiv"]))
            for c in ranked[: TARGET_PAPERS + PREFETCH_EXTRA]
        ]
        with ThreadPoolExecutor(PDF_WORKERS) as pool:
            list(pool.map(lambda item: prefetch_pdf(item[0], pdf_dir / f"{item[1]}.pdf"), wanted))
        anchor_entry, chosen = collect.choose_papers(
            paper, ranked, TARGET_PAPERS, used, pdf_dir, pause=1.0
        )
        collect.write_manifest(paper["id"], [anchor_entry, *chosen])
        return chosen

    def prepare(self, paper: dict) -> dict:
        return prepare_anchor(paper["id"])

    def index(self, paper: dict) -> dict:
        return build(paper["id"], self.config, self.store)

    def quality(self, paper: dict, manifest: dict) -> dict | None:
        """The quality report. A failed check is recorded, but never fails a good build."""
        if not self.quality_report:
            return None
        try:
            return self.quality_report(paper)
        except Exception as error:  # noqa: BLE001 - the index is built and usable regardless
            return {"score": None, "summary": "quality check failed", "error": str(error)[:200]}


def make_record(paper: dict, chosen: list[dict], manifest: dict, quality: dict | None,
                stats: dict) -> dict:
    keep = ("id", "arxiv", "title", "authors", "year", "category", "total", "reason", "pages")
    papers = [{key: entry.get(key) for key in keep} for entry in chosen]
    anchor_keys = ("arxiv", "openalex", "title", "authors", "year", "citation_count", "abstract")
    return {
        "id": paper["id"],
        "featured": False,
        "anchor": {key: paper.get(key) for key in anchor_keys},
        "papers": papers,
        "manifest": {key: value for key, value in manifest.items() if key != "cost"},
        "quality": quality,
        "stats": stats,
        "built_at": now(),
    }


class BuildManager:
    """Runs one build at a time on a background thread and keeps every job's progress."""

    def __init__(self, pipeline: Pipeline, registry, on_built: Callable[[str], None] | None = None,
                 daily_cap: int = DAILY_CAP, run_in_thread: bool = True,
                 on_record: Callable[[dict], None] | None = None):
        self.pipeline = pipeline
        self.registry = registry
        self.on_built = on_built
        self.on_record = on_record
        self.daily_cap = daily_cap
        self.run_in_thread = run_in_thread
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def running(self) -> Job | None:
        active = (job for job in self.jobs.values() if job.status in ("queued", "running"))
        return next(active, None)

    def builds_today(self) -> int:
        today = datetime.now(UTC).strftime("%Y-%m-%d")
        started = sum(1 for job in self.jobs.values() if job.started_at.startswith(today))
        return max(started, self.registry.built_since(today))

    def start(self, paper: dict) -> Job:
        with self._lock:
            if (job := self.running()) is not None:
                if job.paper["id"] == paper["id"]:
                    return job
                raise BuildRefused(
                    f"Another paper is being built: {job.paper['title']}.", 409, job
                )
            if self.builds_today() >= self.daily_cap:
                raise BuildRefused(
                    f"The limit of {self.daily_cap} new papers a day is reached. "
                    "Try a featured paper or come back tomorrow.",
                    429,
                )
            job = Job(paper)
            self.jobs[job.id] = job
        if self.run_in_thread:
            threading.Thread(target=self.run, args=(job,), daemon=True).start()
        else:
            self.run(job)
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def _step(self, job: Job, name: str, action: Callable[[], object],
              detail: Callable[[object], str] | None = None) -> object:
        job.step = name
        job.mark(name, "running")
        start = time.perf_counter()
        result = action()
        job.mark(name, "done", detail(result) if detail else None, time.perf_counter() - start)
        return result

    def run(self, job: Job) -> None:
        paper, pipe = job.paper, self.pipeline
        job.status = "running"
        start = time.perf_counter()
        log_event("build_started", paper=paper["id"], arxiv=paper.get("arxiv"))
        try:
            candidates = self._step(
                job, "fetch", lambda: pipe.fetch(paper),
                lambda found: f"{len(found)} citing papers on arXiv",
            )
            job.graph["candidates"] = [
                {k: c[k] for k in ("arxiv", "title", "year", "citation_count")}
                for c in collect.top_candidates(candidates, SCORED_CANDIDATES)
            ]
            ranked, score_cost = self._step(
                job, "score", lambda: pipe.score(paper, candidates),
                lambda result: f"{len(result[0])} closely related",
            )
            job.graph["scores"] = {
                c["arxiv"]: {"total": c["total"], "category": c["category"]} for c in ranked
            }
            if len(ranked) < MIN_PAPERS:
                raise RuntimeError(
                    f"Only {len(ranked)} citing papers engage closely with this paper; "
                    f"at least {MIN_PAPERS} are needed."
                )
            chosen = self._step(
                job, "select", lambda: pipe.select(paper, ranked),
                lambda chosen: f"{len(chosen)} papers downloaded",
            )
            job.graph["chosen"] = [c["arxiv"] for c in chosen]
            report = self._step(
                job, "prepare", lambda: pipe.prepare(paper),
                lambda report: f"{report['kept']} of {report['total']} papers readable",
            )
            manifest = self._step(
                job, "index", lambda: pipe.index(paper),
                lambda manifest: f"{manifest['passages']} passages",
            )
            quality = self._step(
                job, "quality", lambda: pipe.quality(paper, manifest),
                lambda quality: quality.get("summary", "done") if quality else "skipped",
            )
            kept = {row["id"] for row in report["papers"] if row["status"] == "kept"}
            stats = {
                "candidates": len(candidates),
                "related": len(ranked),
                "seconds": round(time.perf_counter() - start),
                "cost_usd": round(score_cost + manifest.get("cost", 0.0), 4),
            }
            record = make_record(
                paper, [c for c in chosen if c["id"] in kept], manifest, quality, stats
            )
            saved = self._step(job, "save", lambda: self.registry.save(record))
            if self.on_built:
                self.on_built(paper["id"])
            if self.on_record:
                self.on_record(saved)
            job.status = "done"
            log_event(
                "build_done", paper=paper["id"], papers=len(record["papers"]),
                passages=manifest.get("passages"), quality=(quality or {}).get("score"), **stats,
            )
        except Exception as error:  # noqa: BLE001 - any failure is reported on the job
            traceback.print_exc()
            if job.step:
                job.mark(job.step, "failed")
            job.status = "failed"
            job.error = str(error) or type(error).__name__
            log_event(
                "build_failed", logging.WARNING, paper=paper["id"], step=job.step, error=job.error
            )
        finally:
            job.finished_at = now()
