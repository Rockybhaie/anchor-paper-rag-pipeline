"""FastAPI service. Start it with: uvicorn src.app:app"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

import requests
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import OpenAIError
from pinecone.exceptions import PineconeException

from src import observability
from src.catalog import Catalog, summary
from src.config import load_config
from src.live_judge import LiveJudge
from src.observability import log_event, setup_logging
from src.paper_lookup import PaperNotFound, lookup_arxiv, parse_arxiv_id, resolve
from src.quality import quality_report
from src.rag import RagEngine
from src.registry import Registry
from src.runtime_build import BuildManager, BuildRefused, Pipeline
from src.schemas import (
    BuildRequest,
    ExplainResponse,
    PaperSummary,
    PredictResponse,
    QuestionRequest,
    SearchResult,
    VerifyRequest,
    VerifyResponse,
)
from src.verify import Verifier

VERSION = "3.0.0"


def log_build(record: dict) -> None:
    """MLflow is imported only when a build finishes, so the idle service stays small."""
    from src.tracking import log_build as log_to_mlflow

    log_to_mlflow(record)


class RequestStats:
    """Request count and latency since the service started. Restarting resets them."""

    def __init__(self):
        self.count = 0
        self.total_ms = 0.0
        self.by_path: dict[str, list[float]] = {}

    def record(self, path: str, elapsed_ms: float) -> None:
        self.count += 1
        self.total_ms += elapsed_ms
        totals = self.by_path.setdefault(path, [0, 0.0])
        totals[0] += 1
        totals[1] += elapsed_ms

    def summary(self) -> dict:
        def average(total: float, count: int) -> float:
            return round(total / count, 1) if count else 0.0

        return {
            "request_count": self.count,
            "average_latency_ms": average(self.total_ms, self.count),
            # Health checks are frequent and fast, so each path is also shown on its own.
            "by_path": {
                path: {"count": int(count), "average_latency_ms": average(total, count)}
                for path, (count, total) in sorted(self.by_path.items())
            },
        }


def create_app(
    engine: RagEngine | None = None,
    live_judge: LiveJudge | None = None,
    builder: BuildManager | None = None,
    verifier: Verifier | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Fails at startup with a clear message if the saved index has not been built.
        config_name = os.environ.get("ANCHOR_RAG_CONFIG", "serving")
        rag = engine or RagEngine(load_config(config_name))
        if rag.registry is None:
            rag.registry = Registry(rag.store, rag.config["embedding"]["model"])
        app.state.engine = rag
        app.state.catalog = Catalog(rag.registry, featured=list(rag.indexes))

        def check_quality(paper: dict) -> dict:
            return quality_report(paper["id"], paper["title"], rag.config, rag.store)

        app.state.builder = builder or BuildManager(
            Pipeline(rag.config, rag.store, quality=check_quality),
            rag.registry,
            on_built=rag.forget,
            on_record=log_build,
        )
        app.state.verifier = verifier or Verifier(
            max_per_hour=int(os.environ.get("VERIFY_MAX_PER_HOUR", "60"))
        )
        app.state.live_judge = live_judge or LiveJudge.from_env()
        app.state.started_at = time.time()
        if engine is None:
            # The real service: JSON logs on stdout, and alerts if a webhook is set.
            setup_logging()
            observability.ALERTER = observability.Alerter.from_env()
        log_event(
            "service_started",
            version=VERSION,
            featured=sorted(rag.indexes),
            alerts=observability.ALERTER.enabled,
            judge_sample_rate=app.state.live_judge.sample_rate,
        )
        yield

    app = FastAPI(
        title="Anchor Paper RAG",
        description=(
            "Answers questions about a research paper from the papers that cite it. Four papers "
            "are featured; any other arXiv paper can be built while the service runs."
        ),
        version=VERSION,
        lifespan=lifespan,
    )
    app.state.stats = RequestStats()
    # The frontend is served from another domain (Vercel), so browsers need CORS headers.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def track_requests(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        app.state.stats.record(request.url.path, elapsed_ms)
        # Health checks arrive every few seconds, so they are counted but not logged.
        if request.url.path != "/health":
            log_event(
                "request",
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                ms=round(elapsed_ms),
            )
        return response

    def run(request: Request, method: str, body: QuestionRequest):
        rag = request.app.state.engine
        try:
            if rag.index_for(body.anchor_id) is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"No paper {body.anchor_id}. See GET /papers, or build it.",
                )
            if method == "verify":
                verifier = request.app.state.verifier
                if not verifier.allow():
                    raise HTTPException(status_code=429, detail="Too many checks this hour.")
                passages = rag.passages(body.anchor_id, body.question)
                return {"anchor_id": body.anchor_id} | verifier.check(body.answer, passages)
            return getattr(rag, method)(body.anchor_id, body.question)
        except (OpenAIError, PineconeException, RuntimeError, ValueError) as error:
            log_event(
                "service_error", logging.ERROR, endpoint=method, anchor_id=body.anchor_id,
                error=type(error).__name__,
            )
            raise HTTPException(
                status_code=503, detail=f"A required service failed: {type(error).__name__}"
            ) from error

    @app.post("/predict", response_model=PredictResponse)
    def predict(request: Request, body: QuestionRequest, background: BackgroundTasks) -> dict:
        """Answer a question and name the source papers."""
        response, passages = run(request, "answer", body)
        log_event(
            "answer",
            anchor_id=body.anchor_id,
            model=response["model"],
            latency_ms=response["latency_ms"],
            sources=len(response["sources"]),
        )
        live_judge = request.app.state.live_judge
        if live_judge.should_judge():
            # Runs after the response is sent, so judging never slows the answer down.
            background.add_task(live_judge.score, body.question, response["answer"], passages)
        return response

    @app.post("/explain", response_model=ExplainResponse)
    def explain(request: Request, body: QuestionRequest) -> dict:
        """Return the passages used for a question and the paper each came from."""
        return run(request, "explain", body)

    @app.post("/verify", response_model=VerifyResponse)
    def verify(request: Request, body: VerifyRequest) -> dict:
        """Check an answer from /predict claim by claim against the passages it was written from.

        Each claim is SUPPORTED, PARTIAL or NOT_SUPPORTED, with the passage that supports it.
        """
        return run(request, "verify", body)

    @app.get("/papers", response_model=list[PaperSummary])
    def papers(request: Request) -> list[dict]:
        """The featured papers, then the papers built at runtime, newest first."""
        return [summary(record) for record in request.app.state.catalog.all()]

    @app.get("/papers/search", response_model=list[SearchResult])
    def search_papers(
        request: Request,
        q: str = Query(min_length=3, max_length=200, description="A title, arXiv link or ID"),
    ) -> list[dict]:
        """Find arXiv papers by title, link or ID. paper_id is set for papers already served."""
        try:
            found = resolve(q)
        except PaperNotFound:
            return []
        except requests.RequestException as error:
            raise HTTPException(status_code=503, detail="Paper search is unavailable.") from error
        catalog = request.app.state.catalog
        results = []
        for paper in found:
            served = catalog.by_arxiv(paper["arxiv"])
            results.append(paper | {"paper_id": served["id"] if served else None})
        return results

    @app.post("/papers", status_code=202)
    def build_paper(request: Request, body: BuildRequest) -> JSONResponse:
        """Start building a paper's index in the background, then poll GET /jobs/{job_id}.

        Returns 200 if the paper is already served, 409 while another build runs, and 429 once
        the daily limit is reached.
        """
        arxiv = parse_arxiv_id(body.paper)
        if arxiv is None:
            raise HTTPException(status_code=422, detail="Enter an arXiv link or ID.")
        served = request.app.state.catalog.by_arxiv(arxiv)
        if served:
            return JSONResponse({"status": "ready", "paper_id": served["id"]}, status_code=200)
        try:
            paper = lookup_arxiv(arxiv)
            job = request.app.state.builder.start(paper)
        except PaperNotFound as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except BuildRefused as error:
            detail = {"message": str(error), "job_id": error.job.id if error.job else None}
            raise HTTPException(status_code=error.status, detail=detail) from error
        except requests.RequestException as error:
            raise HTTPException(status_code=503, detail="Paper lookup is unavailable.") from error
        content = {"status": "building", "paper_id": paper["id"], "job": job.to_dict()}
        return JSONResponse(content, status_code=202)

    @app.get("/jobs/{job_id}")
    def job_status(request: Request, job_id: str) -> dict:
        """Progress of a build: each step's status, and the citing papers found so far."""
        job = request.app.state.builder.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="No such job. Jobs end on a restart.")
        return job.to_dict()

    @app.get("/papers/{paper_id}")
    def paper_detail(request: Request, paper_id: str) -> dict:
        """One paper with its citing papers, their categories and scores, and its quality."""
        record = request.app.state.catalog.get(paper_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"No paper {paper_id}.")
        return record

    @app.get("/health")
    def health(request: Request) -> dict:
        """Report that the service is up and which anchors it serves. Calls no outside service."""
        return {
            "status": "ok",
            "version": VERSION,
            "anchors": sorted(request.app.state.engine.indexes),
        }

    @app.get("/stats")
    def stats(request: Request) -> dict:
        """Request count and average latency since start, the live judge, and today's builds."""
        uptime_s = time.time() - request.app.state.started_at
        builder = request.app.state.builder
        running = builder.running()
        return request.app.state.stats.summary() | {
            "uptime_s": int(uptime_s),
            "live_judge": request.app.state.live_judge.summary(),
            "alerts": observability.ALERTER.summary(),
            "builds": {
                "today": builder.builds_today(),
                "daily_cap": builder.daily_cap,
                "running": running.paper["id"] if running else None,
            },
        }

    return app


app = create_app()
