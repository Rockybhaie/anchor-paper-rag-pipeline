import shutil

import pytest
from fastapi.testclient import TestClient

from src import app as app_module
from src import generation, retrieval
from src.app import create_app
from src.build_index import build
from src.llm import ChatResult
from src.rag import RagEngine
from src.registry import Registry, compact
from src.runtime_build import BuildManager, BuildRefused, Job, Pipeline
from tests.conftest import fake_embed

PAPER = {
    "id": "arxiv-2305-18290",
    "arxiv": "2305.18290",
    "openalex": "W1",
    "title": "Direct Preference Optimization",
    "authors": "Rafailov et al.",
    "year": 2023,
    "citation_count": 13000,
    "abstract": "An abstract.",
}


def ranked(count):
    return [
        {"arxiv": f"2401.0000{i}", "title": f"Paper {i}", "total": 14, "category": "Application",
         "citation_count": 5, "influential": False, "year": 2024}
        for i in range(count)
    ]


class FakePipeline(Pipeline):
    """Stand-ins for the network steps. Indexing is real, on the tiny test corpus."""

    def __init__(self, config, store, related=6):
        super().__init__(config, store)
        self.related = related

    def fetch(self, paper):
        return ranked(8)

    def score(self, paper, candidates):
        return ranked(self.related), 0.01

    def select(self, paper, chosen):
        return [{"id": "01_citing", "arxiv": "2401.00001", "title": "Citing Paper",
                 "authors": "A. Author", "year": 2026, "category": "Application", "total": 14,
                 "reason": "Uses it.", "pages": 9}]

    def prepare(self, paper):
        rows = [{"id": "00_anchor", "status": "kept"}, {"id": "01_citing", "status": "kept"}]
        return {"kept": 2, "total": 2, "papers": rows}


@pytest.fixture
def runtime_corpus(corpus):
    """The test corpus, also under the new paper's ID, as prepare_data would leave it."""
    for folder in ("anchors", "processed"):
        shutil.copytree(corpus / folder / "titans", corpus / folder / PAPER["id"])
    return corpus


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed)
    monkeypatch.setattr(retrieval, "rerank_scores", lambda q, texts: [0.5] * len(texts))
    monkeypatch.setattr(
        generation, "chat", lambda *a, **k: ChatResult("Preferences (Source 1).", 100, 20, 0.1)
    )


def manager(config, store, registry, **kwargs):
    pipeline = FakePipeline(config, store, **kwargs)
    return BuildManager(pipeline, registry, run_in_thread=False)


def test_a_build_runs_every_step_and_the_paper_survives_a_restart(
    runtime_corpus, store, config, fakes
):
    registry = Registry(store)
    builder = manager(config, store, registry)

    job = builder.start(PAPER)

    assert job.status == "done", job.error
    assert [step["status"] for step in job.steps] == ["done"] * 7
    assert job.steps[5]["detail"] == "skipped"
    assert len(job.graph["candidates"]) == 8 and job.graph["chosen"] == ["2401.00001"]
    record = registry.get(PAPER["id"])
    assert record["anchor"]["title"] == PAPER["title"]
    assert record["papers"][0]["arxiv"] == "2401.00001"
    assert record["manifest"]["passages"] > 0 and "cost" not in record["manifest"]

    # A restart wipes the disk. The paper comes back from the store, checked by its manifest.
    shutil.rmtree(runtime_corpus / "artifacts")
    shutil.rmtree(runtime_corpus / "index_manifests")
    engine = RagEngine(config, store=store, anchors=[], registry=Registry(store))
    assert engine.index_for("arxiv-9999-99999") is None
    answer = engine.predict(PAPER["id"], "How are preferences used?")
    assert answer["answer"] == "Preferences (Source 1)."


def test_a_paper_with_too_few_related_citations_fails_clearly(runtime_corpus, store, config):
    job = manager(config, store, Registry(store), related=2).start(PAPER)

    assert job.status == "failed"
    assert "at least 5" in job.error
    assert job.steps[1]["status"] == "failed"
    assert job.steps[2]["status"] == "waiting"


def test_only_one_build_runs_at_a_time(store, config):
    builder = manager(config, store, Registry(store))
    running = Job(PAPER, status="running")
    builder.jobs[running.id] = running

    assert builder.start(PAPER) is running
    with pytest.raises(BuildRefused) as refused:
        builder.start(PAPER | {"id": "arxiv-other", "title": "Other"})
    assert refused.value.status == 409 and refused.value.job is running


def test_the_daily_cap_stops_new_builds(store, config):
    builder = manager(config, store, Registry(store))
    builder.daily_cap = 1
    done = Job(PAPER, status="done")
    builder.jobs[done.id] = done

    with pytest.raises(BuildRefused) as refused:
        builder.start(PAPER | {"id": "arxiv-other"})
    assert refused.value.status == 429


def test_the_api_builds_a_new_paper_and_then_answers_about_it(
    runtime_corpus, store, config, fakes, monkeypatch
):
    build("titans", config, store)
    engine = RagEngine(config, store=store, anchors=["titans"], registry=Registry(store))
    builder = BuildManager(FakePipeline(config, store), engine.registry, on_built=engine.forget,
                           run_in_thread=False)
    monkeypatch.setattr(app_module, "lookup_arxiv", lambda arxiv: PAPER)

    with TestClient(create_app(engine, builder=builder)) as client:
        started = client.post("/papers", json={"paper": "arXiv:2305.18290"})
        assert started.status_code == 202
        job = client.get(f"/jobs/{started.json()['job']['id']}").json()
        assert job["status"] == "done"

        assert [p["id"] for p in client.get("/papers").json()] == ["titans", PAPER["id"]]
        again = client.post("/papers", json={"paper": "2305.18290"})
        assert again.json() == {"status": "ready", "paper_id": PAPER["id"]}
        question = {"anchor_id": PAPER["id"], "question": "How are preferences used?"}
        assert client.post("/predict", json=question).status_code == 200
        assert client.post("/explain", json=question).json()["passages"]
        assert client.get("/stats").json()["builds"]["today"] == 1


def test_registry_records_are_shortened_to_fit_pinecone():
    record = {
        "id": "x",
        "anchor": {"abstract": "a" * 5000},
        "papers": [{"reason": "r" * 3000} for _ in range(15)],
    }
    small = compact(record)
    assert len(small["anchor"]["abstract"]) == 1500
    assert all(len(paper["reason"]) <= 300 for paper in small["papers"])

    with pytest.raises(ValueError, match="too large"):
        compact({"id": "x", "anchor": {}, "papers": [{"title": "t" * 50_000}]})
