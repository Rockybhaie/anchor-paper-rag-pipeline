import pytest
from fastapi.testclient import TestClient
from openai import OpenAIError

from src import app as app_module
from src import generation, retrieval
from src.app import create_app
from src.build_index import build
from src.llm import ChatResult
from src.rag import RagEngine
from tests.conftest import fake_embed

QUESTION = {"anchor_id": "titans", "question": "How is memory used for robot control?"}


@pytest.fixture
def client(corpus, store, config, monkeypatch):
    """The real service and retrieval path, with stand-ins for embeddings, reranking and the LLM."""
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed)
    monkeypatch.setattr(retrieval, "rerank_scores", lambda q, texts: [0.5] * len(texts))
    monkeypatch.setattr(
        generation,
        "chat",
        lambda *args, **kwargs: ChatResult("Memory guides control (Source 1).", 100, 20, 0.1),
    )
    build("titans", config, store)
    engine = RagEngine(config, store=store, anchors=["titans"])
    with TestClient(create_app(engine)) as test_client:
        yield test_client


def test_predict_returns_answer_with_sources(client):
    response = client.post("/predict", json=QUESTION)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Memory guides control (Source 1)."
    assert body["anchor_id"] == "titans"
    assert body["model"] == "gpt-4o-mini"
    assert body["setup"] == "recursive-400-80__text-embedding-3-small__v1"
    assert {source["title"] for source in body["sources"]} <= {"Anchor Paper", "Citing Paper"}
    assert body["sources"]


def test_predict_lists_each_source_paper_once(client):
    sources = client.post("/predict", json=QUESTION).json()["sources"]
    titles = [source["title"] for source in sources]
    assert len(titles) == len(set(titles))


def test_explain_returns_the_passages_and_their_papers(client):
    response = client.post("/explain", json=QUESTION)

    assert response.status_code == 200
    passages = response.json()["passages"]
    assert len(passages) == 5
    assert [passage["rank"] for passage in passages] == [1, 2, 3, 4, 5]
    assert all(passage["text"] and passage["title"] for passage in passages)


@pytest.mark.parametrize(
    "payload",
    [
        {"anchor_id": "Not An Anchor!", "question": "A valid question here?"},
        {"anchor_id": "titans", "question": ""},
        {"anchor_id": "titans", "question": "   a  "},
        {"anchor_id": "titans", "question": "x" * 501},
        {"anchor_id": "titans"},
        {"question": "A valid question here?"},
    ],
)
@pytest.mark.parametrize("path", ["/predict", "/explain"])
def test_invalid_requests_are_rejected(client, path, payload):
    assert client.post(path, json=payload).status_code == 422


@pytest.mark.parametrize("anchor_id", ["hrm", "arxiv-9999-99999"])
def test_a_paper_that_is_not_served_returns_404(client, anchor_id):
    payload = {"anchor_id": anchor_id, "question": "A valid question here?"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 404
    assert "GET /papers" in response.json()["detail"]


def test_a_failed_model_call_returns_503(client, monkeypatch):
    def fail(*args, **kwargs):
        raise OpenAIError("service down")

    monkeypatch.setattr(generation, "chat", fail)
    response = client.post("/predict", json=QUESTION)
    assert response.status_code == 503
    assert "OpenAIError" in response.json()["detail"]


def test_service_uses_the_config_named_in_the_environment(corpus, store, config, monkeypatch):
    loaded = []

    def fake_engine(chosen):
        loaded.append(chosen)
        return RagEngine(config, store=store, anchors=[])

    monkeypatch.setenv("ANCHOR_RAG_CONFIG", "free")
    monkeypatch.setattr(app_module, "RagEngine", fake_engine)
    with TestClient(create_app()):
        pass
    assert loaded[0]["generation"]["provider"] == "gemini"


def test_startup_explains_a_missing_index(corpus, store, config):
    with pytest.raises(FileNotFoundError, match="Run src.build_index"):
        RagEngine(config, store=store, anchors=["titans"])


def test_docs_are_generated(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "/predict" in paths and "/explain" in paths


def test_health_reports_ok_and_the_loaded_anchors(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "3.0.0", "anchors": ["titans"]}


def test_stats_count_requests_and_average_their_latency(client):
    before = client.get("/stats").json()["request_count"]
    for _ in range(3):
        client.post("/predict", json=QUESTION)

    stats = client.get("/stats").json()

    # The three questions plus the first /stats call.
    assert stats["request_count"] == before + 4
    assert stats["by_path"]["/predict"]["count"] == 3
    assert stats["by_path"]["/predict"]["average_latency_ms"] > 0
    assert stats["average_latency_ms"] > 0


def test_stats_also_count_rejected_requests(client):
    client.post("/predict", json={"anchor_id": "not_an_anchor", "question": "A valid question?"})
    assert client.get("/stats").json()["by_path"]["/predict"]["count"] == 1


def test_stats_report_uptime_and_the_live_judge(client):
    stats = client.get("/stats").json()

    assert stats["uptime_s"] >= 0
    assert {"enabled", "judged", "failed", "average_faithfulness"} <= stats["live_judge"].keys()
    assert stats["builds"] == {"today": 0, "daily_cap": 10, "running": None}


def test_papers_lists_the_featured_paper_with_its_citing_papers(client):
    papers = client.get("/papers").json()
    assert [paper["id"] for paper in papers] == ["titans"]
    assert papers[0]["featured"] and papers[0]["arxiv"] == "2501.00663"
    assert papers[0]["citing_papers"] == 14

    record = client.get("/papers/titans").json()
    assert len(record["papers"]) == 14
    assert {"title", "arxiv", "category", "total"} <= record["papers"][0].keys()
    assert client.get("/papers/arxiv-9999-99999").status_code == 404


def test_search_marks_papers_that_are_already_served(client, monkeypatch):
    found = [
        {"arxiv": "2501.00663", "title": "Titans", "authors": "B", "year": 2025},
        {"arxiv": "2305.18290", "title": "DPO", "authors": "R", "year": 2023},
    ]
    monkeypatch.setattr(app_module, "resolve", lambda q: found)

    results = client.get("/papers/search", params={"q": "memory"}).json()

    assert [(r["arxiv"], r["paper_id"]) for r in results] == [
        ("2501.00663", "titans"),
        ("2305.18290", None),
    ]


def test_building_a_served_paper_returns_it_at_once(client):
    response = client.post("/papers", json={"paper": "https://arxiv.org/abs/2501.00663v2"})
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "paper_id": "titans"}


def test_building_needs_an_arxiv_link_or_id(client):
    response = client.post("/papers", json={"paper": "attention is all you need"})
    assert response.status_code == 422


def test_unknown_jobs_return_404(client):
    assert client.get("/jobs/nope").status_code == 404


def test_cors_allows_the_frontend(client):
    response = client.options(
        "/papers",
        headers={"Origin": "https://example.vercel.app", "Access-Control-Request-Method": "GET"},
    )
    assert response.headers["access-control-allow-origin"] in ("*", "https://example.vercel.app")
