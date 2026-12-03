import json

import pytest
from fastapi.testclient import TestClient

from src import generation, judge, quality, retrieval, tracking
from src.app import create_app
from src.build_index import build
from src.judge import JudgeResult
from src.live_judge import BASELINE_FAITHFULNESS, LiveJudge
from src.llm import ChatResult
from src.rag import RagEngine
from src.verify import Verifier, read_checks
from tests.conftest import fake_embed

QUESTION = {"anchor_id": "titans", "question": "How is memory used for robot control?"}
ANSWER = "Memory guides robot control (Source 1). Titans was trained on Mars (Source 2)."


def judge_replies(prompt: str) -> str:
    """A stand-in judge: extracts two claims, supports the first and rejects the second."""
    if "Extract all distinct factual claims" in prompt:
        return json.dumps(["Memory guides robot control.", "Titans was trained on Mars."])
    if "Generate exactly 3 questions" in prompt:
        return json.dumps(["How is memory used?"])
    if '"source"' in prompt:
        return json.dumps([
            {"id": 1, "verdict": "SUPPORTED", "source": 1},
            {"id": 2, "verdict": "NOT_SUPPORTED", "source": 2},
        ])
    return json.dumps([{"id": 1, "verdict": "SUPPORTED"}, {"id": 2, "verdict": "SUPPORTED"}])


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed)
    monkeypatch.setattr(retrieval, "rerank_scores", lambda q, texts: [0.5] * len(texts))
    monkeypatch.setattr(
        generation, "chat", lambda *a, **k: ChatResult("Memory guides control (Source 1).", 1, 1, 0)
    )
    monkeypatch.setattr(
        judge, "chat", lambda p, m, messages, **k: ChatResult(judge_replies(messages[0]["content"]),
                                                              100, 20, 0.1)
    )
    monkeypatch.setattr(judge, "embed_texts", fake_embed)


@pytest.fixture
def client(corpus, store, config, fakes):
    build("titans", config, store)
    engine = RagEngine(config, store=store, anchors=["titans"])
    with TestClient(create_app(engine, verifier=Verifier(max_per_hour=2))) as test_client:
        yield test_client


def test_verify_checks_each_claim_and_links_its_passage(client):
    response = client.post("/verify", json=QUESTION | {"answer": ANSWER})

    assert response.status_code == 200
    body = response.json()
    assert body["faithfulness"] == 0.5
    first, second = body["claims"]
    assert first["verdict"] == "SUPPORTED" and first["source"] == 1
    assert first["title"] in ("Anchor Paper", "Citing Paper") and first["quote"]
    explained = client.post("/explain", json=QUESTION).json()["passages"]
    assert first["quote"] == explained[0]["text"][:400]
    assert second["verdict"] == "NOT_SUPPORTED" and second["source"] is None


def test_verify_is_capped_per_hour_and_rejects_unknown_papers(client):
    payload = QUESTION | {"answer": ANSWER}
    assert client.post("/verify", json=payload | {"anchor_id": "hrm"}).status_code == 404
    assert client.post("/verify", json=payload).status_code == 200
    assert client.post("/verify", json=payload).status_code == 200
    assert client.post("/verify", json=payload).status_code == 429


def test_read_checks_tolerates_bad_verdicts_and_sources():
    passages = [{"text": "One.", "paper_id": "a", "title": "A"}]
    verdicts = [{"id": "1", "verdict": "partial", "source": 7}, {"verdict": "SUPPORTED"}]

    checks = read_checks(verdicts, ["First claim here.", "Second claim here."], passages)

    assert checks[0]["verdict"] == "PARTIAL" and checks[0]["source"] is None
    assert checks[1]["verdict"] == "NOT_SUPPORTED"


def test_quality_report_answers_and_judges_generated_questions(corpus, store, config, fakes,
                                                                monkeypatch):
    build("titans", config, store)
    monkeypatch.setattr(quality, "write_questions",
                        lambda title, passages: ["How is memory used?", "What about robots?"])
    monkeypatch.setattr(quality, "pick_passages", lambda chunks: chunks[:2])

    report = quality.quality_report("titans", "Titans", config, store)

    assert report["questions"] == 2 and report["answered"] == 2
    assert 0 <= report["score"] <= 1
    assert report["summary"].startswith("faithfulness")
    assert report["items"][0]["question"] == "How is memory used?"


def test_pick_passages_takes_each_from_a_different_citing_paper():
    chunks = [{"paper_id": f"p{i % 4}", "text": "x" * 600, "id": str(i)} for i in range(20)]
    chunks.append({"paper_id": "00_anchor", "text": "y" * 600, "id": "anchor"})

    picked = quality.pick_passages(chunks, count=3)

    assert len({chunk["paper_id"] for chunk in picked}) == 3
    assert all(chunk["paper_id"] != "00_anchor" for chunk in picked)


class SteadyJudge:
    def __init__(self, settings):
        pass

    def score(self, question, answer, context):
        return JudgeResult(faithfulness=SteadyJudge.value, relevancy=0.7, cost=0.0)


@pytest.mark.parametrize(("value", "drift"), [(0.95, False), (0.6, True)])
def test_drift_is_flagged_when_live_faithfulness_falls_well_below_the_baseline(value, drift):
    SteadyJudge.value = value
    live = LiveJudge(sample_rate=1.0, judge_class=SteadyJudge)
    assert live.summary()["drift"] is None
    for _ in range(8):
        live.score("q", "a", [])

    summary = live.summary()
    assert summary["drift"] is drift
    assert summary["baseline_faithfulness"] == BASELINE_FAITHFULNESS
    assert summary["recent_faithfulness"] == value


def test_builds_are_logged_only_to_a_shared_server(monkeypatch):
    record = {"id": "x", "anchor": {}, "papers": [], "manifest": {}}
    assert tracking.log_build(record) is False

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")
    monkeypatch.setattr(tracking, "get_experiment", lambda name: (_ for _ in ()).throw(OSError()))
    assert tracking.log_build(record) is False
