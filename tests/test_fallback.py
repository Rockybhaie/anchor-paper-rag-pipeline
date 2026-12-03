import httpx
import pytest
from openai import APIConnectionError

from src import generation, rag, retrieval
from src.build_index import build
from src.llm import ChatResult
from src.rag import RagEngine
from tests.conftest import fake_embed

QUESTION = "How is memory used for robot control?"


@pytest.fixture
def engine(corpus, store, config, monkeypatch):
    """The real engine with Gemini as the served model, and a stand-in for every model call."""
    monkeypatch.setattr(retrieval, "embed_texts", fake_embed)
    config["generation"].update(provider="gemini", model="gemini-3.5-flash-lite")
    build("titans", config, store)
    return RagEngine(config, store=store, anchors=["titans"])


def fake_chat(calls: list, gemini_up: bool):
    def chat(provider, model, messages, **kwargs):
        calls.append((model, kwargs.get("retries")))
        if provider == "gemini" and not gemini_up:
            raise APIConnectionError(request=httpx.Request("POST", "https://gemini.test"))
        return ChatResult(f"Answer from {model} (Source 1).", 100, 20, 0.1)

    return chat


def test_the_served_model_answers_when_it_is_up(engine, monkeypatch):
    calls = []
    monkeypatch.setattr(generation, "chat", fake_chat(calls, gemini_up=True))

    response = engine.predict("titans", QUESTION)

    assert response["model"] == "gemini-3.5-flash-lite"
    assert calls == [("gemini-3.5-flash-lite", rag.PRIMARY_RETRIES)]


def test_a_failing_served_model_falls_back_quickly_and_rests(engine, monkeypatch):
    calls = []
    monkeypatch.setattr(generation, "chat", fake_chat(calls, gemini_up=False))

    first = engine.predict("titans", QUESTION)
    second = engine.predict("titans", QUESTION)

    # The answer says which model wrote it, and Gemini is tried only once, with few retries.
    assert first["model"] == second["model"] == "gpt-4o-mini"
    assert first["answer"] == "Answer from gpt-4o-mini (Source 1)."
    assert [model for model, _ in calls] == ["gemini-3.5-flash-lite", "gpt-4o-mini", "gpt-4o-mini"]
    assert calls[0][1] == rag.PRIMARY_RETRIES


def test_the_served_model_is_tried_again_after_its_rest(engine, monkeypatch):
    calls = []
    monkeypatch.setattr(generation, "chat", fake_chat(calls, gemini_up=False))
    engine.predict("titans", QUESTION)

    engine.primary_paused_until = 0.0
    monkeypatch.setattr(generation, "chat", fake_chat(calls, gemini_up=True))

    assert engine.predict("titans", QUESTION)["model"] == "gemini-3.5-flash-lite"
