import json
import logging

import pytest

from src import generation, observability
from src.judge import JudgeResult
from src.live_judge import LiveJudge
from src.observability import Alerter, log_event
from tests.test_fallback import QUESTION, engine, fake_chat  # noqa: F401 - engine is a fixture


class Webhook:
    """Stands in for the Discord webhook and keeps every message it receives."""

    def __init__(self, fail: bool = False):
        self.messages: list[tuple[str, str]] = []
        self.fail = fail

    def __call__(self, url: str, text: str) -> None:
        if self.fail:
            raise ConnectionError("webhook down")
        self.messages.append((url, text))


@pytest.fixture
def webhook(monkeypatch):
    hook = Webhook()
    monkeypatch.setattr(
        observability, "ALERTER", Alerter(url="https://hook.test", post=hook, background=False)
    )
    return hook


def events(caplog) -> list[dict]:
    return [json.loads(record.getMessage()) for record in caplog.records if record.name == "anchor"]


def test_events_are_logged_as_one_json_line_each(caplog):
    with caplog.at_level(logging.INFO, logger="anchor"):
        log_event("answer", model="gemini-3.5-flash-lite", latency_ms=1200)

    assert events(caplog) == [
        {"event": "answer", "level": "info", "model": "gemini-3.5-flash-lite", "latency_ms": 1200}
    ]


def test_alerts_are_only_logged_when_no_webhook_is_set(caplog):
    posted = Webhook()
    alerter = Alerter(url=None, post=posted, background=False)

    with caplog.at_level(logging.INFO, logger="anchor"):
        assert alerter.send("drift", "Drift", {"recent": 0.7}) is False

    assert posted.messages == []
    assert events(caplog)[0] == {
        "event": "alert", "level": "warning", "kind": "drift", "title": "Drift",
        "delivered": False, "recent": 0.7,
    }


def test_each_kind_of_alert_is_sent_at_most_once_per_cooldown():
    hook = Webhook()
    alerter = Alerter(url="https://hook.test", cooldown_s=600, post=hook, background=False)

    assert alerter.send("fallback", "Switched", {"error": "RateLimitError"}) is True
    assert alerter.send("fallback", "Switched", {"error": "RateLimitError"}) is False
    assert alerter.send("drift", "Drift", {}) is True

    assert len(hook.messages) == 2
    url, text = hook.messages[0]
    assert url == "https://hook.test"
    assert text == "**Anchor alert: Switched**\n- error: RateLimitError"
    assert alerter.summary()["sent"] == 2


def test_a_failing_webhook_never_breaks_the_service():
    alerter = Alerter(url="https://hook.test", post=Webhook(fail=True), background=False)

    alerter.send("drift", "Drift", {})

    assert alerter.summary() == {"enabled": True, "sent": 0, "failed": 1, "last": None}


def test_falling_back_to_the_backup_model_sends_one_alert(engine, webhook, monkeypatch):  # noqa: F811
    monkeypatch.setattr(generation, "chat", fake_chat([], gemini_up=False))

    engine.predict("titans", QUESTION)
    engine.predict("titans", QUESTION)  # Gemini is resting, so no second alert.

    assert len(webhook.messages) == 1
    assert "Answers switched to gpt-4o-mini" in webhook.messages[0][1]
    assert "gemini-3.5-flash-lite" in webhook.messages[0][1]


class FixedJudge:
    value = 0.6

    def __init__(self, settings):
        pass

    def score(self, question, answer, context):
        return JudgeResult(faithfulness=FixedJudge.value, relevancy=0.8, cost=0.0)


def test_drift_sends_one_alert_when_it_starts(webhook):
    FixedJudge.value = 0.6
    live = LiveJudge(sample_rate=1.0, judge_class=FixedJudge)

    for _ in range(12):
        live.score("q", "Memory is updated at test time (Source 1).", [])

    assert len(webhook.messages) == 1
    assert "drifted below the offline baseline" in webhook.messages[0][1]


def test_no_drift_alert_while_answers_stay_faithful(webhook):
    FixedJudge.value = 0.95
    live = LiveJudge(sample_rate=1.0, judge_class=FixedJudge)

    for _ in range(12):
        live.score("q", "Memory is updated at test time (Source 1).", [])

    assert webhook.messages == []
