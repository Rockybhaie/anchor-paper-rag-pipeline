"""Score a sample of live answers with the LLM judge, after the response has been sent.

This is the start of the project's LLM-as-a-Judge focus: the same judge that chose the served
setup keeps checking it on real questions. Scores are kept in memory and shown by /stats.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from collections import deque

from src.generation import format_context, is_refusal
from src.judge import Judge
from src.observability import alert, log_event

# The Stage 1 winner: the judge that best told real passages from unrelated ones.
JUDGE_SETTINGS = {"provider": "openai", "model": "gpt-4o-mini", "prompt": "rubric"}
HOUR_S = 3600
# Faithfulness of the served setup on the held-back test questions (results/best_run.json,
# D-hybrid-free-generator). Live answers well below it suggest the service has drifted, for
# example after a model update or with questions unlike the test set.
BASELINE_FAITHFULNESS = 0.978
DRIFT_MARGIN = 0.10
DRIFT_WINDOW = 20
DRIFT_MIN_JUDGED = 8


class LiveJudge:
    def __init__(
        self,
        sample_rate: float = 0.0,
        max_per_hour: int = 30,
        settings: dict | None = None,
        judge_class=Judge,
    ):
        self.sample_rate = sample_rate
        self.max_per_hour = max_per_hour
        self.settings = settings or JUDGE_SETTINGS
        self.judge_class = judge_class
        self.lock = threading.Lock()
        self.started: deque[float] = deque()
        self.judged = 0
        self.failed = 0
        self.refusals = 0
        self.faithfulness: list[float] = []
        self.relevancy: list[float] = []
        self.cost = 0.0
        self.last: dict | None = None
        self.drifting = False

    @classmethod
    def from_env(cls) -> LiveJudge:
        """Off unless JUDGE_SAMPLE_RATE is set, so local runs and tests spend nothing."""
        return cls(
            sample_rate=float(os.environ.get("JUDGE_SAMPLE_RATE", "0")),
            max_per_hour=int(os.environ.get("JUDGE_MAX_PER_HOUR", "30")),
        )

    def should_judge(self) -> bool:
        """Sample answers, and cap how many are judged each hour to limit spend on a public URL."""
        if random.random() >= self.sample_rate:
            return False
        now = time.monotonic()
        with self.lock:
            while self.started and now - self.started[0] > HOUR_S:
                self.started.popleft()
            if len(self.started) >= self.max_per_hour:
                return False
            self.started.append(now)
            return True

    def score(self, question: str, answer: str, passages: list[dict]) -> None:
        judge = self.judge_class(self.settings)
        try:
            result = judge.score(question, answer, format_context(passages))
        except Exception as error:  # noqa: BLE001 - a failed check must never affect the service
            with self.lock:
                self.failed += 1
                self.last = {"question": question, "error": type(error).__name__}
            log_event("judge_failed", logging.WARNING, error=type(error).__name__)
            return
        refused = result.faithfulness is None or is_refusal(answer)
        with self.lock:
            self.judged += 1
            self.cost += result.cost
            self.relevancy.append(result.relevancy)
            if refused:
                # A refusal, counted the same way as in the offline evaluation: a refusal phrase,
                # or no factual claims. Its "claim" that nothing is said would score as unsupported
                # and drag faithfulness down, which is not the drift the flag is meant to catch.
                self.refusals += 1
            else:
                self.faithfulness.append(result.faithfulness)
            self.last = {
                "question": question,
                "faithfulness": result.faithfulness,
                "relevancy": result.relevancy,
            }
            state = self.drift()
            started = bool(state["drift"]) and not self.drifting
            ended = state["drift"] is False and self.drifting
            self.drifting = bool(state["drift"])
        log_event(
            "judged",
            faithfulness=result.faithfulness,
            relevancy=result.relevancy,
            refusal=refused,
            recent_faithfulness=state["recent_faithfulness"],
        )
        if started:
            # Alerts once when drift begins, and again only if it clears and comes back.
            details = {
                "recent_faithfulness": state["recent_faithfulness"],
                "baseline": BASELINE_FAITHFULNESS,
                "window": f"last {DRIFT_WINDOW} judged answers",
            }
            log_event("drift_started", logging.WARNING, **details)
            alert("drift", "Live faithfulness has drifted below the offline baseline", **details)
        elif ended:
            log_event("drift_ended", recent_faithfulness=state["recent_faithfulness"])

    def drift(self) -> dict:
        """Compare the latest judged answers with the offline baseline. Call with the lock held."""
        recent = self.faithfulness[-DRIFT_WINDOW:]
        mean = round(sum(recent) / len(recent), 4) if recent else None
        drifted = None
        if len(recent) >= DRIFT_MIN_JUDGED:
            drifted = mean < BASELINE_FAITHFULNESS - DRIFT_MARGIN
        return {
            "baseline_faithfulness": BASELINE_FAITHFULNESS,
            "recent_faithfulness": mean,
            "window": DRIFT_WINDOW,
            "drift": drifted,
        }

    def summary(self) -> dict:
        def average(values: list[float]) -> float | None:
            return round(sum(values) / len(values), 4) if values else None

        with self.lock:
            return self.drift() | {
                "enabled": self.sample_rate > 0,
                "judge": self.settings["model"],
                "sample_rate": self.sample_rate,
                "max_per_hour": self.max_per_hour,
                "judged": self.judged,
                "failed": self.failed,
                "no_claims": self.refusals,
                "average_faithfulness": average(self.faithfulness),
                "average_relevancy": average(self.relevancy),
                "estimated_cost_usd": round(self.cost, 5),
                "last": self.last,
            }
