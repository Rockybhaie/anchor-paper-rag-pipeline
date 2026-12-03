"""Check an answer claim by claim, and point each claim at the passage that supports it.

This is the judge brought into the product: the user presses Verify on an answer, and each claim
is shown as supported, partly supported or not supported, linked to its source passage. It uses
the judge that did best on the planted-error stress test (src/judge_stress.py).
"""

from __future__ import annotations

import threading
import time
from collections import deque

from src.generation import format_context
from src.judge import VERDICT_SCORES, Judge, parse_json_list

# The judge with the best balanced accuracy on the stress test, with the served rubric.
VERIFY_JUDGE = {"provider": "openai", "model": "gpt-4o-mini", "prompt": "sources"}
HOUR_S = 3600


def read_checks(verdicts: list[dict], claims: list[str], passages: list[dict]) -> list[dict]:
    """Match verdicts to claims by position; a missing or unknown verdict is not supported."""
    by_id = {}
    for item in verdicts:
        try:
            by_id[int(item["id"])] = item
        except (KeyError, TypeError, ValueError):
            continue
    checks = []
    for position, claim in enumerate(claims, start=1):
        item = by_id.get(position, {})
        verdict = str(item.get("verdict", "NOT_SUPPORTED")).strip().upper()
        verdict = verdict if verdict in VERDICT_SCORES else "NOT_SUPPORTED"
        source = item.get("source")
        source = source if isinstance(source, int) and 1 <= source <= len(passages) else None
        if verdict == "NOT_SUPPORTED":
            source = None
        passage = passages[source - 1] if source else None
        checks.append({
            "claim": claim,
            "verdict": verdict,
            "source": source,
            "paper_id": passage.get("paper_id") if passage else None,
            "title": passage.get("title") if passage else None,
            "quote": passage["text"][:400] if passage else None,
        })
    return checks


class Verifier:
    """Runs claim checks, capped per hour, since each costs a paid judge call on a public URL."""

    def __init__(self, settings: dict | None = None, max_per_hour: int = 60, judge_class=Judge):
        self.settings = settings or VERIFY_JUDGE
        self.max_per_hour = max_per_hour
        self.judge_class = judge_class
        self.started: deque[float] = deque()
        self.lock = threading.Lock()
        self.cost = 0.0

    def allow(self) -> bool:
        now = time.monotonic()
        with self.lock:
            while self.started and now - self.started[0] > HOUR_S:
                self.started.popleft()
            if len(self.started) >= self.max_per_hour:
                return False
            self.started.append(now)
            return True

    def check(self, answer: str, passages: list[dict]) -> dict:
        judge = self.judge_class(self.settings)
        claims = judge.extract_claims(answer)
        if not claims:
            return {"claims": [], "faithfulness": None, "judge": self.settings["model"]}
        numbered = "\n".join(f"{i}. {claim}" for i, claim in enumerate(claims, start=1))
        reply = judge._ask(
            f"verify_{self.settings['prompt']}",
            {"claims": numbered, "context": format_context(passages)},
            60 * len(claims) + 50,
        )
        checks = read_checks(parse_json_list(reply), claims, passages)
        with self.lock:
            self.cost += judge.cost
        score = sum(VERDICT_SCORES[c["verdict"]] for c in checks) / len(checks)
        return {"claims": checks, "faithfulness": round(score, 4), "judge": self.settings["model"]}
