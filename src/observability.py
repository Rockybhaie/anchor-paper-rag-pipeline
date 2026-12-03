"""Structured logs and alerts for the live service.

Every event is one JSON line on stdout, such as {"event": "fallback", ...}. Render keeps stdout
in each service's Logs page, where events can be searched by name.

A few events also send an alert to a Discord channel through a webhook, if ALERT_WEBHOOK_URL is
set. Without it nothing is sent, so tests and local runs never alert anyone. Render's free plan
blocks email ports, which is why alerts use a webhook over HTTPS.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable

import requests

logger = logging.getLogger("anchor")


def setup_logging() -> None:
    """Send the service's events to stdout, one JSON line each. Safe to call more than once."""
    if logger.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def log_event(event: str, level: int = logging.INFO, **fields) -> None:
    line = {"event": event, "level": logging.getLevelName(level).lower(), **fields}
    logger.log(level, json.dumps(line, default=str, ensure_ascii=False))


def post_to_webhook(url: str, text: str) -> None:
    # Discord allows 2,000 characters per message.
    response = requests.post(url, json={"content": text[:1900]}, timeout=10)
    response.raise_for_status()


class Alerter:
    """Sends an alert to a webhook, at most once per cooldown for each kind of alert."""

    def __init__(
        self,
        url: str | None = None,
        cooldown_s: float = 600,
        post: Callable[[str, str], None] = post_to_webhook,
        background: bool = True,
    ):
        self.url = url
        self.cooldown_s = cooldown_s
        self.post = post
        self.background = background
        self.lock = threading.Lock()
        self.last_sent: dict[str, float] = {}
        self.sent = 0
        self.failed = 0
        self.last: dict | None = None

    @classmethod
    def from_env(cls) -> Alerter:
        return cls(
            url=os.environ.get("ALERT_WEBHOOK_URL") or None,
            cooldown_s=float(os.environ.get("ALERT_COOLDOWN_S", "600")),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def send(self, kind: str, title: str, details: dict) -> bool:
        """Log the alert, and post it unless alerts are off or the same kind was sent recently."""
        now = time.monotonic()
        with self.lock:
            recent = now - self.last_sent.get(kind, -float("inf")) < self.cooldown_s
            deliver = self.enabled and not recent
            if deliver:
                self.last_sent[kind] = now
        log_event("alert", logging.WARNING, kind=kind, title=title, delivered=deliver, **details)
        if not deliver:
            return False
        lines = [f"- {key}: {value}" for key, value in details.items()]
        text = "\n".join([f"**Anchor alert: {title}**", *lines])
        if self.background:
            threading.Thread(target=self._deliver, args=(kind, title, text), daemon=True).start()
        else:
            self._deliver(kind, title, text)
        return True

    def _deliver(self, kind: str, title: str, text: str) -> None:
        try:
            self.post(self.url, text)
        except Exception as error:  # noqa: BLE001 - an alert must never break the service
            with self.lock:
                self.failed += 1
            log_event("alert_failed", logging.ERROR, kind=kind, error=type(error).__name__)
            return
        with self.lock:
            self.sent += 1
            at = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
            self.last = {"kind": kind, "title": title, "at": at}

    def summary(self) -> dict:
        with self.lock:
            return {
                "enabled": self.enabled,
                "sent": self.sent,
                "failed": self.failed,
                "last": self.last,
            }


# One alerter for the process. The app replaces it with one read from the environment at start.
ALERTER = Alerter()


def alert(kind: str, title: str, **details) -> bool:
    return ALERTER.send(kind, title, details)
