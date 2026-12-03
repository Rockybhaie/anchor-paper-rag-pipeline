"""The question-answering path used by the API: load indexes, find passages, write an answer."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict

from src.build_index import LoadedIndex, committed_manifest_path, load_index, setup_name
from src.config import load_anchors
from src.generation import GeneratedAnswer, generate
from src.llm import NETWORK_ERRORS
from src.observability import alert, log_event
from src.retrieval import retrieve
from src.vector_store import PineconeStore


def unique_sources(passages: list[dict]) -> list[dict]:
    """List each source paper once, in the order it was first retrieved."""
    sources = {}
    for passage in passages:
        sources.setdefault(
            passage["paper_id"],
            {key: passage.get(key) for key in ("title", "authors", "year")},
        )
    return list(sources.values())


# If the free generator is rate-limited or down, answers come from the next-best Milestone 1 setup
# (E: gpt-4o-mini, faithfulness 0.962 on the held-back questions), and the free one rests a while.
FALLBACK_GENERATION = {"provider": "openai", "model": "gpt-4o-mini"}
PRIMARY_RETRIES = 2
PRIMARY_PAUSE_S = 600


class RagEngine:
    def __init__(
        self,
        config: dict,
        store=None,
        anchors: list[str] | None = None,
        registry=None,
        max_runtime: int = 4,
    ):
        self.config = config
        self.store = store or PineconeStore(**{
            key: value for key, value in config.get("index", {}).items() if key != "provider"
        })
        names = load_anchors() if anchors is None else anchors
        # A container has no local artifact, so each index is rebuilt from Pinecone on first start.
        self.indexes: dict[str, LoadedIndex] = {
            name: load_index(name, config, self.store) for name in names
        }
        # Papers built at runtime are loaded when first asked about, and only a few are kept in
        # memory at once, since the free host has 512 MB.
        self.registry = registry
        self.max_runtime = max_runtime
        self.runtime: OrderedDict[str, LoadedIndex] = OrderedDict()
        self._lock = threading.Lock()
        self.primary_paused_until = 0.0

    def index_for(self, anchor_id: str) -> LoadedIndex | None:
        """Return a paper's index, loading a runtime-built one on demand, or None if unknown."""
        if anchor_id in self.indexes:
            return self.indexes[anchor_id]
        with self._lock:
            if anchor_id in self.runtime:
                self.runtime.move_to_end(anchor_id)
                return self.runtime[anchor_id]
            record = self.registry.get(anchor_id) if self.registry else None
            if record is None:
                return None
            # The registry holds the manifest that checks the passages rebuilt from Pinecone.
            path = committed_manifest_path(anchor_id, self.config)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(record["manifest"], indent=2) + "\n", "utf-8")
            index = load_index(anchor_id, self.config, self.store)
            self.runtime[anchor_id] = index
            while len(self.runtime) > self.max_runtime:
                self.runtime.popitem(last=False)
            return index

    def forget(self, anchor_id: str) -> None:
        """Drop a cached index, so a rebuilt paper is loaded fresh."""
        with self._lock:
            self.runtime.pop(anchor_id, None)

    def _index(self, anchor_id: str) -> LoadedIndex:
        index = self.index_for(anchor_id)
        if index is None:
            raise KeyError(anchor_id)
        return index

    def passages(self, anchor_id: str, question: str) -> list[dict]:
        """The passages an answer to this question is written from, in source order."""
        return retrieve(question, self._index(anchor_id), self.config, self.store).passages

    def explain(self, anchor_id: str, question: str) -> dict:
        result = retrieve(question, self._index(anchor_id), self.config, self.store)
        return {
            "anchor_id": anchor_id,
            "question": question,
            "passages": [
                {
                    "rank": rank,
                    **{
                        key: passage.get(key)
                        for key in ("text", "paper_id", "title", "authors", "year", "score")
                    },
                }
                for rank, passage in enumerate(result.passages, start=1)
            ],
            "setup": setup_name(self.config),
        }

    def answer(self, anchor_id: str, question: str) -> tuple[dict, list[dict]]:
        """Return the response and the passages it was written from, which the live judge needs."""
        start = time.perf_counter()
        result = retrieve(question, self._index(anchor_id), self.config, self.store)
        answer, model = self._generate(question, result.passages)
        response = {
            "anchor_id": anchor_id,
            "answer": answer.text,
            "sources": unique_sources(result.passages),
            "model": model,
            "setup": setup_name(self.config),
            "latency_ms": int((time.perf_counter() - start) * 1000),
        }
        return response, result.passages

    def _generate(self, question: str, passages: list[dict]) -> tuple[GeneratedAnswer, str]:
        """Answer with the served model, falling back quickly if it is rate-limited or down."""
        primary = self.config["generation"]
        if time.monotonic() >= self.primary_paused_until:
            try:
                answer = generate(question, passages, primary, retries=PRIMARY_RETRIES)
                return answer, primary["model"]
            except NETWORK_ERRORS as error:
                if primary["model"] == FALLBACK_GENERATION["model"]:
                    raise
                self.primary_paused_until = time.monotonic() + PRIMARY_PAUSE_S
                # Sent once per pause, since answers skip the primary until the pause ends.
                details = {
                    "primary": primary["model"],
                    "fallback": FALLBACK_GENERATION["model"],
                    "error": type(error).__name__,
                    "retry_in": f"{PRIMARY_PAUSE_S // 60} minutes",
                }
                log_event("fallback", logging.WARNING, **details)
                alert("fallback", f"Answers switched to {FALLBACK_GENERATION['model']}", **details)
        fallback = {**primary, **FALLBACK_GENERATION}
        return generate(question, passages, fallback), fallback["model"]

    def predict(self, anchor_id: str, question: str) -> dict:
        return self.answer(anchor_id, question)[0]
