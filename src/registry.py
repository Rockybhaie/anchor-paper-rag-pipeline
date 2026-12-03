"""The list of papers built at runtime, kept in Pinecone so it survives a restart.

Render's free disk is wiped on every restart, but the vectors in Pinecone are not. So each built
paper is saved as one record in a `registry` namespace of the same index: a placeholder vector,
with the paper, its citing papers, the index manifest and the quality report as JSON metadata.
The four featured papers are not stored here; their manifests are committed to the repository.
"""

from __future__ import annotations

import json
import threading

import numpy as np

from src.embeddings import DIMENSIONS

NAMESPACE = "registry"
# Pinecone allows 40 KB of metadata per vector. Records are kept well under it.
MAX_RECORD_BYTES = 36_000
ABSTRACT_CHARS = 1500


def placeholder(dimension: int) -> np.ndarray:
    """Pinecone rejects all-zero vectors for cosine indexes, so records use a fixed unit vector."""
    return np.full((1, dimension), 1 / np.sqrt(dimension), dtype=np.float32)


def compact(record: dict) -> dict:
    """Shorten long text fields until the record fits in Pinecone's metadata limit."""
    record = json.loads(json.dumps(record))
    anchor = record.get("anchor", {})
    if anchor.get("abstract"):
        anchor["abstract"] = anchor["abstract"][:ABSTRACT_CHARS]
    for limit in (300, 150, 60, 0):
        if len(json.dumps(record).encode("utf-8")) <= MAX_RECORD_BYTES:
            return record
        for paper in record.get("papers", []):
            paper["reason"] = (paper.get("reason") or "")[:limit]
        for item in (record.get("quality") or {}).get("items", []):
            item["answer"] = (item.get("answer") or "")[: limit * 2]
    raise ValueError(f"The registry record for {record.get('id')} is too large for Pinecone.")


class Registry:
    """Read and write paper records. Works with PineconeStore and with InMemoryStore in tests."""

    def __init__(self, store, model: str = "text-embedding-3-small"):
        self.store = store
        self.dimension = DIMENSIONS[model]
        self._cache: dict[str, dict] | None = None
        self._lock = threading.Lock()

    def save(self, record: dict) -> dict:
        record = compact(record)
        metadata = [{"record": json.dumps(record, ensure_ascii=False)}]
        with self._lock:
            self.store.upsert(NAMESPACE, [record["id"]], placeholder(self.dimension), metadata)
            if self._cache is not None:
                self._cache[record["id"]] = record
        return record

    def _load(self) -> dict[str, dict]:
        with self._lock:
            if self._cache is None:
                ids = self.store.list_ids(NAMESPACE, self.dimension)
                rows = self.store.fetch(NAMESPACE, self.dimension, ids, values=False) if ids else {}
                self._cache = {
                    key: json.loads(row["metadata"]["record"])
                    for key, row in rows.items()
                    if "record" in row.get("metadata", {})
                }
            return self._cache

    def get(self, paper_id: str) -> dict | None:
        return self._load().get(paper_id)

    def all(self) -> list[dict]:
        return sorted(self._load().values(), key=lambda r: r.get("built_at", ""), reverse=True)

    def built_since(self, timestamp: str) -> int:
        """How many papers were built at or after an ISO timestamp, for the daily cap."""
        return sum(1 for record in self._load().values() if record.get("built_at", "") >= timestamp)
