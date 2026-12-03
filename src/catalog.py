"""Every paper the service can answer about: the four featured ones and those built at runtime.

Featured papers come from configs/anchors.yaml and their committed manifests. Built papers come
from the registry in Pinecone. Both are returned in the same shape, so the frontend treats them
alike.
"""

from __future__ import annotations

import json
from functools import cache

from src.config import ANCHOR_DATA, load_anchors

SUMMARY_KEYS = ("arxiv", "title", "authors", "year")


@cache
def featured_record(anchor_id: str) -> dict:
    anchor = load_anchors()[anchor_id]
    manifest = json.loads((ANCHOR_DATA / anchor_id / "manifest.json").read_text("utf-8"))
    keep = ("id", "title", "authors", "year", "category", "total", "reason", "pages")
    papers = []
    for paper in manifest["papers"]:
        if paper["role"] != "citing":
            continue
        item = {key: paper.get(key) for key in keep}
        item["arxiv"] = paper.get("arxiv") or arxiv_from_url(paper["urls"][0])
        papers.append(item)
    return {
        "id": anchor_id,
        "featured": True,
        "anchor": {key: anchor.get(key) for key in SUMMARY_KEYS},
        "papers": papers,
        "quality": None,
        "built_at": None,
    }


def arxiv_from_url(url: str) -> str | None:
    """https://arxiv.org/pdf/2501.00663v2 gives 2501.00663. Other hosts give None."""
    if "arxiv.org/pdf/" not in url:
        return None
    tail = url.split("arxiv.org/pdf/", 1)[1].removesuffix(".pdf")
    base, _, version = tail.rpartition("v")
    return base if base and version.isdigit() else tail


def summary(record: dict) -> dict:
    """The short form shown in lists: who wrote it, how many papers, how good the answers are."""
    quality = record.get("quality") or {}
    return {
        "id": record["id"],
        "featured": record["featured"],
        **{key: record["anchor"].get(key) for key in SUMMARY_KEYS},
        "citing_papers": len(record["papers"]),
        "quality": quality.get("score"),
        "built_at": record.get("built_at"),
    }


class Catalog:
    def __init__(self, registry=None, featured: list[str] | None = None):
        self.registry = registry
        self.featured = list(load_anchors()) if featured is None else featured

    def get(self, paper_id: str) -> dict | None:
        if paper_id in self.featured:
            return featured_record(paper_id)
        return self.registry.get(paper_id) if self.registry else None

    def all(self) -> list[dict]:
        built = self.registry.all() if self.registry else []
        return [featured_record(name) for name in self.featured] + built

    def by_arxiv(self, arxiv: str) -> dict | None:
        """The paper already served for an arXiv ID, featured or built, if there is one."""
        return next((r for r in self.all() if r["anchor"].get("arxiv") == arxiv), None)
