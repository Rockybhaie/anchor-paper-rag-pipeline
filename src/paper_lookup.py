"""Find the anchor paper a user means, from an arXiv link, an arXiv ID or a title.

OpenAlex resolves both, without a key and without the strict limits of Semantic Scholar. Only
papers with an arXiv copy are returned, because the build downloads free PDFs from arXiv.

Example: python -m src.paper_lookup "Mamba: Linear-Time Sequence Modeling"
"""

from __future__ import annotations

import argparse
import re

from src.collect_citations import OPENALEX, OPENALEX_FIELDS, _request, abstract_of, arxiv_of

# New-style IDs such as 2312.00752 or 2312.00752v2, and old-style ones such as cs/0112017.
NEW_ID = r"\d{4}\.\d{4,5}"
OLD_ID = r"[a-z\-]+(?:\.[A-Z]{2})?/\d{7}"
ARXIV_ID = re.compile(rf"(?<![\w.])({NEW_ID}|{OLD_ID})(?:v\d+)?(?![\w])")
ARXIV_URL = re.compile(rf"arxiv\.org/(?:abs|pdf|html)/({NEW_ID}|{OLD_ID})", re.IGNORECASE)


class PaperNotFound(LookupError):
    """No paper with an arXiv copy matches what the user entered."""


def parse_arxiv_id(text: str) -> str | None:
    """Return the arXiv ID in a link or a bare ID, without its version, or None for a title."""
    text = text.strip()
    match = ARXIV_URL.search(text) or ARXIV_ID.fullmatch(text.removeprefix("arXiv:"))
    return match.group(1) if match else None


def anchor_id_for(arxiv: str) -> str:
    """A stable ID that is safe in URLs and Pinecone namespaces, such as arxiv-2312-00752."""
    return "arxiv-" + re.sub(r"[^a-z0-9]+", "-", arxiv.lower()).strip("-")


def to_paper(work: dict) -> dict | None:
    """Turn an OpenAlex work into the anchor fields, or None if it has no arXiv copy."""
    arxiv = arxiv_of(work.get("ids"))
    if not arxiv or not work.get("title"):
        return None
    authors = [a["author"]["display_name"] for a in work.get("authorships") or []]
    return {
        "id": anchor_id_for(arxiv),
        "arxiv": arxiv,
        "openalex": work["id"].rsplit("/", 1)[-1],
        "title": work["title"],
        "authors": ", ".join(authors[:6]) + (" et al." if len(authors) > 6 else ""),
        "year": work.get("publication_year"),
        "citation_count": work.get("cited_by_count") or 0,
        "abstract": abstract_of(work.get("abstract_inverted_index")),
    }


def _works(params: dict) -> list[dict]:
    params = {**params, "select": OPENALEX_FIELDS}
    return _request(f"{OPENALEX}/works", tries=4, params=params).json().get("results") or []


def lookup_arxiv(arxiv: str) -> dict:
    for work in _works({"filter": f"ids.arxiv:{arxiv}", "per-page": 5}):
        if (paper := to_paper(work)) and paper["arxiv"] == arxiv:
            return paper
    raise PaperNotFound(f"No paper found for arXiv {arxiv}.")


def search(query: str, limit: int = 8) -> list[dict]:
    """Search titles, most cited first, so "attention is all you need" finds the famous paper.

    Papers without an arXiv copy are left out, so fewer than limit can return. If no title
    matches, a full-text search is tried.
    """
    # Commas, colons and bars have a meaning inside an OpenAlex filter.
    words = " ".join(re.sub(r"[,:|]+", " ", query).split())
    size = limit * 3
    titles = {"filter": f"title.search:{words}", "sort": "cited_by_count:desc", "per-page": size}
    works = _works(titles) or _works({"search": query, "per-page": size})
    papers = {}
    for work in works:
        if (paper := to_paper(work)) and paper["arxiv"] not in papers:
            papers[paper["arxiv"]] = paper
    return list(papers.values())[:limit]


def resolve(text: str, limit: int = 8) -> list[dict]:
    """Return the matching papers: one for an arXiv link or ID, or the best title matches."""
    text = text.strip()
    if len(text) < 3:
        raise PaperNotFound("Enter an arXiv link, an arXiv ID or at least three characters.")
    arxiv = parse_arxiv_id(text)
    papers = [lookup_arxiv(arxiv)] if arxiv else search(text, limit)
    if not papers:
        raise PaperNotFound(f"No paper with an arXiv copy matches {text!r}.")
    return papers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", help="An arXiv link, an arXiv ID or a title")
    for paper in resolve(parser.parse_args().query):
        print(f"{paper['arxiv']:<14} {paper['year']}  {paper['citation_count']:>6} citations  "
              f"{paper['title']}")


if __name__ == "__main__":
    main()
