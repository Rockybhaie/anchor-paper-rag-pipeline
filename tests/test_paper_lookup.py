import pytest

from src import paper_lookup
from src.paper_lookup import PaperNotFound, anchor_id_for, parse_arxiv_id, resolve


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


def work(arxiv, title="A Paper", authors=7, work_id="W1"):
    return {
        "id": f"https://openalex.org/{work_id}",
        "title": title,
        "publication_year": 2024,
        "authorships": [{"author": {"display_name": f"Author {i}"}} for i in range(authors)],
        "ids": {"arxiv": f"https://arxiv.org/abs/{arxiv}"} if arxiv else {"doi": "10.1/x"},
        "cited_by_count": 42,
        "abstract_inverted_index": {"An": [0], "abstract.": [1]},
    }


def serve(monkeypatch, results, calls=None):
    def fake_request(url, tries=7, params=None, **kwargs):
        if calls is not None:
            calls.append((url, params))
        return FakeResponse({"results": results})

    monkeypatch.setattr(paper_lookup, "_request", fake_request)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2312.00752", "2312.00752"),
        ("2312.00752v2", "2312.00752"),
        ("arXiv:1706.03762", "1706.03762"),
        ("https://arxiv.org/abs/2312.00752v1", "2312.00752"),
        ("https://arxiv.org/pdf/2312.00752", "2312.00752"),
        ("arxiv.org/html/2501.00663v3#section", "2501.00663"),
        ("cs/0112017", "cs/0112017"),
        ("Mamba: Linear-Time Sequence Modeling", None),
        ("attention is all you need", None),
    ],
)
def test_parse_arxiv_id_reads_links_and_ids_but_not_titles(text, expected):
    assert parse_arxiv_id(text) == expected


def test_anchor_id_is_safe_for_urls_and_namespaces():
    assert anchor_id_for("2312.00752") == "arxiv-2312-00752"
    assert anchor_id_for("cs/0112017") == "arxiv-cs-0112017"


def test_resolve_looks_up_an_arxiv_id_directly(monkeypatch):
    calls = []
    serve(monkeypatch, [work("2312.00752v2", "Mamba", work_id="W4389326242")], calls)

    papers = resolve("https://arxiv.org/abs/2312.00752v2")

    assert calls[0][0] == "https://api.openalex.org/works"
    assert calls[0][1]["filter"] == "ids.arxiv:2312.00752"
    assert papers == [{
        "id": "arxiv-2312-00752",
        "arxiv": "2312.00752",
        "openalex": "W4389326242",
        "title": "Mamba",
        "authors": "Author 0, Author 1, Author 2, Author 3, Author 4, Author 5 et al.",
        "year": 2024,
        "citation_count": 42,
        "abstract": "An abstract.",
    }]


def test_resolve_searches_titles_and_drops_papers_without_arxiv_or_repeats(monkeypatch):
    rows = [
        work(None, "Journal only"),
        work("1706.03762", "Attention"),
        work("1706.03762v5", "Attention again"),
        work("2401.00001", "Other"),
    ]
    serve(monkeypatch, rows)

    assert [paper["title"] for paper in resolve("attention is all you need")] == [
        "Attention",
        "Other",
    ]
    assert [paper["title"] for paper in resolve("attention", limit=1)] == ["Attention"]


def test_resolve_reports_an_unknown_arxiv_id(monkeypatch):
    serve(monkeypatch, [])
    with pytest.raises(PaperNotFound, match="9999.99999"):
        resolve("9999.99999")


def test_resolve_reports_a_search_with_no_arxiv_matches(monkeypatch):
    serve(monkeypatch, [work(None, "Journal only")])
    with pytest.raises(PaperNotFound):
        resolve("a title nobody wrote")


def test_resolve_rejects_input_that_is_too_short():
    with pytest.raises(PaperNotFound):
        resolve("ab")


def test_search_matches_titles_most_cited_first_and_falls_back_to_full_text(monkeypatch):
    calls = []

    def fake_request(url, tries=7, params=None, **kwargs):
        calls.append(params)
        found = [] if "filter" in params else [work("2401.00001", "Found by full text")]
        return FakeResponse({"results": found})

    monkeypatch.setattr(paper_lookup, "_request", fake_request)

    papers = resolve("Mamba: linear-time, selective")

    assert calls[0]["filter"] == "title.search:Mamba linear-time selective"
    assert calls[0]["sort"] == "cited_by_count:desc"
    assert calls[1]["search"] == "Mamba: linear-time, selective"
    assert [paper["title"] for paper in papers] == ["Found by full text"]
