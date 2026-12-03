import json

import pytest

from src import collect_citations as collect
from src.collect_citations import parse_score, rank_candidates, select_papers, title_key
from src.llm import ChatResult


def candidate(arxiv, category="Core Extension", influential=True, total=12, citations=0):
    return {
        "arxiv": arxiv,
        "title": f"Paper {arxiv}",
        "category": category,
        "influential": influential,
        "total": total,
        "citation_count": citations,
    }


def test_parse_score_adds_the_total_and_handles_code_fences():
    reply = '```json\n{"relevance": 5, "depth": 4, "density": 3, "category": "Application"}\n```'
    assert parse_score(reply)["total"] == 12


def test_parse_score_rejects_a_reply_that_is_not_json():
    with pytest.raises(json.JSONDecodeError):
        parse_score("I cannot score this paper.")


def test_rank_puts_influential_papers_above_high_abstract_scores():
    papers = [
        {"arxiv": "a", "influential": False, "citation_count": 900},
        {"arxiv": "b", "influential": True, "citation_count": 1},
        {"arxiv": "c", "influential": True, "citation_count": 50},
    ]
    scores = {
        "a": {"total": 15, "category": "Core Extension"},
        "b": {"total": 13, "category": "Application"},
        "c": {"total": 13, "category": "Application"},
    }
    assert [p["arxiv"] for p in rank_candidates(papers, scores)] == ["c", "b", "a"]


def test_rank_drops_weak_citations_and_unscored_papers():
    papers = [{"arxiv": "a", "influential": True, "citation_count": 0}, {"arxiv": "b"}]
    assert rank_candidates(papers, {"a": {"total": 15, "category": "Weak Citation"}}) == []


def test_select_keeps_the_category_mix_when_it_can():
    ranked = [candidate(f"core{i}") for i in range(20)]
    ranked += [candidate(f"app{i}", "Application") for i in range(5)]
    ranked += [candidate(f"theory{i}", "Related Theory") for i in range(5)]

    chosen = select_papers(ranked, 14, set(), lambda c: c)

    categories = [paper["category"] for paper in chosen]
    assert categories.count("Core Extension") == 7
    assert categories.count("Application") == 4
    assert categories.count("Related Theory") == 3


def test_select_fills_the_target_when_a_category_runs_short():
    ranked = [candidate(f"core{i}") for i in range(20)]
    assert len(select_papers(ranked, 14, set(), lambda c: c)) == 14


def test_select_skips_papers_used_elsewhere_and_ones_that_fail_checks():
    ranked = [candidate("used"), candidate("bad"), candidate("good")]
    used = {title_key("Paper used")}

    chosen = select_papers(ranked, 2, used, lambda c: None if c["arxiv"] == "bad" else c)

    assert [paper["arxiv"] for paper in chosen] == ["good"]


def test_title_key_ignores_case_and_punctuation():
    assert title_key("Attention Is Not: Retention!") == title_key("attention is not retention")


def test_top_candidates_prefers_influential_then_cited_papers():
    papers = [
        {"arxiv": "a", "influential": False, "citation_count": 900},
        {"arxiv": "b", "influential": True, "citation_count": 1},
        {"arxiv": "c", "influential": True, "citation_count": 50},
    ]
    assert [p["arxiv"] for p in collect.top_candidates(papers, 2)] == ["c", "b"]


def test_parse_batch_scores_keeps_only_known_ids_and_valid_scores():
    reply = """```json
    [{"id": "1", "relevance": 5, "depth": 4, "density": 3, "category": "Application"},
     {"id": "2", "relevance": "x", "depth": 4, "density": 3, "category": "Application"},
     {"id": "3", "relevance": 5, "depth": 4, "density": 3, "category": "Made Up"},
     {"id": "9", "relevance": 5, "depth": 5, "density": 5, "category": "Application"}]
    ```"""

    scores = collect.parse_batch_scores(reply, ["1", "2", "3"])

    assert scores == {"1": {"relevance": 5, "depth": 4, "density": 3,
                            "category": "Application", "total": 12}}


def test_parse_batch_scores_rejects_a_reply_without_a_list():
    with pytest.raises(ValueError):
        collect.parse_batch_scores("I cannot help with that.", ["1"])


def test_score_batches_scores_in_batches_and_skips_unreadable_replies(monkeypatch):
    prompts = []

    def fake_chat(provider, model, messages, **kwargs):
        prompt = messages[0]["content"]
        prompts.append(prompt)
        if "id: p3" in prompt:
            return ChatResult("not json", 10, 10, 0.1)
        ids = [line[4:] for line in prompt.splitlines() if line.startswith("id: ")]
        rows = [{"id": i, "relevance": 4, "depth": 4, "density": 4, "category": "Core Extension"}
                for i in ids]
        return ChatResult(json.dumps(rows), 1000, 100, 0.1)

    monkeypatch.setattr(collect, "get_client", lambda provider: None)
    monkeypatch.setattr(collect, "chat", fake_chat)
    papers = [{"arxiv": f"p{i}", "title": "T", "abstract": "A"} for i in range(5)]

    scores, cost = collect.score_batches("Anchor", papers, "openai", "gpt-4o-mini", batch_size=2)

    assert len(prompts) == 3
    assert sorted(scores) == ["p0", "p1", "p4"]
    assert cost > 0


def test_choose_papers_checks_pages_and_looks_up_versions_once(monkeypatch, tmp_path):
    version_calls = []

    def fake_versions(ids, pause=3.0):
        version_calls.append(ids)
        return {i: "v2" for i in ids}

    pages = {"00_anchor": 20, "c1": 3, "c2": 12}
    monkeypatch.setattr(collect, "latest_arxiv_versions", fake_versions)
    monkeypatch.setattr(
        collect,
        "inspect_pdf",
        lambda url, path, pause=3.0: {"sha256": "x", "pages": pages[path.stem]},
    )
    anchor = {"arxiv": "anchor", "title": "Anchor", "authors": "A", "year": 2024}
    ranked = [candidate("c1"), candidate("c2")]
    for paper in ranked:
        paper |= {"authors": "B", "year": 2025, "reason": "r"}

    anchor_entry, chosen = collect.choose_papers(anchor, ranked, 2, set(), tmp_path, pause=0)

    assert len(version_calls) == 1
    assert anchor_entry["urls"] == ["https://arxiv.org/pdf/anchorv2"]
    assert [paper["id"] for paper in chosen] == ["c2"]


def test_choose_papers_fails_when_the_anchor_cannot_be_downloaded(monkeypatch, tmp_path):
    monkeypatch.setattr(collect, "latest_arxiv_versions", lambda ids, pause=3.0: {})
    monkeypatch.setattr(collect, "inspect_pdf", lambda url, path, pause=3.0: None)
    anchor = {"arxiv": "anchor", "title": "Anchor", "authors": "A", "year": 2024}

    with pytest.raises(RuntimeError, match="anchor paper"):
        collect.choose_papers(anchor, [], 2, set(), tmp_path, pause=0)


def test_citing_candidates_stops_at_the_page_cap(monkeypatch):
    offsets = []

    class Page:
        def __init__(self, data):
            self.data = data

        def json(self):
            return self.data

    def fake_request(url, params=None, **kwargs):
        offsets.append(params["offset"])
        row = {
            "isInfluential": params["offset"] == 0,
            "citingPaper": {
                "title": f"Paper {params['offset']}",
                "externalIds": {"ArXiv": f"2401.{params['offset']:05d}"},
                "abstract": "An abstract.",
                "authors": [{"name": "A"}],
            },
        }
        return Page({"data": [row], "next": params["offset"] + 500})

    monkeypatch.setattr(collect, "_request", fake_request)

    listed, candidates = collect.citing_candidates("2312.00752", pause=0, max_pages=2)

    assert offsets == [0, 500]
    assert listed == 2
    assert [c["arxiv"] for c in candidates] == ["2401.00000", "2401.00500"]
    assert candidates[0]["influential"] is True


def test_arxiv_of_and_abstract_of_read_openalex_records():
    assert collect.arxiv_of({"arxiv": "https://arxiv.org/abs/2312.00752v2"}) == "2312.00752"
    assert collect.arxiv_of({"arxiv": "https://arxiv.org/abs/cs/0112017"}) == "cs/0112017"
    assert collect.arxiv_of({"doi": "x"}) is None
    assert collect.abstract_of({"world": [1], "Hello": [0], "again,": [2]}) == "Hello world again,"
    assert collect.abstract_of(None) == ""


def test_openalex_candidates_keep_arxiv_papers_with_abstracts(monkeypatch):
    params_seen = []

    def work(arxiv, title, abstract=True, cited=5):
        return {
            "title": title,
            "publication_year": 2024,
            "authorships": [{"author": {"display_name": "A"}}],
            "ids": {"arxiv": f"https://arxiv.org/abs/{arxiv}"} if arxiv else {},
            "cited_by_count": cited,
            "abstract_inverted_index": {"Text.": [0]} if abstract else None,
        }

    class Page:
        def json(self):
            return {"results": [
                work("2401.00001", "Kept", cited=90),
                work("2401.00002", "No abstract", abstract=False),
                work(None, "No arXiv"),
                work("2312.00752", "The anchor itself"),
                work("2401.00001v2", "Repeat of kept"),
            ]}

    def fake_request(url, tries=7, params=None, **kwargs):
        params_seen.append(params)
        return Page()

    monkeypatch.setattr(collect, "_request", fake_request)

    result = collect.openalex_candidates("W4389326242", "2312.00752", limit=500)

    assert params_seen[0]["filter"] == "cites:W4389326242"
    assert params_seen[0]["sort"] == "cited_by_count:desc"
    assert params_seen[0]["per-page"] == 200
    assert result == [{
        "arxiv": "2401.00001", "title": "Kept", "year": 2024, "authors": "A",
        "abstract": "Text.", "influential": False, "citation_count": 90,
    }]
