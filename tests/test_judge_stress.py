import json

import pytest

from src import judge_stress as stress
from src.llm import ChatResult

FILLER = (
    "Experiments cover language modeling benchmarks with several architectures and careful "
    "ablations of memory depth, gating functions, optimizer momentum, chunked training kernels, "
    "parallel scans, sequence lengths, retrieval tasks, needle tests, reasoning puzzles, "
    "throughput measurements, perplexity curves, scaling behaviour and downstream evaluations. "
)


def chunk(anchor, number, fact):
    return {"id": f"{anchor}-{number}", "text": fact + " " + FILLER * 2, "title": anchor.title(),
            "year": 2025}


FACTS = {
    "titans": "Titans reaches 2 million tokens of context with a neural long-term memory module.",
    "hrm": "The hierarchical reasoning model solves Sudoku puzzles from 1000 training samples.",
}


def fake_writer(passage):
    fact = next(f for f in FACTS.values() if f in passage)
    first = fact.split(" ")[0]
    return {
        "supported": fact,
        "negated": fact.replace("reaches", "never reaches").replace("solves", "fails to solve"),
        "swapped": fact.replace(first, "Mambafusion"),
        "fabricated": fact.rstrip(".") + ", beating GPT-4 by 12 points on MMLU.",
        "number": fact.replace("2 million", "8 million").replace("1000", "50000"),
    }


def chunk_source(anchor):
    return [chunk(anchor, i, FACTS[anchor]) for i in range(8)]


def test_checks_confirm_each_planted_error_is_real():
    claim = "Titans reaches 2 million tokens of context."
    assert stress.check_variant("number", claim, "Titans reaches 3 million tokens of context.")
    assert not stress.check_variant("number", "No digits here at all.", "None here either.")
    assert stress.check_variant("negated", claim, "Titans never reaches 2 million tokens.")
    assert not stress.check_variant("negated", claim, "Titans reaches 2 million tokens, wow.")
    assert stress.check_variant("swapped", claim, "Mamba reaches 2 million tokens of context.")
    assert not stress.check_variant("fabricated", claim, claim)
    assert stress.grounded(claim, "In our tests, Titans reaches 2 million tokens of context.")
    assert not stress.grounded("Diffusion models generate images.", "Titans uses memory.")


def test_make_set_is_balanced_reproducible_and_checked():
    items = stress.make_set(["titans", "hrm"], per_anchor=5, writer=fake_writer,
                            chunk_source=chunk_source)
    again = stress.make_set(["titans", "hrm"], per_anchor=5, writer=fake_writer,
                            chunk_source=chunk_source)

    assert [i["claim"] for i in items] == [i["claim"] for i in again]
    kinds = [item["kind"] for item in items]
    assert kinds.count("supported") == 10
    assert set(kinds) - {"supported"} == set(stress.ERROR_TYPES)
    assert len(items) == 20
    for item in items:
        assert item["passage"] in item["context"]
        assert item["expected"] == ("SUPPORTED" if item["kind"] == "supported" else "NOT_SUPPORTED")
    unrelated = next(i for i in items if i["kind"] == "unrelated")
    assert FACTS[unrelated["anchor"]] not in unrelated["claim"]


def test_score_counts_partial_as_catching_an_error():
    items = [
        {"id": 1, "kind": "supported", "expected": "SUPPORTED"},
        {"id": 2, "kind": "supported", "expected": "SUPPORTED"},
        {"id": 3, "kind": "number", "expected": "NOT_SUPPORTED"},
        {"id": 4, "kind": "negated", "expected": "NOT_SUPPORTED"},
    ]
    verdicts = {1: "SUPPORTED", 2: "PARTIAL", 3: "PARTIAL", 4: "SUPPORTED"}

    metrics = stress.score(items, verdicts)

    assert metrics["accuracy"] == 0.5
    assert metrics["false_alarm_rate"] == 0.5
    assert metrics["catch_number"] == 1.0 and metrics["catch_negated"] == 0.0
    assert metrics["balanced_accuracy"] == 0.5


def test_run_all_judges_each_claim_alone_and_writes_the_table(tmp_path, monkeypatch):
    items = stress.make_set(["titans", "hrm"], per_anchor=3, writer=fake_writer,
                            chunk_source=chunk_source)
    stress.save_set(items, tmp_path)
    prompts = []

    def fake_chat(provider, model, messages, **kwargs):
        prompt = messages[0]["content"]
        prompts.append(prompt)
        # A judge that believes everything: perfect on true claims, catches nothing.
        return ChatResult(json.dumps([{"id": 1, "verdict": "SUPPORTED"}]), 100, 10, 0.1)

    monkeypatch.setattr("src.judge.chat", fake_chat)

    results = stress.run_all({"credulous": stress.JUDGES["gpt-4o-mini"]}, tmp_path, log=False)

    assert len(prompts) == len(items)
    assert all(prompt.count("\n1. ") == 1 and "\n2. " not in prompt for prompt in prompts)
    metrics = results[0]["metrics"]
    assert metrics["false_alarm_rate"] == 0.0 and metrics["error_catch_rate"] == 0.0
    assert "| credulous |" in (tmp_path / "results.md").read_text(encoding="utf-8")
    assert (tmp_path / "sanity_check.csv").read_text(encoding="utf-8").count("\n") == 11


def test_an_unreadable_reply_is_counted_not_crashed(monkeypatch):
    monkeypatch.setattr("src.judge.chat", lambda *a, **k: ChatResult("no json here", 1, 1, 0.1))
    item = {"id": 1, "claim": "A claim long enough to check.", "context": "Some context."}
    judge = stress.Judge(stress.JUDGES["gpt-4o-mini"])
    assert stress.judge_claim(judge, item)["verdict"] == "UNREADABLE"


@pytest.mark.parametrize("name", list(stress.JUDGES))
def test_every_judge_uses_the_rubric_prompt(name):
    assert stress.JUDGES[name]["prompt"] == "rubric"


def test_an_altered_copy_must_be_the_same_claim_and_add_something_new():
    claim = "The M3 optimizer supports the effectiveness of CMS in different context flows."
    passage = "In Appendix D (Equation 101) we discuss Adam. " + claim
    other_sentence = "In Appendix D (Equation 101) we discuss that Adam is associative memory."
    assert not stress.check_variant("number", claim, other_sentence, passage)
    swapped_to_known = claim.replace("M3", "Adam")
    assert not stress.check_variant("swapped", claim, swapped_to_known, passage)
    assert stress.check_variant("swapped", claim, claim.replace("M3", "Lion"), passage)


def test_reference_markers_are_not_numbers():
    assert stress.numbers("BigBird [6] and Longformer [3, 7] reach 4096 tokens.") == ["4096"]


def test_a_saved_judge_is_skipped_on_the_next_run(tmp_path, monkeypatch):
    items = stress.make_set(["titans"], per_anchor=2, writer=fake_writer, chunk_source=chunk_source)
    stress.save_set(items, tmp_path)
    calls = []

    def fake_chat(provider, model, messages, **kwargs):
        calls.append(model)
        return ChatResult(json.dumps([{"id": 1, "verdict": "NOT_SUPPORTED"}]), 10, 1, 0.1)

    monkeypatch.setattr("src.judge.chat", fake_chat)
    judges = {"sceptic": stress.JUDGES["gpt-4o-mini"]}

    stress.run_all(judges, tmp_path, log=False)
    first = len(calls)
    results = stress.run_all(judges, tmp_path, log=False)

    assert len(calls) == first == len(items)
    assert results[0]["metrics"]["error_catch_rate"] == 1.0
    assert (tmp_path / "by_judge" / "sceptic.json").exists()


def test_export_for_app_writes_only_judge_and_metrics(tmp_path):
    path = tmp_path / "data" / "stress.json"
    path.parent.mkdir()
    results = [{"judge": "a", "settings": {"model": "m"}, "metrics": {"accuracy": 0.9},
                "verdicts": {"1": "SUPPORTED"}}]
    stress.export_for_app(results, path)
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written == [{"judge": "a", "metrics": {"accuracy": 0.9}}]


def test_export_for_app_skips_a_missing_frontend(tmp_path):
    stress.export_for_app([], tmp_path / "missing" / "stress.json")
    assert not (tmp_path / "missing").exists()
