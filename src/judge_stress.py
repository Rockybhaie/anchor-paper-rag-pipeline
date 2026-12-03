"""Stress-test the LLM judges with claims whose correct verdict is known by construction.

No human labels are needed. From passages of the served indexes, an LLM writes a claim each
passage clearly states (supported), then copies with one planted error each:
  negated     the meaning is reversed
  swapped     a method, model or dataset is replaced with one the passage never mentions
  fabricated  an invented result or detail is added
  number      one number is changed
  unrelated   a true claim from a different paper's passage, checked against this context
Each copy is checked automatically (for example, the number really changed) and dropped if not.

Every judge then checks every claim against a realistic context: the passage plus three other
passages from the same paper, as in a real answer. A judge is right when it marks supported
claims SUPPORTED and planted errors anything else. Results go to results/judge_stress/ and to
the MLflow experiment focus-judge-stress-test.

  python -m src.judge_stress make   # write the claim set (Gemini, free tier)
  python -m src.judge_stress run    # run the four judges and log the comparison
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlflow

from src.build_index import load_index
from src.config import PROMPTS, RESULTS, ROOT, load_anchors, load_config
from src.generation import format_context, read_prompt
from src.judge import Judge
from src.llm import chat
from src.tracking import finish, get_experiment, use_tracking

FOLDER = RESULTS / "judge_stress"
APP_TABLE = ROOT / "frontend" / "src" / "data" / "stress.json"
EXPERIMENT = "focus-judge-stress-test"
SEED = 7
PASSAGES_PER_ANCHOR = 18
CONTEXT_DISTRACTORS = 3
ERROR_TYPES = ["negated", "swapped", "fabricated", "number", "unrelated"]
WRITER = {"provider": "gemini", "model": "gemini-3.5-flash-lite"}
JUDGES = {
    "gpt-4o-mini": {"provider": "openai", "model": "gpt-4o-mini", "prompt": "rubric"},
    "gpt-5-nano": {"provider": "openai", "model": "gpt-5-nano", "prompt": "rubric"},
    "gemini-3.5-flash-lite": {
        "provider": "gemini", "model": "gemini-3.5-flash-lite", "prompt": "rubric"
    },
    "gpt-oss-20b": {"provider": "groq", "model": "openai/gpt-oss-20b", "prompt": "rubric"},
}
# Workers and seconds between calls. Free tiers limit requests per minute, so their judges run
# one call at a time, spaced out; their waiting is not counted in the latency.
PACING = {"openai": (4, 0.0), "gemini": (1, 4.5), "groq": (1, 2.5)}
STOPWORDS = set(
    "the and for that with this from are was were which their have has been into than then "
    "they them these those such also can its our not but more most other only over each both "
    "when where while using used uses based show shows shown".split()
)
NEGATIONS = re.compile(
    r"\b(not|no|never|cannot|can't|fails?|failed|without|unable|neither|nor|worse|"
    r"underperforms?|decreases?|reduces?|lacks?|less)\b",
    re.IGNORECASE,
)


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]{3,}", text.lower()) if w not in STOPWORDS}


def numbers(text: str) -> list[str]:
    """The numbers a claim states, leaving out reference markers such as [5] or [3, 7]."""
    return re.findall(r"\d+(?:\.\d+)?", re.sub(r"\[[\d,\s\-]+\]", " ", text))


def grounded(claim: str, passage: str, minimum: float = 0.7) -> bool:
    """Most of the claim's content words appear in the passage, so it is close to its wording."""
    words = content_words(claim)
    return bool(words) and len(words & content_words(passage)) / len(words) >= minimum


def check_variant(kind: str, supported: str, variant: str | None, passage: str = "") -> bool:
    """Confirm the planted error is really there, so its expected verdict is safe.

    The copy must keep most of the claim's wording (so it is the same claim, altered), and what
    it adds must not appear in the passage (so the passage cannot support it by chance).
    """
    if not variant or variant.strip().lower() == supported.strip().lower():
        return False
    if not grounded(supported, variant, minimum=0.6):
        return False
    passage_words = content_words(passage)
    if kind == "number":
        added = set(numbers(variant)) - set(numbers(supported))
        return bool(added) and not added & set(numbers(passage))
    if kind == "negated":
        return len(NEGATIONS.findall(variant)) != len(NEGATIONS.findall(supported))
    if kind in ("swapped", "fabricated"):
        return bool(content_words(variant) - content_words(supported) - passage_words)
    return True


def sample_passages(rng: random.Random, chunks: list[dict], count: int) -> list[dict]:
    """Passages with enough substance to state a fact: long, and from the body of a paper."""
    usable = [c for c in chunks if len(c["text"]) >= 500 and len(content_words(c["text"])) >= 40]
    return rng.sample(usable, min(count, len(usable)))


def context_for(rng: random.Random, target: dict, chunks: list[dict]) -> str:
    others = rng.sample([c for c in chunks if c["id"] != target["id"]], CONTEXT_DISTRACTORS)
    passages = [target, *others]
    rng.shuffle(passages)
    return format_context(passages)


def write_claims(passage: str, writer: dict = WRITER) -> dict:
    _, template = read_prompt(PROMPTS / "judge" / "stress_claims.txt")
    reply = chat(
        writer["provider"], writer["model"],
        [{"role": "user", "content": template.replace("{passage}", passage)}],
        temperature=0.0, max_tokens=700,
    ).text
    match = re.search(r"\{.*\}", reply.replace("```json", "").replace("```", ""), re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in reply: {reply[:120]}")
    return json.loads(match.group(0))


def make_set(anchors: list[str], per_anchor: int = PASSAGES_PER_ANCHOR, seed: int = SEED,
             writer=write_claims, chunk_source=None) -> list[dict]:
    """Build the balanced claim set: per passage one supported claim and one planted error."""
    rng = random.Random(seed)
    config = load_config("serving")
    chunk_source = chunk_source or (lambda anchor: load_index(anchor, config).chunks)
    items, pending_unrelated = [], []
    error_cycle = 0
    for anchor in anchors:
        chunks = chunk_source(anchor)
        for target in sample_passages(rng, chunks, per_anchor):
            try:
                written = writer(target["text"])
            except (ValueError, json.JSONDecodeError):
                continue
            supported = str(written.get("supported") or "").strip()
            if not grounded(supported, target["text"]):
                continue
            context = context_for(rng, target, chunks)
            base = {"anchor": anchor, "passage_id": target["id"], "passage": target["text"],
                    "context": context}
            items.append(base | {"claim": supported, "kind": "supported", "expected": "SUPPORTED"})
            # Rotate the error types, so each is planted about equally often.
            for offset in range(len(ERROR_TYPES)):
                kind = ERROR_TYPES[(error_cycle + offset) % len(ERROR_TYPES)]
                if kind == "unrelated":
                    pending_unrelated.append(base)
                    break
                if check_variant(kind, supported, written.get(kind), target["text"]):
                    items.append(base | {"claim": written[kind].strip(), "kind": kind,
                                         "expected": "NOT_SUPPORTED"})
                    break
            error_cycle += 1
    # An unrelated claim is a supported claim from another paper, checked against this context.
    supported_claims = [(i["anchor"], i["claim"]) for i in items if i["kind"] == "supported"]
    for base in pending_unrelated:
        others = [claim for anchor, claim in supported_claims if anchor != base["anchor"]]
        candidates = [c for c in others if not grounded(c, base["context"], minimum=0.35)]
        if candidates:
            items.append(base | {"claim": rng.choice(candidates), "kind": "unrelated",
                                 "expected": "NOT_SUPPORTED"})
    for number, item in enumerate(items, start=1):
        item["id"] = number
    return items


def judge_claim(judge: Judge, item: dict) -> dict:
    """One claim per call, so a judge cannot compare a claim with its altered copy."""
    start = time.perf_counter()
    try:
        _, verdicts = judge.verify_claims([item["claim"]], item["context"])
        verdict = verdicts[0]["verdict"]
    except (ValueError, json.JSONDecodeError, KeyError):
        verdict = "UNREADABLE"
    return {"id": item["id"], "verdict": verdict, "seconds": time.perf_counter() - start}


def score(items: list[dict], verdicts: dict[int, str]) -> dict:
    """Accuracy overall, the false-alarm rate on true claims and the catch rate per error type."""
    correct, by_kind = 0, defaultdict(lambda: [0, 0])
    for item in items:
        verdict = verdicts[item["id"]]
        right = (verdict == "SUPPORTED") == (item["expected"] == "SUPPORTED")
        correct += right
        by_kind[item["kind"]][0] += right
        by_kind[item["kind"]][1] += 1
    metrics = {"accuracy": correct / len(items)}
    true_right, true_total = by_kind["supported"]
    metrics["false_alarm_rate"] = 1 - true_right / true_total if true_total else 0.0
    errors = [kind for kind in by_kind if kind != "supported"]
    caught = sum(by_kind[k][0] for k in errors)
    planted = sum(by_kind[k][1] for k in errors)
    metrics["error_catch_rate"] = caught / planted if planted else 0.0
    true_rate = 1 - metrics["false_alarm_rate"]
    metrics["balanced_accuracy"] = (metrics["error_catch_rate"] + true_rate) / 2
    for kind in errors:
        metrics[f"catch_{kind}"] = by_kind[kind][0] / by_kind[kind][1]
    metrics["unreadable"] = sum(1 for v in verdicts.values() if v == "UNREADABLE")
    return {key: round(value, 4) for key, value in metrics.items()}


def run_judge(name: str, settings: dict, items: list[dict]) -> dict:
    workers, pause = PACING.get(settings["provider"], (2, 0.0))
    judge = Judge(settings)

    def one(item: dict) -> dict:
        row = judge_claim(judge, item)
        time.sleep(pause)
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, items))
    verdicts = {row["id"]: row["verdict"] for row in rows}
    metrics = score(items, verdicts) | {
        "cost_per_claim_usd": round(judge.cost / len(items), 6),
        "mean_seconds_per_claim": round(sum(r["seconds"] for r in rows) / len(rows), 2),
    }
    return {"judge": name, "settings": settings, "metrics": metrics, "verdicts": verdicts}


def write_table(results: list[dict], folder: Path) -> str:
    columns = ["accuracy", "balanced_accuracy", "false_alarm_rate", "error_catch_rate",
               *[f"catch_{kind}" for kind in ERROR_TYPES], "cost_per_claim_usd",
               "mean_seconds_per_claim"]
    lines = ["| judge | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for result in sorted(results, key=lambda r: -r["metrics"]["balanced_accuracy"]):
        values = [str(result["metrics"].get(column, "")) for column in columns]
        lines.append(f"| {result['judge']} | " + " | ".join(values) + " |")
    table = "\n".join(lines) + "\n"
    (folder / "results.md").write_text(table, encoding="utf-8")
    return table


def save_set(items: list[dict], folder: Path = FOLDER, seed: int = SEED) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "claims.jsonl", "w", encoding="utf-8") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    # Ten claims for a person to read, as a sanity check that the planted errors are real.
    sample = random.Random(seed).sample(items, min(10, len(items)))
    with open(folder / "sanity_check.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "kind", "expected", "claim", "passage", "looks_right (y/n)"])
        for item in sample:
            writer.writerow([item["id"], item["kind"], item["expected"], item["claim"],
                             item["passage"][:600], ""])
    counts = Counter(item["kind"] for item in items)
    print(f"Wrote {len(items)} claims to {folder}: {dict(counts)}")


def load_set(folder: Path = FOLDER) -> list[dict]:
    lines = (folder / "claims.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run_all(judges: dict[str, dict], folder: Path = FOLDER, log: bool = True,
            fresh: bool = False) -> list[dict]:
    """Run each judge and save it at once, so a rate-limit failure loses nothing.

    A judge already saved is skipped unless fresh is set, so a stopped run can resume.
    """
    items = load_set(folder)
    saved = folder / "by_judge"
    saved.mkdir(parents=True, exist_ok=True)
    for name, settings in judges.items():
        path = saved / f"{name}.json"
        if path.exists() and not fresh:
            print(f"{name}: already judged, skipped", flush=True)
            continue
        print(f"Judging {len(items)} claims with {name}...", flush=True)
        result = run_judge(name, settings, items)
        print(f"  {result['metrics']}", flush=True)
        path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        if log:
            log_judge(result, items, folder)
    order = list(JUDGES)
    results = [json.loads(path.read_text(encoding="utf-8")) for path in saved.glob("*.json")]
    results.sort(key=lambda r: order.index(r["judge"]) if r["judge"] in order else len(order))
    (folder / "verdicts.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    if folder == FOLDER:  # Only the real results reach the app, never a test's.
        export_for_app(results)
    print(write_table(results, folder))
    return results


def export_for_app(results: list[dict], path: Path = APP_TABLE) -> None:
    """Copy the metrics into the frontend, whose Monitoring drawer shows the comparison."""
    if path.parent.exists():
        rows = [{"judge": r["judge"], "metrics": r["metrics"]} for r in results]
        path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


def log_judge(result: dict, items: list[dict], folder: Path) -> None:
    use_tracking()
    experiment = get_experiment(EXPERIMENT)
    counts = Counter(item["kind"] for item in items)
    with mlflow.start_run(experiment_id=experiment, run_name=f"judge-{result['judge']}"):
        mlflow.log_params({f"judge.{k}": v for k, v in result["settings"].items()}
                          | {"claims": len(items), "seed": SEED,
                             "context_passages": CONTEXT_DISTRACTORS + 1,
                             "writer": WRITER["model"]}
                          | {f"count.{kind}": n for kind, n in counts.items()})
        mlflow.log_metrics(result["metrics"])
        mlflow.set_tags({"focus": "llm-as-a-judge", "test": "planted-errors"})
        mlflow.log_artifact(str(folder / "claims.jsonl"))
        mlflow.log_dict(result, "verdicts.json")
    finish(ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["make", "run"])
    parser.add_argument("--judges", nargs="*", choices=list(JUDGES), help="Default: all four.")
    parser.add_argument("--no-log", action="store_true", help="Do not log to MLflow.")
    parser.add_argument("--fresh", action="store_true", help="Judge again, even if saved.")
    args = parser.parse_args()
    if args.action == "make":
        save_set(make_set(list(load_anchors())))
    else:
        chosen = {name: JUDGES[name] for name in (args.judges or JUDGES)}
        run_all(chosen, log=not args.no_log, fresh=args.fresh)


if __name__ == "__main__":
    main()
