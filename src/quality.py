"""An automatic quality report for each paper built at runtime.

No golden questions exist for a new paper, so the report makes its own: an LLM writes a few
questions from passages of different citing papers, the served pipeline answers them, and the
judge scores each answer for faithfulness and relevancy. The score is shown on the paper and
logged to the shared MLflow server, so a weak build is visible instead of silently served.
"""

from __future__ import annotations

import random

from src.build_index import load_index
from src.config import PROMPTS
from src.generation import format_context, generate, read_prompt
from src.judge import Judge, parse_json_list
from src.llm import chat
from src.retrieval import retrieve

QUESTIONS = 5
WRITER = {"provider": "gemini", "model": "gemini-3.5-flash-lite"}
JUDGE = {"provider": "openai", "model": "gpt-4o-mini", "prompt": "rubric"}
SEED = 7


def pick_passages(chunks: list[dict], count: int = QUESTIONS, seed: int = SEED) -> list[dict]:
    """One substantial passage from each of several citing papers, so questions vary."""
    rng = random.Random(seed)
    by_paper: dict[str, list[dict]] = {}
    for chunk in chunks:
        if chunk["paper_id"] != "00_anchor" and len(chunk["text"]) >= 500:
            by_paper.setdefault(chunk["paper_id"], []).append(chunk)
    papers = rng.sample(sorted(by_paper), min(count, len(by_paper)))
    return [rng.choice(by_paper[paper]) for paper in papers]


def write_questions(title: str, passages: list[dict], writer: dict = WRITER) -> list[str]:
    _, template = read_prompt(PROMPTS / "judge" / "quality_questions.txt")
    numbered = "\n\n".join(f"{i}. {p['text']}" for i, p in enumerate(passages, start=1))
    prompt = template.replace("{title}", title).replace("{passages}", numbered)
    reply = chat(writer["provider"], writer["model"], [{"role": "user", "content": prompt}],
                 temperature=0.0, max_tokens=600).text
    return [str(q).strip() for q in parse_json_list(reply) if len(str(q).strip()) > 10][:QUESTIONS]


def quality_report(paper_id: str, title: str, config: dict, store) -> dict:
    """Answer and judge the generated questions. Returns the report saved with the paper."""
    index = load_index(paper_id, config, store)
    questions = write_questions(title, pick_passages(index.chunks))
    judge = Judge(JUDGE)
    items = []
    for question in questions:
        passages = retrieve(question, index, config, store).passages
        answer = generate(question, passages, config["generation"]).text
        result = judge.score(question, answer, format_context(passages))
        items.append({
            "question": question,
            "answer": answer[:600],
            "faithfulness": result.faithfulness,
            "relevancy": result.relevancy,
        })
    faithful = [i["faithfulness"] for i in items if i["faithfulness"] is not None]
    score = round(sum(faithful) / len(faithful), 4) if faithful else None
    relevancy = round(sum(i["relevancy"] for i in items) / len(items), 4) if items else None
    return {
        "score": score,
        "faithfulness": score,
        "relevancy": relevancy,
        "questions": len(items),
        "answered": len(faithful),
        "judge": JUDGE["model"],
        "cost_usd": round(judge.cost, 5),
        "summary": f"faithfulness {score:.2f} on {len(items)} questions" if score is not None
        else "no answers to judge",
        "items": items,
    }
