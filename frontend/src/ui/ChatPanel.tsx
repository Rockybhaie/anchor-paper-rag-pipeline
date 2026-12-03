import { useEffect, useRef, useState } from "react";
import { api, type ClaimCheck, type Passage, type Prediction, type Verification } from "../api";
import Answer from "./Answer";

type Turn = {
  question: string;
  prediction?: Prediction;
  passages?: Passage[];
  verification?: Verification;
  error?: string;
  busy?: "answer" | "verify" | "passages";
  open?: number | null;
};

type Props = {
  paperId: string;
  suggestions: string[];
  // Called with the titles of the papers an answer drew on, so the graph can light them up.
  onSources: (titles: string[]) => void;
};

const MARKS: Record<ClaimCheck["verdict"], [string, string]> = {
  SUPPORTED: ["✓", "var(--ok)"],
  PARTIAL: ["~", "var(--part)"],
  NOT_SUPPORTED: ["✕", "var(--bad)"],
};

function Thinking({ label }: { label: string }) {
  return (
    <div className="thinking">
      <i />
      <i />
      <i /> {label}
    </div>
  );
}

export default function ChatPanel({ paperId, suggestions, onSources }: Props) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const thread = useRef<HTMLDivElement>(null);

  // Braces matter: newer Chrome returns a Promise from scrollTo, and React would call it as a cleanup.
  useEffect(() => {
    thread.current?.scrollTo({ top: thread.current.scrollHeight, behavior: "smooth" });
  }, [turns]);

  const update = (index: number, change: Partial<Turn>) =>
    setTurns((all) => all.map((turn, i) => (i === index ? { ...turn, ...change } : turn)));

  async function ask(question: string) {
    if (question.trim().length < 5) return;
    const index = turns.length;
    setTurns((all) => [...all, { question, busy: "answer" }]);
    setInput("");
    try {
      // The passages come too, so a citation can show its text and light up its paper.
      const [prediction, explained] = await Promise.all([api.predict(paperId, question), api.explain(paperId, question)]);
      update(index, { prediction, passages: explained.passages, busy: undefined });
      onSources(prediction.sources.map((s) => s.title));
    } catch (e) {
      update(index, { error: e instanceof Error ? e.message : "The question failed.", busy: undefined });
    }
  }

  async function verify(index: number) {
    const turn = turns[index];
    if (!turn.prediction) return;
    update(index, { busy: "verify" });
    try {
      update(index, { verification: await api.verify(paperId, turn.question, turn.prediction.answer), busy: undefined });
    } catch (e) {
      update(index, { error: e instanceof Error ? e.message : "The check failed.", busy: undefined });
    }
  }

  function cite(index: number, source: number) {
    const passage = turns[index].passages?.[source - 1];
    update(index, { open: turns[index].open === source ? null : source });
    if (passage) onSources([passage.title]);
  }

  return (
    <aside className="panel glass fade-up" style={{ animationDelay: "0.2s" }}>
      <div className="panel-head">
        <div className="label">Ask the literature</div>
        <div className="small muted">Answers come only from the citing papers, with sources you can check.</div>
      </div>
      <div className="thread" ref={thread}>
        {!turns.length && (
          <div className="row" style={{ flexDirection: "column", alignItems: "stretch" }}>
            {suggestions.map((s) => (
              <button key={s} className="pill" style={{ whiteSpace: "normal", textAlign: "left", borderRadius: 14 }} onClick={() => ask(s)}>
                {s}
              </button>
            ))}
          </div>
        )}
        {turns.map((turn, i) => (
          <div key={i} className="fade-up">
            <div className="q">{turn.question}</div>
            {turn.busy === "answer" && <Thinking label="Retrieving passages and writing an answer" />}
            {turn.error && <div className="error">{turn.error}</div>}
            {turn.prediction && (
              <>
                <Answer text={turn.prediction.answer} onCite={(n) => cite(i, n)} />
                {turn.open && turn.passages?.[turn.open - 1] && (
                  <div className="passage">
                    <b>Source {turn.open}</b> · {turn.passages[turn.open - 1].title}
                    <div style={{ marginTop: 4 }}>{turn.passages[turn.open - 1].text.slice(0, 700)}…</div>
                  </div>
                )}
                <div className="row" style={{ marginTop: 8 }}>
                  <span className="small muted">
                    {(turn.prediction.latency_ms / 1000).toFixed(1)} s · {turn.prediction.model}
                  </span>
                  {!turn.verification && (
                    <button className="pill" onClick={() => verify(i)} disabled={turn.busy === "verify"}>
                      {turn.busy === "verify" ? "Checking claims…" : "Verify claims"}
                    </button>
                  )}
                </div>
                {turn.verification && <Claims result={turn.verification} onCite={(n) => cite(i, n)} />}
              </>
            )}
          </div>
        ))}
      </div>
      <form className="ask" onSubmit={(e) => (e.preventDefault(), ask(input))}>
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask how later work used this paper…" />
        <button className="pill dark" disabled={input.trim().length < 5}>
          Ask
        </button>
      </form>
    </aside>
  );
}

function Claims({ result, onCite }: { result: Verification; onCite: (n: number) => void }) {
  // Quotes are folded away so the list stays short; a click on a claim shows its evidence.
  const [open, setOpen] = useState<number | null>(null);
  const supported = result.claims.filter((c) => c.verdict === "SUPPORTED").length;
  return (
    <div className="claims fade-up">
      <div className="small steel">
        {supported} of {result.claims.length} claims supported by the passages · judged by {result.judge}
      </div>
      {result.claims.map((c, i) => {
        const [mark, color] = MARKS[c.verdict];
        return (
          <div key={i} className="claim">
            <header onClick={() => setOpen(open === i ? null : i)}>
              <span className="mark" style={{ background: color }}>
                {mark}
              </span>
              <span>
                {c.claim}
                {c.source && (
                  <span className="cite" onClick={(e) => (e.stopPropagation(), onCite(c.source!))}>
                    {c.source}
                  </span>
                )}
              </span>
              {c.quote && <span className="more">{open === i ? "hide" : "evidence"}</span>}
            </header>
            {c.quote && open === i && <blockquote className="fade-up">“{c.quote.slice(0, 320)}…” — {c.title}</blockquote>}
          </div>
        );
      })}
    </div>
  );
}
