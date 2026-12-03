import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { ApiError, api, type Job, type PaperRecord } from "../api";
import { go } from "../router";
import CitationGraph, { type Area, type GraphNode } from "../scene/CitationGraph";
import { CATEGORY_COLORS } from "../scene/common";
import BuildSteps from "../ui/BuildSteps";
import ChatPanel from "../ui/ChatPanel";
import CitedList from "../ui/CitedList";

const key = (title: string) => title.toLowerCase().replace(/[^a-z0-9]/g, "").slice(0, 60);

function recordNodes(record: PaperRecord): GraphNode[] {
  return record.papers.map((p) => ({
    key: key(p.title),
    title: p.title,
    arxiv: p.arxiv,
    year: p.year,
    category: p.category,
    total: p.total,
    reason: p.reason,
    state: "chosen",
  }));
}

/** While building: every candidate found, then scored, then the chosen ones drawn inwards. */
function jobNodes(job: Job): GraphNode[] {
  const scored = Object.keys(job.graph.scores).length > 0;
  const chosen = new Set(job.graph.chosen);
  return job.graph.candidates.map((c) => {
    const score = job.graph.scores[c.arxiv];
    return {
      key: key(c.title),
      title: c.title,
      arxiv: c.arxiv,
      year: c.year,
      category: score?.category ?? null,
      total: score?.total ?? null,
      // Once the corpus is chosen, everything else fades back.
      state: chosen.has(c.arxiv) ? "chosen" : chosen.size ? "weak" : score ? "scored" : scored ? "weak" : "candidate",
    };
  });
}

/**
 * Starter questions. These phrasings were checked to get a real answer on every served paper;
 * naming the paper ("How have later papers extended Titans?") pulls the anchor's own passages
 * and the answer says the excerpts are silent. A built paper adds its best quality-check question.
 */
function suggestions(record: PaperRecord | null): string[] {
  if (!record) return [];
  const checked = (record.quality?.items ?? [])
    .filter((item) => (item.faithfulness ?? 0) >= 0.8)
    .sort((a, b) => (b.faithfulness ?? 0) - (a.faithfulness ?? 0))
    .map((item) => item.question);
  return [
    "What new methods do the citing papers propose?",
    "What limitations or open problems do the citing papers identify?",
    checked[0] ?? "In which areas or tasks do the citing papers use this work?",
  ];
}

/** Measures the title block, so the graph can be centred in the space below it and left of the chat. */
function useFreeArea(building: boolean, listOpen: boolean) {
  const head = useRef<HTMLElement>(null);
  const [free, setFree] = useState<Area>({ top: 300, right: 0, bottom: 60, left: 0 });
  useLayoutEffect(() => {
    const measure = () => {
      const wide = window.innerWidth > 860;
      const top = (head.current?.getBoundingClientRect().bottom ?? 280) + 12;
      // The chat panel takes the right side on wide screens and the bottom on narrow ones.
      const right = wide && !building ? Math.min(580, window.innerWidth * 0.42) + 30 : 0;
      const bottom = wide ? (building ? 60 : 50) : window.innerHeight * 0.56 + 16;
      // The list of citing papers opens on the left, below the title.
      const left = wide && listOpen ? Math.min(440, window.innerWidth * 0.32) + 30 : 0;
      setFree({ top, right, bottom, left });
    };
    measure();
    const observer = new ResizeObserver(measure);
    if (head.current) observer.observe(head.current);
    window.addEventListener("resize", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [building, listOpen]);
  return { head, free };
}

export default function PaperPage({ id, jobId }: { id: string; jobId?: string }) {
  const [record, setRecord] = useState<PaperRecord | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lit, setLit] = useState<Set<string>>(new Set());
  const [listOpen, setListOpen] = useState(false);
  const [pointed, setPointed] = useState<string | null>(null);
  const area = useFreeArea(Boolean(jobId), listOpen);

  useEffect(() => {
    if (jobId) return;
    setRecord(null);
    api.paper(id).then(setRecord, (e) => setError(e instanceof ApiError && e.status === 404 ? "This paper is not built yet." : e.message));
  }, [id, jobId]);

  useEffect(() => {
    if (!jobId) return;
    let stop = false;
    const poll = async () => {
      try {
        const next = await api.job(jobId);
        if (stop) return;
        setJob(next);
        if (next.status === "done") setTimeout(() => go({ page: "paper", id }), 2500);
        else if (next.status !== "failed") setTimeout(poll, 1500);
      } catch (e) {
        if (!stop) setError(e instanceof Error ? e.message : "Lost the build.");
      }
    };
    poll();
    return () => {
      stop = true;
    };
  }, [jobId, id]);

  const nodes = useMemo(() => (job && jobId ? jobNodes(job) : record ? recordNodes(record) : []), [job, jobId, record]);
  const title = record?.anchor.title ?? job?.paper.title ?? "";
  const authors = record?.anchor.authors ?? job?.paper.authors;
  const year = record?.anchor.year ?? job?.paper.year;
  const building = Boolean(jobId && job && job.status !== "done" && job.status !== "failed");
  const quality = record?.quality;
  const shown = useMemo(() => (pointed ? new Set([...lit, pointed]) : lit), [lit, pointed]);

  return (
    <>
      <CitationGraph title={title} nodes={nodes} lit={shown} building={building} area={area.free} />
      <header ref={area.head} className="paper-head fade-up">
        <button className="pill small" onClick={() => go({ page: "home" })}>← All papers</button>
        <h1 className="display blur-in">{title || "…"}</h1>
        <div className="small steel">{[authors, year].filter(Boolean).join(" · ")}</div>
        {record && (
          <div className="chips">
            <button className={`pill small ${listOpen ? "dark" : ""}`} onClick={() => setListOpen(!listOpen)}>
              {record.papers.length} citing papers · {listOpen ? "hide list" : "see list"}
            </button>
            {record.featured ? (
              <span className="pill small"><span className="dot" style={{ background: "var(--ok)" }} />Held-out test · faithfulness 98%</span>
            ) : quality?.score != null ? (
              <span className="pill small" title={quality.summary}>
                <span className="dot" style={{ background: quality.score >= 0.85 ? "var(--ok)" : "var(--part)" }} />
                Auto-check · faithfulness {Math.round(quality.score * 100)}% on {quality.questions} questions
              </span>
            ) : null}
            {record.stats && (
              <span className="pill small">
                {record.stats.candidates} found · {record.stats.related} related · built in {Math.round(record.stats.seconds / 60)} min
              </span>
            )}
          </div>
        )}
        {error && <div className="error" style={{ marginTop: 10 }}>{error}</div>}
      </header>
      {job && jobId && <BuildSteps job={job} />}
      {record && listOpen && (
        <CitedList top={area.free.top} papers={record.papers} onClose={() => setListOpen(false)} onPoint={(title) => setPointed(title ? key(title) : null)} />
      )}
      <div className="legend">
        {Object.entries(CATEGORY_COLORS).map(([name, color]) => (
          <span key={name}><span className="dot" style={{ background: color }} />{name}</span>
        ))}
        <span><span className="dot" style={{ background: "var(--accent)" }} />Used in the answer</span>
      </div>
      {record && !jobId && (
        <ChatPanel
          key={record.id}
          paperId={record.id}
          suggestions={suggestions(record)}
          onSources={(titles) => setLit(new Set(titles.map(key)))}
        />
      )}
    </>
  );
}
