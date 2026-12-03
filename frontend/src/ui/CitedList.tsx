import type { CitingPaper } from "../api";
import { categoryColor } from "../scene/common";

type Props = { top: number; papers: CitingPaper[]; onClose: () => void; onPoint: (title: string | null) => void };

/** Every citing paper in the corpus, most relevant first. Pointing at one lights it up in the graph. */
export default function CitedList({ top, papers, onClose, onPoint }: Props) {
  const sorted = papers.slice().sort((a, b) => (b.total ?? 0) - (a.total ?? 0) || (b.year ?? 0) - (a.year ?? 0));
  return (
    <aside className="cited glass fade-up" style={{ top }} aria-label="Citing papers">
      <div className="cited-head">
        <div>
          <div className="label">Citing papers in the corpus</div>
          <div className="small steel">Most relevant first. Point at one to find it in the graph.</div>
        </div>
        <button className="pill small" onClick={onClose}>Close</button>
      </div>
      <ol className="cited-list">
        {sorted.map((paper, i) => (
          <li key={paper.id} onMouseEnter={() => onPoint(paper.title)} onMouseLeave={() => onPoint(null)}>
            <span className="n">{i + 1}</span>
            <div>
              {paper.arxiv ? (
                <a className="cited-title" href={`https://arxiv.org/abs/${paper.arxiv}`} target="_blank" rel="noreferrer">
                  {paper.title}
                </a>
              ) : (
                <span className="cited-title">{paper.title}</span>
              )}
              <div className="small steel row" style={{ gap: 8, marginTop: 3 }}>
                {paper.category && (
                  <span className="row" style={{ gap: 5 }}>
                    <span className="dot" style={{ background: categoryColor(paper.category) }} />
                    {paper.category}
                  </span>
                )}
                {paper.year && <span>{paper.year}</span>}
                {paper.total != null && <span>relevance {paper.total}/15</span>}
              </div>
              {paper.reason && <p className="small cited-reason">{paper.reason}</p>}
            </div>
          </li>
        ))}
      </ol>
    </aside>
  );
}
