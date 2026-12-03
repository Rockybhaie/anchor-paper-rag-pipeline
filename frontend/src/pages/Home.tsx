import { useEffect, useState } from "react";
import { api, type PaperSummary } from "../api";
import { go } from "../router";
import Orb from "../scene/Orb";
import SearchBar from "../ui/SearchBar";

function PaperCard({ paper, delay }: { paper: PaperSummary; delay: number }) {
  const meta = [paper.authors?.split(",")[0]?.trim(), paper.year].filter(Boolean).join(" · ");
  return (
    <button className="card fade-up" style={{ animationDelay: `${delay}s` }} onClick={() => go({ page: "paper", id: paper.id })}>
      <span className="label">{paper.featured ? "Featured" : "Built live"}</span>
      <span className="card-title display">{paper.title}</span>
      {meta && <span className="small steel">{meta}</span>}
      <span className="card-foot small">
        <span>{paper.citing_papers} citing papers</span>
        <span className="arrow">→</span>
      </span>
    </button>
  );
}

export default function Home() {
  const [papers, setPapers] = useState<PaperSummary[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.papers().then(setPapers, (e: Error) => setError(e.message));
  }, []);

  return (
    <main className="home">
      <Orb />
      <h1 className="display blur-in">
        Ask any paper <span className="soft">what came after it.</span>
      </h1>
      <p className="lead fade-up" style={{ animationDelay: "0.15s" }}>
        Anchor finds the work that builds on a paper, answers your questions from it with sources, and checks
        every claim.
      </p>
      <SearchBar />
      {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}
      {papers.length > 0 && (
        <section className="cards">
          {papers.map((paper, i) => (
            <PaperCard key={paper.id} paper={paper} delay={0.25 + i * 0.06} />
          ))}
        </section>
      )}
    </main>
  );
}
