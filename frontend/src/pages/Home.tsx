import { useEffect, useState } from "react";
import { api, type PaperRecord } from "../api";
import { go } from "../router";
import Constellation from "../scene/Constellation";
import SearchBar from "../ui/SearchBar";

export default function Home() {
  const [records, setRecords] = useState<PaperRecord[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .papers()
      .then((list) => Promise.all(list.map((p) => api.paper(p.id))))
      .then(setRecords, (e: Error) => setError(e.message));
  }, []);

  return (
    <>
      {records.length > 0 && <Constellation records={records} onOpen={(id) => go({ page: "paper", id })} />}
      <section className="hero">
        <div className="label fade-up">Retrieval over the papers that cite a paper</div>
        <h1 className="serif blur-in">
          Ask any paper
          <br />
          <em>what came after it.</em>
        </h1>
        <p className="fade-up" style={{ animationDelay: "0.15s" }}>
          Pick a paper. Anchor finds the work that builds on it, reads it, and answers with sources, then lets a
          judge check every claim.
        </p>
        <SearchBar />
        {error && <div className="error" style={{ marginTop: 12 }}>{error}</div>}
        <div className="featured fade-up" style={{ animationDelay: "0.4s" }}>
          {records.map((r) => (
            <button key={r.id} className="pill" onClick={() => go({ page: "paper", id: r.id })}>
              <span className="dot" style={{ background: r.featured ? "var(--ink)" : "var(--accent)" }} />
              {r.anchor.title.split(":")[0]}
            </button>
          ))}
        </div>
      </section>
    </>
  );
}
