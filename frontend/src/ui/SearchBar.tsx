import { useState } from "react";
import { ApiError, api, type SearchResult } from "../api";
import { go } from "../router";

/** One box for an arXiv link, an arXiv ID or a title. Opening a new paper starts its build. */
export default function SearchBar() {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<SearchResult[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function open(paper: string, servedId: string | null) {
    if (servedId) return go({ page: "paper", id: servedId });
    setBusy(true);
    setError(null);
    try {
      const started = await api.build(paper);
      go({ page: "paper", id: started.paper_id, job: started.job?.id });
    } catch (e) {
      if (e instanceof ApiError && e.status === 409 && e.jobId) setError(`${e.message} Watch it, or try again in a few minutes.`);
      else setError(e instanceof Error ? e.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    const text = query.trim();
    if (text.length < 3) return;
    setBusy(true);
    setError(null);
    try {
      const found = await api.search(text);
      setResults(found);
      if (!found.length) setError("No arXiv paper matches that. Try the arXiv link.");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Search failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="search fade-up" style={{ animationDelay: "0.25s" }} onSubmit={submit}>
      <input
        value={query}
        onChange={(e) => (setQuery(e.target.value), setResults(null))}
        placeholder="Paste an arXiv link, or search a title…"
        aria-label="Paper"
      />
      <button className="pill dark go" disabled={busy}>
        {busy ? "Working…" : "Search"}
      </button>
      {(results?.length || error) && (
        <div className="results glass">
          {error && <div className="error" style={{ padding: "8px 12px" }}>{error}</div>}
          {results?.map((r) => (
            <div key={r.arxiv} className="result" onClick={() => open(r.arxiv, r.paper_id)}>
              <div className="t">
                <div>{r.title}</div>
                <div className="small muted">
                  {[r.authors?.split(",")[0], r.year, `${r.citation_count.toLocaleString()} citations`, `arXiv ${r.arxiv}`]
                    .filter(Boolean)
                    .join(" · ")}
                </div>
              </div>
              <span className="pill small">{r.paper_id ? "Open" : "Build"}</span>
            </div>
          ))}
        </div>
      )}
    </form>
  );
}
