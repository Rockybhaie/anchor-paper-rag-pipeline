// A small typed client for the Anchor RAG API.
export const API_URL = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export type PaperSummary = {
  id: string;
  featured: boolean;
  arxiv: string | null;
  title: string;
  authors: string | null;
  year: number | null;
  citing_papers: number;
  quality: number | null;
  built_at: string | null;
};

export type CitingPaper = {
  id: string;
  arxiv: string | null;
  title: string;
  authors: string | null;
  year: number | null;
  category: string | null;
  total: number | null;
  reason: string | null;
};

export type QualityReport = {
  score: number | null;
  relevancy?: number | null;
  questions?: number;
  summary: string;
  judge?: string;
  items?: { question: string; answer: string; faithfulness: number | null; relevancy: number }[];
};

export type PaperRecord = {
  id: string;
  featured: boolean;
  anchor: { arxiv: string | null; title: string; authors: string | null; year: number | null };
  papers: CitingPaper[];
  quality: QualityReport | null;
  stats?: { candidates: number; related: number; seconds: number; cost_usd: number };
  built_at: string | null;
};

export type SearchResult = {
  arxiv: string;
  title: string;
  authors: string | null;
  year: number | null;
  citation_count: number;
  paper_id: string | null;
};

export type Step = { name: string; label: string; status: string; detail?: string; seconds?: number };

export type Job = {
  id: string;
  paper_id: string;
  paper: { arxiv: string; title: string; authors: string | null; year: number | null };
  status: "queued" | "running" | "done" | "failed";
  step: string | null;
  steps: Step[];
  error: string | null;
  graph: {
    candidates: { arxiv: string; title: string; year: number | null; citation_count: number }[];
    scores: Record<string, { total: number; category: string }>;
    chosen: string[];
  };
};

export type Source = { title: string; authors: string | null; year: number | null };
export type Prediction = { answer: string; sources: Source[]; model: string; latency_ms: number };
export type Passage = { rank: number; text: string; paper_id: string; title: string; score: number | null };
export type ClaimCheck = {
  claim: string;
  verdict: "SUPPORTED" | "PARTIAL" | "NOT_SUPPORTED";
  source: number | null;
  paper_id: string | null;
  title: string | null;
  quote: string | null;
};
export type Verification = { faithfulness: number | null; claims: ClaimCheck[]; judge: string };

export type Stats = {
  request_count: number;
  average_latency_ms: number;
  uptime_s: number;
  by_path: Record<string, { count: number; average_latency_ms: number }>;
  live_judge: {
    enabled: boolean;
    judged: number;
    average_faithfulness: number | null;
    baseline_faithfulness: number;
    recent_faithfulness: number | null;
    drift: boolean | null;
  };
  builds: { today: number; daily_cap: number; running: string | null };
  alerts?: { enabled: boolean; sent: number; failed: number; last: { kind: string; title: string; at: string } | null };
};

export class ApiError extends Error {
  status: number;
  jobId: string | null;
  constructor(status: number, message: string, jobId: string | null = null) {
    super(message);
    this.status = status;
    this.jobId = jobId;
  }
}

async function call<T>(path: string, init?: RequestInit & { timeoutMs?: number }): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), init?.timeoutMs ?? 90_000);
  try {
    const response = await fetch(`${API_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: init?.body ? { "Content-Type": "application/json" } : undefined,
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok && response.status !== 202) {
      const detail = body?.detail;
      const message = typeof detail === "string" ? detail : detail?.message ?? `Request failed (${response.status})`;
      throw new ApiError(response.status, message, detail?.job_id ?? null);
    }
    return body as T;
  } finally {
    clearTimeout(timer);
  }
}

const post = <T>(path: string, body: unknown) => call<T>(path, { method: "POST", body: JSON.stringify(body) });

export const api = {
  health: () => call<{ status: string; anchors: string[] }>("/health", { timeoutMs: 8_000 }),
  papers: () => call<PaperSummary[]>("/papers"),
  paper: (id: string) => call<PaperRecord>(`/papers/${encodeURIComponent(id)}`),
  search: (q: string) => call<SearchResult[]>(`/papers/search?q=${encodeURIComponent(q)}`),
  build: (paper: string) =>
    post<{ status: "ready" | "building"; paper_id: string; job?: Job }>("/papers", { paper }),
  job: (id: string) => call<Job>(`/jobs/${encodeURIComponent(id)}`),
  predict: (anchor_id: string, question: string) => post<Prediction>("/predict", { anchor_id, question }),
  explain: (anchor_id: string, question: string) =>
    post<{ passages: Passage[] }>("/explain", { anchor_id, question }),
  verify: (anchor_id: string, question: string, answer: string) =>
    post<Verification>("/verify", { anchor_id, question, answer }),
  stats: () => call<Stats>("/stats"),
};
