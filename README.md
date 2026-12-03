# Anchor Paper RAG

Pick a research paper. Anchor finds the papers that cite it, reads them, and answers questions about what came after it, using only those papers and naming its sources. A judge model then checks every claim in the answer.

| | |
|---|---|
| **App** | <https://anchor-paper-rag-pipeline.vercel.app> |
| **API** | <https://anchor-paper-rag-pipeline.onrender.com> ([docs](https://anchor-paper-rag-pipeline.onrender.com/docs)) |
| **Shared MLflow** | <https://anchor-mlflow.onrender.com> (a team login is needed) |

Everything runs on free plans, so the first visit after a quiet period takes about a minute while the API wakes up. The app shows a "waking" screen meanwhile.

## Architecture

```mermaid
flowchart LR
    U[React + three.js app<br/>on Vercel] --> API
    subgraph API["FastAPI in Docker, on Render"]
        Q["/predict, /explain"] --> R[Keyword + meaning search<br/>then Gemini writes the answer]
        V["/verify"] --> J[gpt-4o-mini judge<br/>claim by claim]
        B["POST /papers"] --> W[Build job:<br/>find, score, choose,<br/>download, index, check]
        R -. sampled .-> L[Live judge and<br/>drift flag in /stats]
    end
    W --> OA[(OpenAlex<br/>citing papers)]
    W --> AX[(arXiv PDFs)]
    W --> P
    R --> P[(Pinecone:<br/>vectors + paper registry)]
    W -. build runs .-> M[(Shared MLflow<br/>Render + Supabase)]
    E[evaluate.py, judge_stress.py] -. runs .-> M
    GH[GitHub Actions:<br/>lint, test, frontend, images] -. every push .-> API
```

- **Four featured papers** were chosen and evaluated in Milestone 1. Their lists are frozen in `data/anchors/`.
- **Any other arXiv paper** is built while you wait: about 7 minutes and under one cent. It is then stored in Pinecone, so it survives restarts.
- The container holds no paper text. It restores passages from Pinecone, where each vector carries its passage, and checks them against the committed manifests.

## Using it

**In the app:** paste an arXiv link or ID, or search by title. A paper that is already built opens straight away. Otherwise a build starts and the 3D graph fills in as it runs.

On a paper's page you can:
- Ask a question. The papers the answer used light up in the graph.
- Click a citation to read its passage.
- Press **Verify claims** to see each claim checked against the passages.
- Open **Monitoring** for live service health and the judge stress test.

**Through the API:**

```bash
API=https://anchor-paper-rag-pipeline.onrender.com
curl $API/papers                                                     # Papers that can be asked about
curl -X POST $API/predict -H "Content-Type: application/json" \
  -d '{"anchor_id": "titans", "question": "How does Titans use surprise when updating its memory?"}'
curl -X POST $API/papers -H "Content-Type: application/json" -d '{"paper": "2305.18290"}'   # Build a paper
curl $API/jobs/<job id>                                              # Its progress
```

In Windows PowerShell, `Invoke-RestMethod` avoids JSON quoting problems:

```powershell
$body = @{anchor_id = "titans"; question = "How does Titans use surprise when updating its memory?"} | ConvertTo-Json
Invoke-RestMethod -Method Post https://anchor-paper-rag-pipeline.onrender.com/predict -ContentType "application/json" -Body $body
```

| Endpoint | What it does |
|---|---|
| `POST /predict` | Answers a question about one paper (`anchor_id` from `/papers`) and names the source papers. |
| `POST /explain` | Returns the passages behind the answer. |
| `POST /verify` | Splits an answer into claims and judges each against the passages. Returns verdicts, quotes and faithfulness. |
| `GET /papers` | Featured and built papers. |
| `GET /papers/search?q=` | Finds arXiv papers by title, ID or link. |
| `POST /papers` | Starts building a paper. Returns `202` with a job, or `200` if it is already built. |
| `GET /jobs/{id}` | A build's steps, timings and graph data. |
| `GET /papers/{id}` | A paper's citing papers, scores, categories and quality report. |
| `GET /health` | `ok`, the version and the featured papers. Calls no outside service. |
| `GET /stats` | Requests and latency, the live judge, the drift flag, and builds today. |

Questions must be 5 to 500 characters long. An unknown paper returns `404`.

**Fallback:** answers are written by `gemini-3.5-flash-lite` on Google's free tier. If it is rate-limited or down, the answer comes from `gpt-4o-mini` instead, the next-best setup in Milestone 1 (0.962 faithfulness). Gemini then rests for 10 minutes. The response's `model` field always names the model that answered.

## Any paper at runtime

A build runs in a background thread. `src/runtime_build.py` runs these steps:

| Step | What happens |
|---|---|
| Find | OpenAlex lists the works that cite the paper and are on arXiv, with their abstracts. |
| Score | Gemini scores the 60 most-cited abstracts for how closely each builds on the paper, as Core Extension, Application or Related Theory. `gpt-4o-mini` is the fallback. |
| Choose | PDFs are downloaded in parallel. The 15 best papers that download and pass the checks are kept. |
| Prepare | Text is extracted and cleaned, and references are removed, as in Milestone 1. |
| Index | 800/120 recursive chunks are embedded with `text-embedding-3-small` and stored in Pinecone. |
| Check | Gemini writes 5 questions from passages of different citing papers. The served pipeline answers them, and `gpt-4o-mini` judges the answers. This **quality report** is shown on the paper's page. |
| Save | The paper's record goes to the Pinecone registry, and the build is logged to MLflow. |

**Guards:**
- One build runs at a time.
- At most 10 builds a day (`BUILD_DAILY_CAP`).
- Indexes load on demand, with at most 4 built papers in memory, to fit Render's 512 MB.
- A paper with fewer than 5 usable citing papers is refused, with the reason.

The LoRA paper (2106.09685) took 430 seconds and cost $0.0056: 185 citing papers found, 31 related, 15 kept and 1,349 passages.

BERT (1810.04805), built from the live website, took 114 seconds and cost $0.0049: 163 citing papers found, 51 related, 15 kept and 1,260 passages. Its quality report scored faithfulness 1.00 and relevancy 0.67 on 5 questions, judged by `gpt-4o-mini`, and the build appears in the shared MLflow's `runtime-builds` experiment.

## Frontend

`frontend/` is a React, TypeScript and Vite app.
- 3D scenes use three.js through React Three Fiber.
- The style is light silver with grain, the Geist typeface, hairline pills and solid white panels.
- **Home** has one search box for an arXiv link, ID or title, and a card for each paper that is ready to ask.
- **A paper's page** shows the citation graph. Closer and larger spheres build more directly on the paper, and colour shows the category. A list of the citing papers, most relevant first, opens from the title area.
- During a build, every candidate appears, is scored and fades, and the chosen papers are drawn in towards the anchor.

```bash
cd frontend && npm install
echo "VITE_API_URL=http://localhost:8000" > .env.local
npm run dev            # http://localhost:5173
```

## Quick start (API)

You need Python 3.11 and these keys in `.env`; `.env.example` lists them all.

| Key | Needed for | Where to get it |
|---|---|---|
| `OPENAI_API_KEY` | Embeddings and the judge. A featured index costs about $0.02, and a runtime build under $0.01. | [platform.openai.com](https://platform.openai.com/api-keys) |
| `PINECONE_API_KEY` | Vectors and the paper registry. The free plan is enough. | [app.pinecone.io](https://app.pinecone.io) |
| `GEMINI_API_KEY` | Writing answers and scoring abstracts. Free. | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |

```bash
git clone https://github.com/Rockybhaie/anchor-paper-rag-pipeline.git && cd anchor-paper-rag-pipeline
make setup                 # Then add your keys to .env
make data                  # Download and prepare the featured papers
make index                 # Build their search index
make serve                 # Start the API on http://127.0.0.1:8000
```

On Windows PowerShell, use `py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements-dev.txt`, then `python -m src.prepare_data`, `python -m src.build_index` and `uvicorn src.app:app`. Keep the project in a short folder path, because some packages pass Windows' 260-character path limit.

The first setup can take up to an hour, mostly downloading 60 papers and uploading vectors. Runtime builds need none of this.

## Run with Docker

```bash
docker build -t anchor-rag:v3.0 . && docker run --env-file .env -p 8000:8000 anchor-rag:v3.0
```

`docker ps` shows `(healthy)` after about a minute. The image installs only `requirements-serve.txt` plus PyMuPDF, about 760 MB. Your Pinecone account must hold the featured indexes (see Quick start). Mount `-v "$(pwd)/artifacts:/app/artifacts"` to skip restoring passages from Pinecone.

## Deployment

| Service | Where | Deploys from |
|---|---|---|
| API | Render web service, Docker, free plan | `Dockerfile`, on every push to `main` |
| Frontend | Vercel, root directory `frontend/` | Every push to `main`. `VITE_API_URL` points at the API |
| MLflow server | Render web service, Docker, free plan | `mlflow-server/Dockerfile` |
| MLflow storage | Supabase Postgres (runs) and Supabase Storage (artifacts) | Free plan |

Keys are secret environment variables in Render and Vercel, never in the repository. [RUNBOOK.md](RUNBOOK.md) covers setting up each service, redeploying, rolling back and common problems.

## Monitoring

`GET /stats` reports, since the last start:
- Requests and average latency, overall and per endpoint.
- The live judge's scores.
- Builds today against the daily cap.

```json
{
  "request_count": 52,
  "by_path": {"/predict": {"count": 9, "average_latency_ms": 4882.0}},
  "live_judge": {"judged": 9, "average_faithfulness": 0.97, "baseline_faithfulness": 0.978,
                 "recent_faithfulness": 0.97, "window": 20, "drift": false},
  "builds": {"today": 1, "daily_cap": 10, "running": null}
}
```

**Drift:** once at least 8 answers are judged, `drift` turns `true` if live faithfulness over the last 20 drops more than 0.10 below the offline held-back score (0.978). The app's Monitoring drawer shows the same numbers. Refusals ("the excerpts do not contain enough information", or no factual claims) are counted apart and left out, as in the offline evaluation; otherwise the judge would score "there is no information" as an unsupported claim and raise a false alarm.

### Logging and alerts

**Logs.** The API writes one JSON line per event to stdout, which Render keeps on the service's **Logs** page. Search for an event's name to find it:

| Event | When | Main fields |
|---|---|---|
| `service_started` | On start | version, featured papers, whether alerts are on |
| `request` | Every request except `/health` | method, path, status, ms |
| `answer` | Every answer | paper, model that answered, latency, sources |
| `fallback` | Gemini failed and answers switched to `gpt-4o-mini` | error, retry time |
| `judged` / `judge_failed` | Each live judgement | faithfulness, relevancy, refusal, recent faithfulness |
| `drift_started` / `drift_ended` | Drift turns on or off | recent faithfulness, baseline |
| `build_started` / `build_done` / `build_failed` | Runtime builds | paper, papers, passages, quality, seconds, cost, or the failed step and error |
| `service_error` | A required service failed and the user got a 503 | endpoint, error |
| `alert` / `alert_failed` | An alert was raised | kind, whether it was delivered |

**Alerts.** Two events also post a message to the team's Discord channel:
- **Fallback:** answers switched to `gpt-4o-mini` because Gemini is rate-limited or down. At most once per 10-minute pause.
- **Drift:** live faithfulness fell more than 0.10 below the offline score. Sent when drift starts, and again only if it clears and returns.

Alerts go to the webhook in `ALERT_WEBHOOK_URL`; without it they are only logged. Each kind is sent at most once every 10 minutes (`ALERT_COOLDOWN_S`), and a failed post never affects the service. `/stats` shows whether alerts are on and how many were sent. We use a webhook, not email, because Render's free plan blocks outbound email ports (25, 465 and 587).

## Shared MLflow server

Every member logs to one MLflow server with their own login (`Rockybhaie`, `Ateeb30`, `Notgafarr08`). Runs are stored in Supabase Postgres and artifacts in a Supabase Storage bucket.

| Experiment | Runs |
|---|---|
| `stage-1` to `stage-4`, `final-held-back-test` | The 57 Milestone 1 runs, migrated by `tools/migrate_mlflow.py` with metric history and artifacts |
| `focus-judge-stress-test` | One run per judge in the stress test below |
| `runtime-builds` | One run per paper built in the live app: counts, timings, cost and quality report |

To log to it, set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` in `.env`. Without them, scripts log to the local `mlflow.db`, which still holds the Milestone 1 history: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Dataset and task

**Task:** answer questions using only retrieved passages from the papers that cite one anchor paper. This is retrieval-augmented question answering, so building the search index takes the place of training, and evaluation scores the answers.

| Featured paper (`anchor_id`) | Paper | Papers in corpus | Passages served |
|---|---|---|---|
| `nested_learning` | Nested Learning: The Illusion of Deep Learning Architectures | 15 | 1,391 |
| `titans` | Titans: Learning to Memorize at Test Time | 15 | 1,251 |
| `ttt_rnn` | Learning to (Learn at Test Time): RNNs with Expressive Hidden States | 15 | 981 |
| `hrm` | Hierarchical Reasoning Model | 15 | 940 |

Each featured corpus is the anchor plus 14 citing papers, frozen in `data/anchors/<anchor>/manifest.json`. `src/prepare_data.py` downloads them, checks each is a real PDF, flags changed files, removes references and rejects papers with too little text. Papers built at runtime follow the same steps, with their lists stored in the registry.

## Evaluation and best run

As the course asks for RAG projects, MLflow records evaluations of the system's inference, not training cycles. **Faithfulness**, the share of an answer's claims that the retrieved passages support, is the one metric used to choose. Relevancy, whether the right paper was found, refusals, latency and cost are logged alongside it.

**Questions:** 120 new questions, 30 per anchor, with about 1 in 5 comparing two papers. 15 per anchor choose the setup, and 15 are held back for the final score.

**Stages:** each stage tries a few settings on one anchor and passes its winners on.

| Stage | Anchor | Setting | Tried (faithfulness) | Chosen |
|---|---|---|---|---|
| 1 | Nested Learning | Judge | 5 judge options | `gpt-4o-mini` with rubric |
| 1 | Nested Learning | Chunking | fixed 512/50 0.891, recursive 400/80 0.921, recursive 800/120 0.950, semantic 0.921 | recursive 800/120 |
| 1 | Nested Learning | Embeddings | `text-embedding-3-small` 0.950, `all-MiniLM-L6-v2` 0.937 | `text-embedding-3-small` |
| 2 | Titans | Retrieval | meaning 0.938, keyword 0.978, hybrid 0.944, hybrid + rerank 0.938 | keyword |
| 2 | Titans | Passages | 3: 0.965, 5: 0.978, 8: 0.972 | 8 (close tie, better relevancy) |
| 3 | TTT RNNs | Prompt | P0 0.948, P1 0.982, P2 0.963, P3 0.990, P4 0.935 | P1 (close tie, better relevancy) |
| 4 | Hierarchical Reasoning | Model | `gpt-4o-mini` 0.974, `gpt-5-nano` 0.963, `gemini-3.5-flash-lite` 0.967, `gpt-oss-20b` 0.922 | `gpt-4o-mini` |
| 4 | Hierarchical Reasoning | Temperature | 0.0: 0.986, 0.1: 0.974, 0.4: 0.946, 0.7: 0.970, 1.0: 0.957 | 0.0 |

Runs that refuse more than 34% of questions, or answer fewer than 80%, are ruled out. Near ties within 0.01 go to higher relevancy, then lower latency.

### Final scores on the 60 held-back questions

| Setup | Retrieval | Generator | Faithfulness | Relevancy | Relevancy when answered | Right paper found | Refusals | Avg time |
|---|---|---|---|---|---|---|---|---|
| C: top score | Keyword | `gemini-3.5-flash-lite` | **0.985** | 0.717 | 0.717 | 0.98 | 10% | 10.1 s |
| **D: served** | **Hybrid** | **`gemini-3.5-flash-lite`** | **0.978** | 0.705 | 0.702 | 0.97 | **5%** | 10.3 s |
| E | Hybrid | `gpt-4o-mini` | 0.962 | 0.738 | 0.736 | 0.97 | 7% | 3.9 s |
| A: all stage winners | Keyword | `gpt-4o-mini` | 0.956 | 0.738 | 0.734 | 0.98 | 7% | 2.2 s |
| B: earlier project's setup | Hybrid + rerank | `gpt-4o-mini` | 0.928 | **0.771** | **0.755** | 0.96 | 18% | 3.6 s |

All setups except B use recursive 800/120 chunks, 8 passages, prompt P1 and temperature 0.0.

**We serve D, not C.** The 0.007 gap is too small to matter on 60 questions. D searches by meaning as the proposal describes, refuses half as often (5% against 10%), and is the most consistent across anchors (0.976 to 0.979). The test questions also favour keyword search, because they name the method being asked about.

**Limits:**
- Each stage uses 15 questions on one anchor.
- The questions were written by an LLM.
- Faithfulness cannot catch an answer that is faithful to the wrong passages, which is why the right-paper rate is logged too.

[reports/milestone1_report.pdf](reports/milestone1_report.pdf), [results/summary.csv](results/summary.csv) and [reports/full_results.pdf](reports/full_results.pdf) have the details. The evaluation cost about $0.47, and `python -m src.evaluate` reuses saved answers.

## Project Focus: LLM-as-a-Judge

**Why.** This system has no labels to score against, so every decision rests on an LLM judge. In Milestone 1 the choice of judge alone moved the same answers' faithfulness from 0.78 to 0.96. Our focus is to **prove the judge can be trusted, choose it on evidence, and use it in the live product.**

**1. A stress test with planted errors** (`src/judge_stress.py`, `results/judge_stress/`). We built claims whose correct verdict is known by construction, so nobody had to label anything:
- **Supported claims.** Gemini restates a sentence from a real passage of the served corpus. A check keeps a claim only if at least 60% of its key words come from the passage.
- **Wrong claims.** A copy of a supported claim gets exactly one planted error, also checked automatically:
  - **negated:** says the opposite
  - **swapped:** a method or dataset replaced by another one from the corpus
  - **fabricated:** an added result the passage never states
  - **number:** a changed number
  - **unrelated:** a claim from a different anchor's corpus
- Each claim is judged alone, against its passage plus 3 distractor passages, as in the live app.
- The set has 140 claims: 70 supported and 70 wrong. The team read a random sample of 10 against their passages (`sanity_check.csv`) and agreed with all 10 labels.

**Results** (logged to `focus-judge-stress-test`; the full table is in `results/judge_stress/results.md`):

| Judge | Accuracy | True claims rejected | Errors caught | Negated | Swapped | Fabricated | Number | Unrelated | $ per 1,000 claims | Seconds per claim |
|---|---|---|---|---|---|---|---|---|---|---|
| `gemini-3.5-flash-lite` (also writes the answers) | **99.3%**\* | 1.4% | **100%**\* | 100% | **100%** | 100%\* | 100%\* | 100% | free tier | 6.4 |
| `gpt-oss-20b` (Groq) | 97.1% | 1.4% | 95.7% | 100% | 75% | 100% | 100% | 100% | free tier | 5.8 |
| **`gpt-4o-mini` (served)** | 95.7% | 1.4% | 92.9% | 93% | 75% | 93% | 100% | 100% | 0.16 | **1.3** |
| `gpt-5-nano` | 85.7% | 8.6% | 80.0% | 93% | 33% | 93% | 50% | 96% | 0.06 | 1.3 |

Claims per type: negated 14, swapped 12, fabricated 15, number 6, unrelated 23. \*Two of Gemini's replies could not be read, both on wrong claims (one fabricated, one number), so they count as caught. Counting them as misses gives 97.9% accuracy and 97.1% of errors caught.

**What it shows:**
- Swapped names are the hardest error. A claim that credits the wrong method still reads as fluent and on-topic: every judge except Gemini missed at least a quarter of them.
- `gpt-5-nano` rejects 6 times as many true claims and misses most swapped names. Milestone 1 could not show this, because it only compared real passages with unrelated ones.

**2. The served judge is chosen from these results.** No judge is significantly more accurate than `gpt-4o-mini`. An exact McNemar test compares two judges on the claims where they disagree:
- `gemini-3.5-flash-lite`: right on 6 claims where `gpt-4o-mini` was wrong, and wrong on 1 where it was right (p = 0.13; p = 0.51 if its 2 unreadable replies count as misses).
- `gpt-oss-20b`: 4 to 2 (p = 0.69).

So we keep `gpt-4o-mini`:
- **It is independent of the answers.** Gemini writes them, and a model judging its own output is a known source of bias.
- It is about 5 times faster than Gemini or `gpt-oss-20b`, which matters because **Verify** runs while the user waits.
- It has no free-tier rate limit. Gemini's daily quota is shared with answer generation, and it ran out once during this test.
- The offline score that drift is measured against was judged by it, so the two stay comparable.

Gemini's clean record on swapped names is the strongest result here, and with more claims it may prove significantly better. `gpt-oss-20b` is a free backup that is just as accurate. Judging with `gpt-5-nano` would have cut cost by 60%, but it would have wrongly failed about 1 true claim in 12.

**3. Claim-by-claim checking in the product.** `POST /verify` and the app's **Verify claims** button run the chosen judge on an answer. Each claim gets a verdict and the quote that supports it, linked to its source.

**4. Quality reports for new papers.** Every runtime build is judged on 5 generated questions before anyone uses it. The score is shown on the paper's page and logged to MLflow.

**5. Live judging and drift.** A sample of live answers is judged after they are sent. `/stats` compares their recent faithfulness with the offline score and raises a drift flag (see [Monitoring](#monitoring)).

**Demo:** open a paper, ask a question and press **Verify claims**. Open **Monitoring** to show the stress-test table and the live judge. Then show `focus-judge-stress-test` in the shared MLflow.

## Design trade-offs

**Paper registry in Pinecone, not a database.** Built papers must survive Render restarts, and the free plan has no disk.
- **Chosen:** store each paper's record as metadata on one placeholder vector in a `registry` namespace of the index we already use.
- **Gained:** no new service, account or secret, and the record sits next to the vectors it describes.
- **Cost:** a 40 KB limit per record, which is why long reasons are trimmed, and no real queries such as "papers built this week". We fetch all records instead, which is fine at 10 builds a day but would need a database at scale.

**Other choices:**
- **OpenAlex for runtime builds, not Semantic Scholar.** Semantic Scholar rate-limited unauthenticated builds within minutes. OpenAlex needs no key and returns abstracts in the same call, but not every work has its arXiv ID recorded there.
- **arXiv only.** Every paper must have a free, stable PDF, so citing papers without an arXiv version are skipped. Some well-cited journal work is therefore missing.
- **Gemini's free tier for scoring and answers, OpenAI for embeddings and judging.** This keeps a build under one cent. Embeddings must match the featured indexes, and the stress test showed which judge to pay for.

## Tests and CI

```bash
pytest          # 253 tests, no keys or network needed
ruff check .
cd frontend && npm run lint && npm run typecheck && npm run build
```

The tests use stand-ins for OpenAI, Gemini, Groq, Pinecone, OpenAlex and MLflow. They cover data preparation, indexing and restoring from Pinecone, retrieval, generation, the judge, evaluation, the API, runtime builds (one at a time, the daily cap, and restoring after a restart), the registry, claim checks, quality reports, drift, the stress test and the MLflow migration.

GitHub Actions runs four jobs on every push and pull request:
- **lint:** `ruff check .`
- **test:** `pytest`
- **frontend:** install, lint, type-check and build
- **build:** builds the API and MLflow server images, and runs only when the other three pass

## Project layout

```text
src/            API, retrieval, generation, judge, runtime builds, registry, verify, quality, stress test, tracking, logging and alerts
frontend/       React + three.js app
mlflow-server/  Shared MLflow server image (Postgres runs, S3 artifacts, basic-auth logins)
configs/        Anchors, served setup, staged evaluation, free setup
prompts/        Generation, judge, question and stress-test prompts
data/           Frozen paper lists, golden questions, index manifests
results/        Saved answers and scores, stress-test claims and verdicts
tools/          Report builder, MLflow migration, MLflow logins
tests/          pytest tests
```

## Changes from the proposal

| Proposal | Now | Why |
|---|---|---|
| Any anchor paper at runtime | Done: any arXiv paper, plus 4 featured | Built for the final phase |
| Read Google Scholar's Cited by page | OpenAlex at runtime, Semantic Scholar for the featured lists | Official APIs rather than reading web pages |
| Local MLflow | Shared, self-hosted MLflow server | Instructor feedback |
| Three MLflow runs | 57 evaluation runs, plus judge and build runs | The course's RAG update |

## Reused work and credits

**Earlier project:** [Tracking the Evolution of Nested Learning via RAG](https://github.com/Rockybhaie/Tracking-the-Evolution-of-Nested-Learning-via-RAG) supplied anchor 1's papers, the cleaning steps, chunking settings, retrieval design, first prompts and judge approach.

**Libraries:** [FastAPI](https://fastapi.tiangolo.com), [MLflow](https://mlflow.org), [Pinecone](https://www.pinecone.io), [OpenAI Python](https://github.com/openai/openai-python), [PyMuPDF](https://pymupdf.readthedocs.io), [rank-bm25](https://github.com/dorianbrown/rank_bm25), [LangChain Text Splitters](https://python.langchain.com), [FastEmbed](https://github.com/qdrant/fastembed), [React](https://react.dev), [three.js](https://threejs.org), [React Three Fiber and drei](https://docs.pmnd.rs), [Vite](https://vite.dev), [Playwright](https://playwright.dev), pytest and Ruff.

**Models:** `gpt-4o-mini`, `gpt-5-nano` and `text-embedding-3-small` from OpenAI, `gemini-3.5-flash-lite` from Google, `gpt-oss-20b` through Groq, and `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` from Hugging Face.

**Data:** citations from [OpenAlex](https://openalex.org) and [Semantic Scholar](https://www.semanticscholar.org). Papers belong to their authors and are downloaded from [arXiv](https://arxiv.org).

**Fonts:** Geist from Google Fonts. The visual style follows a team member's portfolio; no code was reused from it.

See [CONTRIBUTION.md](CONTRIBUTION.md) for who did what, [AI_USAGE.md](AI_USAGE.md) for how AI tools were used, and [LICENSE](LICENSE) for the MIT license.
