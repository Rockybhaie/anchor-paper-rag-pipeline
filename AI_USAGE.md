# AI usage

## Our work

This project builds on our own earlier project, which supplied anchor 1's paper selection, the retrieval design, the chunking settings, the first prompts and the judge approach. We wrote the idea and proposal for this project ourselves.

The team made the main decisions:

- **Scope:** four fixed anchor papers, with 14 citing papers for each.
- **Index:** using Pinecone for the search index.
- **Evaluation design:** testing a few settings on each anchor and passing the winners on, instead of running every setting on every anchor.
- **What to compare:** prompt options, judge models, and OpenAI against free models.
- **Deliverables:** a results report with MLflow screenshots.
- **Work split:** which member owns which part of the system.

The team also approved the citing papers for each anchor, approved the removal of 13 golden questions that did not stand alone, and tested and reviewed the system before submission.

## Tools used

| Tool | Used for |
|---|---|
| Claude Code (Anthropic, Claude Opus 5.5) | Planning the milestone with the team, drafting most of the code, tests, configuration and documentation, running the pipeline and evaluation, debugging, and drafting the report |

Claude Code wrote most of the first drafts of the code in `src/`, `tests/`, `tools/` and `configs/`, along with `README.md`, the report, the member reflections in `CONTRIBUTION.md`, and this file's first draft.

### Milestone 2

The team made the main decisions:

- **Passages:** rebuilding them from Pinecone at startup, so no paper text is published in the repo or the image.
- **Platform:** Render, deployed from the Docker image.
- **Project Focus:** LLM-as-a-Judge, starting with live judging and a check of the judge against our own labels.
- **Work split:** which member owns which part of the milestone.

The team also set up the Render service, reviewed and tested each pull request, and recorded the video.

Claude Code wrote most of the first drafts of the Milestone 2 code, tests and documentation, including the `Dockerfile`, `RUNBOOK.md` and the new README sections.

### Final phase

The team made the main decisions:

- **Scope:**
  - Making the system work for any arXiv paper at runtime, with 15 citing papers chosen by an LLM score.
  - Keeping the 4 evaluated papers as featured.
  - Limiting builds to one at a time and 10 a day.
- **Project Focus:**
  - Proving the judge trustworthy with planted errors instead of labelling claims by hand.
  - Comparing 4 judges, adding claim checks to the product, quality reports for new papers, and a drift flag.
- **MLflow:** a self-hosted shared server on Render and Supabase, following the instructor's comment, with one login per member.
- **Frontend:**
  - A 3D research tool in the visual style of a team member's portfolio, hosted on Vercel.
  - No code was taken from the portfolio.
  - After the first deploy, the team rejected the busy home page and an unreadable monitoring panel, chose a simpler layout (search plus paper cards), and asked for a smaller, centred graph. The team also found the page going blank after a question; Claude Code traced it to a React effect that returned `scrollTo`'s Promise in newer Chrome.
- **Logging and alerts:** added after the instructor asked for them. The team chose Discord over email once Render's free plan turned out to block email ports, and chose to alert only on fallback and drift.
- **Budget:** at most $1.50 of OpenAI spending, with Gemini's free tier used wherever possible.
- **Served judge:** keeping `gpt-4o-mini` after the stress test found no judge significantly more accurate. Gemini scored highest but also writes the answers.

The team also:
- Set up the Supabase, Render and Vercel services.
- Created the API keys.
- Reviewed and tested each pull request.

Claude Code wrote most of the first drafts of the final phase's code, tests and documentation. This includes:
- The runtime build, the registry, `/verify`, the quality reports and the stress test.
- The MLflow server image and migration tool.
- The frontend.
- The README, the runbook and the reflection drafts.

It also ran the stress test and the migration, and checked the frontend with automated screenshots.

## Models used inside the project

These are part of the system, separate from the coding assistant above:

- `gpt-4o-mini` scored paper abstracts, wrote the golden questions, and acted as the evaluation judge.
- `gpt-4o-mini`, `gpt-5-nano`, `gemini-3.5-flash-lite` and `gpt-oss-20b` were compared as answer generators, and as judges.
- In the deployed service, `gemini-3.5-flash-lite` writes the answers, with `gpt-4o-mini` as the fallback, and `gpt-4o-mini` judges a sample of them and checks claims for **Verify**.
- In runtime builds, `gemini-3.5-flash-lite` scores citing papers' abstracts and writes the quality-report questions.
- In the stress test, `gemini-3.5-flash-lite` wrote the claims and planted the errors. `gpt-4o-mini`, `gpt-5-nano`, `gemini-3.5-flash-lite` and `gpt-oss-20b` were compared as judges.

## Group confirmation

We have read and reviewed all AI-suggested code, tested it, and understand it. Each of us can explain any part of the system, including parts we did not personally write.
