# Runbook

How to set up, redeploy and roll back Anchor's three services. Anyone on the team should be able to follow it without asking.

## The services

| Service | Platform | Health check | Secrets |
|---|---|---|---|
| **API** `anchor-paper-rag-pipeline` | Render web service, Docker, free plan, from `Dockerfile` on `main` | `GET /health` | `OPENAI_API_KEY`, `PINECONE_API_KEY`, `GEMINI_API_KEY`, `MLFLOW_TRACKING_PASSWORD`, `ALERT_WEBHOOK_URL` |
| **Frontend** | Vercel, root directory `frontend/`, from `main` | The page loads and leaves the "waking" screen | None. `VITE_API_URL` is public |
| **MLflow server** | Render web service, Docker, free plan, from `mlflow-server/Dockerfile` | `GET /health` | `MLFLOW_BACKEND_URI`, `AWS_SECRET_ACCESS_KEY`, `MLFLOW_ADMIN_PASSWORD`, `MLFLOW_FLASK_SERVER_SECRET_KEY` |
| **MLflow storage** | Supabase: Postgres for runs, Storage bucket `mlflow-artifacts` for artifacts | Supabase dashboard | Database password, S3 access keys |

Secrets live only in Render, Vercel and each member's own `.env`. They are never committed.

## Before a demo

1. **Wake the services:**
   - Open the API's `/health` and the MLflow server's address about 5 minutes early. Free Render services sleep after 15 quiet minutes and take about a minute to wake.
   - The MLflow server is slower, because Supabase is far away. Each page can take several seconds.
2. **Check Supabase is not paused.** Free projects pause after 7 days without use. If the dashboard shows **Paused**, choose **Restore** and wait a few minutes.
3. **Keep the Gemini quota for the demo.** Answers are written with Gemini's free tier. If its quota runs out, answers still work through `gpt-4o-mini`, but builds also use Gemini, so avoid running the stress test or many builds that day.
4. **Check builds are available:** `/stats` should show `builds.today` below the cap.

## Set up from nothing

### MLflow server (Render)

1. In Supabase:
   - Create a project.
   - Under **Storage**, create a private bucket `mlflow-artifacts`.
   - Under **Storage → S3 Connection**, create an access key.
   - Copy the **Session pooler** connection string from **Connect**.
2. In Render, choose **New → Web Service**, connect the repository, and set:
   - **Root Directory:** `mlflow-server`
   - **Runtime:** Docker
   - **Region:** Singapore, the closest to Supabase
   - **Plan:** Free
   - **Health Check Path:** `/health`
3. Add these environment variables:

   | Name | Value |
   |---|---|
   | `MLFLOW_BACKEND_URI` | The Supabase pooler string, starting `postgresql://` |
   | `MLFLOW_S3_ENDPOINT_URL` | `https://<project>.supabase.co/storage/v1/s3` |
   | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | The Supabase S3 key |
   | `AWS_DEFAULT_REGION` | The project's region, for example `ap-southeast-2` |
   | `MLFLOW_ADMIN_PASSWORD` | The first password for the admin login `Rockybhaie` |
   | `MLFLOW_FLASK_SERVER_SECRET_KEY` | Any long random string. Keeps logins valid across restarts |

4. **First deploy:** it creates MLflow's tables in Postgres, which took about 15 minutes for us. Later starts take seconds.
5. **Member logins:**
   - Put the server's URL and the admin login in your `.env` as `MLFLOW_TRACKING_*`.
   - Run `python tools/mlflow_users.py create`. This adds `Ateeb30` and `Notgafarr08` with random passwords in `mlflow_logins.txt`, which is gitignored.
   - Send each password privately, then delete the file.
   - Each member changes theirs with `python tools/mlflow_users.py password`.
6. **Old runs:** `python tools/migrate_mlflow.py` copies the 57 runs from `mlflow.db`. Use `--dry-run` to only count them. Runs copied before are skipped, so it can be run again safely.

### API (Render)

1. Choose **New → Web Service**, connect the repository, and set:
   - **Runtime:** Docker
   - **Branch:** `main`
   - **Plan:** Free
   - **Health Check Path:** `/health`
2. Add these environment variables:
   - `OPENAI_API_KEY`, `PINECONE_API_KEY`, `GEMINI_API_KEY`
   - `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`: a team login, so builds are logged
   - `CORS_ORIGINS`: the Vercel address, for example `https://anchor-paper-rag-pipeline.vercel.app`
   - `ALERT_WEBHOOK_URL`: the team Discord channel's webhook (see below), so fallback and drift alerts are posted
   - Optional: `OPENALEX_API_KEY`, `BUILD_DAILY_CAP` (default 10), `VERIFY_MAX_PER_HOUR` (default 60)
3. The image already sets `JUDGE_SAMPLE_RATE=1.0` and `JUDGE_MAX_PER_HOUR=30`.

### Frontend (Vercel)

1. **Add New → Project**, then import the repository.
2. Set **Root Directory** to `frontend`. Vercel detects Vite, so the build command `npm run build` and output folder `dist` are filled in.
3. Add the environment variable `VITE_API_URL` = `https://anchor-paper-rag-pipeline.onrender.com`, then deploy.
4. Put the Vercel address in the API's `CORS_ORIGINS` and redeploy the API.

### Alerts (Discord)

1. In the team's Discord server, create a channel such as `#anchor-alerts`.
2. Open the channel's **Edit Channel → Integrations → Webhooks → New Webhook**, then **Copy Webhook URL**.
3. Put it in the API service's `ALERT_WEBHOOK_URL` on Render. Treat it as a secret: anyone with it can post to the channel.
4. After the redeploy, `GET /stats` shows `"alerts": {"enabled": true, ...}`, and the Render log has a `service_started` line with `"alerts": true`.

To read the logs, open the API service on Render and choose **Logs**. Search for an event name such as `fallback`, `drift_started` or `build_failed`.

## Redeploy

- **Normal change:** merge a pull request into `main`. Render redeploys the API, Vercel redeploys the frontend, and Render redeploys the MLflow server if `mlflow-server/` changed.
- **Same code, new secret:** in Render choose **Manual Deploy → Deploy latest commit**. In Vercel choose **Redeploy**; a changed `VITE_` variable needs a new build, because it is baked into the page.
- **Check it worked:**
  - `/health` returns `ok`.
  - One `/predict` request shows up in `/stats`.
  - The app opens a paper.

## Roll back

1. **Fastest:**
   - **Render:** open the service, go to **Events**, find the last good deploy and choose **Rollback**.
   - **Vercel:** open **Deployments**, find the last good one and choose **Promote to Production**.
2. **In Git, so `main` matches what runs:**

   ```bash
   git checkout main && git pull
   git revert <bad commit>
   git push origin HEAD:fix/revert-bad-deploy    # Then open and merge the pull request
   ```

3. **Confirm:** `/health` is `ok` and the app answers a question.

Releases are tagged (`v2.0-milestone2`, `v3.0-final`). To run one locally: `git checkout <tag>`, `docker build -t anchor-rag:<tag> .`, then `docker run --env-file .env -p 8000:8000 anchor-rag:<tag>`.

## Common problems

| Symptom | Likely cause | Fix |
|---|---|---|
| The app stays on "Waking the server" | The API is asleep or failed to start | Open `/health`. If it never answers, read the Render deploy log, usually for a missing secret |
| The app loads but every request fails | `CORS_ORIGINS` does not include the Vercel address, or `VITE_API_URL` is wrong | Fix the variable and redeploy. A changed `VITE_API_URL` needs a Vercel redeploy |
| Answers name `gpt-4o-mini` as their model | Gemini's free quota is used up or Gemini is down, so the API fell back to `gpt-4o-mini` and rests Gemini for 10 minutes | Nothing breaks. To get Gemini back sooner, wait for the daily reset (midnight Pacific time) or set another `GEMINI_API_KEY` in Render |
| `POST /papers` returns 429 | The daily build cap is reached | Wait until tomorrow (UTC), or raise `BUILD_DAILY_CAP` |
| `POST /papers` returns 409 | Another build is running | Wait. The response includes the running job |
| A build fails with "Only N citing papers engage closely with this paper" | Fewer than 5 citing papers on arXiv build closely on it | Expected for some papers. Try a more-cited paper |
| A built paper disappeared after a restart | Its registry record failed to save | Check the Render log for the save step. Rebuilding is safe |
| The MLflow server returns 401 | No login, or the wrong one | Use your own login. Ask the admin to reset it |
| The MLflow server returns 502 or never starts | Supabase is paused, or the connection string is wrong | Restore the project in Supabase, then check `MLFLOW_BACKEND_URI` |
| The MLflow deploy fails with "Out of memory (used over 512Mi)" | MLflow's background job runner is on. It starts several processes and needs about 2 GB | Make sure `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` is set. The image sets it; a Render variable must not override it with `true` |
| Runs log to `mlflow.db`, not the server | `MLFLOW_TRACKING_URI` is missing from `.env` | Add the three `MLFLOW_TRACKING_*` values |
| Start fails with "do not match" | The passages in Pinecone differ from a committed manifest | Rebuild that index with `python -m src.build_index` and commit the manifest |
| A fallback or drift alert arrives in Discord | Gemini is rate-limited or down (fallback), or recent live answers score well below the offline faithfulness (drift) | Fallback: nothing breaks; see the `gpt-4o-mini` row above. Drift: open `/stats` and search the log for `judged` lines to see which answers scored low |
| No alerts ever arrive | `ALERT_WEBHOOK_URL` is missing or wrong | Check `/stats` → `alerts.enabled`, and search the log for `alert_failed` |
| `/stats` went back to zero | The service restarted or slept | Expected. Counts live in memory; builds and papers do not |

## Rotate a secret

1. Create a new key with the provider.
2. Replace it in Render, or in Vercel and redeploy.
3. Delete the old key with the provider.
4. Update your own `.env`.

For the MLflow admin password, change it with `python tools/mlflow_users.py password`. Changing `MLFLOW_ADMIN_PASSWORD` in Render later has no effect, because it is only used to create the admin the first time.
