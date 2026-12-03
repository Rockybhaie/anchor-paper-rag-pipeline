# The team's shared MLflow server. It runs as its own Render service, separate from the API.
# Runs and logins are kept in Supabase Postgres and artifacts in Supabase Storage, so nothing is
# lost when Render restarts the container. All settings come from environment variables.
FROM python:3.11-slim

# MLflow's background job runner starts several worker processes, each loading all of MLflow
# (about 2 GB in total). We use none of its jobs (trace archiving, online scoring), and Render's
# free plan has 512 MB, so it is off: the server then needs about 390 MB.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_BOTO_CLIENT_ADDRESSING_STYLE=path \
    MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY start.sh .
RUN chmod +x start.sh && useradd --create-home mlflow && chown -R mlflow /app
USER mlflow

EXPOSE 5000
CMD ["./start.sh"]
