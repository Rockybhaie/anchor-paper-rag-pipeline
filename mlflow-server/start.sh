#!/bin/sh
# Start the shared MLflow server with a login per team member.
# Needs: MLFLOW_BACKEND_URI (Supabase Postgres), MLFLOW_S3_ENDPOINT_URL, AWS_ACCESS_KEY_ID,
# AWS_SECRET_ACCESS_KEY and AWS_DEFAULT_REGION (Supabase Storage), MLFLOW_ADMIN_PASSWORD.
set -eu

: "${MLFLOW_BACKEND_URI:?Set MLFLOW_BACKEND_URI to the Supabase Postgres connection string}"
: "${MLFLOW_ADMIN_PASSWORD:?Set MLFLOW_ADMIN_PASSWORD for the first admin login}"

# The ini file treats % as special, so double it (a URL-encoded password may contain %).
BACKEND_INI=$(printf '%s' "$MLFLOW_BACKEND_URI" | sed 's/%/%%/g')

# Logins live in the same Postgres database, in their own tables, so they survive restarts.
# MLflow reads the admin password from the environment, never from this file.
cat > /app/basic_auth.ini <<INI
[mlflow]
default_permission = EDIT
database_uri = ${BACKEND_INI}
admin_username = ${MLFLOW_ADMIN_USERNAME:-Rockybhaie}
authorization_function = mlflow.server.auth:authenticate_request_basic_auth
INI
export MLFLOW_AUTH_CONFIG_PATH=/app/basic_auth.ini

# Signs the login forms. Set a fixed one on Render; a random one works until the next restart.
if [ -z "${MLFLOW_FLASK_SERVER_SECRET_KEY:-}" ]; then
    MLFLOW_FLASK_SERVER_SECRET_KEY=$(python -c "import secrets; print(secrets.token_hex(32))")
    echo "MLFLOW_FLASK_SERVER_SECRET_KEY is not set, so a random one is used."
fi
export MLFLOW_FLASK_SERVER_SECRET_KEY
export MLFLOW_AUTH_ADMIN_PASSWORD="$MLFLOW_ADMIN_PASSWORD"

# Only answer to the public Render address and to local checks.
HOSTS="${RENDER_EXTERNAL_HOSTNAME:-localhost},localhost,localhost:*,127.0.0.1:*,10.*,172.*,192.168.*"

exec mlflow server \
    --host 0.0.0.0 \
    --port "${PORT:-5000}" \
    --workers 1 \
    --backend-store-uri "$MLFLOW_BACKEND_URI" \
    --artifacts-destination "s3://${MLFLOW_ARTIFACT_BUCKET:-mlflow-artifacts}" \
    --serve-artifacts \
    --app-name basic-auth \
    --allowed-hosts "${MLFLOW_SERVER_ALLOWED_HOSTS:-$HOSTS}"
