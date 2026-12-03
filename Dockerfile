# The Anchor Paper RAG API.
# Build: docker build -t anchor-rag:v3.0 .
# Run:   docker run --env-file .env -p 8000:8000 anchor-rag:v3.0
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ANCHOR_RAG_CONFIG=serving \
    JUDGE_SAMPLE_RATE=1.0 \
    JUDGE_MAX_PER_HOUR=30 \
    PORT=8000

WORKDIR /app

# Installed before the code is copied, so a code change does not reinstall every package.
# Only the packages the API needs are installed; evaluation tools stay out of the image.
# PyMuPDF reads the PDFs of papers built at runtime. Its optional layout add-ons would add about
# 300 MB (onnxruntime and more) that plain text extraction never uses, so they are skipped.
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt && pip install --no-deps pymupdf==2.1

COPY src/ src/
COPY configs/ configs/
COPY prompts/ prompts/
COPY data/index_manifests/ data/index_manifests/
COPY data/anchors/ data/anchors/

# The passages are not in the image. On start, the API rebuilds them from Pinecone and checks them
# against data/index_manifests. Runtime builds also write PDFs, text and indexes under data/, so
# the app user owns both folders.
RUN useradd --create-home app && mkdir -p artifacts data/raw data/processed && chown -R app /app
USER app

EXPOSE 8000
# Rebuilding the passages takes a little while on the first start, hence the start period.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'), timeout=4)"

# Hosting platforms set PORT. exec lets uvicorn receive the stop signal and shut down cleanly.
CMD ["sh", "-c", "exec uvicorn src.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
