# syntax=docker/dockerfile:1

# 3.11: chromadb 0.4.24 (chroma-hnswlib 0.7.3) and langchain 0.3.7 (numpy<2) have no 3.12+ wheels.
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Writable locations for the non-root user (mounted as volumes in compose).
    CHROMA_DIR=/data/chroma \
    UPLOAD_DIR=/data/uploads

WORKDIR /app

# Non-privileged user the app runs as.
ARG UID=10001
RUN adduser \
    --disabled-password \
    --gecos "" \
    --home "/nonexistent" \
    --shell "/sbin/nologin" \
    --no-create-home \
    --uid "${UID}" \
    appuser \
 && mkdir -p /data/chroma /data/uploads \
 && chown -R appuser:appuser /data

# Install dependencies in their own cached layer.
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=requirements.txt,target=requirements.txt \
    python -m pip install -r requirements.txt

USER appuser

COPY . .

EXPOSE 8000

# Production WSGI server; exec form so SIGTERM reaches the process.
# One process (threads share worker.py's in-memory chain); long timeout for CPU LLM calls.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "300", "app:app"]
