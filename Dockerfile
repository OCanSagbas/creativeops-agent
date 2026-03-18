# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder
WORKDIR /app
COPY pyproject.toml .
COPY src/ ./src/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir "."

# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime
WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source
COPY src/ ./src/
COPY ui/ ./ui/

ENV PYTHONPATH=/app/src:/app
ENV PYTHONUNBUFFERED=1

# Cloud Run injects PORT env var (default 8080); respect it at runtime
EXPOSE 8080

CMD ["sh", "-c", "uvicorn creative_ops.api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
