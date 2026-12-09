# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
RUN pip install --no-deps . \
    && useradd --create-home --uid 10001 aurora \
    && mkdir -p /app/data && chown -R aurora:aurora /app/data

USER aurora

ENV AURORA_HOST=0.0.0.0 \
    AURORA_PORT=8000 \
    AURORA_PERSONA_PATH=/app/config/persona.yaml \
    AURORA_KNOWLEDGE_BASE_PATH=/app/config/knowledge_base.json \
    AURORA_DATABASE_PATH=/app/data/aurora.db

EXPOSE 8000
VOLUME ["/app/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["aurora", "serve"]
