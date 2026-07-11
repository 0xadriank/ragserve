FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAGSERVE_DB_PATH=/data/ragserve.db

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY ragserve ./ragserve

RUN pip install --no-cache-dir ".[api]" \
    && useradd --create-home --uid 1000 app \
    && mkdir -p /data \
    && chown app:app /data

USER app

EXPOSE 8000
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "ragserve.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
