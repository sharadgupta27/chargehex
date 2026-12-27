FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.11 /uv /bin/uv

# LightGBM needs the OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --no-create-home app

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1

# Dependencies change rarely, so they get their own cached layer.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-cache --compile-bytecode

COPY chargehex/ chargehex/
COPY static/ static/
COPY predict.py model.bin ./
COPY data/processed/hex_latest.parquet data/processed/

USER 10001
EXPOSE 9696
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD ["python", "-c", "import os, urllib.request as u; u.urlopen(f\"http://localhost:{os.getenv('PORT', '9696')}/health\")"]

# Cloud platforms choose the port through $PORT. exec lets the server receive stop signals.
CMD ["sh", "-c", "exec uvicorn predict:app --host 0.0.0.0 --port ${PORT:-9696}"]
