FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src

RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /evidence /models /data \
    && chown -R appuser:appuser /app /evidence /models /data

COPY --chown=appuser:appuser pyproject.toml Makefile ./
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser tests/ ./tests/
COPY --chown=appuser:appuser mock_server/ ./mock_server/
COPY --chown=appuser:appuser scripts/ ./scripts/
# Packaged development dataset: restored from the DVC-tracked snapshot in the packaged local remote
# (dvc-storage/), md5-verified, so a fresh clone builds without `dvc pull`. Baked in at /data/nvda.csv.
COPY --chown=appuser:appuser data/nvda.csv.dvc ./data/nvda.csv.dvc
COPY --chown=appuser:appuser dvc-storage/ ./dvc-storage/
RUN python scripts/materialize_data.py --dvc-file data/nvda.csv.dvc --storage dvc-storage \
    && cp data/nvda.csv /data/nvda.csv \
    && mkdir -p /data/demo \
    && python scripts/prepare_data.py --source data/nvda.csv --out /data/demo/nvda_until_2017-06-30.csv --until 2017-06-30

USER appuser

ENV DATASET_PATH=/data/nvda.csv \
    EVIDENCE_PATH=/evidence \
    MODEL_DIR=/models

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status==200 else 1)"

CMD ["python", "-m", "uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]
