# Real-time multimodal voice agent: GPU image.
#   docker compose up --build            (needs the NVIDIA Container Toolkit)
# Models are downloaded on first start into the /data volume (~5 GB), not baked
# into the image. PyTorch's CUDA 12.8 wheels ship their own CUDA runtime, so a
# slim Python base is enough; the host only needs a recent NVIDIA driver.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    RTMA_DATA_DIR=/data \
    RTMA_SERVER_HOST=0.0.0.0 \
    RTMA_SERVER_PORT=8765 \
    RTMA_SERVER_RUNS_DIR=/data/runs \
    USE_HUB_KERNELS=0

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libsndfile1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements.txt -r requirements-dev.txt
COPY rtma ./rtma
COPY web ./web
COPY bench ./bench
COPY tests ./tests
COPY scripts ./scripts
COPY pyproject.toml README.md ./
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

VOLUME ["/data"]
EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=3s --start-period=180s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=2).status == 200 else 1)"
ENTRYPOINT ["/entrypoint.sh"]
CMD ["python", "-m", "rtma"]
