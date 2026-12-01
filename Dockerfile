FROM nvidia/cuda:12.8.2-runtime-ubuntu24.04

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    RELIGHT_HOST=0.0.0.0 \
    RELIGHT_PORT=8000 \
    RELIGHT_DEVICE=cuda \
    RELIGHT_STORAGE_DIR=/data/relight_server \
    HF_HOME=/data/relight_server/model_cache \
    RELIGHT_MODEL_CACHE=/data/relight_server/model_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv git ca-certificates libgl1 libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-models.txt requirements-server.txt requirements-models312-constraints.txt /app/

RUN python3 -m venv /app/.venv-models312
ENV PATH="/app/.venv-models312/bin:${PATH}"
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1 \
    && python -m pip install --no-cache-dir -r requirements-models.txt -r requirements-server.txt -c requirements-models312-constraints.txt \
    && python -m pip install --no-cache-dir 'utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37' \
    && python -m pip install --no-cache-dir --no-deps 'moge @ git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a'

COPY relight_engine /app/relight_engine
COPY scripts /app/scripts

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["python3", "scripts/run_server.py"]
