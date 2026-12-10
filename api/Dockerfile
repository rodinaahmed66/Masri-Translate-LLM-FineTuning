# Build the Egyptian (arz) espeak-ng fork used by the tiny-voca front end.
FROM python:3.11-slim AS espeak
# DNS/apt can be flaky on slow links; retry the whole step a few times.
RUN set -eux; \
    for i in $(seq 1 12); do \
        apt-get update \
        && apt-get install -y --no-install-recommends \
            build-essential cmake curl ca-certificates \
        && break; \
        echo "apt failed (attempt $i), retrying in 10s"; sleep 10; \
    done; \
    rm -rf /var/lib/apt/lists/*
RUN mkdir -p /src/espeak \
    && curl -fsSL --retry 10 --retry-delay 5 --retry-all-errors \
        "https://huggingface.co/oddadmix/tiny-voca-neural-egyptian-code-switching/resolve/main/espeak-ng-arz.tar.gz" \
        | tar xz -C /src/espeak \
    && cmake -S /src/espeak -B /src/espeak/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DUSE_LIBPCAUDIO=OFF \
        -DUSE_LIBSONIC=OFF \
        -DUSE_MBROLA=OFF \
    && cmake --build /src/espeak/build -j"$(nproc)"

# Fetch the 23 MB TTS checkpoint and its Python front end.
FROM python:3.11-slim AS model
ENV PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=20 \
    HF_HUB_DOWNLOAD_TIMEOUT=180
RUN pip install --no-cache-dir "huggingface_hub==0.27.1"
RUN python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="oddadmix/tiny-voca-neural-egyptian-code-switching",
    local_dir="/models",
    allow_patterns=["*.pt", "config.json", "LICENSE", "code/**", "phonemizer/**"],
)
PY
RUN rm -rf /models/.cache

FROM python:3.11-slim
WORKDIR /srv
# Slow links: retry instead of failing the build on a single stalled socket.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=180 \
    PIP_RETRIES=20 \
    HF_HUB_DOWNLOAD_TIMEOUT=180 \
    ARZ_ESPEAK_ROOT=/app/tts-model/espeak-arz/build \
    DIZIONE_DATA=/app/tts-model/phonemizer \
    HF_HUB_DISABLE_TELEMETRY=1
COPY api/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 \
    && pip install --no-cache-dir -r requirements.txt
COPY --from=espeak /src/espeak/build /app/tts-model/espeak-arz/build
COPY --from=model /models /app/tts-model
COPY api/app ./app
COPY src/prompts.py ./prompts.py
COPY ui ./ui
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
