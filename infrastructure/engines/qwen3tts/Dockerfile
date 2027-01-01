# Qwen3-TTS engine (Alibaba Qwen open-weight multilingual TTS family, Apache 2.0):
# Supports 1.7B VoiceDesign, 1.7B/0.6B CustomVoice (9 built-in speakers + 1.7B instruction control),
# 1.7B/0.6B Base (3-second zero-shot ICL & x-vector voice cloning), Design-then-Clone two-stage locking,
# multi-speaker dialogue batch synthesis, acoustic analysis, post-processing, and 12Hz speech tokenizer inspection.
# Runs offline against Weightroom's read-only /models mount (tts/qwen3-tts/... and audio_encoders/...).
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential ffmpeg libsndfile1 sox \
    && rm -rf /var/lib/apt/lists/*

ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_CACHE_DIR=/tmp/uv-cache \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPYCACHEPREFIX=/tmp/pyc \
    TOKENIZERS_PARALLELISM=false

RUN uv venv --python 3.11 /opt/qwen3tts-venv && VIRTUAL_ENV=/opt/qwen3tts-venv uv pip install \
    torch==2.9.1 \
    torchaudio==2.9.1 \
    qwen-tts==0.1.1 \
    transformers==4.57.3 \
    accelerate==1.12.0 \
    "huggingface-hub>=0.34" \
    "numpy>=2.0" \
    "soundfile>=0.13" \
    "librosa>=0.10" \
    "einops>=0.8" \
    "onnxruntime>=1.20" \
    && rm -rf /tmp/uv-cache \
    && /opt/qwen3tts-venv/bin/python -c "import torch, torchaudio, soundfile, qwen_tts; from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer" \
    && chmod -R a+rX /opt

COPY common/engine_job.py qwen3tts/run.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/qwen3tts-venv/bin/python", "/engine/run.py"]
