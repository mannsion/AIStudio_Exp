# Voice (research step 13): the spoken line Audio2Face-3D turns into a talking face.
# Breeze TTS 2 (open-weight #1 on the Artificial Analysis TTS leaderboard: voice design from a description, cloning, direction, vocal events)
# is the default. Chatterbox (emotion exaggeration, zero-shot cloning) is the second tool. Their pins conflict (torch 2.9.1 + transformers 4.57.3
# against torch 2.6.0 + transformers 5.2.0), so each has its own venv. Breeze runs eager: flash-attn is only needed by its --fast-all path.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates build-essential ffmpeg libsndfile1 sox && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/pyc TOKENIZERS_PARALLELISM=false

# Breeze TTS 2, Python 3.11 as its Docker image uses.
WORKDIR /opt/breeze-tts
RUN git init . && git remote add origin https://github.com/breezeblue-ai/breeze-tts.git && git fetch --depth 1 origin daa6cb2efe5471f09369229f322d20bb956cb3c3 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN uv venv --python 3.11 /opt/breeze-venv && VIRTUAL_ENV=/opt/breeze-venv uv pip install torch==2.9.1 torchaudio==2.9.1 qwen-tts==0.1.1 transformers==4.57.3 "huggingface-hub>=0.34" "numpy>=2.0" "soundfile>=0.13"

# Chatterbox, Python 3.11 with its own torch 2.6.0 and transformers 5.2.0.
WORKDIR /opt/chatterbox
RUN git init . && git remote add origin https://github.com/resemble-ai/chatterbox.git && git fetch --depth 1 origin ab55923c27757c90cfcc407baa57dc25a7d25217 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN uv venv --python 3.11 /opt/chatterbox-venv && VIRTUAL_ENV=/opt/chatterbox-venv uv pip install /opt/chatterbox soundfile && rm -rf /tmp/uv-cache
RUN /opt/breeze-venv/bin/python -c "import sys; sys.path.insert(0, '/opt/breeze-tts'); import qwen_tts, transformers; from models.breeze import BreezeForConditionalGeneration" \
 && /opt/chatterbox-venv/bin/python -c "from chatterbox.tts import ChatterboxTTS; import perth" \
 && chmod -R a+rX /opt

COPY common/engine_job.py voice/run.py voice/chatterbox_say.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/breeze-venv/bin/python", "/engine/run.py"]
