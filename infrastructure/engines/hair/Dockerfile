# HairDeck (research step 5): stylized hair cards and spring-bone chains from the hero picture. Upstream: Python 3.12, torch 2.8.0 on CUDA 12.8
# (requirements.txt), no compile step. SAM 3 and DINOv3 code are the fixed commits download_weights.py names; their weights come from /models.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgl1 libegl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN uv venv /opt/venv --python 3.12

WORKDIR /opt/hairdeck
RUN git init . && git remote add origin https://github.com/hyz317/HairDeck.git && git fetch --depth 1 origin b582150ee3fb7b80476093c00af876f2bee7e21b && git checkout --detach FETCH_HEAD && rm -rf .git
# requirements.txt pins torch 2.8.0 (the CUDA 12.8 wheel on PyPI), numpy 2.5.4, transformers 5.20.2 and the rest. pyrender (previews, VRM) is not needed.
RUN uv pip install -r requirements.txt && rm -rf /tmp/uv-cache

WORKDIR /opt
RUN git init sam3_src && cd sam3_src && git remote add origin https://github.com/facebookresearch/sam3.git && git fetch --depth 1 origin 0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc && git checkout --detach FETCH_HEAD && rm -rf .git
RUN git init dinov3_src && cd dinov3_src && git remote add origin https://github.com/facebookresearch/dinov3.git && git fetch --depth 1 origin 6876159a11b4df116f30f667f8c9888617df0751 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN test -f /opt/sam3_src/sam3/model_builder.py && test -f /opt/dinov3_src/hubconf.py

COPY common/engine_job.py hair/run.py /engine/
ENV PYTHONPATH=/engine:/opt/hairdeck PYTHONPYCACHEPREFIX=/tmp/pycache HAIRDECK_ROOT=/tmp/hairdeck HAIRDECK_SAM3_REPO=/opt/sam3_src HAIRDECK_DINOV3_REPO=/opt/dinov3_src TORCH_HOME=/opt/torchhub
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
