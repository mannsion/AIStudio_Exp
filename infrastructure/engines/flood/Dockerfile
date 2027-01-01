# FloodDiffusion 2 (research step 13, streaming A/B) at its only commit, on its tested stack: Python 3.10, torch 2.9.1 (PyPI's Linux
# wheel is the CUDA 12.8 build), SDPA attention, no extensions to compile. Rendering (pyrender, SMPL-H) is not installed: the engine
# stops at joint rotations and retargets them itself.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/flood
RUN git init . && git remote add origin https://github.com/AlayaLab/FloodDiffusion2.git && git fetch --depth 1 origin 12c38faa67d25ffb49722f064d9a49950a27b87d && git checkout --detach FETCH_HEAD && rm -rf .git
# the versions of requirements-tested.txt that the inference path imports
RUN uv venv --python 3.10 /opt/venv && uv pip install --python /opt/venv/bin/python \
    torch==2.9.1 lightning==2.6.6 torch-ema==0.3 torchmetrics==1.9.0 transformers==5.17.0 tokenizers==0.23.2 safetensors==0.8.0 \
    huggingface_hub==1.33.0 diffusers==0.40.0 omegaconf==2.3.1 einops==0.8.2 ftfy==6.3.1 numpy==2.2.6 scipy==1.15.3 sentencepiece==0.2.2 \
    protobuf==7.36.2 regex==2026.9.10 tqdm==4.70.1 PyYAML==6.0.3 && rm -rf /tmp/uv-cache
RUN /opt/venv/bin/python -c "import torch, lightning, torch_ema, transformers, diffusers, ftfy, einops, omegaconf, scipy; print(torch.__version__)"

COPY common/engine_job.py flood/run.py flood/retarget.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
