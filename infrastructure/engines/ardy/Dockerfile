# ARDY (research step 13, Live): nv-tlabs/ardy at its newest commit (2026-10-15), SOMA model, PyTorch eager (no TensorRT: a plan cannot be
# built without a card at image build time). Python 3.11 and CUDA 12.x are what the upstream was tested on. The motion-correction C++ extension is built here.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates cmake build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache TORCH_CUDA_ARCH_LIST="8.6;8.9" MAX_JOBS=8
WORKDIR /opt/ardy
RUN git init . && git remote add origin https://github.com/nv-tlabs/ardy.git && git fetch --depth 1 origin e706e27acc88070918308a10922b8f7174d0825e && git checkout --detach FETCH_HEAD && rm -rf .git
RUN uv venv --python 3.11 .venv \
 && uv pip install --python .venv/bin/python torch==2.8.0 \
 && uv pip install --python .venv/bin/python -e . aiohttp==3.12.15 \
 && .venv/bin/python -c "import ardy.model.load_model, motion_correction" \
 && chmod -R a+rX /opt/ardy /opt/uv-python && rm -rf /tmp/uv-cache

# The newest transformers no longer finds the LLM2Vec adapter in its folder: the versions Kimodo runs the same encoder on
RUN UV_CACHE_DIR=/tmp/uv-cache uv pip install --python .venv/bin/python transformers==5.1.0 peft==0.18.1 && rm -rf /tmp/uv-cache \
 && .venv/bin/python -c "import ardy.model.load_model, transformers; assert transformers.__version__ == '5.1.0'" && chmod -R a+rX /opt/ardy

COPY common/engine_job.py ardy/run.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/ardy/.venv/bin/python", "/engine/run.py"]
