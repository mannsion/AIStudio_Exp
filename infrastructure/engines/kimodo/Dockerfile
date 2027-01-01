# Kimodo v1.2 (research step 13: paths and keyframes), nv-tlabs/kimodo at its newest commit (2026-10-15), SOMA to Mixamo 52 in run.py.
# Upstream's own image is NGC pytorch 24.10 (Python 3.10, CUDA 12.6): here Python 3.10 and torch 2.5.1 on CUDA 12.4 through uv.
# Generation does not import SOMA-X or the viser demo, so neither is installed. transformers is pinned at 5.1.0 as upstream says.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates cmake build-essential libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache SKIP_MOTION_CORRECTION_IN_SETUP=1 VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
WORKDIR /opt/kimodo
RUN git init . && git remote add origin https://github.com/nv-tlabs/kimodo.git && git fetch --depth 1 origin e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN uv venv --python 3.10 /opt/venv \
 && uv pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124 \
 && sed -E '/^(-e |py-soma-x|\.\/MotionCorrection)/d' docker_requirements.txt > /tmp/requirements.txt \
 && uv pip install -r /tmp/requirements.txt pygltflib==1.16.5 \
 && uv pip install --no-deps ./MotionCorrection \
 && uv pip install --no-deps -e . \
 && rm -rf /tmp/uv-cache /tmp/requirements.txt
# The wrapper picks the post-processing IK and the encoder prompt format by name: both must be present.
RUN python -c "import motion_correction, kimodo, pygltflib" && grep -q 'config._name_or_path == "meta-llama/Meta-Llama-3-8B-Instruct"' kimodo/model/llm2vec/llm2vec.py

COPY common/engine_job.py common/soma.py common/wrist_wave.py common/loop.py kimodo/run.py /engine/
ENV PYTHONPATH=/engine PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
