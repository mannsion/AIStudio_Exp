# Step 8 A/B: TaoFlowForge (Alibaba Taobao3D), image to a triangle mesh with its own topology, from the turnaround's front view.
# The upstream pins: Python 3.10, torch 2.5.1 (cu121), numpy 1.24.4, transformers 4.57.3. No CUDA extension is compiled; flash-attn is optional (SDPA is the fallback).
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgl1 libegl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache
# requirements.txt without gradio and plotly (the demo's); the rest as pinned, torch from the cu121 index.
RUN uv venv --python 3.10 /opt/taoflow-env \
 && uv pip install --python /opt/taoflow-env/bin/python torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 \
 && uv pip install --python /opt/taoflow-env/bin/python numpy==1.24.4 Pillow==12.0.0 tqdm==4.66.5 transformers==4.57.3 trimesh==4.4.7 scipy==1.14.0 open3d==0.19.0 embreex==4.4.0 \
 && rm -rf /tmp/uv-cache && chmod -R a+rX /opt/uv-python /opt/taoflow-env

WORKDIR /opt/taoflow
RUN git init -q . && git remote add origin https://github.com/alibaba/Taobao3D.git \
 && git fetch -q --depth 1 origin 0fd317733cb719a40514565b524f96bfb4db338d && git checkout -q FETCH_HEAD && rm -rf .git .github \
 && chmod -R a+rX /opt/taoflow
RUN cd TaoFlowForge && /opt/taoflow-env/bin/python -c "import taoflowforge.cli, tools.mesh_hole_fill, tools.normal_correct, open3d"

COPY common/engine_job.py taoflow/run.py /engine/
ENV PYTHONPATH=/engine:/opt/taoflow/TaoFlowForge PYTHONUNBUFFERED=1 PYTHONPYCACHEPREFIX=/tmp/pycache
ENTRYPOINT ["/opt/taoflow-env/bin/python", "/engine/run.py"]
