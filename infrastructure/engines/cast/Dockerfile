# CAST (fankewen/CAST, MIT) at its newest commit: video to motion for any rig. The upstream's own stack: Python 3.10, torch 2.7.0 cu128,
# FlashAttention 2.8.3, xFormers 0.0.30, CUDA 12.8 with its fused-geometry operator compiled. DINOv3 and SAM 2.1 come from their repositories at pinned commits.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates ninja-build gcc g++ libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8 CUDA_HOME=/usr/local/cuda UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy

RUN uv venv --python 3.10 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN uv pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128 && uv pip install setuptools wheel

WORKDIR /opt/cast
RUN git init . && git remote add origin https://github.com/fankewen/CAST.git && git fetch --depth 1 origin 095c4a6ce4f63254eaba1b51e6ecb436e322d996 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN uv pip install -r requirements.txt pygltflib==1.16.5 \
  && uv pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl \
  && uv pip install xformers==0.0.30
# the fused depth-geometry operator, built in place where the code imports it
RUN python ops/setup.py build_ext --inplace && ls ops/cast_fused_depth_geometry*.so

# DINOv3 source at the commit the checkpoints were trained with (its weights come from /models), and its small requirements
WORKDIR /opt/dinov3
RUN git init . && git remote add origin https://github.com/facebookresearch/dinov3.git && git fetch --depth 1 origin 346f38fee679c56a6888f91c51670fae61d364e0 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN uv pip install ftfy omegaconf regex scikit-learn submitit termcolor torchmetrics

# SAM 2.1 for the person mask (its checkpoint comes from /models)
WORKDIR /opt/sam2
RUN git init . && git remote add origin https://github.com/facebookresearch/sam2.git && git fetch --depth 1 origin 2b90b9f5ceec907a1c18123530e92e794ad901a4 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN uv pip install --no-build-isolation . && rm -rf /tmp/uv-cache build

RUN chmod -R a+rX /opt/cast /opt/dinov3 /opt/sam2 /opt/venv /opt/uv-python

COPY common/engine_job.py cast/run.py cast/rigio.py /engine/
WORKDIR /tmp
ENV PYTHONPATH=/engine MPLCONFIGDIR=/tmp/mpl
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
