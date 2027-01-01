# 4DAnyone + Turbo, one video to moving Gaussians, alone on the 4090 (research p.2, p.31: 22 GB peak).
# OpsiClear-4DGS/sam3dbx4danyone is the only public path from a 4DAnyone result to 4D Gaussians: it generates the views with
# 4DAnyone Turbo (Python 3.11, torch 2.8) and trains FreeTimeGsVanilla on them (its own Python 3.12, torch 2.10 environment).
# Its SAM 3D Body pose step replaces GVHMR, so no SMPL-X file is read. TSOG packaging needs WebGPU and is replaced by the .ftgs.ply.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates ffmpeg build-essential ninja-build cmake libgl1 libegl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8 CUDA_HOME=/usr/local/cuda UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_COMPILE_BYTECODE=1 TORCH_HOME=/opt/torchhub TORCH_EXTENSIONS_DIR=/opt/torch_ext PYTHONDONTWRITEBYTECODE=1

# The fork at its newest commit (2026-09-29), with its pinned FreeTimeGsVanilla trainer (TSOG is left out: it needs WebGPU).
WORKDIR /opt/fourd
RUN git init . && git remote add origin https://github.com/OpsiClear-4DGS/sam3dbx4danyone.git && git fetch --depth 1 origin 1356955f5c1c3ecf1ab636af52048d4e312c1069 && git checkout --detach FETCH_HEAD \
 && git submodule update --init --depth 1 third_party/FreeTimeGsVanilla \
 && test "$(git -C third_party/FreeTimeGsVanilla rev-parse HEAD)" = 42e2f9b974ff4b6841e97a1e388aac7f73f52a01
# Generation environment (Python 3.11, torch 2.8 cu128, bundled SageAttention wheel). TensorRT engines cannot be built without the card: ONNX Runtime CUDA runs the SAM backbone.
RUN uv sync --locked --no-install-project
# Training environment (Python 3.12, torch 2.10): gsplat, fused-ssim and torch-scatter compile here for both cards.
# Its lock takes torch built for CUDA 13.2, and a CUDA extension must compile with the same major version: that toolkit sits beside the 12.8 of the generation environment.
RUN apt-get update && apt-get install -y --no-install-recommends cuda-toolkit-13-2 && rm -rf /var/lib/apt/lists/*
RUN NVCC_APPEND_FLAGS=-std=c++20 CXXFLAGS=-std=c++20 CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH uv sync --locked --no-install-project --python 3.12 --project third_party/FreeTimeGsVanilla
RUN third_party/FreeTimeGsVanilla/.venv/bin/python -c "from gsplat.cuda._backend import _C; assert _C is not None" \
 && third_party/FreeTimeGsVanilla/.venv/bin/python -c "from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as L; L(net_type='alex', normalize=True)"
# SAM 3D Body source at the commit the fork pins; the fork checks its revision with git, so the .git folder stays.
RUN git init /opt/sam3d-body && cd /opt/sam3d-body && git remote add origin https://github.com/facebookresearch/sam-3d-body.git && git fetch --depth 1 origin b5c765a0d89d789985e186d396315e7590887b94 && git checkout --detach FETCH_HEAD
RUN rm -rf /tmp/uv-cache && chmod -R a+rX /opt

COPY common/engine_job.py fourd/run.py fourd/fd_cli.py /engine/
# git runs as uid 1000 on root-owned folders.
ENV PYTHONPATH=/engine GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=*
ENTRYPOINT ["/opt/fourd/.venv/bin/python", "/engine/run.py"]
