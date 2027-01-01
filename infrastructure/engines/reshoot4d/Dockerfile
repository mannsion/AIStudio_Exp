# Reshoot 4D's Capture (research step 4D, the runner-up to 4DAnyone; p.2, p.31): itsmetamike/reshoot-4d 0.1.1 chains GVHMR (SMPL-X pose) -> 4DAnyone Turbo (24 generated views)
# -> OpsiClear's FreeTimeGS trainer, seeded from the SMPL-X body. Only that Capture path runs here, the same stages the node runs, without ComfyUI: the camera editor, Retake and the
# Photoreal Pass (ReDirector, LTX 2.3) are the reshoot half of the pack and are not built. AGPL-3.0 code. One card, 24 GB: a 3090 Ti is the card it was tested on (30 minutes a shot).
# Four environments, as the pack keeps them: 4DAnyone upstream (3.11, torch 2.8), the OpsiClear fork's generation environment (3.11, torch 2.8, the entry point here), its trainer (3.12, torch 2.10).
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates ffmpeg build-essential ninja-build cmake libgl1 libegl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8 CUDA_HOME=/usr/local/cuda UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_COMPILE_BYTECODE=1 TORCH_HOME=/opt/torchhub TORCH_EXTENSIONS_DIR=/opt/torch_ext PYTHONDONTWRITEBYTECODE=1

# The reshoot pack at 0.1.1 (2026-11-03): the upstream adapter and the three patches it applies to the checkouts below.
WORKDIR /opt/rs/pack
RUN git init . && git remote add origin https://github.com/itsmetamike/reshoot-4d.git && git fetch --depth 1 origin 2b415960c552d270057e53abb7ace593edcbbebf && git checkout --detach FETCH_HEAD && rm -rf .git

# The OpsiClear fork at the commit the pack pins (and the fourd engine uses), with its FreeTimeGsVanilla trainer; the pack's training-override hook is applied.
WORKDIR /opt/rs/repo
RUN git init . && git remote add origin https://github.com/OpsiClear-4DGS/sam3dbx4danyone.git && git fetch --depth 1 origin 1356955f5c1c3ecf1ab636af52048d4e312c1069 && git checkout --detach FETCH_HEAD \
 && git submodule update --init --depth 1 third_party/FreeTimeGsVanilla \
 && test "$(git -C third_party/FreeTimeGsVanilla rev-parse HEAD)" = 42e2f9b974ff4b6841e97a1e388aac7f73f52a01 \
 && git apply /opt/rs/pack/patches/train_worker_overrides.patch
RUN uv sync --locked --no-install-project
# The trainer (Python 3.12, torch 2.10): its lock takes torch built for CUDA 13.2, so that toolkit sits beside the 12.8 one, as in the fourd engine.
RUN apt-get update && apt-get install -y --no-install-recommends cuda-toolkit-13-2 && rm -rf /var/lib/apt/lists/*
RUN NVCC_APPEND_FLAGS=-std=c++20 CXXFLAGS=-std=c++20 CUDA_HOME=/usr/local/cuda-13.2 PATH=/usr/local/cuda-13.2/bin:$PATH uv sync --locked --no-install-project --python 3.12 --project third_party/FreeTimeGsVanilla
RUN third_party/FreeTimeGsVanilla/.venv/bin/python -c "from gsplat.cuda._backend import _C; assert _C is not None" \
 && third_party/FreeTimeGsVanilla/.venv/bin/python -c "from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as L; L(net_type='alex', normalize=True)"

# 4DAnyone upstream at the commit the pack pins, with GVHMR (its submodule) at 6ec3ca39; torch first, from the CUDA 12.8 index, then upstream's own requirements.
WORKDIR /opt/rs/upstream
RUN git init . && git remote add origin https://github.com/ant-research/4DAnyone.git && git fetch --depth 1 origin 6dcf626d74bd95c42792f86b1d55e3841075c10c && git checkout --detach FETCH_HEAD \
 && git init third_party/GVHMR && git -C third_party/GVHMR remote add origin https://github.com/zju3dv/GVHMR.git && git -C third_party/GVHMR fetch --depth 1 origin 6ec3ca39336c50492c0fae65fba2fb831fc7d866 && git -C third_party/GVHMR checkout --detach FETCH_HEAD \
 && git apply /opt/rs/pack/patches/upstream_subject_pick.patch
RUN uv venv --python 3.11 .venv \
 && uv pip install --python .venv/bin/python torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 \
 && uv pip install --python .venv/bin/python -r requirements.txt \
 && rm -rf /tmp/uv-cache && chmod -R a+rX /opt

COPY common/engine_job.py reshoot4d/run.py reshoot4d/train_cli.py /engine/
# git runs as uid 1000 on root-owned folders.
ENV PYTHONPATH=/engine GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=*
ENTRYPOINT ["/opt/rs/repo/.venv/bin/python", "/engine/run.py"]
