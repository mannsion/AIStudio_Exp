# SUPRA-Tex texture (research step 10 A/B, for lettering and logos): Supra-3D/SUPRA-Tex cee44356, on the stack its installer insists on:
# Python 3.10, torch 2.6.0+cu124, CUDA 12.4 nvcc, NATTEN 0.17.5 wheel, CuMesh / FlexGEMM / nvdiffrast / o-voxel built from the pinned commits.
# Geometry (Pixal3D, DINOv3, NAF) and RMBG-2 are never used here: the mesh comes from the job, the picture has alpha.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv python3-dev git curl ca-certificates build-essential ninja-build libjpeg-dev libgl1 libegl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*

# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8 CUDA_HOME=/usr/local/cuda BUILD_TARGET=cuda ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa \
    VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PYTHONNOUSERSITE=1 TORCH_HOME=/opt/torchhub
RUN python3 -m venv /opt/venv

WORKDIR /opt/supratex
RUN git init . && git remote add origin https://github.com/Supra-3D/SUPRA-Tex.git && git fetch --depth 1 origin cee4435652d0f23737bd28d5704e0fae9830b411 && git checkout --detach FETCH_HEAD && rm -rf .git

# The upstream's manual install (docs/installation.md), in its order.
RUN pip install pip==25.1.1 setuptools==80.9.0 wheel==0.45.1 packaging==25.0
RUN pip install torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124
RUN pip install -r deployment/runtime/requirements-python.txt
RUN pip install --no-build-isolation --no-deps ./deployment/runtime/moge ./deployment/runtime/utils3d
RUN pip install --no-index --no-deps 'https://github.com/SHI-Labs/NATTEN/releases/download/v0.17.5/natten-0.17.5%2Btorch260cu124-cp310-cp310-linux_x86_64.whl'

# Compiled pieces (deployment/docs/DEPENDENCIES.md), each at its pinned commit with its submodules.
WORKDIR /opt/src
RUN git clone https://github.com/JeffreyXiang/CuMesh.git CuMesh && git -C CuMesh checkout ef40f3ae4612ea3ec934b4151e019dc95c5d276b && git -C CuMesh submodule update --init --recursive \
    && NVCC_APPEND_FLAGS="--extended-lambda" pip install ./CuMesh --no-build-isolation --no-deps
# FlexGEMM's setup.py copies its autotune cache into ~/.flex_gemm: it goes to /opt/flex_gemm instead (the installer's own patch, with the same check).
RUN git clone https://github.com/JeffreyXiang/FlexGEMM.git FlexGEMM && git -C FlexGEMM checkout b1965ad0ae4bc8488d13b5280afb54439ce27359 && git -C FlexGEMM submodule update --init --recursive \
    && sed -i 's#os.path.expanduser("~/.flex_gemm")#"/opt/flex_gemm"#; s#os.path.expanduser(.~/.flex_gemm/autotune_cache.json.)#"/opt/flex_gemm/autotune_cache.json"#' FlexGEMM/setup.py \
    && grep -q '"/opt/flex_gemm/autotune_cache.json"' FlexGEMM/setup.py && ! grep -q '~/.flex_gemm' FlexGEMM/setup.py \
    && pip install ./FlexGEMM --no-build-isolation --no-deps && chmod -R a+rX /opt/flex_gemm
RUN git clone https://github.com/NVlabs/nvdiffrast.git nvdiffrast && git -C nvdiffrast checkout 253ac4fcea7de5f396371124af597e6cc957bfae \
    && pip install ./nvdiffrast --no-build-isolation --no-deps
RUN git clone https://github.com/microsoft/TRELLIS.2.git TRELLIS.2 && git -C TRELLIS.2 checkout 5565d240c4a494caaf9ece7a554542b76ffa36d3 && git -C TRELLIS.2 submodule update --init --recursive \
    && NVCC_APPEND_FLAGS="--extended-lambda -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__" pip install ./TRELLIS.2/o-voxel --no-build-isolation --no-deps
WORKDIR /opt/supratex
RUN rm -rf /opt/src && python -c "import supratex, moge, utils3d, trimesh, safetensors" && chmod -R a+rX /opt/supratex /opt/venv

COPY common/engine_job.py supratex/run.py /engine/
ENV PYTHONPATH=/engine:/opt/supratex:/opt/supratex/deployment/runtime/moge:/opt/supratex/deployment/runtime/utils3d TRITON_CACHE_DIR=/tmp/triton TORCH_EXTENSIONS_DIR=/tmp/torch_extensions OMP_NUM_THREADS=4 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
