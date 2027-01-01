# Alchemy3D (research step 7, Edit): libd1/Alchemy3D at its newest commit, on the stack it was built for (torch 2.6.0 + cu124, flash-attn 2.7.3),
# with its TRELLIS.2 parts (CuMesh, FlexGEMM, o-voxel, nvdiffrast, nvdiffrec) and Blender 4.3.2, which it runs to dump a source asset's PBR.
# Python 3.11, not the 3.10 of its setup.sh: the Instruct variant loads Qwen3.5 (Qwen3_5ForConditionalGeneration), which only transformers 5 has.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates build-essential ninja-build cmake xz-utils libjpeg-dev zlib1g-dev \
    libgl1 libegl1 libglib2.0-0 libgomp1 libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6 libxkbcommon0 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8 CUDA_HOME=/usr/local/cuda UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy
RUN uv venv --python 3.11 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:${PATH}"

# setup.sh --new-env, then --basic (gradio and tensorboard are its UI and training extras, not imported by the pipelines)
RUN uv pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 \
    && uv pip install setuptools wheel packaging psutil numpy \
    && uv pip install imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh "transformers==5.5.0" pandas lpips zstandard modelscope einops scikit-learn scipy matplotlib kornia timm safetensors \
    && uv pip install "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"

# --flash-attn: the published wheel for this torch (a source build would take hours)
RUN uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3%2Bcu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"

# --nvdiffrast (v0.4.0), --nvdiffrec (renderutils), --cumesh, --flexgemm, --o-voxel (from microsoft/TRELLIS.2): each at the newest commit
RUN git clone https://github.com/NVlabs/nvdiffrast.git /opt/ext/nvdiffrast && git -C /opt/ext/nvdiffrast checkout 253ac4fcea7de5f396371124af597e6cc957bfae \
    && git clone https://github.com/JeffreyXiang/nvdiffrec.git /opt/ext/nvdiffrec && git -C /opt/ext/nvdiffrec checkout b296927cc7fd01c2ac1087c8065c4d7248f72da4 \
    && git clone https://github.com/JeffreyXiang/CuMesh.git /opt/ext/CuMesh && git -C /opt/ext/CuMesh checkout 12289e1062f0603f2f0d0771b02e1395d247f26f && git -C /opt/ext/CuMesh submodule update --init --recursive \
    && git clone https://github.com/JeffreyXiang/FlexGEMM.git /opt/ext/FlexGEMM && git -C /opt/ext/FlexGEMM checkout 6dd94a859c26ee8246888502eada3dd8ad85532e && git -C /opt/ext/FlexGEMM submodule update --init --recursive \
    && git clone https://github.com/microsoft/TRELLIS.2.git /opt/ext/TRELLIS.2 && git -C /opt/ext/TRELLIS.2 checkout 75fbf0183001ed9876c8dbb35de6b68552ee08bd && git -C /opt/ext/TRELLIS.2 submodule update --init --recursive -- o-voxel
# o-voxel names CuMesh and FlexGEMM by git URL, and they are installed from the pinned clones just above
RUN uv pip install --no-build-isolation /opt/ext/nvdiffrast /opt/ext/nvdiffrec /opt/ext/CuMesh /opt/ext/FlexGEMM plyfile trimesh tqdm zstandard easydict && uv pip install --no-build-isolation --no-deps /opt/ext/TRELLIS.2/o-voxel && rm -rf /opt/ext /tmp/uv-cache

# --blender: 4.3.2 and Pillow in its own Python, as setup.sh does; BLENDER_PATH is asserted when alchemy3d is imported
ADD --checksum=sha256:4da1c956673c0485e63054e563ee69198cc8f80d8157dd7592dffc8a6a5592e6 https://download.blender.org/release/Blender4.3/blender-4.3.2-linux-x64.tar.xz /tmp/blender.tar.xz
RUN mkdir -p /opt/blender && tar --extract --xz --file /tmp/blender.tar.xz --directory /opt/blender --strip-components=1 && rm /tmp/blender.tar.xz \
    && /opt/blender/4.3/python/bin/python3.11 -m ensurepip --upgrade && /opt/blender/4.3/python/bin/python3.11 -m pip install Pillow
ENV BLENDER_PATH=/opt/blender/blender

WORKDIR /opt/alchemy3d
RUN git init . && git remote add origin https://github.com/libd1/Alchemy3D.git && git fetch --depth 1 origin 0d74142b83ea4f7a24c0c417de769a3489332a3f && git checkout --detach FETCH_HEAD && rm -rf .git
# What was built must load here: a missing build shows now, not in a job. alchemy3d itself is imported by the first job (it may ask for a card).
RUN python -c "import importlib.util, torch, flash_attn, cumesh; from transformers import DINOv3ViTModel, Qwen3_5ForConditionalGeneration; assert importlib.util.find_spec('o_voxel'); print(torch.__version__)"

# Compiled or cached at run time (nvdiffrast's plugin, triton): the image is read-only, /tmp is not.
ENV TORCH_EXTENSIONS_DIR=/tmp/torch_ext TRITON_CACHE_DIR=/tmp/triton MPLCONFIGDIR=/tmp/mpl ATTN_BACKEND=flash_attn
COPY common/engine_job.py alchemy/run.py /engine/
ENV PYTHONPATH=/engine:/opt/alchemy3d
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
