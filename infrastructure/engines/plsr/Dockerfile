# PLSR refine (research step 4 A/B): progressive localized super-resolution of a coarse mesh, geometry + PBR, at the upstream's stack
# (LIU-Yuxin/PLSR d1a4e013, its setup.sh): Python 3.12, torch 2.9.1 + cu128, CUDA 12.8 toolkit, the pinned extensions built here.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates build-essential cmake ninja-build libjpeg-dev libgl1 libegl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8 UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache TORCH_HOME=/opt/torchhub \
    VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH CUDA_HOME=/usr/local/cuda BUILD_TARGET=cuda
RUN uv venv --python 3.12 /opt/venv

WORKDIR /opt/plsr
RUN git init . && git remote add origin https://github.com/LIU-Yuxin/PLSR.git && git fetch --depth 1 origin d1a4e01359cc10da53d224738a8c68d1136fd236 && git checkout --detach FETCH_HEAD && rm -rf .git

# setup.sh --basic --flash-attn --pytorch3d --flexgemm --diffoctreerast --nvdiffrast --cumesh --o-voxel --mapanything --nvdiffrec, in its order.
RUN uv pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
RUN uv pip install setuptools wheel ninja -r requirements.txt
# FlashAttention 2.8.3: the published wheel for torch 2.9 (a source build takes hours); the sdpa fallback stays available.
RUN uv pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
RUN uv pip install --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47'
RUN uv pip install --no-build-isolation 'git+https://github.com/JeffreyXiang/FlexGEMM.git@1d83f0f6e457ddc8d948218ee79fb68808315688'
RUN uv pip install --no-build-isolation 'git+https://github.com/JeffreyXiang/diffoctreerast.git@b09c20b84ec3aace4729e6e18a613112320eca3a'
RUN uv pip install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae'
RUN uv pip install --no-build-isolation 'git+https://github.com/JeffreyXiang/CuMesh.git@12289e1062f0603f2f0d0771b02e1395d247f26f'
RUN uv pip install --no-build-isolation --no-deps ./o-voxel
RUN uv pip install torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128 \
    && uv pip install imageio "uniception==0.1.6" 'utils3d @ git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8' 'git+https://github.com/facebookresearch/map-anything.git@f065d13383ae84a7f80f0e0104a4d12afc7c7c82'
RUN uv pip install --no-build-isolation 'git+https://github.com/JeffreyXiang/nvdiffrec.git@b296927cc7fd01c2ac1087c8065c4d7248f72da4' && rm -rf /tmp/uv-cache
# MapAnything's DINOv2 encoder comes through torch.hub, which cannot reach out at run time.
RUN python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitg14', pretrained=True)" && chmod -R a+rX /opt/torchhub
RUN python -c "import plsr, trellis2, trimesh, mapanything, pytorch3d" && test -f /opt/plsr/assets/hdri/forest.exr

COPY common/engine_job.py plsr/run.py /engine/
ENV PYTHONPATH=/engine:/opt/plsr
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
