# Hi3D v1.0 refine (research step 4): Sparc3DPipeline at 1024, on the stack its weights were verified against (Python 3.10, torch 2.5.0+cu124,
# spconv-cu120, flash-attn 2.7.4.post1, transformers 4.46.3). It is its own image because those pins conflict with the other engines' torch.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 TORCH_CUDA_ARCH_LIST="8.6;8.9" MAX_JOBS=16
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip python3-dev git ca-certificates build-essential ninja-build libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python && pip3 install --upgrade pip setuptools wheel

WORKDIR /opt/hi3d
RUN git init . && git remote add origin https://github.com/hi3d-official/Hi3Dv1.0.git && git fetch --depth 1 origin 13657ad09afaa92e350b461a1cd66399e44a59c4 && git checkout --detach FETCH_HEAD && rm -rf .git
# Every install below lands on the versions the weights were measured against.
ENV PIP_CONSTRAINT=/opt/hi3d/docker/constraints.txt
RUN pip3 install --extra-index-url https://download.pytorch.org/whl/cu124 torch==2.5.0+cu124 torchvision==0.20.0+cu124
# flash-attn has no fallback in Hi3D's transformer: the published wheel for this torch, not a source build.
RUN pip3 install packaging ninja psutil && pip3 install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" \
    && pip3 install ".[inference]" && python -c "import sparc3d, flash_attn, spconv, pyfqmr, accelerate, trimesh; from sparc3d import Sparc3DPipeline"

# the head pass finds the neck with the same measure the other engines use, and cuts the hero's plain background with scipy
RUN pip3 install scipy
COPY common/engine_job.py hi3d/run.py blender/tools/body.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["python3", "/engine/run.py"]
