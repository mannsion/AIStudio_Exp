# SMD-TRELLIS.2 (research step 3, Bit's fast look, never the output): the 4-step distilled shape student for TRELLIS.2-4B, zjwfufu/SMD-TRELLIS.2.
# The inference code lives only in the Hugging Face repository (the GitHub repo zjwfufu/SMD is training code), pinned here by its sha.
# Its own stack: Python 3.12, torch 2.7.1 cu126, flash-attn 2.7.4.post1 (published wheel), CUDA 12.8 development tools.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates build-essential ninja-build cmake libjpeg-dev zlib1g-dev libgl1 libegl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8 CUDA_HOME=/usr/local/cuda UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy
RUN uv venv --python 3.12 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH="/opt/venv/bin:${PATH}"

# The repository at its newest commit (b56718082a05d18df01dc34c2b6e88189c5d5c74): code only, the adapters come from /models.
RUN uv pip install huggingface-hub==1.32.0 --prerelease=allow \
    && python -c "from huggingface_hub import snapshot_download; snapshot_download('zjwfufu/SMD-TRELLIS.2', revision='b56718082a05d18df01dc34c2b6e88189c5d5c74', local_dir='/opt/smd', allow_patterns=['trellis2/**', '*.py', '*.txt', '*.sh', 'config.json', 'LICENSE-code', 'licenses/**', 'shape/sampling.json', 'shape/lora/adapter_config.json'])" \
    && test -f /opt/smd/inference_utils.py && test -f /opt/smd/trellis2/pipelines/trellis2_image_to_3d.py

# install.sh, step by step: torch, requirements, flash-attn (the wheel for this torch, a source build would take hours), then the five CUDA parts at their pinned commits
RUN uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126 \
    && uv pip install -r /opt/smd/requirements.txt --prerelease=allow \
    && uv pip install setuptools wheel packaging psutil filelock \
    && uv pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.7cxx11abiFALSE-cp312-cp312-linux_x86_64.whl"
RUN git clone https://github.com/NVlabs/nvdiffrast.git /opt/ext/nvdiffrast && git -C /opt/ext/nvdiffrast checkout 253ac4fcea7de5f396371124af597e6cc957bfae \
    && git clone https://github.com/JeffreyXiang/nvdiffrec.git /opt/ext/nvdiffrec && git -C /opt/ext/nvdiffrec checkout b296927cc7fd01c2ac1087c8065c4d7248f72da4 \
    && git clone https://github.com/JeffreyXiang/CuMesh.git /opt/ext/CuMesh && git -C /opt/ext/CuMesh checkout 12289e1062f0603f2f0d0771b02e1395d247f26f && git -C /opt/ext/CuMesh submodule update --init --recursive \
    && git clone https://github.com/JeffreyXiang/FlexGEMM.git /opt/ext/FlexGEMM && git -C /opt/ext/FlexGEMM checkout 6dd94a859c26ee8246888502eada3dd8ad85532e && git -C /opt/ext/FlexGEMM submodule update --init --recursive \
    && git clone https://github.com/microsoft/TRELLIS.2.git /opt/ext/TRELLIS.2 && git -C /opt/ext/TRELLIS.2 checkout 75fbf0183001ed9876c8dbb35de6b68552ee08bd && git -C /opt/ext/TRELLIS.2 submodule update --init --recursive -- o-voxel
RUN uv pip install --no-build-isolation --no-deps "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8" \
    && uv pip install --no-build-isolation --no-deps /opt/ext/nvdiffrast /opt/ext/nvdiffrec /opt/ext/CuMesh /opt/ext/FlexGEMM /opt/ext/TRELLIS.2/o-voxel \
    && rm -rf /opt/ext /tmp/uv-cache
# What was built must load here: a missing build shows now, not in a job.
RUN cd /opt/smd && python -c "import importlib.util, torch, flash_attn, cumesh, diffusers; from transformers import DINOv3ViTModel; assert all(importlib.util.find_spec(m) for m in ('o_voxel', 'flex_gemm', 'trellis2')); print(torch.__version__)"

# Compiled or cached at run time (triton, FlexGEMM's tuning): HOME and these point inside /cache when the job has it, else /tmp.
ENV MPLCONFIGDIR=/tmp/mpl PYTHONPYCACHEPREFIX=/tmp/pycache OPENCV_IO_ENABLE_OPENEXR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ATTN_BACKEND=flash_attn
COPY common/engine_job.py smd/run.py /engine/
ENV PYTHONPATH=/engine:/opt/smd
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
