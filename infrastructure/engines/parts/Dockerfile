# Hunyuan3D-Part (research step 5): P3-SAM splits the person into parts, X-Part completes every part into a closed shape.
# Upstream wants Python 3.10, torch 2.4.0 and CUDA 12.4 wheels (XPart/requirements.txt). Newest upstream commit, 2025-12-05.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates cmake make build-essential libgl1 libegl1 libglu1-mesa libopengl0 libglib2.0-0 libgomp1 libxrender1 libsm6 libxext6 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN uv venv /opt/venv --python 3.10
RUN uv pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
# what comes later (timm asks for any torchvision) must not lift torch off the pair the PyG wheels and spconv are built for
RUN printf 'torch==2.4.0+cu124\ntorchvision==0.19.0+cu124\n' > /tmp/pins.txt
# Prebuilt wheels of the exact torch/CUDA pair (the two commented lines of XPart/requirements.txt).
RUN uv pip install \
    https://data.pyg.org/whl/torch-2.4.0%2Bcu124/torch_scatter-2.1.2%2Bpt24cu124-cp310-cp310-linux_x86_64.whl \
    https://data.pyg.org/whl/torch-2.4.0%2Bcu124/torch_cluster-1.6.3%2Bpt24cu124-cp310-cp310-linux_x86_64.whl
# XPart/requirements.txt, plus what partgen imports (diffusers, torchdiffeq, omegaconf, timm, einops, skimage, scipy, numba, trimesh).
RUN uv pip install -c /tmp/pins.txt --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match numpy==2.1.2 addict spconv-cu124==2.3.8 scikit-learn==1.5.2 fpsample==1.0.2 pymeshlab==2023.12.post3 easydict==1.13 \
    diffusers==0.32.2 huggingface_hub==0.27.1 safetensors==0.4.5 torchdiffeq==0.2.5 omegaconf==2.3.0 timm==1.0.12 einops==0.8.0 \
    scikit-image==0.24.0 scipy==1.14.1 numba==0.61.0 trimesh==4.5.3 PyYAML tqdm pillow \
    && rm -rf /tmp/uv-cache

# X-Part's Sonata config asks for flash attention: built here against this torch, for the 8.x kernels both cards run (no GPU is visible while building)
RUN uv pip install -c /tmp/pins.txt setuptools wheel packaging ninja einops==0.8.0 \
 && FLASH_ATTENTION_FORCE_BUILD=TRUE FLASH_ATTN_CUDA_ARCHS=80 MAX_JOBS=16 uv pip install --no-build-isolation --no-cache -c /tmp/pins.txt flash-attn==2.7.4.post1 \
 && python -c "import flash_attn" && rm -rf /tmp/uv-cache

WORKDIR /opt/hunyuan-part
RUN git init . && git remote add origin https://github.com/Tencent-Hunyuan/Hunyuan3D-Part.git && git fetch --depth 1 origin e96be065375438962375b55326416291342958a7 && git checkout --detach FETCH_HEAD && rm -rf .git
# P3-SAM/model.py reaches Sonata and smart_load_model through bare names ('models', 'utils') that clash with its own utils/ folder, and
# downloads the Sonata weights into /root/sonata at run time. Use the partgen package names and the file the job provides.
COPY parts/model.sed /tmp/model.sed
RUN sed -i -f /tmp/model.sed P3-SAM/model.py \
    && grep -q '^from partgen.models import sonata' P3-SAM/model.py \
    && grep -q '^from partgen.utils.misc import smart_load_model' P3-SAM/model.py \
    && grep -q "sonata.load(os.environ\['SONATA_CKPT'\])" P3-SAM/model.py \
    && ! grep -q "/root/sonata" P3-SAM/model.py

COPY common/engine_job.py parts/run.py /engine/
ENV PYTHONPATH=/engine:/opt/hunyuan-part/XPart:/opt/hunyuan-part/P3-SAM PYTHONPYCACHEPREFIX=/tmp/pycache
RUN python -c "import torch, torch_scatter, torch_cluster, spconv; assert torch.__version__ == '2.4.0+cu124', torch.__version__"
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
