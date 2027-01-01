# Step 8, Game tier: LATO.2 (up to 5000 vertices) through sakalond's runner, which carries portable stand-ins for o_voxel, torch_scatter and
# flash-attn, so nothing here compiles. Environment as that node's installer builds it: Python 3.12, torch 2.8.0 cu128, spconv-cu126 2.3.8.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgl1 libegl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache
RUN uv venv --python 3.12 /opt/lato2-env \
 && uv pip install --python /opt/lato2-env/bin/python torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 \
 && uv pip install --python /opt/lato2-env/bin/python "numpy<2.3" scipy trimesh pillow tqdm psutil easydict huggingface_hub safetensors spconv-cu126==2.3.8 \
 && uv pip install --python /opt/lato2-env/bin/python xformers==0.0.32.post2 --no-deps \
 && rm -rf /tmp/uv-cache && chmod -R a+rX /opt/uv-python /opt/lato2-env

# LATO.2's code (the commit sakalond tested) and the runner and stand-ins of ComfyUI-LATO2 (its newest commit).
WORKDIR /opt/lato2
RUN mkdir LATO.2 node && cd LATO.2 && git init -q . && git remote add origin https://github.com/LoHhhha/LATO.2.git \
 && git fetch -q --depth 1 origin fbb1f5a5755e6db8700cf6922fd506830b7cdccd && git checkout -q FETCH_HEAD && rm -rf .git
RUN cd node && git init -q . && git remote add origin https://github.com/sakalond/ComfyUI-LATO2.git \
 && git fetch -q --depth 1 origin b9056ca27e6dbdfe546de4700f98afe8c1e7bcf5 && git checkout -q FETCH_HEAD && rm -rf .git

# DINOv2 comes through torch.hub, which cannot reach out at run time: its code and weights are laid in the hub folder LATO.2 reads.
RUN /opt/lato2-env/bin/python -c "import torch; torch.hub.set_dir('/opt/dinov2'); torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg', pretrained=True)" \
 && ls /opt/dinov2/facebookresearch_dinov2_main/hubconf.py && chmod -R a+rX /opt/dinov2 /opt/lato2

COPY common/engine_job.py lato/run.py /engine/
ENV PYTHONPATH=/engine PYTHONUNBUFFERED=1 PYTHONPYCACHEPREFIX=/tmp/pycache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ENTRYPOINT ["/opt/lato2-env/bin/python", "/engine/run.py"]
