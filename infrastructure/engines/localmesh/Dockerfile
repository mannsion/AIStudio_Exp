# LocalMesh Engine's photo projection (research step 10 A/B): the real pixels of the views laid on the mesh's own texels, with the cameras
# recovered from the pictures. Only projection.py is used: it is pure PyTorch (uvraster.py replaces nvdiffrast), so none of the engine's three
# CUDA extensions, TRELLIS.2 or BiRefNet are built; the pictures already carry their alpha. Four views also use Depth Anything 3 (544 MB)
# for the side azimuths, whose code and weights come from /models.
# Upstream: Quentincls/localmesh-engine 1.2.0 at its newest commit, Python 3.12 and torch 2.8.0 / cu128 as it pins.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache
RUN uv venv --python 3.12 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
# What projection.py and the Depth Anything 3 tree beside its weights import: numpy, PIL, scipy, trimesh, cv2, einops, imageio, tqdm, safetensors.
# xatlas unwraps a mesh that arrives without UVs.
RUN uv pip install numpy==2.2.6 Pillow==11.3.0 scipy==1.15.3 trimesh==4.8.3 opencv-python-headless==4.11.0.86 einops==0.8.1 imageio==2.38.1 tqdm safetensors==0.5.3 huggingface_hub==0.34.4 xatlas==0.0.11 && rm -rf /tmp/uv-cache
# CPU structure-from-motion diagnostics on retained orbit frames.
RUN uv pip install pycolmap==4.2.1 && rm -rf /tmp/uv-cache

WORKDIR /opt/localmesh
RUN git init . && git remote add origin https://github.com/Quentincls/localmesh-engine.git && git fetch --depth 1 origin 32987f5966330f70dac19182be1d92ad760a8506 && git checkout --detach FETCH_HEAD && rm -rf .git
# the package is imported by name; its __init__ is lazy, so importing projection loads only torch, numpy, PIL and uvraster
RUN test -f localmesh_engine/projection.py && test -f localmesh_engine/uvraster.py
COPY common/engine_job.py localmesh/run.py /engine/
COPY localmesh/orbit /engine/orbit
ENV PYTHONPATH=/engine:/opt/localmesh
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
