# MoCapAnything V2 (phongdaot/MocapAnything, MIT) at its newest commit, in PixelArtistry's installer stack: Python 3.11, torch 2.9.0 cu128, transformers 5.10.4.
# Blender 4.5 LTS (the upstream's scene is a 4.3 file and its renderer names EEVEE Next) draws the character's picture; ffmpeg is the upstream's video tool.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates xz-utils ffmpeg libgl1 libegl1 libopengl0 libglib2.0-0 libgomp1 \
    libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6 libxkbcommon0 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy
RUN uv venv --python 3.11 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN uv pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
# the installer's stack, with sentencepiece and protobuf for the T5 tokenizer
RUN uv pip install numpy==1.26.4 opencv-python==4.11.0.86 pillow matplotlib scipy scikit-image trimesh==4.9.0 roma==1.5.4 pyyaml tqdm \
    huggingface_hub hf_xet transformers==5.10.4 diffusers==0.38.0 safetensors accelerate imageio imageio-ffmpeg pygltflib sentencepiece protobuf \
  && rm -rf /tmp/uv-cache

WORKDIR /opt/mocapanything
RUN git init . && git remote add origin https://github.com/phongdaot/MocapAnything.git && git fetch --depth 1 origin c99fb22c2f6001958c73c197065322b98ca0b93b && git checkout --detach FETCH_HEAD && rm -rf .git
# PixelArtistry's low-VRAM patch: the upstream encodes 512 frames of DINOv2 in one batch
RUN sed -i 's/^    batch_size = 512$/    batch_size = int(os.environ.get("MOCAP_DINO_BATCH", "16"))/' utils/common.py && grep -q MOCAP_DINO_BATCH utils/common.py

ADD --checksum=sha256:dcdc3eca6c9825bb35a8033b689c053f3cb5a9b0cd2a61b2eac2a49436b4ad3d https://download.blender.org/release/Blender4.5/blender-4.5.9-linux-x64.tar.xz /tmp/blender.tar.xz
RUN mkdir -p /opt/blender && tar --extract --xz --file /tmp/blender.tar.xz --directory /opt/blender --strip-components=1 && rm /tmp/blender.tar.xz
RUN chmod -R a+rX /opt/mocapanything /opt/blender /opt/venv /opt/uv-python

COPY common/engine_job.py mocapany/run.py mocapany/rigio.py /engine/
WORKDIR /tmp
ENV PYTHONPATH=/engine MPLCONFIGDIR=/tmp/mpl MOCAP_DINO_BATCH=16 BLENDER_USER_RESOURCES=/tmp/blender
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
