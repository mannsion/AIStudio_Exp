# Video to motion (research step 13), NVIDIA GEM-X for body and hands, used directly (NVlabs/GEM-X at its newest commit, 2026-11-02):
# Python 3.12, torch 2.10 (cu128), py-soma-x 0.3.3, transformers 5.3.0, onnxruntime for the person detector. The checkpoints and the
# SOMA-X v0.3.3 assets come from /models; the YOLOX-X HumanArt person detector is baked in. The retarget onto the Mixamo rig is numpy only.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates ffmpeg libglib2.0-0 libgomp1 libgl1 \
    && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_INDEX_STRATEGY=unsafe-best-match \
    TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WARP_CACHE_PATH=/tmp/warp
RUN uv venv --python 3.12 /opt/gem/.venv \
    && uv pip install --python /opt/gem/.venv/bin/python torch==2.10.0 --extra-index-url https://download.pytorch.org/whl/cu128 \
    && rm -rf /tmp/uv-cache

# The official install: pip install '.[video,hand]' (the Dockerfile's own default adds train); torch 2.10 stays as installed.
RUN mkdir -p /opt/gem-src && curl -fsSL -o /tmp/gem-x.tar.gz https://codeload.github.com/NVlabs/GEM-X/tar.gz/4aef1452e5df171deff4f293c08e643eb450981e \
    && echo "7f90a798247ecd57ec4c73f4f2b09f589b3ea04d4e030d367cc5fc6f6ffe04f8  /tmp/gem-x.tar.gz" | sha256sum -c - \
    && tar xzf /tmp/gem-x.tar.gz -C /opt/gem-src --strip-components=1 && rm /tmp/gem-x.tar.gz \
    && uv pip install --python /opt/gem/.venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu128 "/opt/gem-src[train,video,hand]" \
    && /opt/gem/.venv/bin/python -c "import torch, soma, gem.inference.body_video, gem.inference.postprocess; print(torch.__version__, soma.__version__)" \
    && rm -rf /tmp/uv-cache /opt/gem-src

# Person detector for Body Motion (docs/PRETRAINED_MODELS.md): the end2end.onnx member of OpenMMLab's YOLOX-X HumanArt archive.
RUN mkdir -p /opt/gemx-weights && curl -fsSL https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip -o /tmp/yolox.zip \
    && echo "1c6fccc5cd450eb563b1fe4eba13c9bdf9ea8263b6ae1cb3ada765aa4ebea2c7  /tmp/yolox.zip" | sha256sum -c - \
    && /opt/gem/.venv/bin/python -c "import zipfile, shutil; z = zipfile.ZipFile('/tmp/yolox.zip'); n = next(m for m in z.namelist() if m.endswith('/end2end.onnx')); shutil.copyfileobj(z.open(n), open('/opt/gemx-weights/yolox_humanart.onnx', 'wb'))" \
    && rm /tmp/yolox.zip && chmod -R a+rX /opt/gemx-weights /opt/gem /opt/uv-python

COPY common/engine_job.py gemx/run.py gemx/retarget.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/gem/.venv/bin/python", "/engine/run.py"]
