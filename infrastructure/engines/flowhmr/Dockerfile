# Video to motion (research step 13), FlowHMR for the body: flowhmr/flowhmr at its newest commit (2026-11-02), with its own
# environment (Python 3.10, torch 2.5.1+cu118), YOLOX, SAM 3D Body and VGGT-Omega as pinned submodules, and the bundled RGBMocap
# contact cleanup (KimodoMotionCorrection, built with cmake). The retarget onto the Mixamo rig is numpy only (retarget.py).
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates cmake make g++ libeigen3-dev ffmpeg libgl1 libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_INDEX_STRATEGY=unsafe-best-match TORCH_HOME=/opt/torchhub \
    TORCH_CUDA_ARCH_LIST="8.6;8.9" PYTHONPYCACHEPREFIX=/tmp/pycache PYTHONUNBUFFERED=1
WORKDIR /opt/flowhmr
RUN git init . && git remote add origin https://github.com/flowhmr/flowhmr.git \
    && git fetch --depth 1 origin 87ebb483ce9da32be72c67971bc8fd76f27251f3 && git checkout --detach FETCH_HEAD \
    && git submodule update --init --depth 1 third_party/YOLOX third_party/vggt-omega third_party/sam-3d-body \
    && rm -rf .git third_party/*/.git
RUN test -f third_party/sam-3d-body/sam_3d_body/__init__.py && test -d third_party/vggt-omega/vggt_omega && test -f third_party/YOLOX/setup.py

# docs/install.md section 2: the V2M environment (requirements pin torch 2.5.1+cu118 from the cu118 index)
RUN uv venv --python 3.10 .venv \
    && uv pip install --python .venv/bin/python wheel setuptools ninja \
    && uv pip install --python .venv/bin/python -r requirements.txt -r tools/web/requirements.txt \
    && uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e third_party/YOLOX \
    && rm -rf /tmp/uv-cache

# docs/install.md "Optional post-processing": the contact planning and anatomical IK, with the system Eigen (offline build)
RUN uv pip install --python .venv/bin/python pybind11==2.11.1 \
    && CMAKE_ARGS="-DEigen3_DIR=/usr/share/eigen3/cmake" uv pip install --python .venv/bin/python --no-build-isolation --no-deps ./third_party/KimodoMotionCorrection \
    && uv pip install --python .venv/bin/python --no-build-isolation --no-deps ./third_party/RGBMocapCorrection \
    && .venv/bin/python -c "from rgbmocap_correction.correction import backend; assert backend().rgb_mocap_anatomical_version == 1" \
    && rm -rf /tmp/uv-cache

# SAM 3D Body builds its DINOv3 backbone through torch.hub (code only, pretrained=False): bake the repository where hub looks offline.
RUN mkdir -p /opt/torchhub/hub && curl -fsSL -o /tmp/dinov3.tar.gz https://codeload.github.com/facebookresearch/dinov3/tar.gz/6876159a11b4df116f30f667f8c9888617df0751 \
    && echo "94da41da596633a73619078bb3bbde64ff3be95c55e8658638fa57c542cc4fe7  /tmp/dinov3.tar.gz" | sha256sum -c - \
    && tar xzf /tmp/dinov3.tar.gz -C /opt/torchhub/hub && rm /tmp/dinov3.tar.gz \
    && mv /opt/torchhub/hub/dinov3-6876159a11b4df116f30f667f8c9888617df0751 /opt/torchhub/hub/facebookresearch_dinov3_main \
    && echo facebookresearch_dinov3 > /opt/torchhub/hub/trusted_list \
    && .venv/bin/python -c "import torch; m = torch.hub.load('facebookresearch/dinov3', 'dinov3_vith16plus', source='github', pretrained=False, trust_repo=True); print(m.embed_dim)" \
    && chmod -R a+rX /opt/torchhub

# Small weights the upstream reads from ckpts/ and assets/: YOLOX-L (release 0.1.1rc0) and the public SMPL joint regressor (GVHMR).
ADD --checksum=sha256:1e6b7fa6240375370b2a8a8eab9066b3cdd43fd1d0bfa8d2027fd3a51def2917 https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth /opt/flowhmr-assets/yolox_l.pth
ADD --checksum=sha256:70e3213bd30fe8d8ce37b54675282745e406f915a51511a003aeff99b6da04cf https://raw.githubusercontent.com/zju3dv/GVHMR/cb702cd2184ba2c51e041beade6b5625432738d3/hmr4d/utils/body_model/smpl_neutral_J_regressor.pt /opt/flowhmr-assets/smpl_neutral_J_regressor.pt
# The image's FFmpeg is Ubuntu 22.04's 4.4, which has no -fps_mode (5.1 and later): upstream's constant-rate re-encode is given the
# option 4.4 knows for the same thing. The build fails if upstream's line moves, so this never goes stale silently.
RUN grep -q '"-fps_mode", "cfr"' /opt/flowhmr/flowhmr/utils/runtime_video_processing.py \
 && sed -i 's/"-fps_mode", "cfr"/"-vsync", "cfr"/' /opt/flowhmr/flowhmr/utils/runtime_video_processing.py
RUN chmod -R a+rX /opt/flowhmr-assets /opt/flowhmr /opt/uv-python

COPY common/engine_job.py flowhmr/run.py flowhmr/retarget.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/flowhmr/.venv/bin/python", "/engine/run.py"]
