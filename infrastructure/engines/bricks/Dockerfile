# MotionBricks (research step 13, In-between): NVlabs/motionbricks at its newest commit (2026-10-23, v0.2.0), SOMA model. The ONNX models and the
# sample clips are Git LFS files: only the SOMA ones are pulled. Python 3.12 and TensorRT 10.8 are the upstream's own pins (uv.lock).
# The TensorRT plan is built for the card on the first generation of a run (a few minutes) and cannot be baked without one.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git git-lfs curl ca-certificates libgl1 libegl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache
WORKDIR /opt/motionbricks
RUN git init . && git remote add origin https://github.com/NVlabs/motionbricks.git \
 && GIT_LFS_SKIP_SMUDGE=1 git fetch --depth 1 origin 54fc563aeaaf819a753d72cc9fdc6713989cdd43 \
 && GIT_LFS_SKIP_SMUDGE=1 git checkout --detach FETCH_HEAD \
 && git lfs install --local \
 && git lfs pull --include="motionbricks/assets/onnx/soma/*,motionbricks/assets/human/*,assets/motions/soma/**" \
 && rm -rf .git \
 && test "$(stat -c%s motionbricks/assets/onnx/soma/mmm_v6_soma_fp32.onnx)" -gt 1000000 \
 && test "$(stat -c%s motionbricks/assets/human/soma_base_skel_minimal_no_root.usd)" -gt 1000
RUN uv sync --locked --python 3.12 \
 && .venv/bin/python -c "import warp, tensorrt, pxr; from motionbricks.model.soma.engine import MotionBricksSOMAEngine; from motionbricks.io.bvh import load_bvh; from motionbricks.runtime.target_pose import TargetPoseIKCorrector" \
 && chmod -R a+rX /opt/motionbricks /opt/uv-python && rm -rf /tmp/uv-cache

COPY common/engine_job.py common/soma.py bricks/run.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/motionbricks/.venv/bin/python", "/engine/run.py"]
