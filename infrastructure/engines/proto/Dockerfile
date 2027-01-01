# ProtoMotions 3 physics polish (research step 13 A/B): Kimodo's SOMA clip is tracked by NVIDIA's SOMA tracking policy in Newton
# (NVIDIA Warp / MuJoCo Warp: no account, no login), and the simulated body is written back as the clip.
# ProtoMotions at its newest commit (2026-11-03). Newton stack as upstream's Dockerfile.newton: Python 3.10, torch on CUDA 12.4,
# newton 1.0.0 (the headless 'sim' extra: the viewer is never opened), warp 1.12.0, mujoco 3.5.0. Warp compiles its kernels at the
# first run: they go to WARP_CACHE_PATH, which the job sets inside /cache.
FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates cmake build-essential libgl1 libegl1 libglu1-mesa libosmesa6 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
# Git LFS is not fetched: the tracker weights (pointer files in the clone) come from /models.
WORKDIR /opt/proto
RUN git init . && git remote add origin https://github.com/NVlabs/ProtoMotions.git && git fetch --depth 1 origin b43fc6fcfebb4996eb651dda8ea8ce981c5433a6 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN uv venv --python 3.10 /opt/venv \
 && uv pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cu124 \
 && sed -E 's/^newton\[examples\]==1\.0\.0/newton[sim]==1.0.0/' requirements_newton.txt > /tmp/requirements.txt \
 && grep -q '^newton\[sim\]==1.0.0' /tmp/requirements.txt \
 && uv pip install -r /tmp/requirements.txt typer pygltflib==1.16.5 \
 && uv pip install -e . \
 && rm -rf /tmp/uv-cache /tmp/requirements.txt
# The tracker's bundle (configs and recipe) rides in the image; run.py lays the weights beside it.
RUN test -f data/pretrained_models/motion_tracker/soma-bones/resolved_configs.json && test -f protomotions/data/assets/mjcf/soma23_humanoid.xml \
 && python -c "import newton, warp, mujoco_warp, protomotions, pygltflib, typer"

COPY common/engine_job.py common/loop.py common/soma.py proto/run.py proto/rollout.py /engine/
ENV PYTHONPATH=/engine PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
