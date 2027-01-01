# Pixal3D multi-view at 1536 on 24 GB, the research's shape step (p.24): over|yonder Espalier-2 at the last commit that carries
# --model pixal3d, --no-texture and --max-tokens. Later commits removed Pixal3D and moved to another pipeline.
# TRELLIS.2-4B, the research's A/B, runs from the same build, and cumesh here does the clean step's decimation.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates cmake make libjpeg-dev libgl1 libegl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=16 UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache TORCH_HOME=/opt/torchhub
WORKDIR /opt/espalier
RUN git init . && git remote add origin https://github.com/overyonder/espalier.git && git fetch --depth 1 origin b51fac8bb18f92f9f29f9aec771d0913b1b9c3c2 && git checkout --detach FETCH_HEAD
RUN ./install.sh --pixal3d && rm -rf /tmp/uv-cache
# Pixal3D's NAF upsampler comes through torch.hub, which cannot reach out at run time.
RUN .venv/bin/python -c "import torch; torch.hub.load('valeoai/NAF', 'naf', pretrained=True, device='cpu', trust_repo=True)" && chmod -R a+rX /opt/torchhub

# Pixal3D's scripts keep FlexGEMM's tuning cache beside themselves; the image is read-only to a job, and HOME lasts between jobs on a card
RUN cd /opt/espalier/src/Pixal3D && sed -i "s|os.path.join(os.path.dirname(os.path.abspath(__file__)), 'autotune_cache.json')|os.path.expanduser('~/.flex_gemm/autotune_cache.json')|" inference.py inference_mv.py && grep -q "expanduser('~/.flex_gemm/autotune_cache.json')" inference_mv.py
# a job sets how hard the shape is pushed toward its views (Pixal3D's own guidance carves faint shading into muscle)
COPY espalier/sampler_patch.py /tmp/sampler_patch.py
RUN .venv/bin/python /tmp/sampler_patch.py /opt/espalier/espalier.py && rm /tmp/sampler_patch.py
COPY common/engine_job.py common/view_cameras.py espalier/run.py espalier/orbit_cameras.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/espalier/.venv/bin/python", "/engine/run.py"]
