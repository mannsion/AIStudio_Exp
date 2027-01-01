# syntax=docker/dockerfile:1.7
# AIStudio anatomy worker: a small Starlette server running geometry ops (ray-cast passes, tet cages, weight solves…), one job at
# a time, on the CPU or, when the container is given an NVIDIA GPU, CUDA (anatomy/gpu/device.py). The bases are pinned by tag; pin
# their digests (docker buildx imagetools inspect <image>) when freezing a release. Debian bookworm's glibc 2.36 covers the
# manylinux_2_35 wheels (Open3D, pymeshlab) and pyuipc's manylinux_2_34; both stages name bookworm, because CUDA 12.8's math headers
# do not compile against the newer glibc (2.41) of the plain `python:3.12-slim` tag (sinpi/cospi exception specifications).

# nvdiffrast 0.4.0 (NVlabs, the v0.4.0 tag's commit, as ComfyUI's image builds it), anatomy/gpu/raster.py's differentiable
# rasterizer: 0.4 compiles its CUDA extension at install time, so the runtime image needs no nvcc. It is built on the runtime's own
# base (same Python and glibc) with the CUDA 12.8 toolkit that torch 2.8.0's default wheel (cu128) was built with. amd64 only;
# elsewhere the wheel folder stays empty and the GPU ops run on the CPU.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS cuda

FROM python:3.12-slim-bookworm AS nvdiffrast
ARG TARGETARCH
COPY --from=cuda /usr/local/cuda-12.8 /usr/local/cuda
# RTX 3090 Ti (8.6) and RTX 4090 (8.9); no GPU is visible while building.
ENV CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:${PATH}" TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8
ADD https://github.com/NVlabs/nvdiffrast.git#253ac4fcea7de5f396371124af597e6cc957bfae /build/nvdiffrast
RUN mkdir -p /wheels \
 && if [ "${TARGETARCH:-amd64}" = "amd64" ]; then \
      apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/* \
   && pip install --no-cache-dir torch==2.8.0 ninja setuptools wheel \
   && cd /build/nvdiffrast && pip wheel --no-cache-dir --no-build-isolation --no-deps -w /wheels .; \
    fi

FROM python:3.12-slim-bookworm

# OpenMP for the solvers; the GL/X client libraries Open3D and pymeshlab load at import (nothing is drawn on screen).
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libusb-1.0-0 libtbb12 libopengl0 libgl1 libegl1 libfontconfig1 libfreetype6 libcom-err2 libgpg-error0 libidn2-0 libp11-kit0 libglib2.0-0 libx11-6 libxext6 libxrender1 \
    libxxf86vm1 libxrandr2 libxinerama1 libxcursor1 \
 && rm -rf /var/lib/apt/lists/*

# The remeshers of the `remesh` op, pinned by checksum (x86-64 only; elsewhere the op falls back to pymeshlab): QuadWild Bi-MDF
# v0.0.2's static CLIs with the configs they read from their own folder (/opt/quadwild), and Instant Meshes' last upstream Linux
# build (2019-11-03; its X client libraries are installed above, batch mode opens no window).
ARG TARGETARCH
ADD --checksum=sha256:f27d9f2ffebf4eafca4ca0ce45b21e5c6cc6fbee70dd8573f5e6dd7cd6b7ccc1 \
    https://github.com/cgg-bern/quadwild-bimdf/releases/download/v0.0.2/linux-binaries.zip /tmp/quadwild.zip
ADD --checksum=sha256:0ca8b7126f0e4cef89b02bf2febb9ca3f9a27c893445696bfc660868eccb7c0c \
    https://instant-meshes.s3.eu-central-1.amazonaws.com/instant-meshes-linux.zip /tmp/instant-meshes.zip
RUN if [ "${TARGETARCH:-amd64}" = "amd64" ]; then \
      python -m zipfile -e /tmp/quadwild.zip /opt/quadwild \
   && python -m zipfile -e /tmp/instant-meshes.zip /opt/instant-meshes \
   && chmod -R a+rX /opt/quadwild /opt/instant-meshes \
   && chmod 0755 /opt/quadwild/quadwild /opt/quadwild/quad_from_patches "/opt/instant-meshes/Instant Meshes" \
   && ln -s /opt/quadwild/quadwild /opt/quadwild/quad_from_patches /usr/local/bin/ \
   && ln -s "/opt/instant-meshes/Instant Meshes" /usr/local/bin/instant-meshes; \
    fi \
 && rm -f /tmp/quadwild.zip /tmp/instant-meshes.zip

# AnyTop (the `anytop` op): its code at the pinned commit (MIT), read from /opt/anytop (ANYTOP_HOME); its weights and t5-base come
# from Weightroom's read-only models mount. Torch uses the default CUDA wheel on amd64 (CPU wheel elsewhere); torch_scatter
# (continuous remeshing's scatter ops) comes from PyG's index for that same torch build.
ADD https://github.com/Anytop2025/Anytop.git#e780d1575ca0121f29bb53821b309cf564156a95 /opt/anytop
RUN chmod -R a+rX /opt/anytop \
 && if [ "${TARGETARCH:-amd64}" = "amd64" ]; then \
      pip install --no-cache-dir torch==2.8.0 \
   && pip install --no-cache-dir --find-links https://data.pyg.org/whl/torch-2.8.0+cu128.html torch-scatter==2.1.2+pt28cu128; \
    else \
      pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 \
   && pip install --no-cache-dir --find-links https://data.pyg.org/whl/torch-2.8.0+cpu.html torch-scatter==2.1.2+pt28cpu; \
    fi

WORKDIR /opt/anatomy
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# nvdiffrast from the builder stage above (amd64; the folder is empty elsewhere).
COPY --from=nvdiffrast /wheels /tmp/wheels
RUN if [ "${TARGETARCH:-amd64}" = "amd64" ]; then pip install --no-cache-dir --no-deps /tmp/wheels/nvdiffrast-*.whl; fi \
 && rm -rf /tmp/wheels

# Continuous remeshing (Profactor, Palfinger 2022) at the pinned commit: no package or wheel upstream, so its two modules are
# installed as the `continuous_remeshing` package (opt.py's absolute `core.remesh` import rewritten to it) with the licence.
ADD https://github.com/Profactor/continuous-remeshing.git#2e556421a6096701519c4f106d4af1f0588e19dd /opt/continuous-remeshing
RUN site="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
 && mkdir "$site/continuous_remeshing" \
 && cp /opt/continuous-remeshing/core/remesh.py /opt/continuous-remeshing/core/opt.py /opt/continuous-remeshing/LICENSE "$site/continuous_remeshing/" \
 && touch "$site/continuous_remeshing/__init__.py" \
 && sed -i 's/^from core\.remesh import/from continuous_remeshing.remesh import/' "$site/continuous_remeshing/opt.py" \
 && grep -q '^from continuous_remeshing\.remesh import' "$site/continuous_remeshing/opt.py" \
 && ! grep -Eq '^(from|import) core' "$site/continuous_remeshing/remesh.py" "$site/continuous_remeshing/opt.py" \
 && rm -rf /opt/continuous-remeshing

# Anny's asset cache (the `body_proxy` op and the grow engine's carrier, `anatomy/grow/carrier.py`): its first model parses
# MakeHuman's assets for minutes and caches them, so it is built here, with the configuration both load, into a folder of the image
# (the root is read-only at runtime; the job reads it). Only the compact model data it loads is kept (106 MB; the intermediate
# caches are 740 MB more). It is built before the code is copied, so a code change does not parse the assets again.
RUN ANNY_CACHE_DIR=/opt/anny-cache python -c "from anny import Anny; Anny(rig='anny', topology='anny', phenotypes='all', skinning_method='lbs')" \
 && find /opt/anny-cache -type f ! -name 'build_compact_model_data_*' -delete \
 && chmod -R a+rX /opt/anny-cache

COPY anatomy/ ./anatomy/
COPY tests/ ./tests/

# The baked cache must hold the configuration the code loads: loading both must add nothing to it, or the build fails here.
RUN before="$(find /opt/anny-cache -type f | sort)" \
 && ANNY_CACHE_DIR=/opt/anny-cache python -c "from anatomy.ops import body_proxy; body_proxy.load_model(); from anatomy.grow import carrier; carrier.load()" \
 && test "$before" = "$(find /opt/anny-cache -type f | sort)"

# The grow engine's reference anatomy (`anatomy/grow/flesh_canon.py`: the plan's skeleton and routed muscles, grown once in a T
# pose, about three minutes): baked here so the first `grow_flesh` job does not grow it. The op reads /opt/flesh-canon first.
RUN python -m anatomy.grow.flesh_canon /opt/flesh-canon && chmod -R a+rX /opt/flesh-canon

# Read-only root friendly: every write goes to /data (the jobs' scratch files) or /tmp.
RUN mkdir -p /data && chown 1000:1000 /data
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ANATOMY_PORT=8767 ANATOMY_BIND=0.0.0.0 ANATOMY_DATA=/data ANATOMY_MODELS=/models ANYTOP_HOME=/opt/anytop ANNY_CACHE_DIR=/opt/anny-cache \
    MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 8767
USER 1000:1000

# One worker: the job table and the single job thread live in this process. `python -m anatomy` reads the env above.
CMD ["python", "-m", "anatomy"]
