# UniMate (research step 13, words to motion on our own rig): Friedrich-M/UniMate at its newest commit, with its own Python 3.10, torch 2.5.1+cu124
# and bpy 4.0.0 (rig_preprocess bakes the canonical rig and the clip is written back into it through Blender). Nothing compiles here.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates build-essential libgl1 libegl1 libglib2.0-0 libgomp1 libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6 libxkbcommon0 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /opt/unimate
RUN git init . && git remote add origin https://github.com/Friedrich-M/UniMate.git && git fetch --depth 1 origin b78c7807df7cf4231d4e67f8d0ece29c5e11025b && git checkout --detach FETCH_HEAD && rm -rf .git

# The two git dependencies are pinned by sha (CLIP, and the Motion library with its legacy setup.py: no build isolation).
RUN sed -i 's#git+https://github.com/openai/CLIP.git#git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6#; s#git+https://github.com/inbar-2344/Motion.git#git+https://github.com/inbar-2344/Motion.git@ac236251f90e5ca37c444c53ad383fc85de6d833#' requirements.txt \
 && grep -q 'CLIP.git@d05afc43' requirements.txt && grep -q 'Motion.git@ac236251' requirements.txt
RUN uv venv --python 3.10 /opt/venv && uv pip install --python /opt/venv/bin/python "setuptools<81" wheel \
 && uv pip install --python /opt/venv/bin/python --index-strategy unsafe-best-match --no-build-isolation -r requirements.txt && rm -rf /tmp/uv-cache
# Offline checks at build time: the spaCy model the T5 conditioner loads, and every module the tools import.
RUN cd /opt/unimate && /opt/venv/bin/python -c "import spacy; spacy.load('en_core_web_sm'); import bpy, Animation, Quaternions, torch_geometric, torchdiffeq; import unimate.inference.sample, data_process.rig_preprocess.cli, data_process.mesh_animation.common"

COPY common/engine_job.py unimate/run.py unimate/drive.py /engine/
ENV PYTHONPATH=/engine:/opt/unimate PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/mpl
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
