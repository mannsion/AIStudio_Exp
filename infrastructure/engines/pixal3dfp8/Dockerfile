# Pixal3D multi-view in fp8 (research step 3, Bit's fast look; p.26): LocalMesh Engine 1.2.0 carries the fp8 conversions of Pixal3D's multi-view
# structure and shape models (Qtn-Cls/LocalMeshEngine, MIT, made from TencentARC/Pixal3D b0cb2e1b) and a fp8 TRELLIS.2 folder. Only its shape
# comes out here. Python 3.12 and torch 2.8.0 / cu128, as its pyproject pins them; its three CUDA extensions and natten compile against that torch.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates cmake make libjpeg-dev libgl1 libegl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz

# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=16 UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache
RUN uv venv --python 3.12 /opt/venv
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH
RUN uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
# LocalMesh Engine's own dependency list (its pyproject), plus what its docs say the extensions and BiRefNet's remote code import without saying so.
RUN uv pip install setuptools wheel ninja "transformers>=5.0,<6" "huggingface_hub>=1.0" "safetensors>=0.5" "einops>=0.8" "numpy>=2.0" "trimesh>=4.5" "Pillow>=11" \
    "opencv-python-headless>=4.10" "scipy>=1.14" "scikit-image>=0.24" "zstandard>=0.22" triton "kornia>=0.7" "timm>=1.0" "easydict>=1.13" "tqdm>=4.66" "nvidia-ml-py>=12" xatlas \
    "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8" \
 && uv pip uninstall plyfile; rm -rf /tmp/uv-cache

# The three CUDA extensions, as its INSTALL.md builds them (CuMesh and FlexGEMM from JeffreyXiang, o-voxel from TRELLIS.2), at Espalier's pins. Never `pip install cumesh`.
RUN git clone --quiet --recursive https://github.com/JeffreyXiang/CuMesh.git /opt/src/CuMesh && git -C /opt/src/CuMesh checkout --quiet 12289e1 && git -C /opt/src/CuMesh submodule update --quiet --init --recursive \
 && git clone --quiet --recursive https://github.com/JeffreyXiang/FlexGEMM.git /opt/src/FlexGEMM && git -C /opt/src/FlexGEMM checkout --quiet 6dd94a8 && git -C /opt/src/FlexGEMM submodule update --quiet --init --recursive \
 && git clone --quiet https://github.com/microsoft/TRELLIS.2.git /opt/src/TRELLIS.2 && git -C /opt/src/TRELLIS.2 checkout --quiet 75fbf0183001ed9876c8dbb35de6b68552ee08bd && git -C /opt/src/TRELLIS.2 submodule update --quiet --init --recursive
RUN uv pip install --no-build-isolation --no-cache /opt/src/CuMesh && uv pip install --no-build-isolation --no-cache /opt/src/FlexGEMM && uv pip install --no-build-isolation --no-cache --no-deps /opt/src/TRELLIS.2/o-voxel \
 && uv pip uninstall plyfile; rm -rf /opt/src /tmp/uv-cache
# natten, for the four-view path: built here against this torch, never in an isolated build
RUN NATTEN_CUDA_ARCH="8.6;8.9" NATTEN_N_WORKERS=16 uv pip install --no-build-isolation --no-cache "natten==0.21.0" && python -c "import natten; assert natten.HAS_LIBNATTEN" && python -c "import importlib.util, cumesh; assert importlib.util.find_spec('flex_gemm')" && rm -rf /tmp/uv-cache

WORKDIR /opt/localmesh
RUN git init . && git remote add origin https://github.com/Quentincls/localmesh-engine.git && git fetch --depth 1 origin 32987f5966330f70dac19182be1d92ad760a8506 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN test -f localmesh_engine/pipeline.py && test -f localmesh_engine/multivue/recette.json
# Its tile fix keeps a way back to a tiled decoder that o-voxel does not publish (not at TRELLIS.2's head either). The fix is the default and needs only what is published: the way back goes.
RUN sed -i 's/^from o_voxel.convert import tiled_flexible_dual_grid_to_mesh as _legacy_tiled_mesh$/_legacy_tiled_mesh = None/' localmesh_engine/owned_tiled_mesh.py && grep -q '^_legacy_tiled_mesh = None$' localmesh_engine/owned_tiled_mesh.py
COPY common/engine_job.py pixal3dfp8/run.py /engine/
ENV PYTHONPATH=/engine:/opt/localmesh
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
