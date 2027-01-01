# Rig (research step 11): Make-It-Animatable v2 places the 52 Mixamo joints, SkinTokens (pure-Python NoBlender build of VAST-AI's 273b691d) skins the mesh
# against that armature (--use_skeleton), Blender 5.2.3 renders the ten extreme poses in Cycles on the card.
# The two Python stacks conflict (torch 2.8 + numpy 1.26 + bpy 4.3 against torch 2.7), so each has its own uv venv and runs as a subprocess.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates xz-utils libgl1 libegl1 libglib2.0-0 libgomp1 libx11-6 libxext6 libxi6 libxxf86vm1 \
    libxfixes3 libxrender1 libsm6 libice6 libxkbcommon0 libgfortran5 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache

# Blender for the pose sheet (Cycles, CUDA/OptiX on the card)
ADD --checksum=sha256:78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec https://download.blender.org/release/Blender5.2/blender-5.2.3-linux-x64.tar.xz /tmp/blender.tar.xz
RUN mkdir -p /opt/blender && tar --extract --xz --file /tmp/blender.tar.xz --directory /opt/blender --strip-components=1 && rm /tmp/blender.tar.xz
ENV PATH="/opt/blender:${PATH}"

# SkinTokens: ComfyUI-SkinTokens-NoBlender 1.0.0 (pure-Python glb I/O, vendors VAST-AI/SkinTokens 273b691d). Upstream's own requirements: torch 2.7.0 cu128.
RUN uv venv --python 3.11 /opt/venv-skin \
 && uv pip install --python /opt/venv-skin/bin/python torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128 \
 && uv pip install --python /opt/venv-skin/bin/python "transformers>=4.57.0" "diffusers>=0.35.0" einops omegaconf lightning python-box addict huggingface_hub "numpy>=1.26.0" scipy trimesh pygltflib pillow \
 && rm -rf /tmp/uv-cache
WORKDIR /opt/skintokens
RUN git init . && git remote add origin https://github.com/stevelittlefish/ComfyUI-SkinTokens-NoBlender.git && git fetch --depth 1 origin 0f7cb09af87001333aa1127eb1df4a4b154487e7 \
 && git checkout --detach FETCH_HEAD && rm -rf .git

# Make-It-Animatable v2 branch (bbd8b158) with its Hunyuan3D-2.1 ShapeVAE fork; the auto-rig-pro and 3DGS submodules only serve its Blender export step, which is not used.
WORKDIR /opt/mia
RUN git init . && git remote add origin https://github.com/jasongzy/Make-It-Animatable.git && git fetch --depth 1 origin bbd8b158d88879c310ad130f9b25056935d221e9 \
 && git checkout --detach FETCH_HEAD && rm -rf .git
WORKDIR /opt/mia/util/Hunyuan3D_21
RUN git init . && git remote add origin https://github.com/jasongzy/Hunyuan3D-2.1.git && git fetch --depth 1 origin b69119772f4d1fc923a9a355153719eed5b8ea12 \
 && git checkout --detach FETCH_HEAD && rm -rf .git assets
WORKDIR /opt/mia
# torch 2.8.0 cu129 first (the PyTorch index must not feed the rest), then the rest of its requirements.txt from PyPI; torch-cluster and pytorch3d are prebuilt wheels for cu129/cp311.
RUN uv venv --python 3.11 /opt/venv-mia \
 && uv pip install --python /opt/venv-mia/bin/python torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129 \
 && uv pip install --python /opt/venv-mia/bin/python --extra-index-url https://download.blender.org/pypi/ --index-strategy unsafe-best-match \
      einops timm PyMCubes "bpy==4.3.0" "gradio>=5.50.0" matplotlib "numpy~=1.26.4" plyfile potpourri3d shapely spaces tqdm "trimesh[easy]" "xformers==0.0.32.post2" "accelerate<1.10" \
      diffusers huggingface_hub scikit-image omegaconf "transformers==4.46.0" "pymeshlab~=2023.12.post3" opencv-contrib-python pyyaml xatlas pygltflib scipy \
      "https://data.pyg.org/whl/torch-2.8.0%2Bcu129/torch_cluster-1.6.3%2Bpt28cu129-cp311-cp311-linux_x86_64.whl" \
      "https://github.com/MiroPsota/torch_packages_builder/releases/download/pytorch3d-0.7.8%2B5043d15/pytorch3d-0.7.8%2B5043d15pt2.8.0cu129-cp311-cp311-linux_x86_64.whl" \
 && rm -rf /tmp/uv-cache
# Its Mixamo template armature (bones.fbx) is a gated dataset: the kinematic tree it gives is rebuilt from the 52 joint names instead.
COPY rig/patch_mia.py /tmp/patch_mia.py
RUN /opt/venv-skin/bin/python /tmp/patch_mia.py /opt/mia/util/dataset_mixamo.py && rm /tmp/patch_mia.py
# Its weights are read from output/best/v2 beside the code: the model view is the place they live.
RUN mkdir -p /opt/mia/output/best && ln -s /models/people/hf/jasongzy--Make-It-Animatable/output/best/v2 /opt/mia/output/best/v2

COPY common/engine_job.py common/cycles_device.py common/soma.py common/gltf_import.py common/shoulder_recipe.py rig/run.py rig/rest_pose.py rig/breasts.py rig/mia_stage.py rig/skin_stage.py rig/poses.py /engine/
COPY rig/authored_skin /engine/authored_skin
ENV PYTHONPATH=/engine MPLCONFIGDIR=/tmp/mpl XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 GRADIO_ANALYTICS_ENABLED=False
ENTRYPOINT ["/opt/venv-skin/bin/python", "/engine/run.py"]
