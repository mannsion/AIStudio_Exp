# UltraTex on Qwen-Image 2.1 (research step 10 A/B): Atlas3DSS/UltraTex (the orwelian84 port, fork of yiboz2001/UltraTex), whose scripts/skin_mesh.sh
# runs Blender G-buffer renders -> multi-view albedo -> UV bake -> textured GLB. It is not a ComfyUI node pack: it imports a ComfyUI checkout as a library
# for the Wan-family VAE (COMFY_ROOT), so ComfyUI here is the same commit as the comfy engine. Text encoding is a cached empty prompt (text_cond.safetensors),
# so Qwen3-VL-8B is not needed. Triton compiles the sparse-attention kernels at run time into the engine cache, so a compiler stays in the image.
FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44

RUN apt-get update && apt-get install -y --no-install-recommends git curl xz-utils ca-certificates python3-venv build-essential libgl1 libegl1 libglib2.0-0 libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6 libxkbcommon0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip uninstall --break-system-packages -y spin && python -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# The Blender the upstream was tested with (4.2.23 LTS), for the G-buffer render and the texture export.
ADD --checksum=sha256:bea0eb3146be13eae6225409a117b215184f41b7f79e799f97cb3abb8f6dc404 https://download.blender.org/release/Blender4.2/blender-4.2.23-linux-x64.tar.xz /tmp/blender.tar.xz
RUN mkdir -p /opt/blender && tar --extract --xz --file /tmp/blender.tar.xz --directory /opt/blender --strip-components=1 && rm /tmp/blender.tar.xz

# ComfyUI as a library (same commit as the comfy engine, which has Qwen-Image 2.1).
WORKDIR /opt/comfyui
RUN git init . && git remote add origin https://github.com/comfyanonymous/ComfyUI.git && git fetch --depth 1 origin 72bcda7696471e5b673c52dabb216650e7c5b71a && git checkout --detach FETCH_HEAD && rm -rf .git
COPY comfy/constraints.txt /tmp/comfyui-constraints.txt
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r requirements.txt \
    && python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt peft==0.19.1 einops safetensors opencv-python-headless pillow numpy trimesh \
    && python -m pip check

WORKDIR /opt/ultratex
RUN git init . && git remote add origin https://github.com/Atlas3DSS/UltraTex.git && git fetch --depth 1 origin df26dcf953d4c56563f40df4a15117b817e9c977 && git checkout --detach FETCH_HEAD && rm -rf .git

# The model-side imports must work with this stack (no card is needed to import them).
RUN cd /opt/ultratex && python -c "import sys; sys.argv=['x', '--cpu']; sys.path.insert(0,'/opt/comfyui'); import comfy.options; comfy.options.enable_args_parsing(); import comfy.sd, comfy.utils, peft, einops, cv2, trimesh, triton; from ultratex import mv; from ultratex.backbones.common import configure_sparse_attention" \
    && chmod -R a+rX /opt/ultratex /opt/comfyui /opt/blender /opt/venv

COPY common/engine_job.py ultratexqwen/run.py /engine/
ENV PYTHONPATH=/engine COMFY_ROOT=/opt/comfyui BLENDER=/opt/blender/blender
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
