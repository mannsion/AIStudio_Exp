# Wan-Animate-2 (14B) as the helper that makes a clean driving video for mocap (research step 13): ComfyUI core only, no custom nodes
# (WanAnimate2ToVideo and WanAnimate2Cache are core at this commit). Same base and pin as the comfy engine.
FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates python3-venv libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip uninstall --break-system-packages -y spin && python -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /opt/comfyui
RUN git init . && git remote add origin https://github.com/comfyanonymous/ComfyUI.git && git fetch --depth 1 origin 72bcda7696471e5b673c52dabb216650e7c5b71a && git checkout --detach FETCH_HEAD && rm -rf .git
COPY comfy/constraints.txt /tmp/comfyui-constraints.txt
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r requirements.txt aiohttp pillow && python -m pip check
# the nodes this tool wires must exist at the pin
RUN grep -q 'node_id="WanAnimate2ToVideo"' comfy_extras/nodes_wan.py && grep -q 'node_id="WanAnimate2Cache"' comfy_extras/nodes_wan.py

COPY common/engine_job.py wananimate/run.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
