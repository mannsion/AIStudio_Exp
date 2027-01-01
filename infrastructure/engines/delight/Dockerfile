# StableDelight (Stable-X/yoso-delight-v0-4-base): one-step diffusion delighting of character views and portrait
# before UV baking so studio specular highlights and cast shadows do not bake into skin albedo.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip git ca-certificates libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python && pip3 install --upgrade pip

WORKDIR /opt/delight
RUN git init . && git remote add origin https://github.com/Stable-X/StableDelight.git \
    && git fetch --depth 1 origin 2a190bcf693dbc1899ce03299ebcfeaa464d3195 && git checkout --detach FETCH_HEAD && rm -rf .git

RUN pip3 install --extra-index-url https://download.pytorch.org/whl/cu124 torch==2.5.1+cu124 torchvision==0.20.1+cu124 \
    && pip3 install "diffusers>=0.28.0,<0.33.0" "transformers>=4.40.0,<4.50.0" accelerate safetensors einops Pillow numpy scipy \
    && python3 -c "import torch, diffusers, transformers; from stabledelight.system.pipeline_yoso_delight import YosoDelightPipeline"

COPY common/engine_job.py delight/run.py /engine/
ENV PYTHONPATH=/engine:/opt/delight
ENTRYPOINT ["python3", "/engine/run.py"]
