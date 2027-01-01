# ComfyUI as a one-shot engine: the research's ComfyUI steps run here (p.25): BiRefNet cut-outs, UltraTex (visualbruno) with the stock
# loaders, LODTailor, Bake Forger, the GPU unwrap, PBRify through the core upscale nodes, Mesh-Quad-Reconstruct, CuMesh-Decimate, FastMerge. Blender 5.2 is here because LODTailor and Bake
# Forger run in it. The container starts ComfyUI, runs one workflow, and exits, which frees the card completely.
# CuMesh, visualbruno's fork (Mesh-Quad-Reconstruct needs its reconstruct_mesh_dc_quad), built into a wheel against this torch: the runtime image has no nvcc.
# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel@sha256:4e76657a91117d4373f0a4ba514fb55cbac4c846539aae8f36ed6800254c9a46 AS cumesh
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential ninja-build && rm -rf /var/lib/apt/lists/*
ENV TORCH_CUDA_ARCH_LIST="8.6;8.9" FORCE_CUDA=1 MAX_JOBS=8
RUN git init /opt/CuMesh && cd /opt/CuMesh && git remote add origin https://github.com/visualbruno/CuMesh.git && git fetch --depth 1 origin d10e54c30ddd03d11472c1431693f985501c7966 && git checkout --detach FETCH_HEAD && rm -rf .git
# setup.py puts third_party/cubvh/third_party/eigen on the include path, a submodule the repo does not carry; the repo's own Eigen/ holds the same headers
RUN mkdir -p /opt/CuMesh/third_party/cubvh/third_party && ln -s ../../.. /opt/CuMesh/third_party/cubvh/third_party/eigen && test -f /opt/CuMesh/third_party/cubvh/third_party/eigen/Eigen/Dense
RUN python -m pip install --no-cache-dir --break-system-packages setuptools wheel tqdm && python -m pip wheel --no-build-isolation --no-deps --wheel-dir /wheels /opt/CuMesh

FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44

RUN apt-get update && apt-get install -y --no-install-recommends git curl xz-utils ca-certificates python3-venv libgl1 libegl1 libglib2.0-0 libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libsm6 libxkbcommon0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip uninstall --break-system-packages -y spin && python -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:/opt/blender:${PATH}"

ADD --checksum=sha256:78486c018b4443efe5e75ab54c290ed8c15abafd249b862c2c9ce2530a918eec https://download.blender.org/release/Blender5.2/blender-5.2.3-linux-x64.tar.xz /tmp/blender.tar.xz
RUN mkdir -p /opt/blender && tar --extract --xz --file /tmp/blender.tar.xz --directory /opt/blender --strip-components=1 && rm /tmp/blender.tar.xz

WORKDIR /opt/comfyui
RUN git init . && git remote add origin https://github.com/comfyanonymous/ComfyUI.git && git fetch --depth 1 origin 72bcda7696471e5b673c52dabb216650e7c5b71a && git checkout --detach FETCH_HEAD && rm -rf .git
COPY comfy/constraints.txt /tmp/comfyui-constraints.txt
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r requirements.txt && python -m pip check

# visualbruno's UltraTex: its GL bake runs on EGL here, since a container has no display.
RUN git init custom_nodes/ComfyUI-UltraTex && cd custom_nodes/ComfyUI-UltraTex && git remote add origin https://github.com/visualbruno/ComfyUI-UltraTex.git && git fetch --depth 1 origin 1f2392308e7d08374cb1c3844afe7e3ee2fadbe0 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN cd custom_nodes/ComfyUI-UltraTex && grep -rl "create_standalone_context(require=330)" . | xargs -r sed -i "s/create_standalone_context(require=330)/create_standalone_context(require=330, backend='egl', libgl='libGL.so.1', libegl='libEGL.so.1')/" && grep -rq "backend='egl'" . && python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt -r requirements.txt triton && python -m pip check
RUN git init custom_nodes/LODTailor && cd custom_nodes/LODTailor && git remote add origin https://github.com/Mstafa-awad/LODTailor-The-Mesh-Trimmer-ComfyuiNode.git && git fetch --depth 1 origin 3d25b7d4aa382fa5dac210eb5d8d0eadc4a4f183 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN git init custom_nodes/BakeForger && cd custom_nodes/BakeForger && git remote add origin https://github.com/Mstafa-awad/LODTailor-Bake-Forger.git && git fetch --depth 1 origin f13589c22558e3ca49dfa87dce709233eb3cc86b && git checkout --detach FETCH_HEAD && rm -rf .git
# city96's ComfyUI-GGUF at its newest commit (2026-01-12): UnetLoaderGGUF for UltraTex's fast look on the Klein Q4_0 GGUF.
RUN git init custom_nodes/ComfyUI-GGUF && cd custom_nodes/ComfyUI-GGUF && git remote add origin https://github.com/city96/ComfyUI-GGUF.git && git fetch --depth 1 origin 6ea2651e7df66d7585f6ffee804b20e92fb38b8a && git checkout --detach FETCH_HEAD && rm -rf .git && python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt "gguf>=0.13.0" && python -m pip check
# Mstafa-awad's mesh nodes: Mesh-Quad-Reconstruct and CuMesh-Decimate (both need the cumesh wheel built above; pymeshlab is Quad's fallback floater filter).
COPY --from=cumesh /wheels /tmp/wheels
RUN python -m pip install --no-cache-dir --no-deps /tmp/wheels/cumesh-*.whl && rm -rf /tmp/wheels && python -c "import cumesh; assert cumesh.remeshing.reconstruct_mesh_dc_quad and cumesh.CuMesh"
RUN git init custom_nodes/QuadReconstruct && cd custom_nodes/QuadReconstruct && git remote add origin https://github.com/Mstafa-awad/ComfyUI-Mesh-Quad-Reconstruct.git && git fetch --depth 1 origin 74048b3415537e26cc72b46b082a010cd0e357ce && git checkout --detach FETCH_HEAD && rm -rf .git
RUN git init custom_nodes/CuMeshDecimate && cd custom_nodes/CuMeshDecimate && git remote add origin https://github.com/Mstafa-awad/ComfyUI-CuMesh-Decimate.git && git fetch --depth 1 origin c4edeb96bf637239cecb731d2869469a3025d742 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt "pymeshlab>=2023.12" && python -m pip check
# WTiVo FastMergeByDistance: its native weld is plain C++17 with OpenMP, built here on Linux; its loader only looks for the Windows names, so the Linux name is added to it.
RUN git init custom_nodes/FastMerge && cd custom_nodes/FastMerge && git remote add origin https://github.com/Mstafa-awad/WTiVo-FastMergeByDistance.git && git fetch --depth 1 origin 5392949165ceed1e74448b1949d6e0dc9b34dd92 && git checkout --detach FETCH_HEAD && rm -rf .git
RUN apt-get update && apt-get install -y --no-install-recommends cmake make g++ && cd custom_nodes/FastMerge && cmake -S cpp -B /tmp/fastmerge -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/fastmerge && cp /tmp/fastmerge/libwtivo_fast_weld_mt.so native/ && sed -i 's/^    "wtivo_fast_weld_mt.dll",/    "libwtivo_fast_weld_mt.so",\n    "wtivo_fast_weld_mt.dll",/' native.py && grep -q '"libwtivo_fast_weld_mt.so"' native.py && apt-get purge -y --auto-remove cmake make g++ && rm -rf /var/lib/apt/lists/* /tmp/fastmerge
RUN python -m pip install --no-cache-dir -c /tmp/comfyui-constraints.txt aiohttp pillow && python -m pip check

COPY comfy/aistudio_nodes /opt/comfyui/custom_nodes/AIStudioNodes
COPY comfy/skin /engine/skin
COPY common/engine_job.py common/view_cameras.py common/paint_mesh.py common/surface_detail.py comfy/run.py comfy/bake_ao.py blender/tools/body.py /engine/
COPY comfy/workflows /engine/workflows
ENV PYTHONPATH=/engine
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
