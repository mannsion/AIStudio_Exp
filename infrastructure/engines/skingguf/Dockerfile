# SkinTokens GGUF (research step 11, Bit's fast look; p.26): localai-org/skin-tokens.cpp, the C++23/ggml port of SkinTokens / TokenRig, with the
# LocalAI-io F16 GGUF bundle. No PyTorch and no CUDA: its backends are the CPU and Vulkan, and the CPU build is what runs here. It makes a skeleton and
# the skin weights of a static mesh; the skin is then written onto the textured mesh and pruned with the same pure-Python code the skintokens engine uses
# (ComfyUI-SkinTokens-NoBlender: glb_io, transfer, weight_repair, relabel; none of them imports torch).
FROM ubuntu:24.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates cmake ninja-build g++ nlohmann-json3-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# skin-tokens.cpp at its newest commit (2026-10-19), with its ggml submodule at the commit it pins (the build copies it and applies the ordered patches in patches/ggml)
RUN git init . && git remote add origin https://github.com/localai-org/skin-tokens.cpp.git && git fetch --depth 1 origin 43aac7b0fe45f5cd802365e6964c13bfc5e5fb52 && git checkout --detach FETCH_HEAD \
 && git init ggml && git -C ggml remote add origin https://github.com/ggml-org/ggml.git && git -C ggml fetch --depth 1 origin 8c63e70982c95ceb862e3a1073a2c1beef75d60a && git -C ggml checkout --detach FETCH_HEAD
RUN cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release -DSKINTOKENS_ENABLE_VULKAN=OFF -DSKINTOKENS_BUILD_TESTS=OFF \
 && cmake --build build/release -j 16 && cmake --install build/release --prefix /opt/skintokens-cpp && test -x /opt/skintokens-cpp/bin/skintokens-cli

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgomp1 libstdc++6 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache
RUN uv venv --python 3.11 /opt/venv && uv pip install --python /opt/venv/bin/python "numpy>=1.26,<2.3" scipy trimesh pygltflib pillow && rm -rf /tmp/uv-cache
# ComfyUI-SkinTokens-NoBlender 1.0.0 at the commit the rig engine pins: only its torch-free modules are imported
WORKDIR /opt/skintokens
RUN git init . && git remote add origin https://github.com/stevelittlefish/ComfyUI-SkinTokens-NoBlender.git && git fetch --depth 1 origin 0f7cb09af87001333aa1127eb1df4a4b154487e7 \
 && git checkout --detach FETCH_HEAD && rm -rf .git
COPY --from=build /opt/skintokens-cpp /opt/skintokens-cpp
RUN /opt/venv/bin/python -c "import sys; sys.path.insert(0, '/opt/skintokens'); from skintokens import glb_io, transfer, weight_repair, relabel; from skintokens.vendor.rig_package.info.asset import Asset"
COPY common/engine_job.py skingguf/run.py /engine/
ENV PYTHONPATH=/engine LD_LIBRARY_PATH=/opt/skintokens-cpp/lib
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
