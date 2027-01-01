# TRELLIS.2 GGUF (research step 3, Bit's fast look; p.26): localai-org/trellis2cpp, a C++/ggml port of the TRELLIS.2-4B image-to-3D pipeline with the
# LocalAI-io f16 GGUFs. No PyTorch. Built here as the shared library its Go demo server loads (libtrellis2.so, CUDA through ggml) and driven from Python
# through its flat C ABI (trellis2_capi.h, ABI 11). Shape only: the PBR texture models are not loaded. CGAL print remeshing and the examples are off.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS build

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates cmake ninja-build build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /src
# trellis2.cpp at its newest commit (2026-07-27), with its ggml submodule (PABannier/ggml) at the commit it pins
RUN git init . && git remote add origin https://github.com/localai-org/trellis2cpp.git && git fetch --depth 1 origin 2f3e6e26edbbaaf8ce93d092f16f46968a366a6a && git checkout --detach FETCH_HEAD \
 && git init ggml && git -C ggml remote add origin https://github.com/PABannier/ggml.git && git -C ggml fetch --depth 1 origin 331b9cba52b23d895bc4ad218c007eb5e667540f && git -C ggml checkout --detach FETCH_HEAD
# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
RUN cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="86;89" -DTRELLIS2_BUILD_EXAMPLES=OFF -DTRELLIS2_BUILD_TESTS=OFF -DTRELLIS2_CGAL=OFF \
 && cmake --build build --target trellis2 -j 16 \
 && mkdir -p /opt/trellis2/lib && find build -name '*.so*' -exec cp -a {} /opt/trellis2/lib/ \; && test -f /opt/trellis2/lib/libtrellis2.so

FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04
RUN apt-get update && apt-get install -y --allow-change-held-packages --no-install-recommends curl ca-certificates libgomp1 libcublas-12-8 && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83 https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz /tmp/uv.tar.gz
RUN tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tar.gz
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/tmp/uv-cache
RUN uv venv --python 3.12 /opt/venv && uv pip install --python /opt/venv/bin/python numpy==2.2.6 Pillow==11.3.0 trimesh==4.8.3 && rm -rf /tmp/uv-cache
COPY --from=build /opt/trellis2/lib /opt/trellis2/lib
COPY common/engine_job.py trellisgguf/run.py /engine/
ENV PYTHONPATH=/engine LD_LIBRARY_PATH=/opt/trellis2/lib
ENTRYPOINT ["/opt/venv/bin/python", "/engine/run.py"]
