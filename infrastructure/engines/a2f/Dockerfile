# Audio2Face-3D v3.0 (research step 13, Voice): NVIDIA's C++ SDK at its newest commit (MIT) with a small CLI built in its tree (cli/).
# The SDK's build dependencies come from NVIDIA's public packman servers and TensorRT 10.13 from NVIDIA's public CUDA apt repository: no login, no EULA form.
# The TensorRT engine is specific to a card and trtexec needs the card, so run.py builds network.trt on the first run on each card (about 2.5 minutes).
FROM nvidia/cuda:12.9.1-devel-ubuntu22.04

ARG TRT=10.13.3.9-1+cuda12.9
RUN apt-get update && apt-get install -y --no-install-recommends git curl wget ca-certificates xz-utils unzip build-essential python3 python3-numpy ffmpeg \
    libnvinfer10=$TRT libnvinfer-plugin10=$TRT libnvinfer-lean10=$TRT libnvinfer-vc-plugin10=$TRT libnvinfer-dispatch10=$TRT libnvonnxparsers10=$TRT \
    libnvinfer-headers-dev=$TRT libnvinfer-headers-plugin-dev=$TRT libnvinfer-dev=$TRT libnvinfer-plugin-dev=$TRT libnvinfer-lean-dev=$TRT libnvinfer-vc-plugin-dev=$TRT libnvinfer-dispatch-dev=$TRT libnvonnxparsers-dev=$TRT libnvinfer-bin=$TRT \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/a2f-sdk
RUN git init . && git remote add origin https://github.com/NVIDIA/Audio2Face-3D-SDK.git && git fetch --depth 1 origin 1ca0f02535ed774f5dbcd724a31cd486368dc783 && git checkout --detach FETCH_HEAD && rm -rf .git
COPY a2f/cli /opt/a2f-sdk/audio2face-sdk/source/samples/a2f-cli
RUN echo 'add_subdirectory(a2f-cli)' >> audio2face-sdk/source/samples/CMakeLists.txt && grep -q a2f-cli audio2face-sdk/source/samples/CMakeLists.txt
RUN ./fetch_deps.sh release
# No GPU is visible while building: the 3090 Ti (8.6) and the 4090 (8.9) are named.
RUN export PATH=/opt/a2f-sdk/_deps/build-deps/ninja:$PATH \
    && _deps/build-deps/cmake/bin/cmake -B _build/release -G Ninja -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89" -DTENSORRT_ROOT_DIR=/usr \
    && _deps/build-deps/cmake/bin/cmake --build _build/release --target a2f-cli --parallel \
    && mkdir -p /opt/a2f/bin /opt/a2f/lib \
    && cp "$(find _build/release -name a2f-cli -type f | head -1)" /opt/a2f/bin/ \
    && cp $(find _build/release -name 'libaudio2x.so*' | head -3) /opt/a2f/lib/ \
    && rm -rf _build _deps /root/.cache /tmp/*
ENV LD_LIBRARY_PATH=/opt/a2f/lib:/usr/local/cuda/lib64

COPY common/engine_job.py a2f/run.py /engine/
ENV PYTHONPATH=/engine
ENTRYPOINT ["python3", "/engine/run.py"]
