# Face (research step 12): ARKit-52 shape keys by deformation transfer, on the CPU. Pure numpy/scipy/trimesh/pygltflib, plus MediaPipe's
# Face Landmarker to read the rendered front view when the caller gives no landmarks. ICT-FaceKit (MIT, USC-ICT) is the source of the shapes.
FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates libgl1 libglib2.0-0 libegl1 libgles2 libportaudio2 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.13.1 trimesh==4.4.9 pygltflib==1.16.5 pillow==10.4.0 mediapipe==0.10.21 \
    && python -c "import numpy; assert numpy.__version__ == '1.26.4'"

# ICT-FaceKit at its newest commit (2020-12): the FaceXModel only, without the 100 identity scans.
WORKDIR /opt/ict-src
RUN git init . && git remote add origin https://github.com/USC-ICT/ICT-FaceKit.git \
    && git fetch --depth 1 origin da5f95a607f5e6b37755b38d3385d7f2853732e5 && git checkout --detach FETCH_HEAD \
    && mkdir -p /opt/ict && cp -r FaceXModel /opt/ict/FaceXModel && cp LICENSE CREDITS.md /opt/ict/ \
    && rm -f /opt/ict/FaceXModel/identity*.obj && cd / && rm -rf /opt/ict-src \
    && test -f /opt/ict/FaceXModel/generic_neutral_mesh.obj && test -f /opt/ict/FaceXModel/vertex_indices.json && test -f /opt/ict/FaceXModel/jawOpen.obj

# MediaPipe Face Landmarker (Apache-2.0), 3758596 bytes.
RUN mkdir -p /opt/mediapipe && curl -fsSL -o /opt/mediapipe/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
    && echo "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  /opt/mediapipe/face_landmarker.task" | sha256sum -c - \
    && chmod -R a+rX /opt/ict /opt/mediapipe

ENV ICT_DIR=/opt/ict/FaceXModel FACE_LANDMARKER=/opt/mediapipe/face_landmarker.task OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MPLCONFIGDIR=/tmp/mpl
COPY common/engine_job.py face/run.py face/fit.py face/ict.py face/gltfio.py face/render.py face/portrait.py face/wrap.py blender/tools/body.py /engine/
COPY face/deformation /engine/deformation
COPY face/references /engine/references
COPY face/appearance /engine/appearance
ENV PYTHONPATH=/engine
ENTRYPOINT ["python", "/engine/run.py"]
