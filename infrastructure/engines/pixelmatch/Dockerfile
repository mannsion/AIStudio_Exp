# Pixel Match (research step 10 A/B), AssetFurnace's photo_paint.py: the pictures' real pixels laid on the mesh's base colour through the
# saved Pixal3D cameras. Pure numpy, SciPy, OpenCV and Pillow: no GPU is used, the card only holds the slot. Upstream: Bingeljell/image-to-3dlab
# 0.5.7 at its newest commit, Python 3.11 and the pins of its requirements.lock.
FROM python:3.11.13-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 scipy==1.17.1 pillow==12.3.0 opencv-python-headless==4.11.0.86 trimesh==5.1.0 xatlas==0.0.11

WORKDIR /opt/assetfurnace
RUN git init . && git remote add origin https://github.com/Bingeljell/image-to-3dlab.git && git fetch --depth 1 origin 17b02e93091d16dbcd3000e57892895ecc357208 && git checkout --detach FETCH_HEAD && rm -rf .git
# importing image_to_3dlab.photo_paint and .view_align must not drag in the studio: __init__ holds only a version
RUN test "$(grep -c import image_to_3dlab/__init__.py)" = 0 && test -f image_to_3dlab/view_align.py
COPY common/engine_job.py common/paint_mesh.py common/garment.py common/garment_band.py pixelmatch/run.py /engine/
COPY pixelmatch/projection /engine/projection
ENV PYTHONPATH=/engine:/opt/assetfurnace
ENTRYPOINT ["python", "/engine/run.py"]
