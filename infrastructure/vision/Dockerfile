# AIStudio vision service: a small Starlette server running YOLO26 and DWPose through ONNX Runtime. CPU build (CUDA is a later
# variant). ultralytics and a CPU torch are in the image only to convert the .pt weights to ONNX once (cached in /cache).
# The base is pinned by tag; pin its digest (docker buildx imagetools inspect python:3.12-slim) when freezing a release.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/vision
COPY requirements.txt requirements-export.txt ./
# ultralytics pulls the GUI opencv build; swap it for the headless one (no extra deps, numpy stays as pinned above).
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir -r requirements-export.txt \
 && pip uninstall -y opencv-python \
 && pip install --no-cache-dir --no-deps --force-reinstall opencv-python-headless==4.12.0.88

COPY vision/ ./vision/
COPY tests/ ./tests/

# Read-only root friendly: every write goes to /cache (converted models) or /tmp. Weights are mounted read-only at /models.
RUN mkdir -p /cache /models && chown 1000:1000 /cache
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    VISION_PORT=8792 VISION_BIND=0.0.0.0 VISION_MODELS=/models VISION_CACHE=/cache \
    YOLO_CONFIG_DIR=/cache/ultralytics MPLCONFIGDIR=/tmp/matplotlib HOME=/tmp
EXPOSE 8792
USER 1000:1000

# One worker: the model sessions and the analysis queue live in this process. `python -m vision` reads the env above.
CMD ["python", "-m", "vision"]
