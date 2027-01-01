# Vision infrastructure

Read the repository `AGENTS.md` first. This is the service behind "Vision": where things are in every picture the app makes
or takes in. Its HTTP contract is `contracts/api.ts` (dependency-free; the app's `server/vision/` and its tests import it).
The Python implementation and the contract stay in sync; change the contract only from the main session.

## What it is

- A small Python 3.12 Starlette server (`vision/`: `app.py` HTTP, `pipeline.py` the active pipeline, `yolo.py`, `dwpose.py`,
  `convert.py`, `cpu.py`, `device.py`, `images.py`) in a `python:3.12-slim` image. Gateway route `<gateway>/vision`
  (prefix stripped); compose lives in `infrastructure/configuration/services/vision/`. No published port.
- Analyzers: `yolo-seg` / `yolo-detect` (objects, COCO 80, outlines), `yolo-pose` (people, 17 body points), `dwpose` (133
  whole-body points on each person box: face 68 points with eyes and mouth, both hands, feet). A pipeline (`PUT /pipeline`)
  lists them in order; the service runs any pipeline of these kinds. `face-id` (`face_id.py`) is separate: SCRFD 10G finds faces
  with 5 landmarks, each is aligned to the ArcFace 112 template and embedded by glintr100 (unit 512-vector, `VisionResult.faces`,
  largest first, empty unless that analyzer runs; both ONNX files are used as they are). `parts` (NudeNet v3 640m, ONNX as it is) and
  `hands` (WiLoR's hand detector, `.pt` converted like the YOLO weights) are raw YOLOv8 heads decoded in `raw.py` (best class per
  candidate, class-agnostic NMS at 0.45; NudeNet's picture padded black at its bottom and right, WiLoR's letterboxed): body parts
  (`VisionResult.parts`) and hands with the side they are (`VisionResult.handSides`), both `explicit`. End-to-end heads now and then report one thing twice:
  a detection repeating a better one's class on a box overlapping it by `DUPLICATE_IOU` (0.7) is left out (`yolo.py`).
- ONNX Runtime 1.31 on the CPU (MLAS picks AVX-512/VNNI itself). Threads = the physical cores the container may use
  (affinity and cgroup quota) or `VISION_THREADS`. CPU is the default; `VISION_GPU` asks for CUDA, which this image does not
  have yet (the status then says so and runs on the CPU). A CUDA image variant (onnxruntime-gpu) comes later.
- One analysis at a time (a worker thread behind a semaphore), a bounded queue (`VISION_QUEUE`), 503 `not_ready` / `busy`
  with `Retry-After`. One uvicorn worker: the sessions live in the process.

## Models and cache

- Weights come from Weightroom's ComfyUI view mounted read-only at `/models` (`VISION_MODELS`); a pipeline names them as
  `vision/yolo26x-seg.pt`, resolved inside that folder only. Ultralytics publishes `.pt` only: `convert.py` exports each
  once with ultralytics + CPU torch (in the image for this alone) at opset `OPSET` (20, the highest torch 2.8 writes;
  Ultralytics would ask for the newest one the onnx package knows) into
  `/cache/onnx/<stem>-<imgsz>-<sha12>-u<version>-o<opset>.onnx` with a `.json` beside it (source, sha256, imgsz, opset,
  class names, exportedAt); a new export removes older exports of the same weights and size. The copy is exported from a
  temp folder under `/cache/export`, never beside the read-only weights, under a file lock. `.onnx` weights (DWPose) are
  used as they are.
- `/cache` (host: `infrastructure/vision/data/cache`) also holds `pipeline.json`, the last accepted pipeline, prepared again
  at start. Everything else writes to `/tmp`; the root filesystem can be read-only. Runs as 1000:1000.
- Output layouts (measured on the exported yolo26x files): detect `[1,300,6]`, seg `[1,300,38]` + `[1,32,H/4,W/4]`, pose
  `[1,300,57]`; DWPose `simcc_x [N,133,576]`, `simcc_y [N,133,768]` on 288 x 384 crops. A raw (non end-to-end) export is
  refused with a sentence, except by `parts` and `hands`, which read `[1, 4 + classes (+ extra), N]`.
- Licence: Ultralytics weights and package are AGPL-3.0 (fine for this local tool; RF-DETR-Seg is the Apache path if that
  changes); DWPose weights are Apache-2.0.

## Testing

Offline, no models: the tests fake the model sessions (`device.Model` takes any callable). The main session runs them inside
the image, one at a time: `docker build -t aistudio-vision infrastructure/vision`, then
`docker run --rm aistudio-vision python -m pytest -p no:cacheprovider tests`.
The live check (real weights, GPU-free) is `GET /status`, `PUT /pipeline`, `POST /analyze` through the gateway.
