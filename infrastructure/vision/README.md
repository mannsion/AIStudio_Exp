# AIStudio vision

Finds objects (boxes, outlines), people (17 body points) and, per person, 133 whole-body points (face with eyes and mouth,
both hands, feet) in a picture. YOLO26 + DWPose through ONNX Runtime on the CPU. Contract: `contracts/api.ts`.

## Endpoints (behind the gateway at `/vision`)

- `GET /health` liveness · `GET /status` device, CPU, pipeline, state, queue
- `PUT /pipeline` prepare a pipeline (converts `.pt` weights to ONNX once, loads, warms up); answers 202 with the status
- `POST /analyze` the picture as the body (`image/png|jpeg|webp`) or a multipart `file`; `?analyzers=a,b&polygons=false`

## Environment

| Variable | Default | |
|---|---|---|
| `VISION_PORT` / `VISION_BIND` | 8792 / 0.0.0.0 | listen address |
| `VISION_MODELS` / `VISION_CACHE` | /models / /cache | read-only weights, writable cache |
| `VISION_THREADS` | physical cores allowed | ONNX Runtime threads |
| `VISION_GPU` | empty (CPU) | a value asks for CUDA (not in this image yet) |
| `VISION_MAX_BYTES` | 67108864 | picture upload cap (413) |
| `VISION_MAX_PIXELS` | 80000000 | decoded size cap (422) |
| `VISION_QUEUE` | 8 | pictures waiting behind the one running (503 `busy`) |

## Try it

```
curl http://127.0.0.1:3000/vision/status
curl -X PUT -H "Content-Type: application/json" --data @pipeline.json http://127.0.0.1:3000/vision/pipeline
curl -X POST -H "Content-Type: image/jpeg" --data-binary @photo.jpg "http://127.0.0.1:3000/vision/analyze?polygons=false"
```
