"""Raw (not end-to-end) YOLOv8 detectors: NudeNet v3's body parts (`parts`) and WiLoR's hands with the side each one is
(`hands`). Pure numpy/cv2 around a `Model`.

Layout: `[1, 4 + classes (+ extra), N]`: each column a candidate: centre x, centre y, width, height in input pixels, then one
score per class (no objectness), then whatever else the head carries (WiLoR's hand keypoints, unused here). A candidate's class
is its best score; candidates at `conf` or over are kept best first through class-agnostic NMS at `NMS_IOU`, as NudeNet itself
decodes them. NudeNet pads the picture with black at its bottom and right to a square before resizing (`corner`); an
Ultralytics export expects the usual centred grey letterbox (`letterbox`, yolo.py)."""
import cv2
import numpy as np

from .yolo import box_dict, letterbox, r3

NMS_IOU = 0.45
# The most rows a head carries past its classes (WiLoR's 21 hand keypoints, three numbers each).
EXTRA_ROWS = 63
# NudeNet v3's classes in index order (nudenet/nudenet.py `__labels`; the 640m ONNX file also carries them as metadata).
NUDENET = ["FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED", "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED",
           "MALE_BREAST_EXPOSED", "ANUS_EXPOSED", "FEET_EXPOSED", "BELLY_COVERED", "FEET_COVERED", "ARMPITS_COVERED",
           "ARMPITS_EXPOSED", "FACE_MALE", "BELLY_EXPOSED", "MALE_GENITALIA_EXPOSED", "ANUS_COVERED", "FEMALE_BREAST_COVERED",
           "BUTTOCKS_COVERED"]
# WiLoR's hand detector (an Ultralytics YOLOv8 export): its class ids.
HAND_SIDES = {0: "left", 1: "right"}


def corner_pad(rgb: np.ndarray, size: int):
    """NudeNet's input: the picture on black, padded at its bottom and right to a square, resized to `size`; -> (input, scale)
    where `scale` takes input pixels back to picture pixels."""
    h, w = rgb.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side, 3), np.uint8)
    canvas[:h, :w] = rgb
    resized = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR) if side != size else canvas
    x = np.ascontiguousarray(resized.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return x, side / size


def raw_columns(out: np.ndarray, classes: int, what: str) -> np.ndarray:
    """The `[1, 4 + classes (+ extra), N]` output as `[N, 4 + classes]`; another layout gets a clear error."""
    a = np.asarray(out)
    # a raw head's rows are the box, the class scores and at most a hand's 21 keypoints (x, y, visibility); an end-to-end one ([1, N, 6]) has a row per detection
    if a.ndim != 3 or a.shape[0] != 1 or not 4 + classes <= a.shape[1] <= 4 + classes + EXTRA_ROWS:
        raise ValueError(f"The {what} model output has shape {list(a.shape)}, not the raw [1, 4 + {classes} classes, N] layout.")
    return a[0, :4 + classes].T


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float = NMS_IOU) -> list:
    """Indices kept by greedy non-maximum suppression, best first (boxes x1, y1, x2, y2)."""
    order = list(np.argsort(-scores, kind="stable"))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if not order:
            break
        rest = np.asarray(order)
        w = np.clip(np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]), 0, None)
        h = np.clip(np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]), 0, None)
        inter = w * h
        union = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1]) + (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]) - inter
        order = [j for j, overlap in zip(order, inter / np.maximum(union, 1e-9)) if overlap <= threshold]
    return keep


def detect_raw(model, rgb: np.ndarray, size: int, conf: float, names: dict, pad: str, what: str) -> list:
    """Detections of a raw YOLOv8 head: [{label, classId, score, box (x1, y1, x2, y2 picture pixels)}], best first."""
    h, w = rgb.shape[:2]
    if pad == "corner":
        x, scale = corner_pad(rgb, size)
        back = lambda xs, ys: (np.clip(xs * scale, 0, w), np.clip(ys * scale, 0, h))  # noqa: E731
    else:
        x, lb = letterbox(rgb, size)
        back = lb.to_original
    classes = len(names)
    columns = raw_columns(model.run(x)[0], classes, what)
    columns = columns[np.isfinite(columns).all(axis=1)]
    scores = columns[:, 4:]
    best = scores.max(axis=1) if classes else np.zeros(len(columns))
    keep = best >= conf
    columns, scores, best = columns[keep], scores[keep], best[keep]
    if not len(columns):
        return []
    cx, cy, bw, bh = columns[:, 0], columns[:, 1], columns[:, 2], columns[:, 3]
    x1, y1 = back(cx - bw / 2, cy - bh / 2)
    x2, y2 = back(cx + bw / 2, cy + bh / 2)
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    ok = (boxes[:, 2] - boxes[:, 0] > 0.5) & (boxes[:, 3] - boxes[:, 1] > 0.5)
    boxes, scores, best = boxes[ok], scores[ok], best[ok]
    out = []
    for i in nms(boxes, best):
        cls = int(np.argmax(scores[i]))
        out.append({"label": names.get(cls, str(cls)), "classId": cls, "score": float(best[i]), "box": tuple(float(v) for v in boxes[i])})
    return out


def as_result(found: list) -> list:
    """Detections as the contract's rows, best first (ids from 1)."""
    return [{"id": i, "label": d["label"], "classId": d["classId"], "score": r3(d["score"]), "box": box_dict(*d["box"])}
            for i, d in enumerate(sorted(found, key=lambda d: -d["score"]), 1)]
