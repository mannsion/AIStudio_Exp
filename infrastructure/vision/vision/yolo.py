"""YOLO26 end-to-end outputs to objects, outlines and people. Pure numpy/cv2 around a `Model`; no ONNX Runtime in here.

Layouts (measured on the exported files): detect `[1,300,6]` = x1,y1,x2,y2,conf,cls in letterboxed pixels; seg
`[1,300,6+32]` + prototypes `[1,32,H/4,W/4]`; pose `[1,300,6+17*3]` (x, y, visibility per point)."""
from dataclasses import dataclass

import cv2
import numpy as np

COCO17 = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
          "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
          "right_ankle"]
MAX_POLYGON_POINTS = 256
# End-to-end heads now and then report one thing twice: the same class on nearly the same box. The weaker one goes.
DUPLICATE_IOU = 0.7


def r1(v) -> float:
    v = float(v)
    return round(v, 1) if np.isfinite(v) else 0.0


def r3(v) -> float:
    v = float(v)
    return round(v, 3) if np.isfinite(v) else 0.0


def box_dict(x1, y1, x2, y2) -> dict:
    return {"x": r1(x1), "y": r1(y1), "width": r1(x2 - x1), "height": r1(y2 - y1)}


def keypoint(name, x, y, score) -> dict:
    return {"name": name, "x": r1(x), "y": r1(y), "score": r3(score)}


@dataclass
class Letterbox:
    """How a picture sits inside the square model input: scale, offsets, the resized size and the original size."""
    ratio: float
    left: int
    top: int
    new_w: int
    new_h: int
    size: int
    width: int
    height: int

    def to_original(self, x, y):
        """Letterboxed pixels -> picture pixels, clipped to the picture."""
        return (np.clip((np.asarray(x, np.float64) - self.left) / self.ratio, 0, self.width),
                np.clip((np.asarray(y, np.float64) - self.top) / self.ratio, 0, self.height))


def letterbox(rgb: np.ndarray, size: int):
    """RGB uint8 -> (float32 NCHW 0-1 input, Letterbox): resized to fit, centred on grey 114."""
    h, w = rgb.shape[:2]
    ratio = min(size / h, size / w)
    nw, nh = max(1, round(w * ratio)), max(1, round(h * ratio))
    img = rgb if (nw, nh) == (w, h) else cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    left, top = max(0, round((size - nw) / 2 - 0.1)), max(0, round((size - nh) / 2 - 0.1))
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = img
    x = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return x, Letterbox(ratio, left, top, nw, nh, size, w, h)


def end_to_end_rows(out: np.ndarray, columns: int, what: str) -> np.ndarray:
    """The `[1,N,columns]` end-to-end output as `[N,columns]`; a raw (non-NMS-free) export gets a clear error."""
    a = np.asarray(out)
    if a.ndim != 3 or a.shape[0] != 1 or a.shape[2] != columns:
        raise ValueError(f"The {what} model output has shape {list(a.shape)}, not the end-to-end [1, N, {columns}] layout; "
                         "export it again with the end-to-end head.")
    return a[0]


def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -60, 60)))


def decode_rows(rows: np.ndarray, lb: Letterbox, conf: float):
    """Keep rows with score >= conf, best first, with their boxes in picture pixels, each thing once. -> (rows, boxes [n,4])."""
    rows = rows[np.isfinite(rows[:, :5]).all(axis=1) & (rows[:, 4] >= conf)]
    rows = rows[np.argsort(-rows[:, 4], kind="stable")]
    x, y = lb.to_original(rows[:, [0, 2]], rows[:, [1, 3]])
    boxes = np.stack([x[:, 0], y[:, 0], x[:, 1], y[:, 1]], axis=1)
    ok = (boxes[:, 2] - boxes[:, 0] > 0.5) & (boxes[:, 3] - boxes[:, 1] > 0.5)
    return drop_duplicates(rows[ok], boxes[ok])


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Intersection over union of one x1,y1,x2,y2 box with each of `boxes`."""
    w = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = w * h
    union = (box[2] - box[0]) * (box[3] - box[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return inter / np.maximum(union, 1e-9)


def drop_duplicates(rows: np.ndarray, boxes: np.ndarray, threshold: float = DUPLICATE_IOU):
    """Rows best first: one that repeats a better row's class on a box overlapping it by `threshold` or more is left out."""
    keep: list[int] = []
    for i in range(len(rows)):
        same = [j for j in keep if rows[j, 5] == rows[i, 5]]
        if same and float(iou(boxes[i], boxes[same]).max()) >= threshold:
            continue
        keep.append(i)
    return rows[keep], boxes[keep]


def largest_polygon(mask: np.ndarray, ox: int, oy: int, limit: int = MAX_POLYGON_POINTS):
    """Largest outer contour of a 0/1 mask, simplified (0.2 % of its length, widened until it fits `limit`), offset."""
    found = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    eps = 0.002 * cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, eps, True)
    while len(approx) > limit:
        eps = max(eps * 1.5, 0.5)
        approx = cv2.approxPolyDP(c, eps, True)
    pts = approx.reshape(-1, 2)
    if len(pts) < 3:
        return None
    return [[r1(x + ox), r1(y + oy)] for x, y in pts]


def object_mask(coeffs: np.ndarray, protos: np.ndarray, raw_box, box, lb: Letterbox):
    """One object's mask: sigmoid(coeffs @ prototypes), cropped to its box in prototype space, upsampled, unpadded, and
    resized to the picture, but only over the box. -> (0/1 uint8 mask of the box region, x0, y0)."""
    n, ph, pw = protos.shape
    m = sigmoid(coeffs @ protos.reshape(n, -1)).reshape(ph, pw).astype(np.float32)
    sx, sy = pw / lb.size, ph / lb.size
    px0, px1 = max(0, int(np.floor(raw_box[0] * sx))), min(pw, int(np.ceil(raw_box[2] * sx)))
    py0, py1 = max(0, int(np.floor(raw_box[1] * sy))), min(ph, int(np.ceil(raw_box[3] * sy)))
    crop = np.zeros_like(m)
    crop[py0:py1, px0:px1] = m[py0:py1, px0:px1]
    big = cv2.resize(crop, (lb.size, lb.size), interpolation=cv2.INTER_LINEAR)
    inner = big[lb.top:lb.top + lb.new_h, lb.left:lb.left + lb.new_w]
    x0, y0 = int(np.floor(box[0])), int(np.floor(box[1]))
    x1, y1 = min(lb.width, max(x0 + 1, int(np.ceil(box[2])))), min(lb.height, max(y0 + 1, int(np.ceil(box[3]))))
    fx, fy = inner.shape[1] / lb.width, inner.shape[0] / lb.height
    sub = inner[int(np.floor(y0 * fy)):max(int(np.floor(y0 * fy)) + 1, int(np.ceil(y1 * fy))),
                int(np.floor(x0 * fx)):max(int(np.floor(x0 * fx)) + 1, int(np.ceil(x1 * fx)))]
    if sub.size == 0:
        return np.zeros((y1 - y0, x1 - x0), np.uint8), x0, y0
    return (cv2.resize(sub, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8), x0, y0


def label_of(names: dict, cls: int) -> str:
    return names.get(cls, str(cls))


def detect_objects(model, rgb: np.ndarray, size: int, conf: float, names: dict, masks: bool, polygons: bool) -> list:
    """Run a yolo-detect or yolo-seg model. -> objects (best first) as dicts: box (x1,y1,x2,y2), score, classId, label,
    area, polygon; ids are assigned later across analyzers."""
    x, lb = letterbox(rgb, size)
    outs = model.run(x)
    if masks:
        protos = np.asarray(outs[1])[0]
        rows = end_to_end_rows(outs[0], 6 + protos.shape[0], "segmentation")
    else:
        rows = end_to_end_rows(outs[0], 6, "detection")
    rows, boxes = decode_rows(rows, lb, conf)
    found = []
    for row, box in zip(rows, boxes):
        cls = int(row[5])
        obj = {"box": tuple(float(v) for v in box), "score": float(row[4]), "classId": cls,
               "label": label_of(names, cls), "area": None, "polygon": None}
        if masks:
            mask, ox, oy = object_mask(row[6:], protos, row[:4], box, lb)
            obj["area"] = int(mask.sum())
            if polygons:
                obj["polygon"] = largest_polygon(mask, ox, oy)
        found.append(obj)
    return found


def detect_people(model, rgb: np.ndarray, size: int, conf: float) -> list:
    """Run a yolo-pose model. -> people (best first): box (x1,y1,x2,y2), score, points [(x, y, score)] x 17."""
    x, lb = letterbox(rgb, size)
    rows = end_to_end_rows(model.run(x)[0], 6 + 17 * 3, "pose")
    rows, boxes = decode_rows(rows, lb, conf)
    people = []
    for row, box in zip(rows, boxes):
        k = row[6:].reshape(17, 3).astype(np.float64)
        px, py = lb.to_original(k[:, 0], k[:, 1])
        vis = k[:, 2]
        if vis.min() < 0 or vis.max() > 1:
            vis = sigmoid(vis)
        people.append({"box": tuple(float(v) for v in box), "score": float(row[4]),
                       "points": [(float(a), float(b), float(c)) for a, b, c in zip(px, py, vis)]})
    return people
