"""Faces and who they are: SCRFD finds faces with five landmarks, each face is aligned to the ArcFace 112 x 112 template and
embedded by glintr100 (InsightFace antelopev2). Pure numpy/cv2 around two `Model`s; no ONNX Runtime in here."""
import cv2
import numpy as np

from .yolo import box_dict, r1, r3

DET_SIZE = 640
STRIDES = (8, 16, 32)
ANCHORS = 2  # anchors per cell of the 10G model
NMS_IOU = 0.4
MAX_FACES = 16
REC_SIZE = 112
# ArcFace 112 x 112: left eye, right eye, nose, left mouth corner, right mouth corner (the subject's sides as seen in the picture).
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float64)


def detector_input(rgb: np.ndarray):
    """The picture, fitted inside 640 x 640 at its top-left on black, normalised ((x - 127.5) / 128) -> (blob, scale)."""
    h, w = rgb.shape[:2]
    scale = DET_SIZE / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = rgb if (nw, nh) == (w, h) else cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((DET_SIZE, DET_SIZE, 3), np.uint8)
    canvas[:nh, :nw] = img
    return ((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None], scale


def decode(outputs, scale: float, conf: float):
    """SCRFD's nine outputs (scores, boxes, landmarks for strides 8, 16, 32) -> boxes [n,4], scores [n], landmarks [n,5,2] in picture pixels."""
    if len(outputs) != 9:
        raise ValueError("The face detector does not have SCRFD's nine outputs.")
    boxes, scores, points = [], [], []
    for i, stride in enumerate(STRIDES):
        s = np.asarray(outputs[i], np.float32).reshape(-1)
        d = np.asarray(outputs[i + 3], np.float32).reshape(-1, 4) * stride
        k = np.asarray(outputs[i + 6], np.float32).reshape(-1, 10) * stride
        n = DET_SIZE // stride
        ys, xs = np.mgrid[:n, :n]
        centers = np.repeat(np.stack([xs, ys], axis=-1).reshape(-1, 2) * stride, ANCHORS, axis=0).astype(np.float32)
        if len(centers) != len(s):
            raise ValueError("The face detector does not take a 640 px input.")
        keep = s >= conf
        c, d, k = centers[keep], d[keep], k[keep]
        boxes.append(np.concatenate([c - d[:, :2], c + d[:, 2:]], axis=1))
        scores.append(s[keep])
        points.append(c[:, None, :] + k.reshape(-1, 5, 2))
    return np.concatenate(boxes) / scale, np.concatenate(scores), np.concatenate(points) / scale


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float = NMS_IOU) -> list:
    """Indices of the boxes kept, best first: a box overlapping a better kept one by more than `threshold` (IoU) goes."""
    order = list(np.argsort(-scores))
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    kept = []
    while order:
        i = order.pop(0)
        kept.append(int(i))
        rest = []
        for j in order:
            iw = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0])
            ih = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            inter = max(iw, 0.0) * max(ih, 0.0)
            union = area[i] + area[j] - inter
            if union <= 0 or inter / union <= threshold:
                rest.append(j)
        order = rest
    return kept


def similarity(src: np.ndarray, dst: np.ndarray):
    """The 2x3 matrix of the least-squares similarity (rotation, uniform scale, shift) taking `src` points onto `dst` (Umeyama), or None when `src` has no spread."""
    n = len(src)
    sm, dm = src.mean(axis=0), dst.mean(axis=0)
    s0, d0 = src - sm, dst - dm
    var = (s0 ** 2).sum() / n
    if var < 1e-9:
        return None
    a = d0.T @ s0 / n
    u, s, vt = np.linalg.svd(a)
    d = np.array([1.0, -1.0 if np.linalg.det(a) < 0 else 1.0])
    r = u @ np.diag(d) @ vt
    scale = (s * d).sum() / var
    return np.concatenate([scale * r, (dm - scale * r @ sm)[:, None]], axis=1)


def align(rgb: np.ndarray, landmarks: np.ndarray):
    """The face upright at 112 x 112 on the ArcFace template, or None."""
    m = similarity(np.asarray(landmarks, np.float64), TEMPLATE)
    if m is None:
        return None
    return cv2.warpAffine(rgb, m, (REC_SIZE, REC_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def recognizer_input(face: np.ndarray) -> np.ndarray:
    """A 112 x 112 RGB face -> the recognizer's input ((x - 127.5) / 127.5, 1x3x112x112)."""
    return ((face.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]


def unit(vector) -> list:
    """The embedding scaled to length 1 (None for a zero or non-finite vector)."""
    v = np.asarray(vector, np.float64).reshape(-1)
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm == 0:
        return None
    return [round(float(x), 6) for x in v / norm]


def run_face_id(detector, recognizer, rgb: np.ndarray, conf: float) -> list:
    """Faces in the picture, largest first: `{box, score, landmarks[5][x, y], embedding[512]}` (the contract's `VisionFaceId`)."""
    h, w = rgb.shape[:2]
    blob, scale = detector_input(rgb)
    boxes, scores, points = decode(detector.run(blob), scale, conf)
    faces = []
    for i in nms(boxes, scores) if len(scores) else []:
        x1, y1, x2, y2 = np.clip(boxes[i], 0, [w, h, w, h])
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        crop = align(rgb, points[i])
        embedding = unit(recognizer.run(recognizer_input(crop))[0]) if crop is not None else None
        if embedding is None:
            continue
        faces.append({"box": box_dict(x1, y1, x2, y2), "score": r3(scores[i]),
                      "landmarks": [[r1(x), r1(y)] for x, y in points[i]], "embedding": embedding})
    faces.sort(key=lambda f: -(f["box"]["width"] * f["box"]["height"]))
    return faces[:MAX_FACES]
