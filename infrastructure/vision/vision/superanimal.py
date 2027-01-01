"""SuperAnimal-Quadruped (DeepLabCut's model zoo): 39 points on a four-legged animal, top-down. RTMPose-s (CSPNeXt + RTMCC
SimCC head, 256 x 256 crops) reads each animal box; SSDLite (torchvision ssdlite320_mobilenet_v3_large, animal or not) finds
the animals when the request names no box and the analyzer has a `detector`, else the whole picture is the one subject.
Both `.pt` checkpoints are converted to ONNX once (convert.py). Crop, normalisation and decode follow DeepLabCut: the box
fitted square with its context, ImageNet mean/std, SimCC logits times sigma x beta, a softmax per axis, the argmax; a
point's score is the lower of its two peaks and its `spread` the softmax's standard deviation, in picture pixels."""
import cv2
import numpy as np

from .face_id import nms
from .tta import apply, augment_box, augment_matrix
from .yolo import box_dict, keypoint, r1, r3

SIZE = 256
SPLIT = 2.0
SIGMA = 5.66
BETA = 150.0
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
DET_SIZE = 320
DET_CONF = 0.6  # DeepLabCut's box_score_thresh for this detector
DET_NMS = 0.55  # torchvision SSD's nms_thresh
MAX_ANIMALS = 12

# DeepLabCut's superanimal_quadruped.yaml, in the model's order ("thai" is DeepLabCut's spelling).
NAMES = ["nose", "upper_jaw", "lower_jaw", "mouth_end_right", "mouth_end_left", "right_eye", "right_earbase", "right_earend",
         "right_antler_base", "right_antler_end", "left_eye", "left_earbase", "left_earend", "left_antler_base",
         "left_antler_end", "neck_base", "neck_end", "throat_base", "throat_end", "back_base", "back_end", "back_middle",
         "tail_base", "tail_end", "front_left_thai", "front_left_knee", "front_left_paw", "front_right_thai",
         "front_right_knee", "front_right_paw", "back_left_paw", "back_left_thai", "back_right_thai", "back_left_knee",
         "back_right_knee", "back_right_paw", "belly_bottom", "body_middle_right", "body_middle_left"]


def _mirror(name: str) -> str:
    return name.replace("left", "\0").replace("right", "left").replace("\0", "right")


FLIP_INDEX = np.array([NAMES.index(_mirror(n)) for n in NAMES])


def crop_matrix(box):
    """Affine (2x3) mapping a box (x, y, w, h), grown on its short side to a square about its centre, onto 256 x 256."""
    x, y, w, h = box
    side = max(w, h, 1.0)
    s = SIZE / side
    cx, cy = x + w / 2, y + h / 2
    return np.array([[s, 0, SIZE / 2 - cx * s], [0, s, SIZE / 2 - cy * s]], np.float64)


def make_crop(rgb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """The picture warped to one normalised 3x256x256 float32 input (outside the picture is black)."""
    crop = cv2.warpAffine(rgb, matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0)).astype(np.float32)
    return ((crop - MEAN) / STD).transpose(2, 0, 1)


def _softmax(v: np.ndarray) -> np.ndarray:
    v = v - v.max(axis=-1, keepdims=True)
    e = np.exp(v)
    return e / e.sum(axis=-1, keepdims=True)


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray):
    """SimCC logits [N,39,512] x2 -> crop-space points [N,39,2], scores [N,39] (the lower peak) and spread [N,39] in
    crop pixels (the root mean square of both axes' standard deviations)."""
    px = _softmax(np.asarray(simcc_x, np.float64) * SIGMA * BETA)
    py = _softmax(np.asarray(simcc_y, np.float64) * SIGMA * BETA)
    xs, ys = px.argmax(axis=-1), py.argmax(axis=-1)
    score = np.minimum(px.max(axis=-1), py.max(axis=-1))
    pts = np.stack([xs / SPLIT, ys / SPLIT], axis=-1)

    def std(p):
        bins = np.arange(p.shape[-1])
        mean = (p * bins).sum(axis=-1)
        return np.sqrt(np.maximum((p * bins ** 2).sum(axis=-1) - mean ** 2, 0.0))

    spread = np.sqrt((std(px) ** 2 + std(py) ** 2) / 2) / SPLIT
    return pts, score, spread


def invert_points(matrix: np.ndarray, xy: np.ndarray) -> np.ndarray:
    s = matrix[0, 0]
    return np.stack([(xy[:, 0] - matrix[0, 2]) / s, (xy[:, 1] - matrix[1, 2]) / s], axis=1)


def run_superanimal(model, rgb: np.ndarray, boxes: list, raw: bool = False) -> list:
    """One batch for every box (x, y, w, h) -> `{score, keypoints}` each (39 named points with their spread, clipped to
    the picture; the score is their mean); `raw` answers each box's unclipped picture points [39,2] and scores [39]."""
    if not boxes:
        return []
    h, w = rgb.shape[:2]
    mats = [crop_matrix(b) for b in boxes]
    outs = model.run(np.stack([make_crop(rgb, m) for m in mats]).astype(np.float32))
    pts, scores, spread = decode_simcc(outs[0], outs[1])
    result = []
    for i, m in enumerate(mats):
        p = invert_points(m, pts[i])
        if raw:
            result.append((p, scores[i]))
            continue
        p[:, 0], p[:, 1] = np.clip(p[:, 0], 0, w), np.clip(p[:, 1], 0, h)
        points = []
        for j, n in enumerate(NAMES):
            k = keypoint(n, p[j, 0], p[j, 1], scores[i, j])
            k["spread"] = r1(spread[i, j] / m[0, 0])
            points.append(k)
        result.append({"score": float(scores[i].mean()), "keypoints": points})
    return result


def detector_input(rgb: np.ndarray) -> np.ndarray:
    """The picture stretched to 320 x 320, normalised as DeepLabCut feeds torchvision's SSD: ImageNet mean/std, then
    torchvision's own (x - 0.5) / 0.5."""
    img = cv2.resize(np.ascontiguousarray(rgb), (DET_SIZE, DET_SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    x = (img - MEAN) / STD
    return ((x - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)


def detect_animals(detector, rgb: np.ndarray, conf: float = DET_CONF) -> list:
    """Animal boxes (x, y, w, h) in picture pixels with their scores, best first (at most `MAX_ANIMALS`). The exported
    detector answers every anchor's decoded box (x1, y1, x2, y2 on the 320 input) and its animal probability."""
    h, w = rgb.shape[:2]
    outs = detector.run(detector_input(rgb))
    boxes = np.asarray(outs[0], np.float32).reshape(-1, 4)
    scores = np.asarray(outs[1], np.float32).reshape(-1)
    keep = scores >= conf
    boxes, scores = boxes[keep] * [w / DET_SIZE, h / DET_SIZE, w / DET_SIZE, h / DET_SIZE], scores[keep]
    found = []
    for i in nms(boxes, scores, DET_NMS) if len(scores) else []:
        x1, y1, x2, y2 = np.clip(boxes[i], 0, [w, h, w, h])
        if x2 - x1 >= 1 and y2 - y1 >= 1:
            found.append(((float(x1), float(y1), float(x2 - x1), float(y2 - y1)), float(scores[i])))
    return found[:MAX_ANIMALS]


def read_augmented(model, rgb: np.ndarray, boxes: list, ids: list) -> list:
    """`tta` for the quadruped reader (tta.py's augmentations): per box `[{id, keypoints}]`, 39 named points in the
    original picture's pixels, a flip's left and right swapped back."""
    out = [[] for _ in boxes]
    if not boxes:
        return out
    h, w = rgb.shape[:2]
    for aug in ids:
        m, size = augment_matrix(aug, w, h)
        picture = cv2.warpAffine(rgb, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        for i, (pts, scores) in enumerate(run_superanimal(model, picture, [augment_box(aug, m, b) for b in boxes], raw=True)):
            p, s = apply(cv2.invertAffineTransform(m), pts), np.asarray(scores)
            if aug == "flip":
                p, s = p[FLIP_INDEX], s[FLIP_INDEX]
            p[:, 0], p[:, 1] = np.clip(p[:, 0], 0, w), np.clip(p[:, 1], 0, h)
            out[i].append({"id": aug, "keypoints": [keypoint(n, p[j, 0], p[j, 1], s[j]) for j, n in enumerate(NAMES)]})
    return out


def animal(box, read: dict, analyzer: str) -> dict:
    """One `VisionAnimal` (without its id) from a box (x, y, w, h) and its reading."""
    x, y, bw, bh = box
    return {"score": r3(read["score"]), "box": box_dict(x, y, x + bw, y + bh), "analyzer": analyzer, "keypoints": read["keypoints"]}
