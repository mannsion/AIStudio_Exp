"""Reads a portrait for the face fit. Run with the engine's /opt/venv python (it has MediaPipe): face_marks_tool.py portrait.png out.json
Writes the 478 MediaPipe landmarks in pixels, the picture's size and the head's silhouette (left and right edge of the head per row, against the plain background)."""
import json
import sys

import numpy as np
from PIL import Image

MODEL = '/opt/mediapipe/face_landmarker.task'


def landmarks(rgb):
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    options = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE, num_faces=1,
                                           min_face_detection_confidence=0.2, min_face_presence_confidence=0.2)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        out = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not out.face_landmarks:
        return None
    return np.array([[q.x, q.y, q.z] for q in out.face_landmarks[0]])


def silhouette(rgb):
    from scipy import ndimage
    a = rgb.astype(float)
    h, w = a.shape[:2]
    # the background may shade across the picture: take it per row from the two edges and blend between them
    left = a[:, :8].mean(1)
    right = a[:, -8:].mean(1)
    t = np.linspace(0, 1, w)[None, :, None]
    bg = left[:, None, :] * (1 - t) + right[:, None, :] * t
    near = np.abs(a - bg).sum(2) < 34
    lab, n = ndimage.label(near)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    mask = ~np.isin(lab, list(edge))
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, iterations=2)
    lab2, n2 = ndimage.label(mask)
    if not lab2[h // 2, w // 2]:
        return None
    mask = lab2 == lab2[h // 2, w // 2]
    col = np.where(mask[:, w // 2])[0]
    rows = {}
    for y in range(int(col.min()), h, 4):
        xs = np.where(mask[y])[0]
        if len(xs):
            rows[y] = [int(xs.min()), int(xs.max())]
    return {'top': int(col.min()), 'rows': rows}


def main():
    src, dst = sys.argv[1], sys.argv[2]
    rgb = np.asarray(Image.open(src).convert('RGB'))
    h, w = rgb.shape[:2]
    pts = landmarks(rgb)
    out = {'size': [w, h]}
    if pts is not None:
        out['points'] = (pts[:, :2] * [w, h]).tolist()
    sil = silhouette(rgb)
    if sil:
        out['silhouette'] = {'top': sil['top'], 'rows': {str(k): v for k, v in sil['rows'].items()}}
    json.dump(out, open(dst, 'w'))
    print('landmarks' if pts is not None else 'no face', len(out.get('points', [])))


if __name__ == '__main__':
    main()
