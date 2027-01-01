"""Read facial anchors and full-figure bounds, retaining portrait registration."""
import json
import sys

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from PIL import Image
from face_field import portrait_to_hero

hero = np.asarray(Image.open(sys.argv[1]).convert('RGB'))
image = hero
source = 'hero'
box = None
if len(sys.argv) == 4:
    metadata = json.load(open(sys.argv[3]))
    box = metadata.get('box')
    if not metadata.get('aligned') or not box or len(box) != 4 or metadata.get('hero') != [hero.shape[1], hero.shape[0]]:
        raise ValueError('Portrait registration does not match the reference image')
    image = np.asarray(Image.open(sys.argv[2]).convert('RGB'))
    source = 'portrait'
options = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path='/opt/mediapipe/face_landmarker.task'), running_mode=vision.RunningMode.IMAGE, num_faces=1)
with vision.FaceLandmarker.create_from_options(options) as detector:
    found = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
if not found.face_landmarks:
    raise RuntimeError(f'No face detected in the {source} reference')
points = found.face_landmarks[0]
indices = ((33, 133), (263, 362), (1,), (61, 291), (152,))
anchors = [[float(np.mean([points[i].x for i in group])), float(np.mean([points[i].y for i in group]))] for group in indices]
if box:
    anchors = portrait_to_hero(anchors, box, [hero.shape[1], hero.shape[0]]).tolist()
solid = hero.min(axis=2) < 245
rows, columns = np.nonzero(solid.any(axis=1))[0], np.nonzero(solid.any(axis=0))[0]
if not len(rows) or not len(columns):
    raise ValueError('The reference figure has no discernible foreground')
result = {'anchors': anchors, 'box': [int(columns[0]), int(rows[0]), int(columns[-1]), int(rows[-1])], 'size': [hero.shape[1], hero.shape[0]], 'source': source}
print(json.dumps(result))
