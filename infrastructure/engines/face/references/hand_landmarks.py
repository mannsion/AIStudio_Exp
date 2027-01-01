"""Read 21 landmarks from named source and target hand images, on CPU."""
import json
import os

import numpy as np
from PIL import Image

from engine_job import IN, OUT, result, say


def hand_landmarks(a):
    import mediapipe as mp
    rows = {}
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, model_complexity=1,
                                 min_detection_confidence=.5) as detector:
        def detect(path):
            if not os.path.exists(path):
                return None, 'Image unavailable'
            with Image.open(path) as source:
                rgba = source.convert('RGBA')
                rgb = Image.new('RGB', rgba.size, 'white')
                rgb.paste(rgba, mask=rgba.getchannel('A'))
            detection = detector.process(np.asarray(rgb))
            if not detection.multi_hand_landmarks:
                return None, 'No hand landmarks found'
            points = [[float(point.x), float(point.y)] for point in detection.multi_hand_landmarks[0].landmark]
            if len(points) != 21 or not np.isfinite(points).all():
                return None, 'Invalid landmark coordinates'
            return {'points': points, 'size': list(rgb.size)}, None

        for side in ('left', 'right'):
            say(f'Reading {side} source and target hand landmarks')
            source, source_error = detect(f"{IN}/{a.get(side, f'hand_{side}.png')}")
            target, target_error = detect(f"{IN}/{a.get(side + 'Target', 'handFront' + side.capitalize() + '.jpg')}")
            # Anatomical side comes from named files, not the classifier, which
            # assumes selfie mirroring. Both images must be independently read.
            rows[side] = {'available': source is not None and target is not None,
                          **({'points': source['points'], 'size': source['size']} if source else {'reason': 'Source: ' + source_error}),
                          **({'targetPoints': target['points'], 'targetSize': target['size']} if target else {'targetReason': target_error})}
    with open(f'{OUT}/handmarks.json', 'w') as handle:
        json.dump(rows, handle)
    result({'files': {'handmarks': 'handmarks.json'}, 'metrics': {side: {'available': rows[side]['available'],
            **({'reason': rows[side].get('reason', rows[side].get('targetReason'))} if not rows[side]['available'] else {})} for side in rows}})
