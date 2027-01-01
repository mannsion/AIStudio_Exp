"""CPU feature and epipolar audit of the retained orbit, without assumed camera angles."""
import json
import os

import cv2
import numpy as np
from PIL import Image

from engine_job import IN, OUT, result, say


def audit(_args):
    folder = os.path.join(IN, 'frames')
    paths = sorted(os.path.join(folder, name) for name in os.listdir(folder) if name.endswith('.png'))
    if len(paths) < 4:
        raise ValueError('At least four retained orbit frames are required.')
    cv2.setRNGSeed(0)
    detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.01)
    points, descriptors, sizes = [], [], []
    for index, path in enumerate(paths):
        say('Finding orbit features', index, len(paths))
        rgb = np.asarray(Image.open(path).convert('RGB'))
        height, width = rgb.shape[:2]
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]), axis=0)
        background = np.median(border, axis=0)
        distance = np.max(np.abs(rgb.astype(np.float32) - background), axis=2)
        # A broad foreground mask removes the blank background but does not
        # change or reframe images. Its threshold and keypoint counts are saved.
        mask = (distance > 12).astype(np.uint8) * 255
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
        keypoints, descriptor = detector.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), mask)
        points.append(np.asarray([key.pt for key in keypoints], dtype=np.float32).reshape(-1, 2))
        descriptors.append(descriptor)
        sizes.append([width, height])
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    # Neighbor links and longer links are proposed by frame order solely to
    # reduce matching work. Camera angles are never inferred from that order.
    pairs = sorted({tuple(sorted((i, (i + stride) % len(paths)))) for i in range(len(paths)) for stride in (1, 3, 6)})
    records, arrays = [], {}
    for index, (left, right) in enumerate(pairs):
        say('Checking orbit correspondences', index, len(pairs))
        if descriptors[left] is None or descriptors[right] is None or len(descriptors[left]) < 8 or len(descriptors[right]) < 8:
            records.append({'frames': [left, right], 'matches': 0, 'inliers': 0})
            continue
        forward = matcher.knnMatch(descriptors[left], descriptors[right], k=2)
        reverse = matcher.knnMatch(descriptors[right], descriptors[left], k=2)
        fwd = {m.queryIdx: m.trainIdx for pair in forward if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance}
        rev = {m.queryIdx: m.trainIdx for pair in reverse if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance}
        matches = np.asarray([(a, b) for a, b in fwd.items() if rev.get(b) == a], dtype=np.int32).reshape(-1, 2)
        row = {'frames': [left, right], 'matches': len(matches), 'inliers': 0}
        if len(matches) >= 8:
            x, y = points[left][matches[:, 0]], points[right][matches[:, 1]]
            matrix, inliers = cv2.findFundamentalMat(x, y, cv2.FM_RANSAC, 1.5, 0.999)
            if matrix is not None and np.asarray(matrix).shape == (3, 3) and inliers is not None:
                good = inliers.reshape(-1).astype(bool)
                row['inliers'] = int(good.sum())
                row['inlierFraction'] = float(good.mean())
                if good.any():
                    spread = np.ptp(x[good], axis=0)
                    row['coverageFraction'] = float((spread[0] * spread[1]) / (sizes[left][0] * sizes[left][1]))
                arrays[f'pair_{left:03}_{right:03}'] = np.concatenate((x[good], y[good]), axis=1)
                arrays[f'fundamental_{left:03}_{right:03}'] = matrix
        records.append(row)
    for i, value in enumerate(points):
        arrays[f'keypoints_{i:03}'] = value
    np.savez_compressed(f'{OUT}/correspondences.npz', **arrays)
    good = [row for row in records if row['inliers'] >= 20]
    neighbors = [set() for _ in paths]
    for row in good:
        left, right = row['frames']
        neighbors[left].add(right)
        neighbors[right].add(left)
    remaining = set(range(len(paths)))
    components = []
    while remaining:
        pending = [remaining.pop()]
        component = []
        while pending:
            node = pending.pop()
            component.append(node)
            attached = neighbors[node] & remaining
            remaining.difference_update(attached)
            pending.extend(attached)
        components.append(sorted(component))
    components.sort(key=len, reverse=True)
    report = {'method': 'OpenCV SIFT mutual ratio matches and fundamental-matrix RANSAC', 'frameCount': len(paths),
              'frameSizes': sizes, 'keypointCounts': [len(value) for value in points], 'backgroundDistanceThreshold': 12,
              'pairs': records, 'qualifiedPairs20': len(good), 'connectedComponents20': components,
              'qualification': '20 inliers is a diagnostic count, not proof of rigid geometry',
              'coordinates': 'original frame pixels', 'cameraEstimates': False}
    with open(f'{OUT}/correspondences.json', 'w') as file:
        json.dump(report, file, indent=2)
    result({'files': {'correspondences': 'correspondences.json', 'correspondencePoints': 'correspondences.npz'},
            'metrics': {'analysis': 'sift-epipolar', 'frameCount': len(paths), 'pairCount': len(records),
                        'qualifiedPairs20': len(good), 'largestComponent20': len(components[0]), 'componentCount20': len(components), 'reconstructionReady': False}})
