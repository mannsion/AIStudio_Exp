"""COLMAP CPU camera-fit diagnostic on retained orbit frames."""
import json
import os
import tempfile

import numpy as np
import pycolmap
import cv2

from engine_job import IN, OUT, result, say


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=np.float64)


def epipolar_errors(left, right, kl, kr, pairs):
    """Sampson error in pixels on an independently extracted match set."""
    relative = right @ np.linalg.inv(left)
    essential = skew(relative[:3, 3]) @ relative[:3, :3]
    fundamental = np.linalg.inv(kr).T @ essential @ np.linalg.inv(kl)
    x = np.column_stack((pairs[:, :2], np.ones(len(pairs))))
    y = np.column_stack((pairs[:, 2:], np.ones(len(pairs))))
    fx, fty = x @ fundamental.T, y @ fundamental
    den = fx[:, 0] ** 2 + fx[:, 1] ** 2 + fty[:, 0] ** 2 + fty[:, 1] ** 2
    return np.abs(np.sum(y * fx, axis=1)) / np.sqrt(np.maximum(den, 1e-15))


def holdout_localization(model, db, holdout_names):
    """Localize unseen frames using map points, scoring matches not used by PnP."""
    database_images = {image.name: image for image in db.read_all_images()}
    landmarks = {}
    for image_id in model.reg_image_ids():
        image = model.images[image_id]
        descriptors = np.asarray(db.read_descriptors(image_id).data)
        for i, point in enumerate(image.points2D):
            if point.has_point3D() and i < len(descriptors) and point.point3D_id not in landmarks:
                landmarks[point.point3D_id] = descriptors[i]
    if len(landmarks) < 12:
        return [{'frame': name, 'reason': 'fewer than 12 mapped feature descriptors'} for name in holdout_names]
    point_ids = list(landmarks)
    map_descriptors = np.asarray([landmarks[key] for key in point_ids], dtype=np.uint8)
    camera = next(iter(model.cameras.values()))
    k = camera.calibration_matrix()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    checks = []
    for name in holdout_names:
        image = database_images.get(name)
        if image is None:
            checks.append({'frame': name, 'reason': 'frame missing from feature database'})
            continue
        descriptors = np.asarray(db.read_descriptors(image.image_id).data)
        keypoints = np.asarray(db.read_keypoints(image.image_id))[:, :2]
        if len(descriptors) < 12:
            checks.append({'frame': name, 'reason': 'fewer than 12 frame features'})
            continue
        forward = matcher.knnMatch(descriptors, map_descriptors, k=2)
        candidates = [(m.queryIdx, m.trainIdx) for pair in forward if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
        # A map point and a held-out feature each appear at most once.
        unique, used = [], set()
        for feature, landmark in candidates:
            if landmark not in used:
                unique.append((feature, landmark)); used.add(landmark)
        if len(unique) < 16:
            checks.append({'frame': name, 'matches': len(unique), 'reason': 'fewer than 16 unique 2D–3D matches'})
            continue
        xyz = np.asarray([model.points3D[point_ids[landmark]].xyz for _, landmark in unique], dtype=np.float64)
        xy = np.asarray([keypoints[feature] for feature, _ in unique], dtype=np.float64)
        train = np.arange(0, len(unique), 2)
        test = np.arange(1, len(unique), 2)
        ok, rotation, translation, inliers = cv2.solvePnPRansac(xyz[train], xy[train], k, None, iterationsCount=1000, reprojectionError=4, confidence=0.999)
        if not ok or inliers is None:
            checks.append({'frame': name, 'matches': len(unique), 'reason': 'held-out frame PnP failed'})
            continue
        projected, _ = cv2.projectPoints(xyz[test], rotation, translation, k, None)
        error = np.linalg.norm(projected[:, 0, :] - xy[test], axis=1)
        checks.append({'frame': name, 'matches': len(unique), 'pnpInliers': len(inliers), 'evaluationMatches': len(test),
                       'medianReprojectionPixels': float(np.median(error)), 'p90ReprojectionPixels': float(np.percentile(error, 90)),
                       'within4PixelsFraction': float(np.mean(error <= 4))})
    return checks


def fit(args):
    image_path = os.path.join(IN, 'frames')
    names = sorted(name for name in os.listdir(image_path) if name.endswith('.png'))
    if len(names) < 4:
        raise ValueError('At least four orbit frames are required.')
    from PIL import Image
    with Image.open(os.path.join(image_path, names[0])) as image:
        width, height = image.size
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = 'SIMPLE_PINHOLE'
    prior_file = os.path.join(IN, 'prior.json')
    prior = None
    if os.path.exists(prior_file):
        with open(prior_file) as file:
            prior = json.load(file)
        source_width = float(prior['processedSize'][0])
        focals = [float(view['intrinsics'][0][0]) * width / source_width for view in prior['views']]
        focal = float(np.median(focals))
        if not np.isfinite(focal) or focal <= 0:
            raise ValueError('The estimated camera prior has an invalid focal length.')
        reader.camera_params = f'{focal},{width / 2},{height / 2}'
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = 8
    extraction.use_gpu = False
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = 8
    matching.use_gpu = False
    mapper = pycolmap.IncrementalPipelineOptions()
    mapper.num_threads = 8
    mapper.random_seed = 0
    mapper.multiple_models = True
    mapper.max_num_models = 4
    mapper.mapper.init_min_num_inliers = 40
    mapper.mapper.init_min_tri_angle = 4.0
    mapper.ba_use_gpu = False
    # Reserve distributed frames for independent localization. Their order is
    # used only to select holdouts, not to infer a pose or angle.
    holdout_names = [names[index] for index in range(9, len(names) - 1, 18)]
    mapper.image_names = [name for name in names if name not in holdout_names]
    with tempfile.TemporaryDirectory(prefix='aistudio-orbit-sfm-') as tmp:
        db = os.path.join(tmp, 'features.db')
        models = os.path.join(tmp, 'models')
        os.mkdir(models)
        say('Extracting COLMAP features')
        pycolmap.extract_features(db, image_path, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cpu)
        say('Matching orbit images')
        match_mode = args.get('matching', 'exhaustive')
        if match_mode == 'local':
            with open(os.path.join(IN, 'correspondences.json')) as file:
                audit = json.load(file)
            pair_path = os.path.join(tmp, 'pairs.txt')
            with open(pair_path, 'w') as file:
                for row in audit['pairs']:
                    left, right = row['frames']
                    if row['inliers'] >= 20 and not (left == 0 and right == len(names) - 1):
                        file.write(f'{names[left]} {names[right]}\n')
            pairing = pycolmap.ImportedPairingOptions()
            pairing.match_list_path = pair_path
            pycolmap.match_image_pairs(db, matching_options=matching, pairing_options=pairing, device=pycolmap.Device.cpu)
        elif match_mode == 'exhaustive':
            pycolmap.match_exhaustive(db, matching_options=matching, device=pycolmap.Device.cpu)
        else:
            raise ValueError('SfM matching must be exhaustive or local.')
        say('Fitting orbit cameras')
        reconstructed = pycolmap.incremental_mapping(db, image_path, models, options=mapper)
        if not reconstructed:
            return result({'files': {}, 'metrics': {'analysis': 'colmap-sfm', 'registeredFrames': 0, 'reconstructionReady': False, 'reason': 'COLMAP could not initialize a camera model.'}})
        model = max(reconstructed.values(), key=lambda value: value.num_reg_images())
        database = pycolmap.Database.open(db)
        try:
            holdout_checks = holdout_localization(model, database, holdout_names)
        finally:
            database.close()
        poses, ks, rows = {}, {}, []
        for image_id in model.reg_image_ids():
            image = model.images[image_id]
            index = int(os.path.splitext(image.name)[0].removeprefix('frame'))
            matrix = np.eye(4)
            matrix[:3, :] = image.cam_from_world().matrix()
            camera = model.cameras[image.camera_id]
            k = camera.calibration_matrix()
            poses[index], ks[index] = matrix, k
            rows.append({'frame': index, 'worldToCamera': matrix.tolist(), 'cameraToWorld': np.linalg.inv(matrix).tolist(), 'intrinsics': k.tolist(),
                         'horizontalFovRadians': float(2 * np.arctan(width / (2 * k[0, 0])))})
        points = list(model.points3D.values())
        errors = [float(point.error) for point in points if np.isfinite(point.error) and point.error >= 0]
        lengths = [int(point.track.length()) for point in points]
        closure = None
        if 0 in poses and len(names) - 1 in poses:
            centers = np.asarray([np.linalg.inv(pose)[:3, 3] for pose in poses.values()])
            center = np.median(centers, axis=0)
            radius = float(np.median(np.linalg.norm(centers - center, axis=1)))
            first, last = poses[0], poses[len(names) - 1]
            first_center, last_center = np.linalg.inv(first)[:3, 3], np.linalg.inv(last)[:3, 3]
            rotation = first[:3, :3] @ last[:3, :3].T
            closure = {'centerDistanceRelativeToMedianRadius': float(np.linalg.norm(first_center - last_center) / max(radius, 1e-12)),
                       'rotationDegrees': float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))))}
        transitions = []
        registered = sorted(poses)
        for left, right in zip(registered, registered[1:]):
            relative_rotation = poses[left][:3, :3] @ poses[right][:3, :3].T
            angle = float(np.degrees(np.arccos(np.clip((np.trace(relative_rotation) - 1) / 2, -1, 1))))
            transitions.append({'frames': [left, right], 'rotationDegrees': angle, 'frameGap': right - left})
        independent = []
        match_file = os.path.join(IN, 'correspondences.npz')
        if os.path.exists(match_file):
            with np.load(match_file) as matches:
                for key in matches.files:
                    if not key.startswith('pair_'):
                        continue
                    _, a, b = key.split('_')
                    left, right = int(a), int(b)
                    if left not in poses or right not in poses or not len(matches[key]):
                        continue
                    error = epipolar_errors(poses[left], poses[right], ks[left], ks[right], matches[key])
                    independent.append({'frames': [left, right], 'points': len(error), 'medianSampsonPixels': float(np.median(error)), 'p90SampsonPixels': float(np.percentile(error, 90))})
        data = {'method': 'COLMAP incremental SfM and bundle adjustment', 'version': pycolmap.__version__,
                'coordinateSystem': 'COLMAP world-to-camera, arbitrary scale', 'frameSize': [width, height],
                'initialFocal': 'median DA3 estimate' if prior else 'COLMAP default 1.2 times image edge',
                'cameraModel': 'SIMPLE_PINHOLE, shared; focal length optimized', 'matching': match_mode,
                'views': sorted(rows, key=lambda row: row['frame']),
                'independentMatches': 'OpenCV audit on same source frames; not a held-out image set', 'independentPairErrors': independent,
                'heldoutFrames': holdout_checks, 'heldoutMethod': 'held-out frame localization by PnP; alternating 2D–3D matches excluded from pose fitting', 'loopClosure': closure,
                'poseTransitions': transitions}
        with open(f'{OUT}/sfm-cameras.json', 'w') as file:
            json.dump(data, file, indent=2)
        np.savez_compressed(f'{OUT}/sfm-points.npz', points=np.asarray([p.xyz for p in points], dtype=np.float32).reshape(-1, 3))
        metrics = {'analysis': 'colmap-sfm', 'matching': match_mode, 'registeredFrames': len(rows), 'totalFrames': len(names), 'sparsePoints': len(points),
                   'medianReprojectionPixels': float(np.median(errors)) if errors else None, 'medianTrackLength': float(np.median(lengths)) if lengths else None,
                   'independentPairCount': len(independent), 'medianIndependentSampsonPixels': float(np.median([r['medianSampsonPixels'] for r in independent])) if independent else None,
                   'frameZeroRegistered': 0 in poses, 'lastFrameRegistered': len(names) - 1 in poses, 'heldoutFrames': holdout_checks, 'loopClosure': closure,
                   'maxPoseTransitionDegrees': max((item['rotationDegrees'] for item in transitions), default=None), 'reconstructionReady': False}
        return result({'files': {'sfmCameras': 'sfm-cameras.json', 'sfmPoints': 'sfm-points.npz'}, 'metrics': metrics})
