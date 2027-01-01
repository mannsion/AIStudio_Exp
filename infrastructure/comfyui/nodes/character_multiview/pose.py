import colorsys
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath

import numpy as np
from PIL import Image, ImageDraw


# OpenPose COCO-18 order. The source has real eye helpers but no nose or ears.
BODY_JOINTS = (
    None, "joint-neck", "joint-r-shoulder", "joint-r-elbow", "joint-r-hand",
    "joint-l-shoulder", "joint-l-elbow", "joint-l-hand", "joint-r-upper-leg",
    "joint-r-knee", "joint-r-ankle", "joint-l-upper-leg", "joint-l-knee",
    "joint-l-ankle", "joint-r-eye", "joint-l-eye", None, None,
)
BODY_EDGES = (
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9),
    (9, 10), (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16),
    (0, 15), (15, 17),
)
BODY_COLORS = (
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
    (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
    (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
    (255, 0, 255), (255, 0, 170), (255, 0, 85),
)


def _joints_path(value):
    import folder_paths

    if not isinstance(value, str) or not value.strip():
        raise ValueError("joints_file must name a relative JSON file in ComfyUI's input directory.")
    relative = Path(value.replace("\\", "/"))
    if relative.is_absolute() or PureWindowsPath(value).drive or ".." in relative.parts:
        raise ValueError("joints_file must stay inside ComfyUI's input directory without '..'.")
    root = Path(folder_paths.get_input_directory()).resolve()
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or target == root or target.suffix.lower() != ".json":
        raise ValueError("joints_file must be a JSON file inside ComfyUI's input directory.")
    if not target.is_file():
        raise FileNotFoundError(f"MakeHuman joints file is missing: {value}. Run pose-guide preparation first.")
    if target.stat().st_size > 1_048_576:
        raise ValueError("The MakeHuman joints JSON exceeds the 1 MiB input limit.")
    return target


def _read_joints(value):
    path = _joints_path(value)
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"MakeHuman joints file is not valid UTF-8 JSON: {value}") from error
    if not isinstance(document, dict) or document.get("version") != 1 or document.get("coordinate_system") != "Y-up":
        raise ValueError("MakeHuman joints require version 1 and the normalized Y-up coordinate system.")
    source = document.get("joints")
    if not isinstance(source, dict):
        raise ValueError("MakeHuman joints JSON requires a 'joints' object of helper centroids.")
    joints = {}
    for name, coordinates in source.items():
        if not isinstance(name, str) or not name.startswith("joint-"):
            raise ValueError("MakeHuman joint names must retain their original 'joint-' helper names.")
        if not isinstance(coordinates, list) or len(coordinates) != 3 or any(
            isinstance(value, bool) or not isinstance(value, (int, float)) for value in coordinates
        ):
            raise ValueError(f"MakeHuman helper '{name}' requires three numeric coordinates.")
        point = np.asarray(coordinates, dtype=np.float64)
        if not np.isfinite(point).all():
            raise ValueError(f"MakeHuman helper '{name}' contains a non-finite coordinate.")
        joints[name] = point
    required = {name for name in BODY_JOINTS[1:14] if name is not None}
    missing = sorted(required.difference(joints))
    if missing:
        raise ValueError("MakeHuman joints are missing body helpers: " + ", ".join(missing))
    return joints


def _camera_parameters(camera_info):
    if not isinstance(camera_info, dict):
        raise ValueError("camera_info must come from CreateCameraInfo or the native Load3D camera output.")

    def vector(key):
        data = camera_info.get(key)
        if not isinstance(data, dict):
            raise ValueError(f"camera_info requires a '{key}' object with x, y and z coordinates.")
        try:
            result = np.asarray([float(data[axis]) for axis in ("x", "y", "z")], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"camera_info.{key} requires numeric x, y and z coordinates.") from error
        if not np.isfinite(result).all():
            raise ValueError(f"camera_info.{key} contains a non-finite coordinate.")
        return result

    eye, target = vector("position"), vector("target")
    if np.linalg.norm(target - eye) <= 1e-6:
        raise ValueError("The pose camera position must differ from its target.")
    try:
        fov = float(camera_info.get("fov", 0) or 0) or 40.0
        zoom = float(camera_info.get("zoom", 1.0) or 1.0)
    except (TypeError, ValueError) as error:
        raise ValueError("camera_info.fov and zoom must be numeric.") from error
    if not math.isfinite(fov) or not 0 < fov < 180 or not math.isfinite(zoom) or zoom < 0:
        raise ValueError("The pose camera requires a finite FOV between 0 and 180 degrees and nonnegative zoom.")
    return eye, target, fov, zoom


def _project_points(points, width, height, eye, basis, fov, zoom):
    # Inverse of native RenderMesh._render_view's pixel-center perspective rays.
    # RenderMesh uses a roll-free Y-up look-at basis, including for camera_info.
    forward, right, up = basis
    relative = np.asarray(points, dtype=np.float64) - eye
    depth = relative @ forward
    tangent = math.tan(math.radians(fov) * 0.5) / max(zoom, 1e-3)
    visible = depth > 1e-5
    safe_depth = np.where(visible, depth, 1.0)
    x = ((relative @ right) / (safe_depth * tangent * width / height) + 1) * width / 2 - 0.5
    y = (1 - (relative @ up) / (safe_depth * tangent)) * height / 2 - 0.5
    result = np.stack((x, y), axis=1)
    result[~visible] = np.nan
    return result


def _draw_pose(joints, width, height, eye, basis, fov, zoom):
    names = tuple(joints)
    projected = _project_points([joints[name] for name in names], width, height, eye, basis, fov, zoom)
    points = {
        name: point if np.isfinite(point).all() and 0 <= point[0] < width and 0 <= point[1] < height else None
        for name, point in zip(names, projected)
    }
    image = Image.new("RGB", (width, height), "black")
    draw = ImageDraw.Draw(image)
    unit = min(width, height) / 512
    radius = max(1, round(4 * unit))
    drawn_edges = 0
    body = [points.get(name) for name in BODY_JOINTS]
    for index, (start, end) in enumerate(BODY_EDGES):
        a, b = body[start], body[end]
        if a is None or b is None:
            continue
        delta = b - a
        length = float(np.linalg.norm(delta))
        if length < 1e-6:
            continue
        direction = delta / length
        perpendicular = np.asarray([-direction[1], direction[0]])
        angles = np.linspace(0, math.tau, 32, endpoint=False)
        polygon = (a + b) / 2 + np.cos(angles)[:, None] * direction * length / 2 + np.sin(angles)[:, None] * perpendicular * radius
        draw.polygon([tuple(point) for point in polygon], fill=tuple(round(channel * 0.6) for channel in BODY_COLORS[index]))
        drawn_edges += 1
    if drawn_edges == 0:
        raise ValueError("No body limbs project inside the pose image. Check the camera target, distance and FOV.")
    for index, point in enumerate(body):
        if point is not None:
            x, y = point
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=BODY_COLORS[index])

    # Each optional hand uses the real wrist and four helper joints for each finger.
    hand_radius = max(1, round(2 * unit))
    for side in ("l", "r"):
        hand = [points.get(f"joint-{side}-hand")]
        hand.extend(points.get(f"joint-{side}-finger-{finger}-{joint}") for finger in range(1, 6) for joint in range(1, 5))
        for finger in range(5):
            chain = (0, *(1 + finger * 4 + joint for joint in range(4)))
            for joint in range(4):
                a, b = hand[chain[joint]], hand[chain[joint + 1]]
                if a is not None and b is not None:
                    color = tuple(round(channel * 255) for channel in colorsys.hsv_to_rgb((finger * 4 + joint) / 20, 1, 1))
                    draw.line([tuple(a), tuple(b)], fill=color, width=hand_radius)
        for point in hand:
            if point is not None:
                x, y = point
                draw.ellipse((x - hand_radius, y - hand_radius, x + hand_radius, y + hand_radius), fill=(255, 0, 0))
    return np.asarray(image, dtype=np.float32)[None] / 255.0


class AIStudioPoseGuide:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "joints_file": ("STRING", {"default": "pose-guides/makehuman-joints.json"}),
            "width": ("INT", {"default": 1200, "min": 64, "max": 4096, "step": 8}),
            "height": ("INT", {"default": 1200, "min": 64, "max": 4096, "step": 8}),
            "camera_info": ("LOAD3D_CAMERA",),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "render"
    CATEGORY = "AIStudio/character"

    @classmethod
    def IS_CHANGED(cls, joints_file, **kwargs):
        return hashlib.sha256(_joints_path(joints_file).read_bytes()).hexdigest()

    def render(self, joints_file, width, height, camera_info):
        import torch
        from comfy_extras.nodes_mesh_postprocess import _camera_basis

        if isinstance(width, bool) or isinstance(height, bool) or not isinstance(width, int) or not isinstance(height, int):
            raise ValueError("Pose width and height must be integers.")
        if not 64 <= width <= 4096 or not 64 <= height <= 4096:
            raise ValueError("Pose width and height must be between 64 and 4096 pixels.")
        joints = _read_joints(joints_file)
        eye, target, fov, zoom = _camera_parameters(camera_info)
        # Share the renderer's authoritative basis; do not duplicate its orientation math.
        basis = tuple(value.numpy() for value in _camera_basis(
            torch.from_numpy(eye), torch.from_numpy(target), torch.tensor([0.0, 1.0, 0.0])
        ))
        return (torch.from_numpy(_draw_pose(joints, width, height, eye, basis, fov, zoom)),)
