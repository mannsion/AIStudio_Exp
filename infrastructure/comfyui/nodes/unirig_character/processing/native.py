import ast
import importlib
import os
from pathlib import Path
import sys
from types import ModuleType

import numpy as np

from ..geometry.glb import _hierarchy


# Proper rotations from glTF Y-up source coordinates to the native UniRig
# Z-up/-Y-front inference coordinates; each transpose is the inverse.
# Hunyuan3D follows the glTF convention (front +Z): its paint renderer's
# azimuth-0 front camera sits on the mesh's +Z axis.
SOURCE_TO_UNIRIG = {
    "+z": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32),
    "-z": np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32),
}


def dependency_directory():
    configured = os.environ.get("AISTUDIO_UNIRIG_SOURCE")
    if not configured:
        raise RuntimeError("AISTUDIO_UNIRIG_SOURCE must identify the installed, pinned UniRig source.")
    source = Path(configured).resolve()
    if not (source / "nodes" / "unirig" / "direct.py").is_file():
        raise FileNotFoundError("The installed UniRig native implementation is missing.")
    return source


def native_engine():
    source = dependency_directory()
    # Import only the native inference package. Its plugin entry point invokes
    # comfy-env installation and its FBX wrappers import Blender; neither is
    # part of this model-patcher and GLB path.
    namespace = "aistudio_unirig_native"
    location = source / "nodes" / "unirig"
    if namespace not in sys.modules:
        package = ModuleType(namespace)
        package.__path__ = [str(location)]
        package.__package__ = namespace
        sys.modules[namespace] = package
    elif Path(sys.modules[namespace].__path__[0]).resolve() != location:
        raise RuntimeError("The UniRig dependency changed within the active process; restart ComfyUI.")
    direct = importlib.import_module(f"{namespace}.direct")
    from .attention import sdpa_attention, sdpa_attention_flat, sdpa_varlen

    # Patch only this private dependency namespace. The pinned sparse package's
    # SDPA fallback builds a quadratic mask across every vertex; independent
    # patch batching preserves that attention while bounding its working set.
    michelangelo = importlib.import_module(f"{namespace}.michelangelo_encoder")
    skin = importlib.import_module(f"{namespace}.unirig_skin")
    point_transformer = importlib.import_module(f"{namespace}.ptv3_encoder")
    michelangelo.comfy_attention = sdpa_attention
    # torch_cluster's farthest point sampling has no bfloat16 kernel; it only
    # returns indices, so sample in float32 and keep the encoder's dtype.
    if not getattr(michelangelo.fps, "aistudio_float32", False):
        sample = michelangelo.fps

        def fps_float32(src, *args, **kwargs):
            return sample(src.float(), *args, **kwargs)

        fps_float32.aistudio_float32 = True
        michelangelo.fps = fps_float32
    skin.comfy_attention_flat = sdpa_attention_flat
    point_transformer.dispatch_varlen_attention = sdpa_varlen
    return direct


def mixamo_labels(names):
    # The pinned upstream mapping remains authoritative without importing the
    # Blender-dependent skeleton extraction node module.
    tree = ast.parse((dependency_directory() / "nodes" / "skeleton_extraction.py").read_text(encoding="utf-8"))
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "VROID_TO_MIXAMO_BONE_MAP" for target in statement.targets):
            mapping = ast.literal_eval(statement.value)
            return [mapping.get(str(name), str(name)) for name in names]
    raise RuntimeError("The pinned UniRig Mixamo bone mapping is missing.")


def _sample_skeleton(direct, mm, vertices, faces, skeleton_model, seed, attempts, precision, attn_backend):
    """Sample the autoregressive skeleton until it emits the full hand part.

    The VRoid vocabulary is a 22-bone body part plus a 30-bone hand part.
    On surfaces with fused fingers the model often stops after the body, or
    emits an incomplete hand part that UniRig's labeller rejects. Keep the
    first complete 52-bone skeleton; otherwise fall back to the first clean
    body-only skeleton and report that the hands have no finger bones.
    """
    body = None
    counts = []
    for attempt in range(attempts):
        native_seed = (seed + attempt) % (2 ** 32)
        np.random.seed(native_seed)
        mm.throw_exception_if_processing_interrupted()
        try:
            skeleton, normalization = direct.predict_skeleton_from_mesh(
                vertices=vertices, faces=faces, skeleton_checkpoint=str(skeleton_model),
                num_samples=2048, cls="vroid", max_new_tokens=2048, seed=native_seed,
                dtype=precision, attn_backend=attn_backend,
            )
        except AssertionError:
            counts.append("partial hands")
            continue
        names = [str(name) for name in skeleton.get("names") or ()]
        generic = sum(name.startswith("bone_") for name in names)
        counts.append(len(names) if not generic else f"{len(names)} ({generic} unlabeled)")
        if len(names) == 52 and not generic:
            return skeleton, normalization, {"skeleton": "body+fingers", "attempts": attempt + 1, "bone_counts": counts}
        if len(names) == 22 and not generic and body is None:
            body = (skeleton, normalization)
    if body is None:
        raise ValueError(f"UniRig produced no usable skeleton in {attempts} attempts: {counts}.")
    return body[0], body[1], {"skeleton": "body only (no finger bones)", "attempts": attempts, "bone_counts": counts}


def predict_rig(vertices, normals, faces, skeleton_model, skin_model, seed, precision, attn_backend, voxel_grid_size, source_front="+z", skeleton_attempts=12):
    import comfy.model_management as mm
    import torch

    direct = native_engine()
    rotation = SOURCE_TO_UNIRIG[source_front]
    vertices = vertices @ rotation.T
    normals = normals @ rotation.T
    device = mm.get_torch_device()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            torch.default_generator.manual_seed(int(seed))
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(int(seed))
            skeleton, normalization, report = _sample_skeleton(
                direct, mm, vertices, faces, skeleton_model, int(seed), skeleton_attempts, precision, attn_backend)
            joints = np.asarray(skeleton.get("joints"), dtype=np.float32)
            parent_values = skeleton.get("parents")
            if parent_values is None:
                raise ValueError("UniRig did not produce a skeleton hierarchy.")
            parents = np.asarray([-1 if parent is None else int(parent) for parent in parent_values], dtype=np.int64)
            names = skeleton.get("names")
            if names is None:
                raise ValueError("UniRig did not produce skeleton joint labels.")
            names = mixamo_labels(names)
            _hierarchy(joints, parents, names)
            center = np.asarray(normalization["center"], dtype=np.float32)
            scale = float(normalization["scale"])
            if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(scale) or scale <= 0:
                raise ValueError("UniRig returned invalid mesh normalization.")
            normalized = ((vertices - center) / scale).astype(np.float32)
            mm.throw_exception_if_processing_interrupted()
            tails = skeleton.get("tails")
            if tails is None:
                tails = joints.copy()
                for index, parent in enumerate(parents):
                    children = np.flatnonzero(parents == index)
                    if len(children):
                        tails[index] = joints[children].mean(axis=0)
                    elif parent >= 0:
                        tails[index] = joints[index] + (joints[index] - joints[parent]) * 0.3
            weights = direct.predict_skinning(
                vertices=normalized, normals=normals, faces=faces, joints=joints,
                parents=parents, tails=np.asarray(tails, dtype=np.float32),
                checkpoint_path=str(skin_model), voxel_grid_size=int(voxel_grid_size),
                dtype=precision, attn_backend=attn_backend,
            )
            mm.throw_exception_if_processing_interrupted()
            return (joints * scale + center) @ rotation, parents, names, np.asarray(weights), report
    finally:
        np.random.set_state(numpy_state)
