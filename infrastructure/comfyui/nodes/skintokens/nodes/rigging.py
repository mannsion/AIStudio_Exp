import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile

from ..validation.transfer import validate_transfer


def _upstream():
    """Puts the pinned SkinTokens package (`skintokens`, baked into the image outside the custom node path) on the path."""
    source = os.environ.get("AISTUDIO_SKINTOKENS_SOURCE", "")
    if not source or not (Path(source) / "skintokens" / "__init__.py").is_file():
        raise FileNotFoundError("The pinned SkinTokens package is missing (AISTUDIO_SKINTOKENS_SOURCE); rebuild the ComfyUI image.")
    if source not in sys.path:
        sys.path.insert(0, source)


# A mesh a job brought, uploaded like a picture (`aistudio/<hash>-mesh.glb [temp]`).
_JOB_FILE = re.compile(r"aistudio/[A-Za-z0-9_-]+\.glb \[temp\]")
CONVENTIONS = ("Mixamo", "none")
MAX_JOINTS = 256


def _source_path(input_filename):
    import folder_paths

    if isinstance(input_filename, str) and _JOB_FILE.fullmatch(input_filename):
        source = Path(folder_paths.get_annotated_filepath(input_filename)).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Missing source GLB: {input_filename}.")
        return source
    if not isinstance(input_filename, str) or not re.fullmatch(r"[A-Za-z0-9_-]+\.glb", input_filename):
        raise ValueError("SkinTokens source must be a plain GLB filename from the output directory.")
    if input_filename == "character-skinned.glb":
        raise ValueError("SkinTokens requires the raw source, not its skinned output.")
    output = Path(folder_paths.get_output_directory()).resolve()
    source = (output / input_filename).resolve()
    if source.parent != output or not source.is_file():
        raise FileNotFoundError(f"Missing source GLB: {input_filename}.")
    return source


def parse_skeleton(text):
    """A skeleton given as JSON: `[{"name", "parent", "head"}]`, parents before children, one root, heads in the mesh's frame."""
    try:
        joints = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"The skeleton is not JSON: {error}.") from None
    if not isinstance(joints, list) or not 2 <= len(joints) <= MAX_JOINTS:
        raise ValueError(f"The skeleton must be a list of 2 to {MAX_JOINTS} joints.")
    names, parsed = set(), []
    for index, joint in enumerate(joints):
        if not isinstance(joint, dict):
            raise ValueError(f"Skeleton joint {index} is not an object.")
        name, parent, head = joint.get("name"), joint.get("parent"), joint.get("head")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,63}", name) or name in names:
            raise ValueError(f"Skeleton joint {index} needs a unique plain name.")
        if isinstance(parent, bool) or not isinstance(parent, int) or not -1 <= parent < index or (parent == -1) != (index == 0):
            raise ValueError(f"Skeleton joint {name} must name an earlier parent; only the first joint is the root.")
        if (not isinstance(head, list) or len(head) != 3
                or not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in head)):
            raise ValueError(f"Skeleton joint {name} needs a head of three finite numbers.")
        names.add(name)
        parsed.append({"name": name, "parent": parent, "head": [float(value) for value in head]})
    return parsed


def skeleton_glb(vertices, faces, joints, target):
    """The surface with our skeleton as its armature, every vertex bound to the root: what upstream reads with `use_skeleton`.
    Without joints, the bare surface in the same vertex order: what the rig is transferred onto."""
    import numpy as np
    from pygltflib import Accessor, Attributes, Buffer, BufferView, GLTF2, Mesh, Node, Primitive, Scene, Skin

    vertices = np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1, 3)
    faces = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1)
    count = len(vertices)
    if count == 0 or len(faces) == 0 or len(faces) % 3 or int(faces.max()) >= count:
        raise ValueError("The surface has no whole triangles.")
    arrays = [(vertices, 5126, "VEC3", 34962), (faces, 5125, "SCALAR", 34963)]
    if joints:
        heads = np.array([joint["head"] for joint in joints], dtype=np.float64)
        weights = np.zeros((count, 4), dtype=np.float32)
        weights[:, 0] = 1
        inverse_bind = np.tile(np.eye(4, dtype=np.float32), (len(joints), 1, 1))
        inverse_bind[:, :3, 3] = -heads
        arrays += [
            (np.zeros((count, 4), dtype=np.uint16), 5123, "VEC4", 34962),
            (weights, 5126, "VEC4", 34962),
            # glTF matrices are column-major
            (np.ascontiguousarray(inverse_bind.transpose(0, 2, 1)).reshape(-1, 16), 5126, "MAT4", None),
        ]
    model, blob = GLTF2(), bytearray()
    for index, (array, component, kind, target_type) in enumerate(arrays):
        data = np.ascontiguousarray(array).tobytes()
        model.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data), target=target_type))
        extra = {"min": vertices.min(axis=0).tolist(), "max": vertices.max(axis=0).tolist()} if index == 0 else {}
        model.accessors.append(Accessor(bufferView=index, componentType=component, count=len(array), type=kind, **extra))
        blob.extend(data)
        while len(blob) % 4:
            blob.append(0)
    if not joints:
        model.meshes = [Mesh(primitives=[Primitive(attributes=Attributes(POSITION=0), indices=1, mode=4)])]
        model.nodes = [Node(name="surface", mesh=0)]
        model.scenes = [Scene(nodes=[0])]
    else:
        model.meshes = [Mesh(primitives=[Primitive(attributes=Attributes(POSITION=0, JOINTS_0=2, WEIGHTS_0=3), indices=1, mode=4)])]
        model.nodes = [Node(name="surface", mesh=0, skin=0)]
        for index, joint in enumerate(joints):
            parent = joint["parent"]
            local = heads[index] - (heads[parent] if parent >= 0 else 0)
            model.nodes.append(Node(name=joint["name"], translation=[float(value) for value in local]))
            if parent >= 0:
                model.nodes[parent + 1].children.append(index + 1)
        model.skins = [Skin(joints=list(range(1, len(joints) + 1)), skeleton=1, inverseBindMatrices=4)]
        model.scenes = [Scene(nodes=[0, 1])]
    model.scene = 0
    model.buffers = [Buffer(byteLength=len(blob))]
    model.set_binary_blob(bytes(blob))
    model.save_binary(str(target))


def skin_joint_names(path):
    """The joint names of a GLB's first skin, in skin order."""
    from pygltflib import GLTF2

    model = GLTF2().load_binary(str(path))
    if not model.skins:
        raise ValueError("SkinTokens returned a GLB without a skin.")
    return [model.nodes[node].name for node in model.skins[0].joints]


def check_skeleton_kept(joints, names):
    """Upstream solved the weights for exactly our bones, names kept; anything else is refused."""
    expected = sorted(joint["name"] for joint in joints)
    if sorted(names) != expected:
        missing = sorted(set(expected) - set(names))
        extra = sorted(set(names) - set(expected))
        raise ValueError(f"SkinTokens changed the given skeleton (missing {missing[:8]}, added {extra[:8]}).")


def _world_surface(source):
    import trimesh

    mesh = trimesh.load(source, force="mesh", process=False)
    if len(mesh.faces) == 0:
        raise ValueError("The source GLB has no triangles.")
    return mesh.vertices, mesh.faces


class AIStudioSkinTokensLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("SKINTOKENS_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "AIStudio/SkinTokens"

    def load(self):
        import comfy.model_management as mm
        import folder_paths

        _upstream()
        from skintokens.comfy_model import wrap_for_comfy
        from skintokens.model_loader import load_model

        models = Path(folder_paths.models_dir) / "skintokens"
        bundle = load_model(models_dir=models, device=mm.unet_offload_device(), download=False)
        return (wrap_for_comfy(bundle),)


class AIStudioSkinTokensRig:
    OUTPUT_FILENAME = "character-skinned.glb"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("SKINTOKENS_MODEL",),
                "input_filename": ("STRING", {"default": "character.glb"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "use_postprocess": ("BOOLEAN", {"default": True}),
                "clean_weights": ("BOOLEAN", {"default": True}),
                "top_k": ("INT", {"default": 5, "min": 1, "max": 200}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 5.0}),
                "repetition_penalty": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 5.0}),
                "num_beams": ("INT", {"default": 10, "min": 1, "max": 50}),
                "convention": (list(CONVENTIONS), {"default": "Mixamo"}),
            },
            "optional": {
                # our joints as JSON (parse_skeleton); empty: TokenRig proposes the skeleton
                "skeleton_json": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("FILE_3D_GLB",)
    RETURN_NAMES = ("skinned_glb",)
    FUNCTION = "rig"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/SkinTokens"

    @classmethod
    def IS_CHANGED(cls, input_filename, **kwargs):
        _source_path(input_filename)
        # The fixed export may have been deleted or replaced outside ComfyUI.
        # Always execute its publisher, including when the inputs are unchanged.
        return float("nan")

    def rig(self, model, input_filename, seed, use_postprocess, clean_weights,
            top_k, top_p, temperature, repetition_penalty, num_beams, convention="Mixamo", skeleton_json=""):
        import comfy.model_management as mm
        import folder_paths
        import numpy as np
        import torch

        _upstream()
        from skintokens import infer, relabel, weight_repair
        from skintokens.comfy_types import make_file3d
        from skintokens.transfer import transfer_rigging

        source = _source_path(input_filename)
        if convention not in CONVENTIONS:
            raise ValueError(f"SkinTokens convention must be one of {', '.join(CONVENTIONS)}.")
        skeleton = parse_skeleton(skeleton_json) if isinstance(skeleton_json, str) and skeleton_json.strip() else None
        original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        output = Path(folder_paths.get_output_directory()).resolve()
        target = output / self.OUTPUT_FILENAME
        np_state, random_state = np.random.get_state(), random.getstate()
        staging = None
        try:
            if getattr(model, "patcher", None) is not None:
                mm.load_models_gpu([model.patcher], memory_required=14 * 1024 ** 3)
            bundle = model.prepare()
            with tempfile.TemporaryDirectory(prefix="aistudio-skintokens-") as temporary:
                # with our skeleton, upstream reads it as the file's armature and solves only the weights, names kept;
                # the rig then goes onto the same surface without that armature (world-baked, geometry only)
                rigged_input = surface = source
                if skeleton is not None:
                    vertices, faces = _world_surface(source)
                    rigged_input = Path(temporary) / "skeleton-input.glb"
                    surface = Path(temporary) / "surface.glb"
                    skeleton_glb(vertices, faces, skeleton, rigged_input)
                    skeleton_glb(vertices, faces, None, surface)
                generated = Path(temporary) / "rigged.glb"
                device = mm.get_torch_device()
                devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.default_generator.manual_seed(int(seed))
                    for device_index in devices:
                        torch.cuda.default_generators[device_index].manual_seed(int(seed))
                    np.random.seed(int(seed) % (2 ** 32))
                    random.seed(int(seed))
                    # upstream's own pipeline (its SkinTokensRig node): inference, relabel, transfer, weight repair
                    rigged = infer.rig_glb(
                        bundle, str(rigged_input), use_skeleton=skeleton is not None, use_postprocess=bool(use_postprocess),
                        generate_kwargs={
                            "top_k": int(top_k), "top_p": float(top_p), "temperature": float(temperature),
                            "repetition_penalty": float(repetition_penalty), "num_beams": int(num_beams),
                        },
                    )
                    if skeleton is not None and len(getattr(rigged, "joints", ())) == len(skeleton):
                        rigged.joint_names = [joint["name"] for joint in skeleton]
                    if skeleton is None and convention != "none":
                        relabel.relabel_asset(rigged, convention="mixamo", with_fingers=True)
                    transfer_rigging(rigged, str(surface), str(generated))
                    if clean_weights:
                        weight_repair.repair_glb(str(generated), str(generated))
                validation = validate_transfer(surface, generated)
                if skeleton is not None:
                    check_skeleton_kept(skeleton, skin_joint_names(generated))
                if hashlib.sha256(source.read_bytes()).hexdigest() != original_hash:
                    raise RuntimeError("The source mesh changed during SkinTokens generation; run rigging again.")
                with tempfile.NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as stream:
                    staging = Path(stream.name)
                shutil.copyfile(generated, staging)
                os.replace(staging, target)
                staging = None
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            return {
                "ui": {
                    "files": [{"filename": self.OUTPUT_FILENAME, "subfolder": "", "type": "output"}],
                    "validation": [{**validation, "sha256": digest, "source_sha256": original_hash}],
                },
                "result": (make_file3d(str(target), "glb"),),
            }
        finally:
            np.random.set_state(np_state)
            random.setstate(random_state)
            if staging is not None:
                staging.unlink(missing_ok=True)
