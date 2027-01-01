"""The rig's file: `character.glb` written as plain glTF 2.0 JSON and one binary chunk, read back, posed from its own data and
checked the way three.js's GLTFLoader and the Khronos validator read it.

Written (`write`):
- Nodes: one per joint (the carrier's bone names, parents before children, local TRS of the bind pose), `skin` (the skinned mesh,
  at the scene root beside the root joint), the inner skinned parts by name (`teeth`, `tongue`: the same skin and face shapes,
  COLOR_0 linear, materials of their names, every clip's weights channel on each) and per eye a node `eye_L` / `eye_R` under its eye joint (meshes `eye_L`/`eye_R`: the
  globe, its front the cornea's bulge) and the lids' shade beside it (`eye_L_shade` / `eye_R_shade`, under the eye joint's parent,
  so it does not turn with the eye: COLOR_0 black with the shade's opacity), rotated so the mesh's own axes are the character
  frame's (gaze +Z), and, when given,
  `hair` (the hair model's cards, anatomy/grow/hair.py): a skinned node of the same skin at the scene root, its joints the head
  and the hair chains' joints (`hair_<c>_<k>`, appended to the joints under the head), POSITION, NORMAL, TEXCOORD_0, COLOR_0,
  JOINTS_0, WEIGHTS_0 and no face shapes; material `hair` (its Surface: the strand tile times the cards' colours, double sided),
  and the inner part `scalp` (the hair's roots, on the skin's joints and face shapes; its Surface blended).
- The skin's primitive: POSITION, NORMAL, TEXCOORD_0 (v flipped to glTF's top-left origin), JOINTS_0 (unsigned bytes or shorts),
  WEIGHTS_0 (floats summing to one), TANGENT when its material has a normal map, indices, and one morph target per face shape
  (POSITION offsets, with bounds; with `sparse`, glTF's sparse accessor over zeros where that is smaller: only the vertices the
  shape moves, a target that moves none no buffer view at all) named in the mesh's `extras.targetNames` (three.js:
  `morphTargetDictionary`), default weights 0.
- The skin (`skins[0]`): every joint, inverse bind matrices (column-major), skeleton the root joint.
- Materials `skin` (the albedo when given, else SKIN_TONE; the skin's normal map as its normalTexture when given), `eye` (the iris texture, opaque and smooth: EYE_ROUGHNESS) and
  `eyeSocket` (the conjunctiva at the eyes' corners: rough, BLEND, its colours and opacity the vertices', EYE_SOCKET_ROUGHNESS) and
  `eyeShade` (BLEND, black, its opacity the vertices' COLOR_0 alpha, KHR_materials_unlit: a viewer that reads it darkens what is
  behind by the opacity alone; one that does not lights a black surface, nearly the same). Images are PNG in buffer views.
- Animations, one per clip, with the clip's `extras` (a dict, when it has one: the walk's `groundSpeed`): a translation channel on
  the root joints (their bind place plus the clip's root offset, `Clip.root()`) and a rotation channel for every joint (a joint the clip does not move gets two keys, so switching clips
  in a mixer never leaves a joint where the last clip put it) and a `weights` channel on `skin`, LINEAR.
Every buffer view starts on a 4-byte boundary; vertex attributes have their own views with the ARRAY_BUFFER target, indices the
ELEMENT_ARRAY_BUFFER target, the rest none.

`write_wearable` writes parts on their own (`hair.cards.glb`): the joints, a skinned mesh node a part, each with its own
material. A part's own material is a `Surface` (textures, roughness, KHR_materials_anisotropy, alpha blending), written by
`_surface_material` and read back by `read_surface`; the file then lists KHR_materials_anisotropy and KHR_materials_specular
in `extensionsUsed`, never in `extensionsRequired`, so a viewer without them still draws the part.

Read (`read`) with pygltflib, posed (`pose_at`: a clip's channels sampled at a time, joint world matrices from the nodes' TRS,
morphs then skinning exactly as glTF defines them) and checked (`problems`: accessor ranges, alignment, bounds, finiteness,
indices, joints, weights, morph and animation shapes, the node tree).
"""
from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from anatomy.gltf_rig import COMPONENTS, WIDTHS, quaternion_to_matrix
from anatomy.gltf_rig import accessor as _dense_accessor
from anatomy.grow import rig as R

FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
SKIN_TONE = [0.80, 0.63, 0.53, 1.0]
# the eye's roughness: smooth enough that a viewer's key light makes one small sharp highlight on the cornea and the room's light
# does not spread over the black pupil (0.3 drew a soft grey disc over every pupil in the studio's viewer)
EYE_ROUGHNESS = 0.03
EYE_SOCKET_ROUGHNESS = 0.25   # moist conjunctiva and caruncle at the eyes' corners


@dataclass
class EyePart:
    name: str                # node and mesh name, "eye_L"
    joint: int               # the eye joint it hangs from
    centre: np.ndarray       # (3,) world, the joint's head
    primitives: list[tuple]  # (vertices around the centre, faces, uv or None, material[, colours (n, 4) linear RGBA])


@dataclass
class Surface:
    """A part's own material (the hair's cards and scalp): its textures (uint8 pictures; `base` sRGB, RGB or RGBA, multiplied by
    the part's COLOR_0 when it has one), roughness, glTF's KHR_materials_anisotropy (`anisotropy` its strength, `rotation`
    radians from the UVs' u), KHR_materials_specular's `specular` (less than 1 dims the reflection a black hair would otherwise show grey),
    alpha blending or masking (`mask`, `cutoff`) and sides. `repeat`: the textures tile (sampler 0), else they are clamped (sampler 2)."""
    base: np.ndarray | None = None
    normal: np.ndarray | None = None
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)  # linear base colour factor
    roughness: float = 0.5
    normal_scale: float = 1.0
    anisotropy: float = 0.0
    rotation: float = 0.0
    specular: float = 1.0    # KHR_materials_specular's factor on the dielectric reflection (1: glTF's own)
    blend: bool = False
    mask: bool = False       # alphaMode MASK: the base picture's alpha cuts the surface at `cutoff` (the viewer draws it with alpha to coverage)
    cutoff: float = 0.5
    double_sided: bool = False
    repeat: bool = True


@dataclass
class SkinMesh:
    vertices: np.ndarray     # (V, 3)
    normals: np.ndarray      # (V, 3)
    uv: np.ndarray | None    # (V, 2) OpenGL convention (v up); None for a part coloured by its vertices
    faces: np.ndarray        # (F, 3)
    joint_ids: np.ndarray    # (V, 4)
    weights: np.ndarray      # (V, 4)
    morph_names: list[str]
    morphs: np.ndarray       # (A, V, 3)
    name: str = "skin"       # node and mesh name
    colors: np.ndarray | None = None  # (V, 3) sRGB 0..1 (COLOR_0, stored linear), for the inner parts
    material: str = "skin"
    surface: Surface | None = None  # its own material (the hair's cards and scalp); None: the material named `material`
    tangents: np.ndarray | None = None  # (V, 4) TANGENT (xyz along +u, w the handedness), with a normal map on its material


def weights32(w: np.ndarray) -> np.ndarray:
    """Weights stored as float32 summing to one in float32 (the rounding put on the largest)."""
    w32 = np.maximum(np.asarray(w, np.float64), 0.0).astype(np.float32)
    if len(w32):
        rows = np.arange(len(w32))
        top = np.argmax(w32, axis=1)
        w32[rows, top] += np.float32(1.0) - w32.sum(axis=1, dtype=np.float32)
        w32 = np.maximum(w32, np.float32(0.0))
    return w32


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def accessor(gltf: Any, blob: bytes, index: int) -> np.ndarray:
    """An accessor's values as `anatomy.gltf_rig.accessor` gives them, a sparse one (or one with no buffer view: zeros) included."""
    a = gltf.accessors[index]
    sparse = a.sparse
    if a.bufferView is not None and not (sparse is not None and _field(sparse, "count")):
        return _dense_accessor(gltf, blob, index)
    dtype = np.dtype(COMPONENTS[a.componentType]).newbyteorder("<")
    width = WIDTHS[a.type]
    if a.bufferView is not None:
        out = _dense_accessor(gltf, blob, index).astype(dtype)
    else:
        out = np.zeros((a.count, width), dtype)
    if sparse is not None and _field(sparse, "count"):
        k = int(_field(sparse, "count"))
        ind, val = _field(sparse, "indices"), _field(sparse, "values")
        iv = gltf.bufferViews[_field(ind, "bufferView")]
        it = np.dtype(COMPONENTS[_field(ind, "componentType")]).newbyteorder("<")
        rows = np.frombuffer(blob, it, count=k, offset=(iv.byteOffset or 0) + (_field(ind, "byteOffset") or 0)).astype(np.int64)
        vv = gltf.bufferViews[_field(val, "bufferView")]
        values = np.frombuffer(blob, dtype, count=k * width, offset=(vv.byteOffset or 0) + (_field(val, "byteOffset") or 0))
        out[rows] = values.reshape(k, width)
    return out.astype(np.float64) if a.componentType == FLOAT else out.astype(np.int64)


def _png(image: np.ndarray) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.asarray(image, np.uint8)).save(out, format="PNG", compress_level=6)
    return out.getvalue()


class _Builder:
    def __init__(self, sparse: bool = False):
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []
        self.sparse = sparse  # morph targets stored sparse where that is smaller

    def add_morph(self, values: np.ndarray) -> int:
        """A morph target's POSITION offsets (n, 3): sparse (only the rows that move, glTF's sparse accessor over zeros) when
        `sparse` is set and that is smaller, no buffer view at all when nothing moves, else dense."""
        arr = np.asarray(values, np.float64).astype(np.float32)
        rows = np.flatnonzero(np.abs(arr).max(axis=1) > 0) if self.sparse else None
        if rows is None or len(rows) * 16 >= arr.size * 4:
            return self.add(arr, "VEC3", target=ARRAY_BUFFER, bounds=True)
        acc: dict[str, Any] = {"componentType": FLOAT, "count": int(len(arr)), "type": "VEC3",
                               "min": [float(x) for x in arr.min(axis=0)], "max": [float(x) for x in arr.max(axis=0)]}
        if len(rows):
            index_type = USHORT if len(arr) < 65536 else UINT
            index_dtype = np.dtype(COMPONENTS[index_type]).newbyteorder("<")
            acc["sparse"] = {"count": int(len(rows)),
                             "indices": {"bufferView": self.view(rows.astype(index_dtype).tobytes()), "componentType": index_type},
                             "values": {"bufferView": self.view(np.ascontiguousarray(arr[rows]).astype("<f4").tobytes())}}
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def view(self, raw: bytes, target: int | None = None) -> int:
        self.data += b"\0" * (-len(self.data) % 4)
        entry = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        self.data += raw
        self.views.append(entry)
        return len(self.views) - 1

    def add(self, values: np.ndarray, kind: str, component: int = FLOAT, target: int | None = None, bounds: bool = False) -> int:
        dtype = np.dtype(COMPONENTS[component]).newbyteorder("<")
        arr = np.ascontiguousarray(np.asarray(values).reshape(len(values), -1).astype(dtype))
        if kind == "MAT4":
            arr = np.ascontiguousarray(np.asarray(values, np.float64).transpose(0, 2, 1).reshape(len(values), 16).astype(dtype))
        acc = {"bufferView": self.view(arr.tobytes(), target), "componentType": component, "count": int(len(arr)), "type": kind}
        if bounds:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
            if component != FLOAT:
                acc["min"] = [int(x) for x in acc["min"]]
                acc["max"] = [int(x) for x in acc["max"]]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def _linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, np.float64), 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


INNER_MATERIALS = {"teeth": 0.16, "tongue": 0.24}  # glossy enamel teeth, naturally moist tongue
HAIR_RGB = [0.23, 0.16, 0.13]  # sRGB: the hair's colour when its cards came without an atlas


def _skinned(b: _Builder, part: SkinMesh, material: int, joints: int) -> dict:
    """A skinned part's mesh (its accessors added to `b`)."""
    n = len(part.vertices)
    attrs = {"POSITION": b.add(part.vertices, "VEC3", target=ARRAY_BUFFER, bounds=True),
             "NORMAL": b.add(part.normals, "VEC3", target=ARRAY_BUFFER)}
    if part.uv is not None:
        attrs["TEXCOORD_0"] = b.add(np.stack([part.uv[:, 0], 1.0 - part.uv[:, 1]], axis=1), "VEC2", target=ARRAY_BUFFER)
    if part.colors is not None:
        attrs["COLOR_0"] = b.add(_linear(part.colors[:, :3]), "VEC3", target=ARRAY_BUFFER)
    if part.tangents is not None:
        attrs["TANGENT"] = b.add(part.tangents, "VEC4", target=ARRAY_BUFFER)
    attrs["JOINTS_0"] = b.add(part.joint_ids, "VEC4", UBYTE if joints < 256 else USHORT, ARRAY_BUFFER)
    attrs["WEIGHTS_0"] = b.add(part.weights, "VEC4", target=ARRAY_BUFFER)
    index_type = USHORT if n < 65535 else UINT
    primitive = {"attributes": attrs, "indices": b.add(part.faces.reshape(-1), "SCALAR", index_type, ELEMENT_ARRAY_BUFFER),
                 "material": material, "mode": 4}
    mesh = {"name": part.name, "primitives": [primitive]}
    if len(part.morph_names):
        primitive["targets"] = [{"POSITION": b.add_morph(m)} for m in part.morphs]
        mesh["weights"] = [0.0] * len(part.morph_names)
        mesh["extras"] = {"targetNames": list(part.morph_names)}
    return mesh


SAMPLERS = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497},   # 0: mipmapped, tiling
            {"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071},   # 1: linear, clamped
            {"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]   # 2: mipmapped, clamped
ANISOTROPY = "KHR_materials_anisotropy"
SPECULAR = "KHR_materials_specular"


def _surface_material(b: _Builder, name: str, s: Surface, images: list, textures: list) -> dict:
    """A part's own material (Surface): its pictures as PNG textures, KHR_materials_anisotropy and KHR_materials_specular
    when it has them (a viewer without them draws the rest)."""
    sampler = 0 if s.repeat else 2

    def texture(picture: np.ndarray, kind: str) -> dict:
        images.append({"bufferView": b.view(_png(picture)), "mimeType": "image/png", "name": f"{name}-{kind}"})
        textures.append({"source": len(images) - 1, "sampler": sampler})
        return {"index": len(textures) - 1}

    pbr: dict[str, Any] = {"baseColorFactor": [float(x) for x in s.color] + [1.0], "metallicFactor": 0.0,
                           "roughnessFactor": float(s.roughness)}
    if s.base is not None:
        pbr["baseColorTexture"] = texture(s.base, "base")
    out: dict[str, Any] = {"name": name, "pbrMetallicRoughness": pbr, "doubleSided": bool(s.double_sided)}
    if s.normal is not None:
        out["normalTexture"] = {**texture(s.normal, "normal"), "scale": float(s.normal_scale)}
    if s.blend:
        out["alphaMode"] = "BLEND"
    elif s.mask:
        out["alphaMode"] = "MASK"
        out["alphaCutoff"] = float(s.cutoff)
    if s.anisotropy > 0:
        out.setdefault("extensions", {})[ANISOTROPY] = {"anisotropyStrength": float(s.anisotropy),
                                                        "anisotropyRotation": float(s.rotation)}
    if s.specular != 1.0:
        out.setdefault("extensions", {})[SPECULAR] = {"specularFactor": float(s.specular)}
    return out


def _uses(materials: list[dict]) -> list[str]:
    return sorted({k for m in materials for k in (m.get("extensions") or {})})


def read_surface(gltf: Any, blob: bytes, index: int | None) -> Surface | None:
    """A material written by _surface_material back as a Surface (its pictures decoded); None for no material."""
    from PIL import Image

    if index is None:
        return None
    m = gltf.materials[index]

    def picture(ref: Any) -> np.ndarray | None:
        if ref is None:
            return None
        k = ref["index"] if isinstance(ref, dict) else ref.index
        view = gltf.bufferViews[gltf.images[gltf.textures[k].source].bufferView]
        start = view.byteOffset or 0
        return np.asarray(Image.open(io.BytesIO(blob[start:start + view.byteLength])))

    pbr = m.pbrMetallicRoughness
    ext = (m.extensions or {}).get(ANISOTROPY) or {}
    sampler = None
    for ref in (pbr.baseColorTexture if pbr else None, m.normalTexture):
        if ref is not None:
            k = ref["index"] if isinstance(ref, dict) else ref.index
            sampler = gltf.textures[k].sampler
            break
    normal = m.normalTexture
    return Surface(base=picture(pbr.baseColorTexture if pbr else None), normal=picture(normal),
                   color=tuple(float(x) for x in ((pbr.baseColorFactor if pbr and pbr.baseColorFactor else [1.0, 1.0, 1.0]))[:3]),
                   roughness=float(pbr.roughnessFactor if pbr and pbr.roughnessFactor is not None else 1.0),
                   normal_scale=float((normal["scale"] if isinstance(normal, dict) else normal.scale) or 1.0) if normal is not None else 1.0,
                   anisotropy=float(ext.get("anisotropyStrength", 0.0)), rotation=float(ext.get("anisotropyRotation", 0.0)),
                   specular=float(((m.extensions or {}).get(SPECULAR) or {}).get("specularFactor", 1.0)),
                   blend=m.alphaMode == "BLEND", mask=m.alphaMode == "MASK",
                   cutoff=float(0.5 if m.alphaCutoff is None else m.alphaCutoff), double_sided=bool(m.doubleSided), repeat=sampler != 2)


def write(path: str | Path, joints: R.Joints, skin: SkinMesh, eyes: list[EyePart], clips: list, albedo: np.ndarray | None,
          eye_texture: np.ndarray, extras: dict[str, Any] | None = None, hair: SkinMesh | None = None,
          inner: list[SkinMesh] = (), normal_map: np.ndarray | None = None, sparse: bool = False,
          eye_texture_r: np.ndarray | None = None, orm_map: np.ndarray | None = None) -> int:
    """Writes character.glb; returns its size in bytes. `inner` are further skinned parts on the same joints with the same face
    shapes (the teeth, tongue, lashes, scalp: nodes of their own names); `hair` a skinned part with no face
    shapes and its own texture (the hair cards on the head and the chains' joints). `normal_map` (uint8 RGB, tangent space in
    the frame of the skin's NORMAL and TANGENT) is the skin material's normal texture; the skin must then carry its tangents.
    `orm_map` (uint8 RGB: R=cavity AO, G=anatomical roughness, B=0 metallic) attaches as both `occlusionTexture` and
    `pbrMetallicRoughness.metallicRoughnessTexture` on the skin material.
    `sparse`: morph targets stored as sparse accessors where that is smaller. `eye_texture_r`: the right eye's own iris texture (material
    `eye_R`, its primitives named so), when the two irises are seated differently in their openings; else both use `eye_texture`."""
    if (normal_map is None) != (skin.tangents is None):
        raise ValueError("The skin's normal map and its tangents go together.")
    b = _Builder(sparse)
    B = len(joints.names)
    local = R.local_bind(joints)
    nodes: list[dict] = []
    for k, name in enumerate(joints.names):
        q = R.quaternions(local[k, :3, :3])
        nodes.append({"name": name, "translation": [float(x) for x in local[k, :3, 3]], "rotation": [float(x) for x in q]})
    for k, p in enumerate(joints.parents):
        if p >= 0:
            nodes[p].setdefault("children", []).append(k)
    skin_node = len(nodes)
    nodes.append({"name": "skin", "mesh": 0, "skin": 0})

    images, textures, materials = [], [], []
    samplers = SAMPLERS
    if albedo is not None:
        images.append({"bufferView": b.view(_png(albedo)), "mimeType": "image/png", "name": "albedo"})
        textures.append({"source": 0, "sampler": 0})
        materials.append({"name": "skin", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                                    "roughnessFactor": 1.0 if orm_map is not None else 0.55}})
    else:
        materials.append({"name": "skin", "pbrMetallicRoughness": {"baseColorFactor": SKIN_TONE, "metallicFactor": 0.0,
                                                                    "roughnessFactor": 1.0 if orm_map is not None else 0.55}})
    if normal_map is not None:
        images.append({"bufferView": b.view(_png(normal_map)), "mimeType": "image/png", "name": "skinNormal"})
        textures.append({"source": len(images) - 1, "sampler": 0})
        materials[0]["normalTexture"] = {"index": len(textures) - 1}
    if orm_map is not None:
        images.append({"bufferView": b.view(_png(orm_map)), "mimeType": "image/png", "name": "skinOrm"})
        textures.append({"source": len(images) - 1, "sampler": 0})
        orm_idx = len(textures) - 1
        materials[0]["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": orm_idx}
        materials[0]["occlusionTexture"] = {"index": orm_idx, "strength": 0.72}
    images.append({"bufferView": b.view(_png(eye_texture)), "mimeType": "image/png", "name": "eye"})
    textures.append({"source": len(images) - 1, "sampler": 1})
    materials.append({"name": "eye", "pbrMetallicRoughness": {"baseColorTexture": {"index": len(textures) - 1}, "metallicFactor": 0.0,
                                                               "roughnessFactor": EYE_ROUGHNESS}})
    if eye_texture_r is not None:
        images.append({"bufferView": b.view(_png(eye_texture_r)), "mimeType": "image/png", "name": "eye_R"})
        textures.append({"source": len(images) - 1, "sampler": 1})
        materials.append({"name": "eye_R", "pbrMetallicRoughness": {"baseColorTexture": {"index": len(textures) - 1}, "metallicFactor": 0.0,
                                                                      "roughnessFactor": EYE_ROUGHNESS}})
    materials.append({"name": "eyeSocket", "alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0,
                                                                      "roughnessFactor": EYE_SOCKET_ROUGHNESS}})
    materials.append({"name": "eyeTearline", "alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [0.04, 0.03, 0.03, 1.0], "metallicFactor": 0.0,
                                                                      "roughnessFactor": 0.015}})
    materials.append({"name": "eyeShade", "alphaMode": "BLEND", "extensions": {"KHR_materials_unlit": {}},
                      "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0}})
    for part in ([hair] if hair is not None else []) + list(inner):
        if part.surface is not None and part.material not in {m["name"] for m in materials}:
            materials.append(_surface_material(b, part.material, part.surface, images, textures))
    if hair is not None and hair.material not in {m["name"] for m in materials}:
        materials.append({"name": hair.material, "doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": [float(x) for x in _linear(np.array(HAIR_RGB))] + [1.0], "metallicFactor": 0.0, "roughnessFactor": 0.7}})
    for part in inner:
        if part.material not in {m["name"] for m in materials}:
            materials.append({"name": part.material, "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0,
                                                                              "roughnessFactor": INNER_MATERIALS.get(part.material, 0.5)}})
    material = {m["name"]: i for i, m in enumerate(materials)}

    meshes: list[dict] = []
    skinned_nodes = [skin_node]

    def skinned(part: SkinMesh) -> dict:
        return _skinned(b, part, material[part.material], B)

    meshes.append(skinned(skin))
    for part in inner:
        if list(part.morph_names) != list(skin.morph_names):
            raise ValueError(f"The part {part.name} must carry the skin's face shapes.")
        meshes.append(skinned(part))
        nodes.append({"name": part.name, "mesh": len(meshes) - 1, "skin": 0})
        skinned_nodes.append(len(nodes) - 1)
    rooted = list(skinned_nodes)  # the scene's skinned nodes; only those with the face shapes play the clips' weights
    if hair is not None:
        meshes.append(skinned(hair))
        nodes.append({"name": "hair", "mesh": len(meshes) - 1, "skin": 0})
        rooted.append(len(nodes) - 1)

    for eye in eyes:
        prims = []
        for v, f, euv, mat, *colours in eye.primitives:
            ev = np.asarray(v, np.float64)
            attributes = {"POSITION": b.add(ev, "VEC3", target=ARRAY_BUFFER, bounds=True),
                          "NORMAL": b.add(R.vertex_normals(ev, np.asarray(f, np.int64)), "VEC3", target=ARRAY_BUFFER)}
            if euv is not None:
                attributes["TEXCOORD_0"] = b.add(np.stack([euv[:, 0], 1.0 - euv[:, 1]], 1), "VEC2", target=ARRAY_BUFFER)
            if colours:
                attributes["COLOR_0"] = b.add(np.asarray(colours[0], np.float64), "VEC4", target=ARRAY_BUFFER)
            prims.append({"attributes": attributes,
                          "indices": b.add(np.asarray(f).reshape(-1), "SCALAR", USHORT if len(ev) < 65535 else UINT, ELEMENT_ARRAY_BUFFER),
                          "material": material[mat], "mode": 4})
        meshes.append({"name": eye.name, "primitives": prims})
        bind = joints.bind[eye.joint]
        rot = bind[:3, :3].T
        node = {"name": eye.name, "mesh": len(meshes) - 1, "rotation": [float(x) for x in R.quaternions(rot)],
                "translation": [float(x) for x in rot @ (np.asarray(eye.centre) - bind[:3, 3])]}
        nodes.append(node)
        nodes[eye.joint].setdefault("children", []).append(len(nodes) - 1)

    ibm = b.add(np.linalg.inv(joints.bind), "MAT4")
    roots = [k for k, p in enumerate(joints.parents) if p < 0]
    skins = [{"name": "body", "joints": list(range(B)), "inverseBindMatrices": ibm, "skeleton": roots[0]}]

    animations = []
    A = len(skin.morph_names)
    for clip in clips:
        times = np.asarray(clip.times, np.float64)
        track = b.add(times, "SCALAR", bounds=True)
        ends = b.add(np.array([times[0], times[-1]]), "SCALAR", bounds=True)
        rot = R.local_rotations(joints, clip.deltas)  # (K, B, 3, 3)
        q = R.continuous(R.quaternions(rot))
        samplers_a, channels = [], []
        for k in range(B):
            keys = q[:, k]
            if np.allclose(keys, keys[0], atol=1e-7):
                samplers_a.append({"input": ends, "output": b.add(np.stack([keys[0], keys[0]]), "VEC4"), "interpolation": "LINEAR"})
            else:
                samplers_a.append({"input": track, "output": b.add(keys, "VEC4"), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers_a) - 1, "target": {"node": k, "path": "rotation"}})
        offsets = clip.root() if hasattr(clip, "root") else np.zeros((len(times), 3))  # the root joints' translation: their bind
        for k in roots:  # place plus the clip's offset (two keys when it holds still)
            keys = joints.bind[k, :3, 3] + offsets
            if np.allclose(keys, keys[0], atol=1e-9):
                samplers_a.append({"input": ends, "output": b.add(np.stack([keys[0], keys[0]]), "VEC3"), "interpolation": "LINEAR"})
            else:
                samplers_a.append({"input": track, "output": b.add(keys, "VEC3"), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers_a) - 1, "target": {"node": k, "path": "translation"}})
        if A:
            w = np.asarray(clip.morphs, np.float64)
            if np.allclose(w, w[0], atol=1e-9):
                samplers_a.append({"input": ends, "output": b.add(np.concatenate([w[0], w[0]]), "SCALAR"), "interpolation": "LINEAR"})
            else:
                samplers_a.append({"input": track, "output": b.add(w.reshape(-1), "SCALAR"), "interpolation": "LINEAR"})
            for node in skinned_nodes:  # every part with the face shapes plays the same weights
                channels.append({"sampler": len(samplers_a) - 1, "target": {"node": node, "path": "weights"}})
        animation = {"name": clip.name, "samplers": samplers_a, "channels": channels}
        clip_extras = getattr(clip, "extras", None)
        if clip_extras:  # what the clip says about itself (the walk's ground speed the studio's floor reads)
            if not isinstance(clip_extras, dict):
                raise ValueError(f"The clip {clip.name}'s extras must be a dict.")
            animation["extras"] = json.loads(json.dumps(clip_extras, allow_nan=False))
        animations.append(animation)

    b.data += b"\0" * (-len(b.data) % 4)
    tree: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "aistudio anatomy grow_rig"},
        "scene": 0,
        "scenes": [{"name": "character", "nodes": roots + rooted}],
        "nodes": nodes, "meshes": meshes, "skins": skins, "materials": materials, "textures": textures, "images": images,
        "samplers": samplers, "animations": animations, "accessors": b.accessors, "bufferViews": b.views,
        "buffers": [{"byteLength": len(b.data)}],
    }
    if _uses(materials):
        tree["extensionsUsed"] = _uses(materials)
    if extras:
        tree["scenes"][0]["extras"] = extras
    return _glb(path, tree, b)


def _glb(path: str | Path, tree: dict[str, Any], b: _Builder) -> int:
    text = json.dumps(tree, separators=(",", ":"), allow_nan=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    blob = bytes(b.data)
    total = 12 + 8 + len(text) + 8 + len(blob)
    data = (struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(blob), 0x004E4942) + blob)
    Path(path).write_bytes(data)
    return total


def write_wearable(path: str | Path, joints: R.Joints, parts: list[SkinMesh], extras: dict[str, Any] | None = None) -> int:
    """Skinned parts as a file of their own (`hair.cards.glb`: the cards and the scalp): the joints (local TRS of the bind pose),
    each part a mesh node of its name at the scene root on one skin, each its own material (its Surface). Returns the size in
    bytes."""
    b = _Builder()
    B = len(joints.names)
    local = R.local_bind(joints)
    nodes: list[dict] = []
    for k, name in enumerate(joints.names):
        nodes.append({"name": name, "translation": [float(x) for x in local[k, :3, 3]],
                      "rotation": [float(x) for x in R.quaternions(local[k, :3, :3])]})
    for k, p in enumerate(joints.parents):
        if p >= 0:
            nodes[p].setdefault("children", []).append(k)
    images: list[dict] = []
    textures: list[dict] = []
    materials, meshes, placed = [], [], []
    for part in parts:
        materials.append(_surface_material(b, part.material, part.surface or Surface(), images, textures))
        meshes.append(_skinned(b, part, len(materials) - 1, B))
        nodes.append({"name": part.name, "mesh": len(meshes) - 1, "skin": 0})
        placed.append(len(nodes) - 1)
    roots = [k for k, p in enumerate(joints.parents) if p < 0]
    tree: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "aistudio anatomy grow_hair"},
        "scene": 0,
        "scenes": [{"name": "wearable", "nodes": roots + placed}],
        "nodes": nodes, "meshes": meshes, "materials": materials,
        "skins": [{"name": parts[0].name, "joints": list(range(B)), "inverseBindMatrices": b.add(np.linalg.inv(joints.bind), "MAT4"),
                   "skeleton": roots[0]}],
        "samplers": SAMPLERS,
        "accessors": b.accessors, "bufferViews": b.views, "buffers": [{"byteLength": 0}],
    }
    if images:
        tree["images"], tree["textures"] = images, textures
    if _uses(materials):
        tree["extensionsUsed"] = _uses(materials)
    if extras:
        tree["scenes"][0]["extras"] = extras
    b.data += b"\0" * (-len(b.data) % 4)
    tree["bufferViews"], tree["accessors"] = b.views, b.accessors
    tree["buffers"] = [{"byteLength": len(b.data)}]
    return _glb(path, tree, b)


# ---------------------------------------------------------------------------------------------------------------- reading


@dataclass
class Loaded:
    gltf: Any
    blob: bytes
    parents: np.ndarray              # (nodes,) parent node or -1
    trs: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    skin_node: int
    joints: list[int]                # skin joint node ids
    inverse_bind: np.ndarray         # (B, 4, 4)
    positions: np.ndarray
    faces: np.ndarray
    joint_ids: np.ndarray
    weights: np.ndarray
    morph_names: list[str]
    morphs: np.ndarray               # (A, V, 3)
    rigid: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray | None, int | None, np.ndarray | None]]] = field(default_factory=dict)
    # every unskinned mesh node (the eyes): per primitive (positions, faces, uv, material, colours) in its own frame
    clips: dict[str, dict] = field(default_factory=dict)
    inner: dict[str, dict[str, Any]] = field(default_factory=dict)
    tangents: np.ndarray | None = None  # the skin's TANGENT, when it has one
    # every other skinned node by name (the teeth, the tongue, the hair): positions, faces, joint_ids, weights, morphs, colors, uv
    # (v up, as SkinMesh holds it), material


def read(path: str | Path) -> Loaded:
    from anatomy.gltf_rig import load_gltf, node_parents, node_trs

    gltf, blob = load_gltf(path)
    skinned = [i for i, n in enumerate(gltf.nodes) if n.mesh is not None and n.skin is not None]
    skin_node = next((i for i in skinned if gltf.nodes[i].name == "skin"), skinned[0])
    node = gltf.nodes[skin_node]
    prim = gltf.meshes[node.mesh].primitives[0]
    skin = gltf.skins[node.skin]
    positions = accessor(gltf, blob, prim.attributes.POSITION)
    faces = accessor(gltf, blob, prim.indices).reshape(-1, 3)
    joint_ids = accessor(gltf, blob, prim.attributes.JOINTS_0)
    weights = accessor(gltf, blob, prim.attributes.WEIGHTS_0)
    targets = prim.targets or []
    morphs = np.stack([accessor(gltf, blob, (t["POSITION"] if isinstance(t, dict) else t.POSITION)) for t in targets]) if targets \
        else np.zeros((0, len(positions), 3))
    names = list((gltf.meshes[node.mesh].extras or {}).get("targetNames", []))
    rigid: dict[int, list] = {}
    for i, n in enumerate(gltf.nodes):
        if n.mesh is not None and n.skin is None:
            parts = []
            for p in gltf.meshes[n.mesh].primitives:
                uv = accessor(gltf, blob, p.attributes.TEXCOORD_0) if p.attributes.TEXCOORD_0 is not None else None
                col = accessor(gltf, blob, p.attributes.COLOR_0) if p.attributes.COLOR_0 is not None else None
                parts.append((accessor(gltf, blob, p.attributes.POSITION), accessor(gltf, blob, p.indices).reshape(-1, 3), uv, p.material,
                              col))
            rigid[i] = parts
    inner: dict[str, dict[str, Any]] = {}
    for i in skinned:
        if i == skin_node:
            continue
        p = gltf.meshes[gltf.nodes[i].mesh].primitives[0]
        pos = accessor(gltf, blob, p.attributes.POSITION)
        tg = p.targets or []
        inner[gltf.nodes[i].name] = {
            "node": i, "positions": pos, "faces": accessor(gltf, blob, p.indices).reshape(-1, 3).astype(np.int64),
            "joint_ids": accessor(gltf, blob, p.attributes.JOINTS_0).astype(np.int64), "weights": accessor(gltf, blob, p.attributes.WEIGHTS_0),
            "morphs": np.stack([accessor(gltf, blob, (t["POSITION"] if isinstance(t, dict) else t.POSITION)) for t in tg]) if tg
            else np.zeros((0, len(pos), 3)),
            "colors": accessor(gltf, blob, p.attributes.COLOR_0) if p.attributes.COLOR_0 is not None else None,
            "uv": None if p.attributes.TEXCOORD_0 is None else
            (lambda t: np.stack([t[:, 0], 1.0 - t[:, 1]], 1))(accessor(gltf, blob, p.attributes.TEXCOORD_0)),
            "material": gltf.materials[p.material].name if p.material is not None else None}
    clips: dict[str, dict] = {}
    for a in gltf.animations:
        channels = []
        for ch in a.channels:
            s = a.samplers[ch.sampler]
            channels.append((ch.target.node, ch.target.path, accessor(gltf, blob, s.input)[:, 0], accessor(gltf, blob, s.output)))
        clips[a.name] = {"channels": channels, "end": max(float(c[2][-1]) for c in channels), "extras": dict(a.extras or {})}
    return Loaded(gltf=gltf, blob=blob, parents=node_parents(gltf), trs=[node_trs(n) for n in gltf.nodes], skin_node=skin_node,
                  joints=[int(j) for j in skin.joints], inverse_bind=accessor(gltf, blob, skin.inverseBindMatrices),
                  positions=positions, faces=faces.astype(np.int64), joint_ids=joint_ids.astype(np.int64), weights=weights,
                  morph_names=names, morphs=morphs, rigid=rigid, clips=clips, inner=inner,
                  tangents=None if getattr(prim.attributes, "TANGENT", None) is None else accessor(gltf, blob, prim.attributes.TANGENT))


def _slerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    d = float(a @ b)
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + u * (b - a)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - u) * th) * a + np.sin(u * th) * b) / np.sin(th)
    return q / np.linalg.norm(q)


def sample(times: np.ndarray, values: np.ndarray, t: float, path: str, width: int) -> np.ndarray:
    """A LINEAR sampler's value at time t (clamped to its keys), as glTF defines it."""
    v = values.reshape(len(times), -1) if path != "weights" else values.reshape(len(times), width)
    if t <= times[0]:
        return v[0]
    if t >= times[-1]:
        return v[-1]
    k = int(np.searchsorted(times, t, side="right") - 1)
    u = (t - times[k]) / (times[k + 1] - times[k])
    if path == "rotation":
        return _slerp(v[k], v[k + 1], u)
    return v[k] + u * (v[k + 1] - v[k])


def pose_at(loaded: Loaded, clip: str | None, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The skin's vertices, every node's world matrix and the morph weights at time t of a clip (None: the bind pose)."""
    trs = [list(x) for x in loaded.trs]
    A = len(loaded.morphs)
    weights = np.zeros(A)
    if clip is not None:
        for node, path, times, values in loaded.clips[clip]["channels"]:
            value = sample(times, values, t, path, A)
            if path == "rotation":
                trs[node][1] = value
            elif path == "translation":
                trs[node][0] = value
            elif path == "scale":
                trs[node][2] = value
            elif path == "weights":
                weights = value
    local = np.zeros((len(trs), 4, 4))
    for i, (tt, rr, ss) in enumerate(trs):
        local[i] = np.eye(4)
        local[i, :3, :3] = quaternion_to_matrix(rr) * np.asarray(ss)[None]
        local[i, :3, 3] = tt
    worlds = np.zeros_like(local)
    order = _order(loaded.parents)
    for i in order:
        p = loaded.parents[i]
        worlds[i] = local[i] if p < 0 else worlds[p] @ local[i]
    base = loaded.positions + (np.tensordot(weights, loaded.morphs, axes=1) if A and np.any(weights) else 0.0)
    skin = worlds[loaded.joints] @ loaded.inverse_bind
    return R.lbs(base, loaded.joint_ids, loaded.weights, skin), worlds, weights


def pose_part(loaded: Loaded, name: str, worlds: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """An inner skinned part's vertices from the file at a pose (`pose_at`'s node worlds and morph weights)."""
    part = loaded.inner[name]
    base = part["positions"] + (np.tensordot(weights, part["morphs"], axes=1) if len(part["morphs"]) and np.any(weights) else 0.0)
    return R.lbs(base, part["joint_ids"], part["weights"], worlds[loaded.joints] @ loaded.inverse_bind)


def _order(parents: np.ndarray) -> list[int]:
    out, seen = [], set()

    def visit(i: int) -> None:
        if i in seen:
            return
        if parents[i] >= 0:
            visit(int(parents[i]))
        seen.add(i)
        out.append(i)

    for i in range(len(parents)):
        visit(i)
    return out


def key_times(loaded: Loaded, clip: str) -> np.ndarray:
    return np.unique(np.concatenate([c[2] for c in loaded.clips[clip]["channels"]]))


# ---------------------------------------------------------------------------------------------------------------- checking


def problems(path: str | Path) -> list[str]:
    """Everything in the file a strict glTF reader would reject or misread, in words (empty when none)."""
    from anatomy.gltf_rig import load_gltf

    data = Path(path).read_bytes()
    out: list[str] = []
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2 or length != len(data):
        out.append("The GLB header is wrong.")
    unreadable = []  # what keeps a reader from loading the file at all
    try:  # the JSON as written: an animation's extras must be an object of JSON values (a reader takes it as one)
        text_length = struct.unpack_from("<I", data, 12)[0]
        for a in json.loads(data[20:20 + text_length]).get("animations", []):
            extras = a.get("extras")
            if extras is not None and not isinstance(extras, dict):
                unreadable.append(f"animation {a.get('name')}: its extras are not an object of JSON values.")
    except (ValueError, struct.error):
        unreadable.append("The file's JSON chunk cannot be read.")
    if unreadable:
        return out + unreadable
    gltf, blob = load_gltf(path)
    if not gltf.buffers or gltf.buffers[0].byteLength is None or gltf.buffers[0].byteLength > len(blob):
        out.append("The buffer's byteLength does not match the binary chunk.")
    for i, v in enumerate(gltf.bufferViews):
        start = v.byteOffset or 0
        if start % 4:
            out.append(f"bufferView {i} starts at {start}, not on a 4-byte boundary.")
        if start + v.byteLength > len(blob):
            out.append(f"bufferView {i} runs past the buffer.")
    attribute_accessors: set[int] = set()
    for m in gltf.meshes:
        for p in m.primitives:
            for name, idx in vars(p.attributes).items():
                if idx is not None:
                    attribute_accessors.add(idx)
            for t in p.targets or []:
                attribute_accessors.add(t["POSITION"] if isinstance(t, dict) else t.POSITION)
    bounded: set[int] = set()
    for m in gltf.meshes:
        for p in m.primitives:
            bounded.add(p.attributes.POSITION)
            for t in p.targets or []:
                bounded.add(t["POSITION"] if isinstance(t, dict) else t.POSITION)
    for a in gltf.animations:
        for s in a.samplers:
            bounded.add(s.input)
    targets_all: set[int] = set()
    for m in gltf.meshes:
        for p in m.primitives:
            for t in p.targets or []:
                targets_all.add(t["POSITION"] if isinstance(t, dict) else t.POSITION)
    for i, a in enumerate(gltf.accessors):
        if a.bufferView is None:
            if i not in targets_all:  # a morph target may be all zeros, or sparse over zeros
                out.append(f"accessor {i} has no buffer view.")
                continue
            sparse = a.sparse
            if sparse is not None and _field(sparse, "count"):
                k = int(_field(sparse, "count"))
                ind, val = _field(sparse, "indices"), _field(sparse, "values")
                iv, vv = gltf.bufferViews[_field(ind, "bufferView")], gltf.bufferViews[_field(val, "bufferView")]
                isz = np.dtype(COMPONENTS[_field(ind, "componentType")]).itemsize
                if (_field(ind, "byteOffset") or 0) + k * isz > iv.byteLength or (_field(val, "byteOffset") or 0) + k * 12 > vv.byteLength:
                    out.append(f"accessor {i}'s sparse data runs past its buffer views.")
                    continue
                rows = np.frombuffer(blob, np.dtype(COMPONENTS[_field(ind, "componentType")]).newbyteorder("<"), count=k,
                                     offset=(iv.byteOffset or 0) + (_field(ind, "byteOffset") or 0))
                if k > a.count or np.any(np.diff(rows.astype(np.int64)) <= 0) or rows.max() >= a.count:
                    out.append(f"accessor {i}'s sparse indices are not rising within its count.")
            values = accessor(gltf, blob, i).reshape(a.count, -1)
            if not np.all(np.isfinite(values)):
                out.append(f"accessor {i} holds NaN or infinity.")
            if a.min is None or a.max is None:
                out.append(f"accessor {i} needs min and max.")
            elif not (np.allclose(a.min, values.min(axis=0), atol=1e-6, rtol=0) and np.allclose(a.max, values.max(axis=0), atol=1e-6, rtol=0)):
                out.append(f"accessor {i}'s min/max are not its values' bounds.")
            continue
        view = gltf.bufferViews[a.bufferView]
        size = np.dtype(COMPONENTS[a.componentType]).itemsize
        width = WIDTHS[a.type]
        offset = (view.byteOffset or 0) + (a.byteOffset or 0)
        stride = view.byteStride or size * width
        if offset % size or (i in attribute_accessors and offset % 4):
            out.append(f"accessor {i} is not aligned.")
        if (a.byteOffset or 0) + stride * (a.count - 1) + size * width > view.byteLength:
            out.append(f"accessor {i} runs past its buffer view.")
            continue
        if a.count < 1:
            out.append(f"accessor {i} is empty.")
        values = accessor(gltf, blob, i).reshape(a.count, -1)
        if a.componentType == FLOAT and not np.all(np.isfinite(values)):
            out.append(f"accessor {i} holds NaN or infinity.")
        if i in bounded:
            if a.min is None or a.max is None:
                out.append(f"accessor {i} needs min and max.")
            elif not (np.allclose(a.min, values.min(axis=0), atol=1e-6, rtol=0) and np.allclose(a.max, values.max(axis=0), atol=1e-6, rtol=0)):
                out.append(f"accessor {i}'s min/max are not its values' bounds.")
    for mi, m in enumerate(gltf.meshes):
        names = (m.extras or {}).get("targetNames")
        for p in m.primitives:
            count = gltf.accessors[p.attributes.POSITION].count
            for name, idx in vars(p.attributes).items():
                if idx is not None and gltf.accessors[idx].count != count:
                    out.append(f"mesh {m.name}: {name} has {gltf.accessors[idx].count} values for {count} vertices.")
            if p.indices is not None:
                idx = accessor(gltf, blob, p.indices)
                if idx.min() < 0 or idx.max() >= count or gltf.accessors[p.indices].count % 3:
                    out.append(f"mesh {m.name}: indices out of range.")
            targets = p.targets or []
            for t in targets:
                k = t["POSITION"] if isinstance(t, dict) else t.POSITION
                if gltf.accessors[k].count != count:
                    out.append(f"mesh {m.name}: a morph target's size differs from the mesh's.")
            if targets and (m.weights is None or len(m.weights) != len(targets)):
                out.append(f"mesh {m.name}: default weights do not match its targets.")
            if targets and names is not None and len(names) != len(targets):
                out.append(f"mesh {m.name}: targetNames do not match its targets.")
            if p.attributes.JOINTS_0 is not None:
                j = accessor(gltf, blob, p.attributes.JOINTS_0)
                w = accessor(gltf, blob, p.attributes.WEIGHTS_0)
                skin_of = [n.skin for n in gltf.nodes if n.mesh == mi and n.skin is not None]
                joints = len(gltf.skins[skin_of[0]].joints) if skin_of else 0
                if not skin_of:
                    out.append(f"mesh {m.name} has joints but no node gives it a skin.")
                if j.max() >= joints or j.min() < 0:
                    out.append(f"mesh {m.name}: a joint index is outside its skin.")
                if np.any(w < 0) or np.abs(w.sum(axis=1) - 1).max() > 2e-6 * 4 + 1e-6:
                    out.append(f"mesh {m.name}: weights are negative or do not sum to one.")
    for s in gltf.skins:
        if s.inverseBindMatrices is None or gltf.accessors[s.inverseBindMatrices].count != len(s.joints):
            out.append("The skin's inverse bind matrices do not match its joints.")
        if len(set(s.joints)) != len(s.joints):
            out.append("The skin lists a joint twice.")
    seen_parent: dict[int, int] = {}
    for i, n in enumerate(gltf.nodes):
        for c in n.children or []:
            if c in seen_parent:
                out.append(f"node {c} has two parents.")
            seen_parent[c] = i
            if c == i:
                out.append(f"node {i} is its own child.")
    for a in gltf.animations:
        for ch in a.channels:
            s = a.samplers[ch.sampler]
            t = accessor(gltf, blob, s.input)[:, 0]
            if len(t) < 1 or np.any(np.diff(t) <= 0) or t[0] < 0:
                out.append(f"animation {a.name}: key times must rise from 0 or later.")
            v = accessor(gltf, blob, s.output)
            if ch.target.path == "weights":
                targets = gltf.meshes[gltf.nodes[ch.target.node].mesh].primitives[0].targets or []
                if len(v) != len(t) * len(targets):
                    out.append(f"animation {a.name}: the weights channel has {len(v)} values for {len(t)} keys.")
            else:
                if len(v) != len(t):
                    out.append(f"animation {a.name}: a {ch.target.path} channel has {len(v)} values for {len(t)} keys.")
                if ch.target.path == "rotation" and np.abs(np.linalg.norm(v, axis=1) - 1).max() > 1e-5:
                    out.append(f"animation {a.name}: a rotation key is not a unit quaternion.")
    for im in gltf.images:
        view = gltf.bufferViews[im.bufferView]
        if im.mimeType != "image/png" or blob[view.byteOffset:view.byteOffset + 8] != b"\x89PNG\r\n\x1a\n":
            out.append(f"image {im.name} is not the PNG it says.")
    return out
