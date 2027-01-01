"""Mesh files for the grow ops: read any triangle mesh as arrays, write named parts as one GLB (one node per part).

`read_mesh(path)` -> (vertices (n, 3) float64, faces (m, 3) int64, colors (n, 4) float32 in 0..1 or None): every triangle mesh
of the file in world space, concatenated in the scene's order, nothing merged or reordered; colours only when every piece has
vertex colours. `read_parts(path)` gives the named parts back (vertices, faces, vertex colours and UVs where present).

`write_glb(path, parts)`: a `Part` is a name, vertices, faces and, optionally, UVs (`uv` (T, 2) with `face_uv` (m, 3) indices into
it, so a seam keeps its own UVs: corners are split per (vertex, uv) pair on export), vertex `colors` ((n, 3|4), 0..1 or uint8), a
`texture` (an (h, w, 3|4) uint8 image) and a `material` ({"color": [r, g, b, a], "metallic", "roughness", "alpha": "OPAQUE" |
"BLEND"}). Vertices are written in metres as given. A part with UVs may carry a tangent-space `normal_map` ((h, w, 3) uint8,
glTF's convention: x along +u, y along cross(normal, tangent) × w, z out) with `tangents` per UV vertex ((T, 4), indexed like
`uv`; xyz along +u, w the handedness) and `normals` per vertex ((n, 3)): the file's normalTexture, TANGENT and NORMAL, so a
viewer rebuilds the frame the map was baked in. `normals` alone replaces the normals the writer would compute. `read_parts`
gives the texture, the normal map, the tangents (per glTF vertex, which is per UV vertex there) and the normals back.

Colours: every colour an op holds (vertex colours, a material's colour, a texture's pixels) is sRGB, the colour a person reads off
a picture. glTF stores vertex colours and base colour factors linear, so `write_glb` converts them on the way out and
`read_parts` / `read_mesh` convert vertex colours back on the way in; a texture stays sRGB in both. A viewer therefore shows black
hair black: written unconverted it showed grey.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

_TANGENT = "_TANGENT"  # the name trimesh carries the tangents under until the file is written


@dataclass
class Part:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None = None
    face_uv: np.ndarray | None = None
    colors: np.ndarray | None = None
    texture: np.ndarray | None = None
    material: dict[str, Any] | None = field(default=None)
    normals: np.ndarray | None = None      # (n, 3) per vertex: the file's NORMAL
    normal_map: np.ndarray | None = None   # (h, w, 3) uint8 tangent-space normals: the material's normalTexture
    tangents: np.ndarray | None = None     # (T, 4) per UV vertex: the file's TANGENT


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """sRGB 0..1 to linear 0..1 (the transfer curve of IEC 61966-2-1); the shape is kept."""
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    """Linear 0..1 to sRGB 0..1; the shape is kept."""
    c = np.clip(np.asarray(c, np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


def _stored(colors: np.ndarray) -> np.ndarray:
    """Vertex colours (n, 4) sRGB 0..1 as the file stores them: linear rgb, alpha as given, 8 bits a channel."""
    out = np.asarray(colors, np.float64).copy()
    out[:, :3] = srgb_to_linear(out[:, :3])
    return np.rint(out * 255.0).astype(np.uint8)


def _colors01(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c)
    if c.dtype == np.uint8:
        c = c.astype(np.float32) / 255.0
    c = c.astype(np.float32)
    if c.shape[1] == 3:
        c = np.concatenate([c, np.ones((len(c), 1), np.float32)], axis=1)
    return np.clip(c, 0.0, 1.0)


def read_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    parts = read_parts(path)
    if not parts:
        raise ValueError(f"{Path(path).name} has no triangles.")
    vs, fs, cs = [], [], []
    offset = 0
    for p in parts:
        vs.append(p.vertices)
        fs.append(p.faces + offset)
        cs.append(p.colors)
        offset += len(p.vertices)
    colors = None if any(c is None for c in cs) else np.concatenate(cs)
    return np.ascontiguousarray(np.concatenate(vs)), np.ascontiguousarray(np.concatenate(fs)), colors


def read_parts(path: str | Path) -> list[Part]:
    """The file's meshes as parts named by their nodes, in world space (look them up by name: the order is the scene graph's)."""
    scene = trimesh.load_scene(str(path), process=False)
    out: list[Part] = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        g = scene.geometry.get(name)
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0:
            continue
        v = trimesh.transform_points(np.asarray(g.vertices, np.float64), transform)
        f = np.asarray(g.faces, np.int64)
        colors = None
        uv = None
        texture = normal_map = normals = None
        vis = g.visual
        if isinstance(vis, trimesh.visual.ColorVisuals) and vis.kind == "vertex":
            colors = _colors01(np.asarray(vis.vertex_colors))
            colors[:, :3] = linear_to_srgb(colors[:, :3]).astype(np.float32)  # the file's are linear
        elif isinstance(vis, trimesh.visual.TextureVisuals) and vis.uv is not None and len(vis.uv) == len(v):
            uv = np.asarray(vis.uv, np.float32)
            material = vis.material
            if getattr(material, "baseColorTexture", None) is not None:
                texture = np.asarray(material.baseColorTexture.convert("RGB"), np.uint8)
            if getattr(material, "normalTexture", None) is not None:
                normal_map = np.asarray(material.normalTexture.convert("RGB"), np.uint8)
        tangents = None if uv is None else _tangents(path, str(node), len(v))
        if tangents is not None:
            normals = trimesh.transform_points(np.asarray(g.vertex_normals, np.float64), transform, translate=False)
        out.append(Part(name=str(node), vertices=np.ascontiguousarray(v), faces=np.ascontiguousarray(f), uv=uv,
                        face_uv=None if uv is None else f.copy(), colors=colors, texture=texture, normals=normals,
                        normal_map=normal_map, tangents=tangents))
    return out


def _tangents(path: str | Path, node: str, count: int) -> np.ndarray | None:
    """The TANGENT of the node's mesh (its one primitive), when the file has one (trimesh does not read it)."""
    from anatomy.gltf_rig import accessor, load_gltf

    gltf, blob = load_gltf(path)
    for n in gltf.nodes:
        if n.name == node and n.mesh is not None:
            attributes = gltf.meshes[n.mesh].primitives[0].attributes
            if getattr(attributes, "TANGENT", None) is None:
                return None
            t = accessor(gltf, blob, attributes.TANGENT)
            return t.astype(np.float32) if len(t) == count else None
    return None


def _material(part: Part):
    m = part.material or {}
    color = [float(x) for x in (list(m.get("color", [0.8, 0.8, 0.8, 1.0])) + [1.0])[:4]]
    kwargs: dict[str, Any] = {
        # the colour is given as a person reads it (sRGB); the file's factor is linear
        "baseColorFactor": [*(float(x) for x in srgb_to_linear(np.array(color[:3]))), color[3]],
        "metallicFactor": float(m.get("metallic", 0.0)),
        "roughnessFactor": float(m.get("roughness", 0.6)),
        "doubleSided": bool(m.get("doubleSided", False)),
        "alphaMode": str(m.get("alpha", "OPAQUE")),
        "name": part.name,
    }
    if part.texture is not None:
        from PIL import Image

        kwargs["baseColorTexture"] = Image.fromarray(np.asarray(part.texture, np.uint8))
    if part.normal_map is not None:
        from PIL import Image

        kwargs["normalTexture"] = Image.fromarray(np.asarray(part.normal_map, np.uint8)[..., :3])
    return trimesh.visual.material.PBRMaterial(**kwargs)


def _mesh(part: Part) -> trimesh.Trimesh:
    v = np.asarray(part.vertices, np.float64)
    f = np.asarray(part.faces, np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"The part {part.name} needs vertices (n, 3) and faces (m, 3).")
    if len(f) and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError(f"A face of {part.name} points at a vertex that does not exist.")
    colors = None if part.colors is None else _colors01(part.colors)
    normals = None if part.normals is None else np.asarray(part.normals, np.float64)
    if normals is not None and normals.shape != v.shape:
        raise ValueError(f"The normals of {part.name} must be one per vertex.")
    if part.uv is None and (part.normal_map is not None or part.tangents is not None):
        raise ValueError(f"The normal map of {part.name} needs its UVs.")
    if (part.normal_map is None) != (part.tangents is None):
        raise ValueError(f"The normal map of {part.name} and its tangents go together.")
    if part.uv is not None:
        uv = np.asarray(part.uv, np.float64)
        fu = np.asarray(part.face_uv if part.face_uv is not None else f, np.int64)
        if fu.shape != f.shape:
            raise ValueError(f"The face UVs of {part.name} must match its faces.")
        pairs = np.stack([f.reshape(-1), fu.reshape(-1)], axis=1)
        unique, inverse = np.unique(pairs, axis=0, return_inverse=True)
        v = v[unique[:, 0]]
        uvs = uv[unique[:, 1]]
        f = inverse.reshape(-1, 3)
        if colors is not None:
            colors = colors[unique[:, 0]]
        visual = trimesh.visual.TextureVisuals(uv=uvs, material=_material(part))
        mesh = trimesh.Trimesh(vertices=v, faces=f, visual=visual, process=False)
        if colors is not None:
            mesh.visual.vertex_attributes["color"] = _stored(colors)
        if normals is not None:
            mesh.vertex_normals = normals[unique[:, 0]]
        if part.tangents is not None:
            tangents = np.asarray(part.tangents, np.float32)
            if tangents.shape != (len(uv), 4):
                raise ValueError(f"The tangents of {part.name} must be (T, 4), one per UV.")
            mesh.vertex_attributes[_TANGENT] = tangents[unique[:, 1]]
        return mesh
    if colors is not None:
        mesh = trimesh.Trimesh(vertices=v, faces=f, vertex_colors=_stored(colors), process=False)
    else:
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
        if part.material is not None:
            mesh.visual = trimesh.visual.TextureVisuals(material=_material(part))
    if normals is not None:
        mesh.vertex_normals = normals
    return mesh


def write_glb(path: str | Path, parts: list[Part], *, extras: dict[str, Any] | None = None) -> None:
    """The parts as one GLB, one named node each, in the given order."""
    from trimesh.exchange.gltf import export_glb

    names = [p.name for p in parts]
    if len(set(names)) != len(names):
        raise ValueError("Part names must be unique.")
    scene = trimesh.Scene()
    for p in parts:
        scene.add_geometry(_mesh(p), node_name=p.name, geom_name=p.name)

    def put_extras(tree: dict) -> None:
        # trimesh writes a vertex attribute of its own under a leading underscore; TANGENT is glTF's
        for mesh in tree.get("meshes", []):
            for primitive in mesh.get("primitives", []):
                attributes = primitive.get("attributes", {})
                if _TANGENT in attributes:
                    attributes["TANGENT"] = attributes.pop(_TANGENT)
        if extras:
            tree["scenes"][tree.get("scene", 0)].setdefault("extras", {}).update(extras)

    Path(path).write_bytes(export_glb(scene, include_normals=True, tree_postprocessor=put_extras))
