"""Layer meshes as one GLB for inspection (`layers.glb`, docs/design.md §6 step 12), written with pygltflib.

`write_glb(path, meshes, extras, scale)` writes one node per mesh, named by its `name`, with its own mesh (POSITION, area-
weighted NORMAL, uint32 indices) in metres (`scale` 0.001 from the generator's millimetres) and Y-up (the canonical frame
already is). Each distinct colour gets one material (`color` sRGB 0–1, else the layer's colour: bone ivory, muscle red, fat
yellow, skin tan, volume blue); the node's `extras` hold its `layer` and the mesh's own `extras`; `extras` go to the scene.
`read_glb_meshes` reads the meshes back as written (node names, vertices in metres, faces).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

LAYER_COLORS = {
    "bone": (0.91, 0.87, 0.76),
    "ligament": (0.82, 0.80, 0.74),
    "muscle": (0.70, 0.17, 0.15),
    "fat": (0.95, 0.80, 0.36),
    "skin": (0.86, 0.67, 0.52),
    "volume": (0.34, 0.54, 0.86),
}
FLOAT, UINT = 5126, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


def color_of(mesh: dict[str, Any]) -> tuple[float, float, float]:
    c = mesh.get("color")
    if c is None:
        layer = mesh.get("layer")
        if layer not in LAYER_COLORS:
            raise ValueError(f"Mesh {mesh.get('name')!r} has no colour and its layer {layer!r} has none either.")
        c = LAYER_COLORS[layer]
    c = tuple(float(x) for x in c)[:3]
    if len(c) != 3 or not all(0.0 <= x <= 1.0 for x in c):
        raise ValueError(f"Mesh {mesh.get('name')!r}: a colour is three numbers from 0 to 1.")
    return c


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def vertex_normals(V: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.zeros_like(V)
    fn = np.cross(V[faces[:, 1]] - V[faces[:, 0]], V[faces[:, 2]] - V[faces[:, 0]])
    for i in range(3):
        np.add.at(n, faces[:, i], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.divide(n, length, out=np.tile([0.0, 1.0, 0.0], (len(V), 1)), where=length > 0)


def write_glb(path: str | Path, meshes: Sequence[dict[str, Any]], extras: dict[str, Any] | None = None,
              scale: float = 0.001) -> None:
    """Writes the meshes [{name, vertices_mm (n, 3), faces (m, 3), color?, layer, extras?}] as a GLB."""
    from pygltflib import (GLTF2, Accessor, Asset, Attributes, Buffer, BufferView, Material, Mesh, Node,
                           PbrMetallicRoughness, Primitive, Scene)

    from anatomy.gltf_rig import _with_extras

    gltf = GLTF2(asset=Asset(version="2.0", generator="aistudio anatomy plan"))
    data = bytearray()
    materials: dict[tuple[float, float, float], int] = {}
    names: set[str] = set()

    def add(values: np.ndarray, kind: str, component: int, target: int, bounds: bool = False) -> int:
        nonlocal data
        data += b"\0" * (-len(data) % 4)
        offset = len(data)
        data += values.tobytes()
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=offset, byteLength=values.nbytes, target=target))
        flat = values.reshape(values.shape[0], -1)
        acc = Accessor(bufferView=len(gltf.bufferViews) - 1, componentType=component, count=int(values.shape[0]), type=kind)
        if bounds:
            acc.min = [float(x) for x in flat.min(axis=0)]
            acc.max = [float(x) for x in flat.max(axis=0)]
        gltf.accessors.append(acc)
        return len(gltf.accessors) - 1

    nodes = []
    for mesh in meshes:
        name = str(mesh["name"])
        if name in names:
            raise ValueError(f"Two meshes are named {name!r}; node names must be distinct.")
        names.add(name)
        V = np.asarray(mesh["vertices_mm"], np.float64)
        faces = np.asarray(mesh["faces"], np.int64)
        if V.ndim != 2 or V.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
            raise ValueError(f"Mesh {name!r} needs vertices (n, 3) and at least one triangle (m, 3).")
        if faces.min() < 0 or faces.max() >= len(V):
            raise ValueError(f"Mesh {name!r} has a face that points at a vertex it does not have.")
        rgb = color_of(mesh)
        if rgb not in materials:
            gltf.materials.append(Material(
                name=str(mesh.get("layer") or f"color{len(materials)}"),
                pbrMetallicRoughness=PbrMetallicRoughness(baseColorFactor=[*(_linear(c) for c in rgb), 1.0],
                                                          metallicFactor=0.0, roughnessFactor=0.7)))
            materials[rgb] = len(gltf.materials) - 1
        pos = add(np.ascontiguousarray(V * scale, "<f4"), "VEC3", FLOAT, ARRAY_BUFFER, bounds=True)
        nor = add(np.ascontiguousarray(vertex_normals(V, faces), "<f4"), "VEC3", FLOAT, ARRAY_BUFFER)
        idx = add(np.ascontiguousarray(faces.reshape(-1), "<u4"), "SCALAR", UINT, ELEMENT_ARRAY_BUFFER)
        gltf.meshes.append(Mesh(name=name, primitives=[Primitive(attributes=Attributes(POSITION=pos, NORMAL=nor), indices=idx,
                                                                  material=materials[rgb], mode=4)]))
        node_extras = {"layer": mesh.get("layer"), **(mesh.get("extras") or {})}
        gltf.nodes.append(Node(name=name, mesh=len(gltf.meshes) - 1, extras=node_extras))
        nodes.append(len(gltf.nodes) - 1)
    gltf.scenes.append(Scene(name="layers", nodes=nodes))
    gltf.scene = 0
    data += b"\0" * (-len(data) % 4)
    gltf.buffers.append(Buffer(byteLength=len(data)))
    gltf.set_binary_blob(bytes(data))
    blob = b"".join(gltf.save_to_bytes())
    Path(path).write_bytes(_with_extras(blob, 0, extras) if extras else blob)


def read_glb_meshes(path: str | Path) -> list[dict[str, Any]]:
    """[{name, vertices_m (n, 3), faces (m, 3), extras}] of every node with a mesh, in node order, as stored (no transforms)."""
    from anatomy.gltf_rig import accessor, load_gltf

    gltf, blob = load_gltf(path)
    out = []
    for node in gltf.nodes:
        if node.mesh is None:
            continue
        vs, fs, offset = [], [], 0
        for prim in gltf.meshes[node.mesh].primitives:
            v = accessor(gltf, blob, prim.attributes.POSITION)
            f = accessor(gltf, blob, prim.indices).reshape(-1, 3)
            vs.append(v)
            fs.append(f + offset)
            offset += len(v)
        out.append({"name": node.name, "vertices_m": np.concatenate(vs), "faces": np.concatenate(fs).astype(np.int64),
                    "extras": node.extras or {}})
    return out
