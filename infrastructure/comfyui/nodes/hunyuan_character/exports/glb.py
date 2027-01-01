import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np


def validate_mesh(mesh, textured=False):
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3 or not np.isfinite(vertices).all():
        raise ValueError("Hunyuan3D produced invalid mesh vertices.")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 1 or faces.dtype.kind not in "iu":
        raise ValueError("Hunyuan3D produced invalid triangle indices.")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Hunyuan3D triangle indices exceed the vertex range.")
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    if not np.any(areas > 1e-12):
        raise ValueError("Hunyuan3D mesh has no nondegenerate surface.")
    if textured:
        uv = getattr(mesh.visual, "uv", None)
        material = getattr(mesh.visual, "material", None)
        if uv is None or np.asarray(uv).shape != (len(vertices), 2) or not np.isfinite(uv).all():
            raise ValueError("Textured Hunyuan3D mesh requires matching finite UV coordinates.")
        image = getattr(material, "image", None) or getattr(material, "baseColorTexture", None)
        if image is None or min(image.size) < 1:
            raise ValueError("Textured Hunyuan3D mesh requires its generated color texture.")
    return {"vertices": len(vertices), "faces": len(faces)}


def validate_glb(data, textured=False):
    if len(data) < 28 or struct.unpack_from("<III", data) != (0x46546C67, 2, len(data)):
        raise ValueError("Hunyuan3D export must be a complete GLB version 2 file.")
    chunks = []
    cursor = 12
    while cursor < len(data):
        if cursor + 8 > len(data):
            raise ValueError("Hunyuan3D export contains a truncated chunk header.")
        length, kind = struct.unpack_from("<II", data, cursor)
        if length < 1 or length % 4 or cursor + 8 + length > len(data):
            raise ValueError("Hunyuan3D export contains an invalid chunk range.")
        chunks.append((kind, data[cursor + 8:cursor + 8 + length]))
        cursor += 8 + length
    if len(chunks) != 2 or chunks[0][0] != 0x4E4F534A or chunks[1][0] != 0x004E4942:
        raise ValueError("Hunyuan3D export requires one JSON chunk and one embedded BIN chunk.")
    document = json.loads(chunks[0][1])
    buffers = document.get("buffers", [])
    if document.get("asset", {}).get("version") != "2.0" or len(buffers) != 1 or buffers[0].get("uri"):
        raise ValueError("Hunyuan3D export must be self-contained glTF 2.0.")
    if not 0 <= len(chunks[1][1]) - buffers[0]["byteLength"] <= 3:
        raise ValueError("Hunyuan3D export buffer size does not match the binary chunk.")
    if not document.get("meshes") or any(image.get("uri") for image in document.get("images", [])):
        raise ValueError("Hunyuan3D export is missing its embedded surface or textures.")
    if textured and (not document.get("images") or not document.get("textures") or not document.get("materials")):
        raise ValueError("Hunyuan3D textured export requires embedded textures and materials.")
    return document


def publish_mesh(mesh, filename, textured=False, source_sha256=None):
    import folder_paths
    import trimesh

    evidence = validate_mesh(mesh, textured=textured)
    data = mesh.export(file_type="glb", include_normals=True)
    validate_glb(data, textured=textured)
    # Parse the actual payload before replacement, preserving the old output
    # if serialization produces an unreadable or incomplete asset.
    from io import BytesIO
    decoded = trimesh.load(BytesIO(data), file_type="glb", force="mesh", process=False)
    validate_mesh(decoded, textured=textured)
    output = Path(folder_paths.get_output_directory())
    staging = None
    try:
        with tempfile.NamedTemporaryFile(dir=output, prefix=".hunyuan-", suffix=".tmp", delete=False) as stream:
            staging = Path(stream.name)
            stream.write(data)
        os.replace(staging, output / filename)
        staging = None
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
    evidence.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
    if source_sha256 is not None:
        evidence["source_sha256"] = source_sha256
    return {"ui": {"files": [{"filename": filename, "subfolder": "", "type": "output"}],
                   "validation": [evidence]}, "result": (filename,)}
