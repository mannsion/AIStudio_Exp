"""Mesh helpers for the character pipeline's plain, Blender-ready output.

Pixal3D/TRELLIS.2 decodes are Y-up in a normalized unit cube. Blender work
needs real scale: this node scales the surface to a target height in metres,
stands it on the ground plane (min Y = 0) and centres it on the Y axis, and
reports simple surface health so a person or agent can judge the mesh.
Published meshes load back from ComfyUI's output for later steps, and a mesh
a job brought (uploaded like a picture) loads from its annotated name.
"""

import hashlib
from pathlib import Path

import torch

from .hi3d_live import AIStudioHi3DRefine
from .snapshot import AIStudioMeshSnapshot


def output_mesh_path(filename):
    import folder_paths

    directory = Path(folder_paths.get_output_directory()).resolve()
    path = (directory / filename).resolve()
    if path.parent != directory or path.suffix.lower() != ".glb":
        raise ValueError("Mesh filenames must be plain .glb names inside ComfyUI's output directory.")
    return path


def surface_report(vertices, faces):
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = torch.sort(edges, dim=1).values
    _, counts = torch.unique(edges, dim=0, return_counts=True)
    referenced = torch.zeros(vertices.shape[0], dtype=torch.bool, device=vertices.device)
    referenced[faces.reshape(-1)] = True
    return {
        "vertices": int(vertices.shape[0]),
        "faces": int(faces.shape[0]),
        "boundary_edges": int((counts == 1).sum()),
        "nonmanifold_edges": int((counts > 2).sum()),
        "unreferenced_vertices": int((~referenced).sum()),
    }


def largest_component(vertices, faces):
    """Keep the faces of the largest vertex-connected piece; reindex vertices."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    f = faces.cpu().numpy()
    count = vertices.shape[0]
    rows = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    cols = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    _, labels = connected_components(coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(count, count)), directed=False)
    face_labels = labels[f[:, 0]]
    keep = face_labels == np.bincount(face_labels).argmax()
    kept = f[keep]
    used = np.unique(kept)
    remap = np.full(count, -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    device = faces.device
    return vertices[torch.as_tensor(used, device=vertices.device)], torch.as_tensor(remap[kept], device=device), int((~keep).sum())


class AIStudioNormalizeMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mesh": ("MESH",),
            "height_m": ("FLOAT", {"default": 1.68, "min": 0.05, "max": 10.0, "step": 0.01}),
            "keep_largest_component": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("MESH",)
    FUNCTION = "normalize"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/Mesh"

    def normalize(self, mesh, height_m, keep_largest_component):
        import copy

        if mesh.vertices.shape[0] != 1:
            raise ValueError("Normalize one mesh at a time.")
        vertices = mesh.vertices[0].float()
        faces = mesh.faces[0].long()
        if vertices.numel() == 0 or faces.numel() == 0 or not torch.isfinite(vertices).all():
            raise ValueError("The mesh is empty or has invalid coordinates.")
        removed = 0
        if keep_largest_component:
            vertices, faces, removed = largest_component(vertices, faces)
        lower, upper = vertices.min(dim=0).values, vertices.max(dim=0).values
        height = float(upper[1] - lower[1])
        if height <= 0:
            raise ValueError("The mesh has no vertical extent to scale.")
        scale = height_m / height
        centre = (lower + upper) / 2
        offset = torch.stack((centre[0], lower[1], centre[2]))
        result = copy.copy(mesh)
        result.vertices = ((vertices - offset) * scale).to(mesh.vertices.dtype)[None]
        result.faces = faces.to(mesh.faces.dtype)[None]
        # Per-vertex attributes no longer match after component removal.
        for name in ("uvs", "vertex_colors", "normals", "tangents"):
            if removed and getattr(result, name, None) is not None:
                setattr(result, name, None)
        report = surface_report(result.vertices[0], faces)
        size = (upper - lower) * scale
        report.update(height_m=round(height_m, 4), width_m=round(float(size[0]), 4), depth_m=round(float(size[2]), 4), removed_faces=removed)
        return {"ui": {"mesh_report": [report]}, "result": (result,)}


class AIStudioLoadMesh:
    """Geometry of a GLB in ComfyUI's output directory, as a MESH for later steps."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": ("STRING", {"default": "character-mesh.glb"})}}

    RETURN_TYPES = ("MESH",)
    FUNCTION = "load"
    CATEGORY = "AIStudio/Mesh"

    @classmethod
    def IS_CHANGED(cls, filename):
        path = output_mesh_path(filename)
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else float("nan")

    def load(self, filename):
        import trimesh
        from comfy_api.latest import Types

        mesh = trimesh.load(output_mesh_path(filename), force="mesh", process=False)
        if len(mesh.faces) == 0:
            raise ValueError(f"{filename} has no triangles.")
        vertices = torch.as_tensor(mesh.vertices, dtype=torch.float32)[None]
        return (Types.MESH(vertices, torch.as_tensor(mesh.faces, dtype=torch.int64)[None]),)


MESH_SUFFIXES = (".glb", ".gltf", ".ply", ".stl", ".obj")


def job_mesh_path(name):
    """The file of a mesh a job uploaded, by its annotated name (`aistudio/<hash>-mesh.glb [temp]`, as LoadImage reads pictures)."""
    import folder_paths

    path = Path(folder_paths.get_annotated_filepath(name))
    if path.suffix.lower() not in MESH_SUFFIXES or not path.is_file():
        raise ValueError(f"{name} is not a mesh file the job brought ({', '.join(MESH_SUFFIXES)}).")
    return path


class AIStudioLoadMeshFile:
    """Geometry of a mesh file a job brought (GLB, glTF, PLY, STL or OBJ, scenes merged), as a MESH for later steps."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"file": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("MESH",)
    FUNCTION = "load"
    CATEGORY = "AIStudio/Mesh"

    @classmethod
    def IS_CHANGED(cls, file):
        try:
            return hashlib.sha256(job_mesh_path(file).read_bytes()).hexdigest()
        except ValueError:
            return float("nan")

    def load(self, file):
        import trimesh
        from comfy_api.latest import Types

        mesh = trimesh.load(job_mesh_path(file), force="mesh", process=False)
        if len(mesh.faces) == 0:
            raise ValueError(f"{file} has no triangles.")
        vertices = torch.as_tensor(mesh.vertices, dtype=torch.float32)[None]
        return (Types.MESH(vertices, torch.as_tensor(mesh.faces, dtype=torch.int64)[None]),)


class AIStudioSolidRemesh:
    """GPU narrow-band solid Dual Contouring + QEM simplification in [-0.45, 0.45]^3, restoring original scale and center."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mesh": ("MESH",),
            "resolution": ("INT", {"default": 512, "min": 128, "max": 1024, "step": 64}),
            "target_faces": ("INT", {"default": 250000, "min": 0, "max": 2000000, "step": 10000}),
        }}

    RETURN_TYPES = ("MESH",)
    FUNCTION = "remesh"
    CATEGORY = "AIStudio/Mesh"

    def remesh(self, mesh, resolution=512, target_faces=250000):
        from comfy_api.latest import Types
        from comfy_extras.mesh3d.postprocess.remesh import remesh_narrow_band_dc
        from comfy_extras.mesh3d.postprocess.qem_decimate import qem_simplify

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        v = mesh.vertices[0].detach().to(device=device, dtype=torch.float32)
        f = mesh.faces[0].detach().to(device=device, dtype=torch.int64)
        rv, rf, _ = remesh_narrow_band_dc(
            v, f, resolution=int(resolution), band=1.0, project_back=0.5,
            fill=20.0, sign_mode="solid", fix_poles=True, smooth_iters=1, drop_small_components=0.01,
        )
        if int(target_faces) > 0 and rf.shape[0] > int(target_faces):
            rv, rf, _ = qem_simplify(rv, rf, target_faces=int(target_faces))
        return (Types.MESH(rv.detach().cpu().to(torch.float32)[None], rf.detach().cpu().to(torch.int64)[None]),)


NODE_CLASS_MAPPINGS = {
    "AIStudioNormalizeMesh": AIStudioNormalizeMesh,
    "AIStudioLoadMesh": AIStudioLoadMesh,
    "AIStudioLoadMeshFile": AIStudioLoadMeshFile,
    "AIStudioSolidRemesh": AIStudioSolidRemesh,
    "AIStudioMeshSnapshot": AIStudioMeshSnapshot,
    "AIStudioHi3DRefine": AIStudioHi3DRefine,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AIStudioNormalizeMesh": "Normalize Mesh (metres, feet at origin)",
    "AIStudioLoadMesh": "Load Mesh (output folder)",
    "AIStudioLoadMeshFile": "Load Mesh (file the job brought)",
    "AIStudioSolidRemesh": "Solid Remesh & Simplify (GPU)",
    "AIStudioMeshSnapshot": "Mesh Snapshot (live view)",
    "AIStudioHi3DRefine": "Hi3D Refine (live)",
}
