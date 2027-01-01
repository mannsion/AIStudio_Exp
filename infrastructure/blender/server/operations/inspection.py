"""Scene topology and deformation inventory for bounded imported assets."""

from collections import Counter
import bpy
from mathutils import Vector

from .assets import load_asset


def scene_inventory():
    objects = []
    for obj in bpy.context.scene.objects:
        entry = {"name": obj.name, "type": obj.type}
        if obj.type == "MESH":
            mesh = obj.data
            edges = Counter()
            for face in mesh.polygons:
                for key in face.edge_keys:
                    edges[tuple(sorted(key))] += 1
            bounds = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
            armatures = [modifier.object.name for modifier in obj.modifiers if modifier.type == "ARMATURE" and modifier.object]
            entry.update({
                "vertices": len(mesh.vertices),
                "edges": len(mesh.edges),
                "faces": len(mesh.polygons),
                "triangles": sum(max(0, len(face.vertices) - 2) for face in mesh.polygons),
                "boundary_edges": sum(count == 1 for count in edges.values()),
                "nonmanifold_edges": sum(count > 2 for count in edges.values()),
                "loose_vertices": len(mesh.vertices) - len({index for edge in mesh.edges for index in edge.vertices}),
                "materials": [material.name if material else None for material in mesh.materials],
                "uv_layers": [layer.name for layer in mesh.uv_layers],
                "shape_keys": [key.name for key in mesh.shape_keys.key_blocks] if mesh.shape_keys else [],
                "vertex_groups": [group.name for group in obj.vertex_groups],
                "armatures": armatures,
                "bounds": {
                    "min": [min(point[axis] for point in bounds) for axis in range(3)],
                    "max": [max(point[axis] for point in bounds) for axis in range(3)],
                },
            })
        elif obj.type == "ARMATURE":
            entry["bones"] = [{"name": bone.name, "parent": bone.parent.name if bone.parent else None, "deform": bone.use_deform} for bone in obj.data.bones]
        objects.append(entry)
    return {
        "objects": objects,
        "actions": [action.name for action in bpy.data.actions],
        "counts": {
            "meshes": sum(obj.type == "MESH" for obj in bpy.context.scene.objects),
            "armatures": sum(obj.type == "ARMATURE" for obj in bpy.context.scene.objects),
            "materials": len(bpy.data.materials),
            "images": len(bpy.data.images),
        },
    }


def inspect_asset(context, arguments):
    context.progress(0.05, "Importing source for inspection")
    source = load_asset(context, arguments["input_path"])
    context.progress(0.35, "Inspecting topology and deformation data")
    inventory = scene_inventory()
    context.check_cancelled()
    return {"source": str(source), **inventory}

