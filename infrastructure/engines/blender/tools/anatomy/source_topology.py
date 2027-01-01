"""Restore smooth authored topology across exporter-created vertex splits."""
from collections import defaultdict

import bmesh
import bpy


def is_smooth_source(mesh):
    sharp = mesh.attributes.get('sharp_edge')
    return (not mesh.has_custom_normals and all(face.use_smooth for face in mesh.polygons)
            and not (sharp and any(value.value for value in sharp.data)))


def restore(obj, mapped, eligible, tolerance):
    mesh = obj.data
    origins = {item[3][0] for item in mapped}
    if not origins or not all(eligible.get(name, False) for name in origins):
        return 0
    # Unknown point semantics cannot be combined safely. Skin weights are
    # checked separately; morphs are rejected until their deltas are checked.
    if mesh.shape_keys:
        raise ValueError('Cannot restore source topology with shape keys')
    supported = {'position', '.select_vert', '.hide_vert'}
    unknown = [a.name for a in mesh.attributes if a.domain == 'POINT' and a.name not in supported]
    if unknown:
        raise ValueError('Cannot restore source topology with point attributes: ' + ', '.join(unknown))
    groups = defaultdict(list)
    for vertex, item in zip(mesh.vertices, mapped):
        groups[item[3]].append(vertex.index)
    def weights(vertex):
        values = {group.group: float(group.weight) for group in vertex.groups if group.weight > 0}
        total = sum(values.values())
        if total <= 1e-12:
            raise ValueError('Cannot restore source topology with unweighted vertices')
        return {key: value / total for key, value in values.items()}
    merges = {}
    for indices in groups.values():
        if len(indices) < 2:
            continue
        base = mesh.vertices[indices[0]]
        expected = weights(base)
        for index in indices[1:]:
            other = mesh.vertices[index]
            actual = weights(other)
            if (other.co - base.co).length > tolerance or set(actual) != set(expected) or any(abs(actual[k] - expected[k]) > 1e-7 for k in expected):
                raise ValueError('Source-token split has incompatible position or skin weights')
            merges[index] = indices[0]
    if not merges:
        return 0
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bmesh.ops.weld_verts(bm, targetmap={bm.verts[index]: bm.verts[base] for index, base in merges.items()})
    bm.to_mesh(mesh)
    bm.free()
    for face in mesh.polygons:
        face.use_smooth = True
    # Remove importer-generated split normals so Blender computes smooth
    # normals from the reconnected source topology, retaining corner UVs.
    bpy.context.view_layer.objects.active = obj
    bpy.ops.mesh.customdata_custom_splitnormals_clear()
    mesh.update()
    return len(merges)
