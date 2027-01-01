"""Inside Blender: the pockets under what a figure wears, closed over.

What she wears bridges the hollows of her body: a band across the chest leaves a tunnel between the breasts and another along the spine, a brief leaves one in each groin. Nobody sees into them,
quads laid through them knot, and what is painted in them is never looked at."""
import os
import subprocess
import tempfile

import bmesh
import numpy as np

# (Blender's own Python has no scipy; the engine's has, and closing.py is plain arrays in and out)
PYTHON = os.environ.get('AISTUDIO_PYTHON', '/opt/venv/bin/python')


def seal(body_object, low, high, middle, half_width, voxel, reach):
    """Closes the surface over its pockets as a hand would close it: a ball of radius `reach` rolled over it from outside cannot get into a gap narrower than itself, and what of the surface lies
    well under where the ball went (not just under a rounded crease) is a pocket's wall. Those walls go and the mouths they leave are capped.
    Only between the heights `low` and `high` and within `half_width` of `middle` across: the trunk of a figure. Fingers, toes, ears and hair have gaps of their own that are meant.
    The object's mesh is changed in place. Returns how many faces went and how many mouths were capped."""
    data = body_object.data
    data.calc_loop_triangles()
    where = np.empty(len(data.vertices) * 3)
    data.vertices.foreach_get('co', where)
    where = where.reshape(-1, 3)
    triangles = np.empty(len(data.loop_triangles) * 3, dtype=np.int64)
    data.loop_triangles.foreach_get('vertices', triangles)
    box_low = np.array([middle - half_width, where[:, 1].min(), low])
    box_high = np.array([middle + half_width, where[:, 1].max(), high])
    with tempfile.TemporaryDirectory(prefix='pockets') as folder:
        np.savez(f'{folder}/surface.npz', points=where, triangles=triangles.reshape(-1, 3), low=box_low, high=box_high, voxel=voxel, reach=reach)
        subprocess.run([PYTHON, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'closing.py'), f'{folder}/surface.npz', f'{folder}/buried.npy'], check=True)
        buried = np.load(f'{folder}/buried.npy')
    if not buried.any():
        return 0, 0
    return cut_away(data, ~buried, False)


def cut_away(data, exposed_vertex, any_one):
    """Takes the faces off whose corners are not `exposed_vertex` (all of them, or, with `any_one`, any one of them), caps what that opens, and draws the rim even with the skin around it.
    The mesh is changed in place. Returns how many faces went and how many mouths were capped."""
    count = len(data.polygons)
    first = np.empty(count, dtype=np.int64)
    size = np.empty(count, dtype=np.int64)
    data.polygons.foreach_get('loop_start', first)
    data.polygons.foreach_get('loop_total', size)
    corner = np.empty(len(data.loops), dtype=np.int64)
    data.loops.foreach_get('vertex_index', corner)
    standing = np.add.reduceat(exposed_vertex[corner].astype(np.int64), first) if count else np.zeros(0, dtype=np.int64)
    gone_ids = np.flatnonzero(standing < size) if any_one else np.flatnonzero(standing == 0)
    removed = len(gone_ids)
    if not removed:
        return 0, 0
    cut = bmesh.new()
    cut.from_mesh(data)
    cut.faces.ensure_lookup_table()
    gone = [cut.faces[int(index)] for index in gone_ids]
    touched_verts = {vertex for face in gone for vertex in face.verts}
    touched_edges = {edge for face in gone for edge in face.edges}
    bmesh.ops.delete(cut, geom=gone, context='FACES')
    bmesh.ops.delete(cut, geom=[vertex for vertex in touched_verts if vertex.is_valid and not vertex.link_faces], context='VERTS')
    open_edges = [edge for edge in touched_edges if edge.is_valid and edge.is_boundary]
    made = bmesh.ops.holes_fill(cut, edges=open_edges, sides=0)['faces'] if open_edges else []
    caps = len(made)
    split = bmesh.ops.triangulate(cut, faces=[face for face in made if face.is_valid and len(face.verts) > 3])['faces']
    # a mouth is cut where the surface dips under the closing, vertex by vertex: its rim is a row of teeth a little below the skin. The rim and the skin just around it are drawn even
    around = {vertex for face in [face for face in made if face.is_valid] + split for vertex in face.verts}
    for _ in range(3):
        around |= {edge.other_vert(vertex) for vertex in list(around) for edge in vertex.link_edges}
    for _ in range(12):
        bmesh.ops.smooth_vert(cut, verts=list(around), factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    cut.to_mesh(data)
    cut.free()
    data.update()
    return removed, caps


def shave(body_object, low, high, middle, half_width, voxel, radius, height, size):
    """Takes the spikes off the trunk: thin things that stand out of the skin and are short (see closing.spikes), as the pockets are taken. What they leave is capped level with the skin around it, and
    drawn even with it, so nothing stands where they stood. Returns the spikes found (a list of dicts, for the log), the faces that went, and the spikes still found after (the guard: it should be none)."""
    import json
    left = []
    found = []
    removed = 0
    for round_ in range(2):
        data = body_object.data
        data.calc_loop_triangles()
        where = np.empty(len(data.vertices) * 3)
        data.vertices.foreach_get('co', where)
        where = where.reshape(-1, 3)
        triangles = np.empty(len(data.loop_triangles) * 3, dtype=np.int64)
        data.loop_triangles.foreach_get('vertices', triangles)
        box_low = np.array([middle - half_width, where[:, 1].min(), low])
        box_high = np.array([middle + half_width, where[:, 1].max(), high])
        with tempfile.TemporaryDirectory(prefix='spikes') as folder:
            np.savez(f'{folder}/surface.npz', points=where, triangles=triangles.reshape(-1, 3), low=box_low, high=box_high, voxel=voxel, radius=radius, height=height, size=size)
            subprocess.run([PYTHON, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'closing.py'), f'{folder}/surface.npz', f'{folder}/spikes.npy'], check=True)
            mask = np.load(f'{folder}/spikes.npy')
            with open(f'{folder}/spikes.npy.json') as file:
                groups = json.load(file)
        if round_ == 0:
            found = groups
        else:
            left = groups
        if not mask.any() or round_ == 1:
            break
        went, _ = cut_away(data, ~mask, True)
        removed += went
    return found, removed, left


def shave_trunk(body_object, frame, args):
    """`shave` over the trunk as the pockets are closed, with its sizes as shares of the figure's height (args: spikeRadius, spikeHeight, spikeSize, sealVoxel). Returns the report: the spikes taken,
    the faces that went, and the spikes still found afterwards."""
    height = frame['height']
    found, removed, left = shave(body_object, frame['crotch'] - 0.06 * height, frame['neck_base'], frame['center_x'], frame['shoulder_reach'],
                                 float(args.get('sealVoxel', 0.001)) * height, float(args.get('spikeRadius', 0.005)) * height, float(args.get('spikeHeight', 0.008)) * height, float(args.get('spikeSize', 0.035)) * height)
    return {'spikes': len(found), 'spikeFaces': removed, 'spikesLeft': len(left), 'spikeList': [{key: (round(value, 4) if isinstance(value, float) else [round(item, 4) for item in value] if isinstance(value, list) else value) for key, value in item.items()} for item in found]}
