"""Bound named tongue targets against the fitted mouth and dental crowns."""
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

from anatomy.face.dental import DENTAL_CORRECTIVES, rigid_fit


def jaw_correctives(tongue, names):
    """Add sampled cross terms for local tongue motion under jaw rotation."""
    keys = tongue.data.shape_keys.key_blocks
    basis = np.asarray([vertex.co[:] for vertex in keys['Basis'].data], dtype=np.float64)
    jaw_points = np.asarray([vertex.co[:] for vertex in keys['jawOpen'].data], dtype=np.float64)
    _, _, rotation = rigid_fit(basis, jaw_points)
    quaternion = Matrix(rotation.T.tolist()).to_quaternion()
    identity = Quaternion((1, 0, 0, 0))
    result = {}
    for name in names:
        values = np.asarray([vertex.co[:] for vertex in keys[name].data], dtype=np.float64)
        delta = values - basis
        result[name] = []
        for amount in (.25, .5, .75, 1.):
            partial = np.asarray(identity.slerp(quaternion, amount).to_matrix()).T
            correction = delta @ partial - delta
            key_name = f'__tongueJaw_{name}_{round(amount * 100):03d}'
            key = tongue.shape_key_add(name=key_name, from_mix=False)
            key.data.foreach_set('co', (basis + correction).astype(np.float32).ravel())
            key.value = 0
            result[name].append(key_name)
    return result


def safe_endpoints(body, teeth, tongue, crown_indices, names):
    """Bake safe sampled endpoints and retain their original source amplitudes."""
    crowns = set(map(int, crown_indices))
    crown_faces = [tuple(poly.vertices) for poly in teeth.data.polygons
                   if all(index in crowns for index in poly.vertices)]
    if not crown_faces:
        raise ValueError('Tongue safety requires native crown faces')
    objects = (body, teeth, tongue)
    graph = bpy.context.evaluated_depsgraph_get()

    def evaluated(obj):
        obj_eval = obj.evaluated_get(graph)
        mesh = obj_eval.to_mesh()
        vertices = [obj.matrix_world @ vertex.co for vertex in mesh.vertices]
        faces = [tuple(poly.vertices) for poly in mesh.polygons]
        obj_eval.to_mesh_clear()
        return vertices, faces

    keys = tongue.data.shape_keys.key_blocks
    basis = np.asarray([vertex.co[:] for vertex in keys['Basis'].data], dtype=np.float64)
    deltas = {name: np.asarray([vertex.co[:] for vertex in keys[name].data], dtype=np.float64) - basis
              for name in names}
    transform = np.asarray(tongue.matrix_world, dtype=np.float64)
    jaw_points = np.asarray([vertex.co[:] for vertex in keys['jawOpen'].data], dtype=np.float64)
    _, _, jaw_rotation = rigid_fit(basis, jaw_points)
    jaw_quaternion = Matrix(jaw_rotation.T.tolist()).to_quaternion()
    identity = Quaternion((1, 0, 0, 0))
    samples = []
    for jaw in (0., .25, .5, .75, 1.):
        for obj in objects:
            obj.data.shape_keys.key_blocks['jawOpen'].value = jaw
        for name, center in zip(DENTAL_CORRECTIVES, (.25, .5, .75)):
            value = max(0., 1. - abs(jaw - center) / .25)
            teeth.data.shape_keys.key_blocks[name].value = value
            tongue.data.shape_keys.key_blocks[name].value = value
        bpy.context.view_layer.update()
        skin_points, skin_faces = evaluated(body)
        teeth_points, _ = evaluated(teeth)
        tongue_points, tongue_faces = evaluated(tongue)
        tongue_points = np.asarray(tongue_points)
        rotation = np.asarray(identity.slerp(jaw_quaternion, jaw).to_matrix()).T
        samples.append((jaw, rotation, tongue_points, tongue_faces, np.asarray(teeth_points),
                        BVHTree.FromPolygons(skin_points, skin_faces),
                        BVHTree.FromPolygons(teeth_points, crown_faces)))
    for obj in objects:
        obj.data.shape_keys.key_blocks['jawOpen'].value = 0
    for name in DENTAL_CORRECTIVES:
        teeth.data.shape_keys.key_blocks[name].value = 0
        tongue.data.shape_keys.key_blocks[name].value = 0
    bpy.context.view_layer.update()

    failure = [None]

    def clear(name, amount, sample):
        jaw, rotation, points, faces, tooth_points, skin, crown = sample
        posed = points + amount * (deltas[name] @ rotation @ transform[:3, :3].T)
        surface = BVHTree.FromPolygons([Vector(point) for point in posed], faces, all_triangles=True)
        skin_pairs = len(surface.overlap(skin))
        overlaps = surface.overlap(crown)
        crown_pairs = len(overlaps)
        if skin_pairs or crown_pairs:
            contact = np.asarray([tooth_points[list(crown_faces[index])].mean(axis=0) for _, index in overlaps])
            failure[0] = (jaw, skin_pairs, crown_pairs,
                          contact.mean(axis=0).round(6).tolist() if len(contact) else None)
            return False
        return True

    amplitudes, envelopes = {}, {}
    for name in names:
        limits = []
        for sample in samples:
            if not clear(name, 0., sample):
                raise ValueError(f'Tongue neutral intersects the mouth in a sampled jaw pose: {name} {failure[0]}')
            safe = 0.
            for step in range(1, 21):
                amount = step / 20.
                if not clear(name, amount, sample):
                    break
                safe = amount
            if safe == 0.:
                for step in range(1, 10):
                    amount = step / 200.
                    if not clear(name, amount, sample):
                        break
                    safe = amount
            limits.append(safe)
        # Solver-basis targets remain at their authored amplitude. A line is
        # validated in combination; the envelope only describes isolated use.
        amplitudes[name] = 1.
        envelopes[name] = limits
    return amplitudes, {'jawSamples': [sample[0] for sample in samples], 'limits': envelopes,
                        'unsupported': [name for name, limits in envelopes.items() if max(limits) == 0.]}
