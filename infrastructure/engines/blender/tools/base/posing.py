"""Posing a base GLB's rig in Blender: rotations about each bone's head in the armature's own axes (x = the character's left, -y = forward, z = up), composed down the chain. Shared by the development proofs."""
import math

from mathutils import Matrix, Quaternion, Vector

P = 'mixamorig:'
X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))


def turn(axis, degrees):
    return Quaternion(axis, math.radians(degrees)).to_matrix()


def pose(rig, spec):
    """spec: bone -> list of (axis, degrees) applied in armature axes about the bone's head, after its parent's turn."""
    import bpy
    rest = {b.name[len(P):]: b.matrix_local.to_3x3() for b in rig.data.bones}
    for pb in rig.pose.bones:
        pb.rotation_mode = 'QUATERNION'
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
    for name in [b.name[len(P):] for b in rig.data.bones]:
        turns = spec.get(name)
        if not turns:
            continue
        d = Matrix.Identity(3)
        for axis, degrees in turns:
            d = turn(axis, degrees) @ d
        r = rest[name]
        rig.pose.bones[P + name].rotation_quaternion = (r.inverted() @ d @ r).to_quaternion()
    bpy.context.view_layer.update()


def mirror(turns):
    """The same turn on the other side of the body: rotations about y and z flip their sense."""
    return [(a, d if abs(a.x) > .5 else -d) for a, d in turns]


def sym(bone, turns):
    return {'Left' + bone: turns, 'Right' + bone: mirror(turns)}


FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
POSES = {
    'rest': {},
    'arms down': {**sym('Arm', [(Y, 45)])},
    'arms up': {**sym('Arm', [(Y, -125)])},
    'arms forward': {'LeftArm': [(Z, 45), (Y, 45)], 'RightArm': [(Z, -45), (Y, -45)]},
    'deep squat': {**sym('UpLeg', [(X, -105), (Z, 12)]), **sym('Leg', [(X, 125)]), **sym('Foot', [(X, -25)]), 'Spine': [(X, 18)], 'Spine1': [(X, 12)], **sym('Arm', [(Y, 35)])},
    'wide stride': {'LeftUpLeg': [(X, -40), (Y, 0)], 'RightUpLeg': [(X, 25), (Y, 0)], 'LeftLeg': [(X, 10)], 'RightLeg': [(X, 20)], **sym('Arm', [(Y, 45)])},
    'side lunge': {'LeftUpLeg': [(Y, -35)], 'RightUpLeg': [(Y, 25)], **sym('Arm', [(Y, 60)])},
    'fist': {**sym('Arm', [(Y, 45)])},
    'head turn': {'Neck': [(Z, 28)], 'Head': [(Z, 32), (X, 8)], **sym('Arm', [(Y, 45)])},
    'bend forward': {'Spine': [(X, 35)], 'Spine1': [(X, 30)], 'Spine2': [(X, 20)], **sym('Arm', [(Y, 45)])},
    'twist': {'Spine': [(Z, 20)], 'Spine1': [(Z, 20)], 'Spine2': [(Z, 20)], 'LeftArm': [(Z, 40), (Y, 45)], 'RightArm': [(Z, 40), (Y, -45)]},
    'tpose-reach': {'LeftArm': [(Y, -45)], 'RightArm': [(Y, 45)]},
    'elbows bent': {**sym('Arm', [(Y, 45)]), 'LeftForeArm': [(Z, 100)], 'RightForeArm': [(Z, -100)]},
}
