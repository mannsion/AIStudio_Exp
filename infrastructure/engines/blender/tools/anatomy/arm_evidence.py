"""Rest-bone landmarks for elbow-to-fingertip inspection overlays."""
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from soma import hand_surface_frame


def landmarks(rig, side):
    names = {'elbow': f'mixamorig:{side}ForeArm', 'wrist': f'mixamorig:{side}Hand',
             'index': f'mixamorig:{side}HandIndex1', 'pinky': f'mixamorig:{side}HandPinky1',
             'middle': f'mixamorig:{side}HandMiddle3'}
    if not rig or any(name not in rig.data.bones for name in names.values()):
        return None
    points = {key: rig.matrix_world @ rig.data.bones[name].head_local for key, name in names.items()}
    points['middle'] = rig.matrix_world @ rig.data.bones[names['middle']].tail_local
    return points


def posed_landmarks(rig, side):
    names = {'elbow': f'mixamorig:{side}ForeArm', 'wrist': f'mixamorig:{side}Hand',
             'index': f'mixamorig:{side}HandIndex1', 'pinky': f'mixamorig:{side}HandPinky1',
             'middle': f'mixamorig:{side}HandMiddle3'}
    if not rig or any(name not in rig.pose.bones for name in names.values()):
        return None
    points = {key: rig.matrix_world @ rig.pose.bones[name].head for key, name in names.items()}
    points['middle'] = rig.matrix_world @ rig.pose.bones[names['middle']].tail
    return points


def hand_surface_directions(rig, side):
    """Return authored palm and dorsal view directions from the hand frame."""
    points = landmarks(rig, side)
    if not points:
        return None
    palm, dorsal = hand_surface_frame(side, points['wrist'], points['index'], points['pinky'])
    return Vector(palm), Vector(dorsal)


def bounds(points, padding):
    values = list(points.values())
    return (Vector(tuple(min(p[i] for p in values) - padding for i in range(3))),
            Vector(tuple(max(p[i] for p in values) + padding for i in range(3))))


def projected(scene, camera, points):
    result = {}
    for name, point in points.items():
        value = world_to_camera_view(scene, camera, point)
        result[name] = [float(value.x), float(1 - value.y)]
    return result
