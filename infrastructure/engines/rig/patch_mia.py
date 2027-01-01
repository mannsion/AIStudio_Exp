"""Build-time patch of Make-It-Animatable's util/dataset_mixamo.py: KINEMATIC_TREE came from reading the gated template bones.fbx through bpy. The same tree
(Joint objects, indices from the 52 names) is built here from the Mixamo hierarchy, so nothing gated is needed."""
import sys

path = sys.argv[1]
text = open(path).read()
old = 'KINEMATIC_TREE = get_kinematic_tree(TEMPLATE_PATH, BONES_IDX_DICT)\n'
assert text.count(old) == 1, 'KINEMATIC_TREE line not found exactly once'
new = '''def _mixamo_parent(name):
    n = name[len(MIXAMO_PREFIX):]
    fixed = {"Hips": None, "Spine": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "Neck": "Spine2", "Head": "Neck"}
    if n in fixed:
        return None if fixed[n] is None else MIXAMO_PREFIX + fixed[n]
    side = "Left" if n.startswith("Left") else "Right"
    rest = n[len(side):]
    chain = {"Shoulder": "Spine2", "Arm": side + "Shoulder", "ForeArm": side + "Arm", "Hand": side + "ForeArm", "UpLeg": "Hips", "Leg": side + "UpLeg", "Foot": side + "Leg", "ToeBase": side + "Foot"}
    if rest in chain:
        return MIXAMO_PREFIX + chain[rest]
    base, k = rest[:-1], int(rest[-1])
    return MIXAMO_PREFIX + side + ("Hand" if k == 1 else base + str(k - 1))


def _mixamo_tree(bones_idx_dict):
    template_joints = tuple(bones_idx_dict.keys())
    nodes = {}
    for name in template_joints:
        parent = _mixamo_parent(name)
        assert parent is None or parent in nodes, f"{name}: parent {parent} must come first"
        joint = Joint(name, index=bones_idx_dict[name], parent=None if parent is None else nodes[parent], children=[], template_joints=template_joints)
        if parent is not None:
            nodes[parent].children.append(joint)
        nodes[name] = joint
    return nodes[MIXAMO_PREFIX + "Hips"]


KINEMATIC_TREE = _mixamo_tree(BONES_IDX_DICT)
'''
open(path, 'w').write(text.replace(old, new))
assert '_mixamo_tree(BONES_IDX_DICT)' in open(path).read()
