"""Secondary motion baked into the clips: the chest bones' damped spring and the spring chains of hair and skirts (the viewer's own VRM-style spring, plus collision against the body).
The pose of a few bones over a clip is computed here from the clip's curves and the rest pose, so no frame of the scene is ever evaluated (the character's mesh is never deformed for it)."""
import json
import math
import re

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

from secondary import CHAIN, PARAMS as BREAST_PARAMS, max_degrees, matrices_to_quaternions, simulate_chains, simulate_clip

PATH = re.compile(r'^pose\.bones\["(.+)"\]\.(location|rotation_quaternion|scale)$')
# the bones whose bodies hair and skirts must not sink into
COLLIDERS = ('Head', 'Neck', 'Spine2', 'Spine1', 'Spine', 'Hips', 'LeftShoulder', 'RightShoulder', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm', 'LeftUpLeg', 'RightUpLeg', 'LeftLeg', 'RightLeg')


def plain(name):
    return name.split(':')[-1].replace('mixamorig', '')


def fcurves_of(action, slot=None):
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                if slot is None or bag.slot == slot:
                    yield from bag.fcurves


class Skeleton:
    """The armature's rest pose as numpy: every bone's matrix in armature space, its parent, and what it takes to pose a few of them."""

    def __init__(self, armature):
        self.armature = armature
        bones = list(armature.data.bones)
        self.names = [bone.name for bone in bones]
        self.index = {name: i for i, name in enumerate(self.names)}
        self.parent = [self.index[bone.parent.name] if bone.parent else -1 for bone in bones]
        self.rest = np.array([np.array(bone.matrix_local) for bone in bones])
        self.head = np.array([np.array(bone.head_local) for bone in bones])
        self.tail = np.array([np.array(bone.tail_local) for bone in bones])
        self.plain = {plain(name): i for i, name in enumerate(self.names) if plain(name) not in {plain(n) for n in self.names[:i]}}

    def chain_to_root(self, i):
        out = []
        while i >= 0:
            out.append(i)
            i = self.parent[i]
        return out[::-1]

    def closure(self, wanted):
        """The wanted bones and everything above them, parents first."""
        seen = []
        for i in wanted:
            for j in self.chain_to_root(i):
                if j not in seen:
                    seen.append(j)
        return sorted(seen, key=lambda j: len(self.chain_to_root(j)))


def _sample(fc, frames):
    count = len(fc.keyframe_points)
    co = np.empty(count * 2)
    fc.keyframe_points.foreach_get('co', co)
    return np.interp(frames, co[0::2], co[1::2])


def clip_keys(action, slot):
    """The frames a clip has keys on (the busiest curve's)."""
    best = None
    for fc in fcurves_of(action, slot):
        if best is None or len(fc.keyframe_points) > len(best.keyframe_points):
            best = fc
    if best is None:
        return np.array([])
    co = np.empty(len(best.keyframe_points) * 2)
    best.keyframe_points.foreach_get('co', co)
    return co[0::2].copy()


def pose_matrices(skeleton, action, slot, bones, frames):
    """(T, len(bones), 4, 4): each bone's matrix in armature space at the (fractional) frames, bones listed parents first with their parents among them."""
    frames = np.asarray(frames, float)
    T = len(frames)
    wanted = {skeleton.names[i] for i in bones}
    curves = {}
    for fc in fcurves_of(action, slot):
        match = PATH.match(fc.data_path)
        if match and match.group(1) in wanted:
            curves[(match.group(1), match.group(2), fc.array_index)] = fc
    out = {}
    result = np.zeros((T, len(bones), 4, 4))
    for n, i in enumerate(bones):
        name = skeleton.names[i]
        basis = np.zeros((T, 4, 4))
        basis[:] = np.eye(4)
        location = np.stack([_sample(curves[(name, 'location', a)], frames) if (name, 'location', a) in curves else np.zeros(T) for a in range(3)], 1)
        q = np.stack([_sample(curves[(name, 'rotation_quaternion', a)], frames) if (name, 'rotation_quaternion', a) in curves else np.full(T, 1. if a == 0 else 0.) for a in range(4)], 1)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        scale = np.stack([_sample(curves[(name, 'scale', a)], frames) if (name, 'scale', a) in curves else np.ones(T) for a in range(3)], 1)
        w, x, y, z = q.T
        rotation = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(T, 3, 3)
        basis[:, :3, :3] = rotation * scale[:, None, :]
        basis[:, :3, 3] = location
        parent = skeleton.parent[i]
        if parent < 0:
            pose = np.einsum('ij,tjk->tik', skeleton.rest[i], basis)
        else:
            relative = np.linalg.inv(skeleton.rest[parent]) @ skeleton.rest[i]
            pose = np.einsum('tij,jk,tkl->til', out[parent], relative, basis)
        out[i] = pose
        result[:, n] = pose
    return result


def skinning(skeleton, posed, bones):
    """Posed matrices times the inverse rest: carries a point of the rest pose to where the bone has it."""
    return np.einsum('tbij,bjk->tbik', posed, np.linalg.inv(skeleton.rest[bones]))


def fit_colliders(skeleton, armature, objects):
    """Capsules along the body's main bones, as wide as the body is there: every vertex of the body meshes belongs to its nearest bone, and the bone's capsule reaches the far side of most of them. In each bone's rest space."""
    points = []
    inverse = np.array(armature.matrix_world.inverted())
    for obj in objects:
        count = len(obj.data.vertices)
        flat = np.empty(count * 3)
        obj.data.vertices.foreach_get('co', flat)
        local = flat.reshape(-1, 3)
        matrix = inverse @ np.array(obj.matrix_world)
        points.append(local @ matrix[:3, :3].T + matrix[:3, 3])
    if not points:
        return []
    points = np.concatenate(points)
    height = float(np.ptp(points[:, 2])) or 1.
    # every vertex belongs to its nearest bone; the bone's capsule is as wide as most of its own vertices are from its axis
    a, b = skeleton.head, skeleton.tail
    ab = b - a
    nearest = np.zeros(len(points), int)
    best = np.full(len(points), np.inf)
    for k in range(len(a)):
        t = np.clip(((points - a[k]) @ ab[k]) / max(float(ab[k] @ ab[k]), 1e-12), 0, 1)
        distance = np.linalg.norm(points - (a[k] + t[:, None] * ab[k]), axis=1)
        closer = distance < best
        best[closer] = distance[closer]
        nearest[closer] = k
    colliders = []
    for name in COLLIDERS:
        i = skeleton.plain.get(name)
        if i is None:
            continue
        mine = best[nearest == i]
        if len(mine) < 20:
            continue
        radius = float(np.clip(np.percentile(mine, 80) * 0.95, 0.012 * height, 0.13 * height))
        inverse_rest = np.linalg.inv(skeleton.rest[i])
        colliders.append((i, (inverse_rest[:3, :3] @ skeleton.head[i] + inverse_rest[:3, 3]).tolist(), (inverse_rest[:3, :3] @ skeleton.tail[i] + inverse_rest[:3, 3]).tolist(), radius))
    return colliders


def read_springs(path):
    """The spring chains a file lists: a list of chains, or an object with `chains`."""
    if not path:
        return []
    data = json.load(open(path))
    if isinstance(data, dict):
        data = data.get('chains', [])
    return [chain for chain in data if isinstance(chain, dict) and chain.get('bones')]


def build_chains(skeleton, springs):
    """Chains the armature really has, as the simulation takes them; the rest are named as skipped."""
    chains, skipped = [], []
    in_chain = {name for spring in springs for name in spring['bones']}
    for spring in springs:
        names = [name if name in skeleton.index else next((n for n in skeleton.names if plain(n) == plain(name)), None) for name in spring['bones']]
        if any(name is None for name in names):
            skipped.append(f"{spring['bones'][0]}: bones missing")
            continue
        indices = [skeleton.index[name] for name in names]
        parent = skeleton.parent[indices[0]]
        if parent < 0 or skeleton.names[parent] in in_chain:
            skipped.append(f'{names[0]}: no body bone above it')
            continue
        if any(skeleton.parent[indices[k]] != indices[k - 1] for k in range(1, len(indices))):
            skipped.append(f'{names[0]}: bones are not one line')
            continue
        lengths = np.linalg.norm(skeleton.tail[indices] - skeleton.head[indices], axis=1)
        values = {key: float(spring[alias]) for key, alias in (('stiffness', 'stiffness'), ('drag', 'drag'), ('drag', 'damping'), ('gravity', 'gravity'), ('maxAngle', 'maxAngle')) if isinstance(spring.get(alias), (int, float)) and not isinstance(spring.get(alias), bool)}
        chains.append({'bones': names, 'indices': indices, 'rest': skeleton.rest[indices], 'length': lengths, 'driver': parent, **values})
    return chains, skipped


def _sim_grid(keys, fps):
    """The frames the simulation steps through between a clip's keys: about 60 a second. Returns them and how many steps lie between two keys."""
    delta = np.diff(keys)
    steps = max(1, int(math.ceil(float(np.median(delta)) / fps * 60 - 1e-6)))
    frames = (keys[:-1, None] + delta[:, None] * np.arange(steps)[None, :] / steps).reshape(-1)
    return np.append(frames, keys[-1]), steps


def key_rotation(action, slot, bone, frames, quaternions):
    """Keys a pose bone's rotation_quaternion on the clip's action, replacing what was there."""
    strip = action.layers[0].strips[0]
    bag = strip.channelbag(slot, ensure=True)
    for index in range(4):
        path = f'pose.bones["{bone}"].rotation_quaternion'
        for fc in list(bag.fcurves):
            if fc.data_path == path and fc.array_index == index:
                bag.fcurves.remove(fc)
        fc = bag.fcurves.new(path, index=index, group_name=bone)
        fc.keyframe_points.add(len(frames))
        flat = np.empty(len(frames) * 2)
        flat[0::2] = frames
        flat[1::2] = quaternions[:, index]
        fc.keyframe_points.foreach_set('co', flat)
        for point in fc.keyframe_points:
            point.interpolation = 'LINEAR'
        fc.update()


def bake_chains(skeleton, chains, colliders, action, slot, fps, loop, up):
    """Simulates every chain over one clip and keys the chain bones. Returns the clip's numbers: the biggest bend, the fastest turn a chain bone makes, and how far the last key was from the first before the seam was closed."""
    keys = clip_keys(action, slot)
    if len(keys) < 2:
        return None
    frames, steps = _sim_grid(keys, fps)
    spacing = float(np.median(np.diff(keys))) / fps
    driving = skeleton.closure([c['driver'] for c in chains] + [collider[0] for collider in colliders])
    place = {bone: n for n, bone in enumerate(driving)}
    posed = pose_matrices(skeleton, action, slot, driving, frames)
    # the character's travel across the floor is not wind on its hair: the simulation sees it standing where it started (turns, bobbing and the limbs all stay)
    root = next(n for n, bone in enumerate(driving) if skeleton.parent[bone] < 0)
    travel = posed[:, root, :3, 3] - posed[0, root, :3, 3]
    travel -= np.outer(travel @ np.asarray(up, float), np.asarray(up, float))
    posed[:, :, :3, 3] -= travel[:, None, :]
    skin = skinning(skeleton, posed, driving)
    simulated = [{**c, 'parent': place[c['driver']]} for c in chains]
    wired = [(place[i], head, tail, radius) for i, head, tail, radius in colliders if i in place]
    # looping clips run twice and the second round is kept, so the end meets the start
    quats = simulate_chains(simulated, np.concatenate([skin, skin[1:]]) if loop else skin, spacing / steps, wired, up=up)
    if loop:
        quats = quats[len(skin) - 1:]
    at_keys = quats[::steps][:len(keys)]
    angle = lambda a, b: np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=-1)), 0, 1)))
    seam = float(angle(at_keys[0], at_keys[-1]).max()) if loop else 0.
    if loop:
        at_keys[-1] = at_keys[0]
    for c, chain in enumerate(chains):
        for k, name in enumerate(chain['bones']):
            key_rotation(action, slot, name, keys, at_keys[:, c, k])
    return {'maxDegrees': float(np.degrees(2 * np.arccos(np.clip(at_keys[..., 0], -1, 1))).max()), 'maxDegreesPerSecond': float(angle(at_keys[1:], at_keys[:-1]).max() / spacing), 'seamDegrees': seam}


def bake_chest(skeleton, action, slot, fps, params, up=(0, 0, 1)):
    """The breast bones' spring over one clip (the old `secondary` tool, on the same curves). Returns its numbers, or None when there are no breast bones."""
    found = {}
    for i, name in enumerate(skeleton.names):
        if name.startswith('aistudio:') and plain(name) in ('LeftBreast', 'RightBreast'):
            found['left' if plain(name) == 'LeftBreast' else 'right'] = i
    if not found:
        return None
    hips = skeleton.plain.get('Hips')
    parents = {skeleton.parent[i] for i in found.values()}
    if hips is None or len(parents) != 1 or next(iter(parents)) < 0:
        return None
    parent = parents.pop()
    keys = clip_keys(action, slot)
    if len(keys) < 2:
        return None
    posed = pose_matrices(skeleton, action, slot, skeleton.closure([parent, hips]), keys)
    order = skeleton.closure([parent, hips])
    parent_mats, hips_mats = posed[:, order.index(parent)], posed[:, order.index(hips)]
    inverse = np.linalg.inv(skeleton.rest[parent])
    sides, rests = {}, {}
    for side, i in found.items():
        tip = next((j for j in range(len(skeleton.names)) if skeleton.parent[j] == i and plain(skeleton.names[j]) == plain(skeleton.names[i]) + 'Tip'), None)
        if tip is None:
            return None
        sides[side] = (inverse[:3, :3] @ skeleton.head[i] + inverse[:3, 3], inverse[:3, :3] @ skeleton.head[tip] + inverse[:3, 3])
        rests[side] = (inverse @ skeleton.rest[i])[:3, :3]
    times = (keys - keys[0]) / fps
    quats = simulate_clip(times, parent_mats, hips_mats, sides, params, up=up, parent_rest=skeleton.rest[parent], hips_rest=skeleton.rest[hips])
    for side, i in found.items():
        rest = rests[side]
        local = np.array([(rest.T @ Quaternion((w, x, y, z)).to_matrix() @ rest) for x, y, z, w in quats[side]])
        key_rotation(action, slot, skeleton.names[i], keys, matrices_to_quaternions(local))
    return {'bones': [skeleton.names[i] for i in found.values()], 'frames': len(keys), 'maxDegrees': {side: max_degrees(quats[side]) for side in found}, 'params': params}
