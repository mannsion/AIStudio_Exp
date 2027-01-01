"""A character's soles: where the bottom of each foot is in the skin, and how the foot rests.
A motion model stands its feet flat on the floor. A rig may not rest that way: a body drawn with its toes pointed has the heel in the air in its rest pose, and every pose copied from a flat rest then walks on tiptoe.
So the sole is read off the mesh itself: the line the foot would stand on (heel to ball), the turn that lays that line flat, and the skin vertices of the sole, to measure and to place the foot with.
Everything here is in the rig's own units, Y up, the person facing +Z, rest rotations of the bones as the file has them."""
import numpy as np


def skin_arrays(gltf):
    """The skinned mesh as numpy: rest positions [N, 3], joint slots [N, 4], weights [N, 4] and the skin's joint node list."""
    blob = gltf.binary_blob()
    primitive = next(item for mesh in gltf.meshes for item in mesh.primitives if item.attributes.JOINTS_0 is not None)

    def read(index, kind, size):
        accessor = gltf.accessors[index]
        view = gltf.bufferViews[accessor.bufferView]
        offset = (view.byteOffset or 0) + (accessor.byteOffset or 0)
        step = view.byteStride or np.dtype(kind).itemsize * size
        return np.ndarray((accessor.count, size), np.dtype(kind), blob, offset, (step, np.dtype(kind).itemsize)).copy()

    points = read(primitive.attributes.POSITION, np.float32, 3).astype(np.float64)
    links = read(primitive.attributes.JOINTS_0, {5121: np.uint8, 5123: np.uint16}[gltf.accessors[primitive.attributes.JOINTS_0].componentType], 4).astype(np.int64)
    weights = read(primitive.attributes.WEIGHTS_0, np.float32, 4).astype(np.float64)
    return points, links, weights, list(next(iter(gltf.skins)).joints)


def _lower_hull(points):
    """Lower convex hull of 2D points sorted by x."""
    hull = []
    for p in points:
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) <= 0:
            hull.pop()
        hull.append(p)
    return hull


def support_line(s, y, ball):
    """The line a foot stands on, from the lower edge of its profile: s along the foot, y up, `ball` the s of the toe joint. Returns (s_heel, y_heel, s_ball, y_ball): the longest straight stretch of the profile's lower hull before the toes."""
    keep = s <= ball + 0.25 * max(s.max() - ball, 1e-9)
    s, y = s[keep], y[keep]
    bins = np.linspace(s.min(), s.max() + 1e-9, 25)
    index = np.digitize(s, bins)
    envelope = []
    for k in np.unique(index):
        member = np.nonzero(index == k)[0]
        low = member[np.argmin(y[member])]
        envelope.append((float(s[low]), float(y[low])))
    hull = _lower_hull(sorted(envelope))
    if len(hull) < 2:
        return float(s.min()), float(y.min()), float(s.max()), float(y.min())
    best = max(zip(hull[:-1], hull[1:]), key=lambda edge: edge[1][0] - edge[0][0])
    return best[0][0], best[0][1], best[1][0], best[1][1]


class Sole:
    """One foot's sole. `flat`: the turn (world, 3x3) that lays the resting sole flat. `pitch`: how far the rest has the toes pointed down, in degrees (negative: toes up).
    `vertices`: the skin vertices of the foot and toes (rest positions), `heel` and `front` pick those at the heel and at the ball and toes: what stands on the floor is the lowest of them. `ankle_height`: from the ankle to the sole's line, once flat."""

    def __init__(self, gltf, bones, rest_world, side, arrays=None):
        points, links, weights, joints = arrays or skin_arrays(gltf)
        slot = {node: k for k, node in enumerate(joints)}
        self.foot, self.toe = bones[f'{side}Foot'], bones[f'{side}ToeBase']
        both = [slot[self.foot], slot[self.toe]]
        share = ((links == both[0]) | (links == both[1])) * weights
        total = share.sum(axis=1)
        foot_rest, toe_rest = rest_world(self.foot), rest_world(self.toe)
        self.foot_rest, self.toe_rest = foot_rest, toe_rest
        ankle, ball_at = foot_rest[:3, 3], toe_rest[:3, 3]
        forward = ball_at - ankle
        forward[1] = 0.0
        size = np.linalg.norm(forward)
        forward = forward / size if size > 1e-9 else np.array([0.0, 0.0, 1.0])
        weight_foot = ((links == both[0]) * weights).sum(axis=1)
        weight_toe = ((links == both[1]) * weights).sum(axis=1)
        on = total >= 0.95
        v = points[on]
        s = (v - ankle) @ forward
        h = v[:, 1]
        ball_s = float((ball_at - ankle) @ forward)
        s_a, y_a, s_b, y_b = support_line(s, h, ball_s)
        slope = (y_b - y_a) / max(s_b - s_a, 1e-9)
        self.pitch = float(-np.degrees(np.arctan(slope)))
        direction = forward + np.array([0.0, 1.0, 0.0]) * slope
        direction /= np.linalg.norm(direction)
        from soma import swing
        self.flat = swing(direction, forward) if abs(self.pitch) > 1.0 else np.eye(3)
        if abs(self.pitch) > 55:
            self.flat = np.eye(3)
            self.pitch = 0.0
        length = float(s.max() - s.min())
        # every vertex of the foot and toes counts: a foot tipped onto its toes stands on their tips, not on the flat of the sole
        self.vertices = v
        mine = np.nonzero(on)[0]
        self.share_toe = weight_toe[mine] / np.maximum(weight_foot[mine] + weight_toe[mine], 1e-12)
        self.heel = s <= s_a + 0.35 * (s_b - s_a)
        self.front = s >= s_b - 0.15 * (s_b - s_a)
        self.forward = forward
        self.length = length
        self.floor = float(v[:, 1].min())
        # a flat foot's ankle height: the rest, turned flat about the ankle, with its heel and ball on the floor
        rotated = (self.vertices - ankle) @ self.flat.T
        self.ankle_height = float(-rotated[:, 1].min())

    def points(self, foot_rotation, foot_place, toe_rotation, toe_place):
        """The sole's vertices in the world, [T, N, 3], from the foot's and the toe's world rotations [T, 3, 3] and positions [T, 3]."""
        local_foot = (self.vertices - self.foot_rest[:3, 3]) @ self.foot_rest[:3, :3]
        local_toe = (self.vertices - self.toe_rest[:3, 3]) @ self.toe_rest[:3, :3]
        a = foot_place[:, None, :] + np.einsum('tij,nj->tni', foot_rotation, local_foot)
        b = toe_place[:, None, :] + np.einsum('tij,nj->tni', toe_rotation, local_toe)
        t = self.share_toe[None, :, None]
        return a * (1 - t) + b * t
