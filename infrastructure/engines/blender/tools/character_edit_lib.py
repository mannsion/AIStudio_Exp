"""Changes a finished character's mesh and paint in place, without regenerating it. The face step's mesh.glb (rigged, textured, ARKit morph targets, eyes, teeth and tongue as their own
meshes) is read and written as plain glTF buffers with numpy: Blender's importer may merge, split or reorder vertices and drops what it does not know, and an edit must keep the vertex
count and order, the UVs, the joint names, the weights and the morph target names. Whatever an edit does not touch is copied byte for byte.

Everything is expressed as a smooth map of space, `F(points) -> points`: the surface, the eyes, teeth and tongue, the skeleton's joints and the helper bones all go through the same map, and
every morph target follows it through the map's Jacobian, so a blink or a jaw opening still does what it did on the edited body. Edits that are not a map (inflate, smooth, flatten,
symmetrize) move vertices by a displacement field and leave the morph deltas as they were.

Units: the file's own (a character is about one unit tall, the export scales it to a real height). `Character.mm` turns file units into real millimetres at `height_m`."""
import hashlib
import io
import json
import math
import struct

import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
CODE = {np.dtype(v): k for k, v in CT.items()}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
TYPE = {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4', 16: 'MAT4'}


class EditError(Exception):
    """A request the tool refuses, said so the caller can fix the call."""


# ---- glTF buffers -----------------------------------------------------------------------------------------------------------------------------------

class Glb:
    """A binary glTF as its JSON and one blob. Accessors are read dense (sparse ones expanded) and written back as new buffer views; save() drops the views nothing points at any more
    and keeps every other byte where it was."""

    def __init__(self, path):
        with open(path, 'rb') as file:
            data = file.read()
        magic, version, _ = struct.unpack_from('<4sII', data, 0)
        if magic != b'glTF' or version != 2:
            raise EditError('The file is not a binary glTF 2.0.')
        position, self.g, self.blob = 12, None, b''
        while position < len(data):
            size, kind = struct.unpack_from('<I4s', data, position)
            body = data[position + 8:position + 8 + size]
            if kind == b'JSON':
                self.g = json.loads(body)
            elif kind == b'BIN\0':
                self.blob = bytearray(body)
            position += 8 + size
        if self.g is None:
            raise EditError('The glTF has no JSON chunk.')
        if self.g.get('extensionsRequired'):
            raise EditError(f"The glTF requires extensions this tool does not edit: {', '.join(self.g['extensionsRequired'])}.")

    # reading
    def _view_bytes(self, view, offset, count, size):
        bv = self.g['bufferViews'][view]
        start = bv.get('byteOffset', 0) + offset
        stride = bv.get('byteStride') or size
        if stride == size:
            return np.frombuffer(self.blob, np.uint8, count * size, start)
        raw = np.frombuffer(self.blob, np.uint8)
        rows = np.arange(count, dtype=np.int64)[:, None] * stride + start + np.arange(size)[None]
        return raw[rows].reshape(-1)

    def read(self, index):
        """The accessor as an array (count, components): a copy, sparse substitutions applied."""
        a = self.g['accessors'][index]
        dt = np.dtype(CT[a['componentType']])
        n = NC[a['type']]
        if 'bufferView' in a:
            out = self._view_bytes(a['bufferView'], a.get('byteOffset', 0), a['count'], dt.itemsize * n).view(dt).reshape(a['count'], n).copy()
        else:
            out = np.zeros((a['count'], n), dt)
        sparse = a.get('sparse')
        if sparse:
            ids = sparse['indices']
            idx = self._view_bytes(ids['bufferView'], ids.get('byteOffset', 0), sparse['count'], np.dtype(CT[ids['componentType']]).itemsize).view(CT[ids['componentType']]).astype(np.int64)
            vals = self._view_bytes(sparse['values']['bufferView'], sparse['values'].get('byteOffset', 0), sparse['count'], dt.itemsize * n).view(dt).reshape(-1, n)
            out[idx] = vals
        return out

    def is_sparse(self, index):
        return 'sparse' in self.g['accessors'][index]

    def weights_float(self, index):
        a = self.g['accessors'][index]
        raw = self.read(index)
        if a['componentType'] == 5126:
            return raw.astype(np.float64)
        return raw.astype(np.float64) / float(np.iinfo(CT[a['componentType']]).max)

    # writing
    def _append(self, data, target=None):
        while len(self.blob) % 4:
            self.blob.append(0)
        offset = len(self.blob)
        self.blob += data
        view = {'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)}
        if target:
            view['target'] = target
        self.g['bufferViews'].append(view)
        return len(self.g['bufferViews']) - 1

    def write(self, index, array, sparse=None):
        """Replaces an accessor's content. `sparse` None keeps the accessor's own kind; a sparse accessor stores only the rows that are not zero."""
        a = self.g['accessors'][index]
        dt = np.dtype(CT[a['componentType']])
        array = np.ascontiguousarray(array, dt)
        n = NC[a['type']]
        if array.shape != (a['count'], n):
            raise EditError(f'Accessor {index}: the new content has shape {array.shape}, expected {(a["count"], n)}.')
        was = a.get('bufferView') is not None and self.g['bufferViews'][a['bufferView']].get('target')
        sparse = ('sparse' in a) if sparse is None else sparse
        for key in ('bufferView', 'byteOffset', 'sparse'):
            a.pop(key, None)
        if sparse:
            rows = np.nonzero((array != 0).any(axis=1))[0]
            if not len(rows):
                pass  # an accessor without a view is all zeros
            else:
                ids = self._append(rows.astype(np.uint32).tobytes())
                vals = self._append(np.ascontiguousarray(array[rows]).tobytes())
                a['sparse'] = {'count': int(len(rows)), 'indices': {'bufferView': ids, 'componentType': 5125}, 'values': {'bufferView': vals}}
        else:
            a['bufferView'] = self._append(array.tobytes(), was or None)
        if 'min' in a or 'max' in a:
            a['min'], a['max'] = [float(v) for v in array.min(axis=0)], [float(v) for v in array.max(axis=0)]

    def image(self, index):
        view = self.g['images'][index]['bufferView']
        bv = self.g['bufferViews'][view]
        return bytes(self.blob[bv.get('byteOffset', 0):bv.get('byteOffset', 0) + bv['byteLength']])

    def write_image(self, index, data):
        self.g['images'][index]['bufferView'] = self._append(data)

    # saving
    def dump(self):
        g = json.loads(json.dumps(self.g))
        used = set()

        def walk(node, collect):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key == 'bufferView' and isinstance(value, int):
                        collect(node, key)
                    else:
                        walk(value, collect)
            elif isinstance(node, list):
                for value in node:
                    walk(value, collect)

        rest = {k: v for k, v in g.items() if k != 'bufferViews'}
        walk(rest, lambda node, key: used.add(node[key]))
        order = sorted(used)
        blob, views, remap = bytearray(), [], {}
        for old in order:
            view = dict(g['bufferViews'][old])
            while len(blob) % 4:
                blob.append(0)
            start = view.get('byteOffset', 0)
            remap[old] = len(views)
            view['byteOffset'] = len(blob)
            blob += self.blob[start:start + view['byteLength']]
            views.append(view)
        walk(rest, lambda node, key: node.__setitem__(key, remap[node[key]]))
        g.update(rest)
        g['bufferViews'] = views
        g['buffers'] = [{**g['buffers'][0], 'byteLength': len(blob)}]
        text = json.dumps(g, separators=(',', ':')).encode()
        text += b' ' * (-len(text) % 4)
        blob += b'\0' * (-len(blob) % 4)
        return struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(blob)) + struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(blob), b'BIN\0') + bytes(blob)

    def save(self, path):
        data = self.dump()
        with open(path, 'wb') as file:
            file.write(data)
        return len(data)


def bone_key(name):
    for prefix in ('mixamorig:', 'mixamorig_', 'mixamorig'):
        if (name or '').startswith(prefix):
            return name[len(prefix):]
    return name or ''


def smoothstep(low, high, x):
    t = np.clip((np.asarray(x, dtype=np.float64) - low) / (high - low), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def bump(x, low0, low1, high0, high1):
    """0 below low0, rising to 1 at low1, 1 until high0, falling to 0 at high1."""
    return smoothstep(low0, low1, x) * (1.0 - smoothstep(high0, high1, x))


def vertex_normals(points, tris):
    corner = points[tris]
    face = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    total = np.zeros_like(points)
    for k in range(3):
        np.add.at(total, tris[:, k], face)
    return total


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)


def rotate_between(a, b, v):
    """Applies to `v` the rotation that takes the direction `a` to `b` (row-wise); rows where they agree are returned untouched."""
    a, b = unit(a), unit(b)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis, axis=1)
    c = (a * b).sum(1)
    out = v.copy()
    on = s > 1e-9
    if on.any():
        k = axis[on] / s[on, None]
        vv = v[on]
        cc, ss = c[on, None], s[on, None]
        out[on] = vv * cc + np.cross(k, vv) * ss + k * (k * vv).sum(1, keepdims=True) * (1 - cc)
    return out


# ---- the character ----------------------------------------------------------------------------------------------------------------------------------

class Part:
    """One vertex buffer of the file and what hangs on it: the body (its `person` and `face` primitives share one), an eye, the teeth."""

    def __init__(self, glb, name, position_accessor, primitives, target_names):
        self.glb, self.name, self.accessor = glb, name, position_accessor
        first = primitives[0]['attributes']
        self.acc = {key: value for key, value in first.items() if key in ('POSITION', 'NORMAL', 'TEXCOORD_0', 'JOINTS_0', 'WEIGHTS_0', 'COLOR_0')}
        self.materials = [(p.get('material'), glb.g['materials'][p['material']]['name'] if p.get('material') is not None else None) for p in primitives]
        self.pos = glb.read(position_accessor).astype(np.float64)
        self.pos0 = self.pos.copy()
        self.nrm = glb.read(first['NORMAL']).astype(np.float64) if 'NORMAL' in first else None
        self.nrm0 = None if self.nrm is None else self.nrm.copy()
        self.joints = glb.read(first['JOINTS_0']).astype(np.int64) if 'JOINTS_0' in first else None
        self.weights = glb.weights_float(first['WEIGHTS_0']) if 'WEIGHTS_0' in first else None
        self.uv = glb.read(first['TEXCOORD_0']).astype(np.float64) if 'TEXCOORD_0' in first else None
        self.prim_tris = [glb.read(p['indices']).reshape(-1, 3).astype(np.int64) for p in primitives]
        self.tris = np.concatenate(self.prim_tris)
        self.target_names = target_names
        # morph targets by accessor, shared between the primitives that share them
        self.t_pos, self.t_nrm = {}, {}
        for p in primitives:
            for t, target in enumerate(p.get('targets') or []):
                if t not in self.t_pos:
                    self.t_pos[t] = target['POSITION']
                    if 'NORMAL' in target:
                        self.t_nrm[t] = target['NORMAL']
                elif self.t_pos[t] != target['POSITION'] or self.t_nrm.get(t) != target.get('NORMAL'):
                    raise EditError(f'Part {name}: primitives of one vertex buffer carry different morph target accessors; not edited.')
        self.dpos = np.stack([glb.read(self.t_pos[t]) for t in sorted(self.t_pos)]).astype(np.float32) if self.t_pos else np.zeros((0, len(self.pos), 3), np.float32)
        self.dnrm = np.stack([glb.read(self.t_nrm[t]) for t in sorted(self.t_nrm)]).astype(np.float32) if self.t_nrm and len(self.t_nrm) == len(self.t_pos) else None
        self.dpos0 = self.dpos.copy() if len(self.dpos) else self.dpos
        self.dnrm0 = None if self.dnrm is None else self.dnrm.copy()
        self.hash = {'tris': hashlib.sha1(self.tris.tobytes()).hexdigest(), 'uv': hashlib.sha1(self.uv.tobytes()).hexdigest() if self.uv is not None else None,
                     'joints': hashlib.sha1(self.joints.tobytes()).hexdigest() if self.joints is not None else None,
                     'weights': hashlib.sha1(self.weights.tobytes()).hexdigest() if self.weights is not None else None}

    def material_vertices(self, material):
        """The vertices of the primitives that use the material of that name."""
        picked = [self.prim_tris[i] for i, (_, name) in enumerate(self.materials) if name == material]
        return np.unique(np.concatenate(picked)) if picked else np.zeros(0, np.int64)

    def fix_normals(self, before):
        """Turns each vertex normal by how much the surface around that vertex turned between `before` and now: hard edges stay hard."""
        if self.nrm is None:
            return
        old, new = vertex_normals(before, self.tris), vertex_normals(self.pos, self.tris)
        changed = np.abs(unit(new) - unit(old)).max(axis=1) > 1e-9
        if changed.any():
            fixed = self.nrm.copy()
            fixed[changed] = unit(rotate_between(old[changed], new[changed], self.nrm[changed]))
            self.nrm = fixed

    def set(self, position, jacobian=None):
        """Moves the vertices. With the map's Jacobian the morph deltas follow it (and the normal deltas its inverse transpose); without one they stay as they were."""
        before = self.pos
        self.pos = position
        self.fix_normals(before)
        if jacobian is not None and len(self.dpos):
            moved = np.abs(jacobian - np.eye(3)).max(axis=(1, 2)) > 1e-6
            if moved.any():
                jm = jacobian[moved].astype(np.float32)
                self.dpos[:, moved] = np.einsum('nij,tnj->tni', jm, self.dpos[:, moved])
                if self.dnrm is not None:
                    inv_t = np.linalg.inv(jacobian[moved]).transpose(0, 2, 1).astype(np.float32)
                    self.dnrm[:, moved] = np.einsum('nij,tnj->tni', inv_t, self.dnrm[:, moved])

    @property
    def changed(self):
        return np.abs(self.pos - self.pos0).max(axis=1) > 0 if len(self.pos) else np.zeros(0, bool)


class Rig:
    """The skeleton: the skin's joints by name, their parents and where they stand in the rest pose."""

    def __init__(self, glb):
        g = glb.g
        self.glb = glb
        self.skin = g['skins'][0] if g.get('skins') else None
        self.nodes = g['nodes']
        self.parent = {c: p for p, n in enumerate(self.nodes) for c in n.get('children', [])}
        self.joints = list(self.skin['joints']) if self.skin else []
        self.names = [self.nodes[i].get('name', '') for i in self.joints]
        self.slot = {bone_key(n): s for s, n in enumerate(self.names)}
        self.ibm = glb.read(self.skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64) if self.skin and 'inverseBindMatrices' in self.skin else None
        self.world = {i: self._world(i) for i in range(len(self.nodes))}
        self.world0 = {i: m.copy() for i, m in self.world.items()}

    def _local(self, node):
        n = self.nodes[node]
        if 'matrix' in n:
            return np.array(n['matrix'], float).reshape(4, 4).T
        m = np.eye(4)
        r = np.eye(3)
        if n.get('rotation'):
            x, y, z, w = n['rotation']
            r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        s = np.diag(n['scale']) if n.get('scale') else np.eye(3)
        m[:3, :3] = r @ s
        if n.get('translation'):
            m[:3, 3] = n['translation']
        return m

    def _world(self, node):
        chain, i = [], node
        while i is not None:
            chain.append(i)
            i = self.parent.get(i)
        m = np.eye(4)
        for i in reversed(chain):
            m = m @ self._local(i)
        return m

    def find(self, name):
        """A joint's node index by its name with or without the Mixamo prefix, case-insensitive; None when the skeleton has none."""
        want = bone_key(name).lower().replace(' ', '')
        for word, bone in (('knee', 'leg'), ('ankle', 'foot'), ('elbow', 'forearm'), ('wrist', 'hand'), ('hip', 'upleg'), ('thigh', 'upleg'), ('pelvis', 'hips')):
            if want.endswith(word) and (want[:-len(word)] in ('left', 'right', '')):
                want = want[:-len(word)] + bone
        for i, n in zip(self.joints, self.names):
            if bone_key(n).lower() == want:
                return i
        return None

    def at(self, name):
        i = self.find(name)
        if i is None:
            raise EditError(f"The skeleton has no joint '{name}'. Joints: {', '.join(bone_key(n) for n in self.names)}.")
        return self.world[i][:3, 3].copy()

    def set_positions(self, positions):
        """Puts joints (node index -> world position) at new places: orientations stay, the local translations and the inverse bind matrices follow."""
        for i, p in positions.items():
            self.world[i] = self.world[i].copy()
            self.world[i][:3, 3] = p
        for i in positions:
            parent = self.parent.get(i)
            local = np.linalg.inv(self.world[parent]) @ self.world[i] if parent is not None else self.world[i]
            self.nodes[i]['translation'] = [float(v) for v in local[:3, 3]]
        # a child whose parent moved keeps its world place: its local translation is rewritten against the parent's new place
        for i in self.parent:
            if i in positions:
                continue
            parent = self.parent[i]
            if parent in positions:
                local = np.linalg.inv(self.world[parent]) @ self.world[i]
                self.nodes[i]['translation'] = [float(v) for v in local[:3, 3]]

    def inverse_bind(self):
        return np.stack([np.linalg.inv(self.world[i]) for i in self.joints])

    def local_of(self, node):
        return self._local(node)


class Character:
    """The finished body as a numpy model. `parts` by name (`body`, `teeth`, `iris_left` ...), `rig`, and the edits."""

    def __init__(self, path, height_m=1.72):
        self.path = path
        self.glb = Glb(path)
        g = self.glb.g
        self.height_m = float(height_m)
        self.parts = {}
        owners = {}
        for mesh in g['meshes']:
            names = (mesh.get('extras') or {}).get('targetNames') or []
            groups = {}
            for p in mesh['primitives']:
                groups.setdefault(p['attributes']['POSITION'], []).append(p)
            for accessor, prims in groups.items():
                mats = [g['materials'][p['material']]['name'] for p in prims if p.get('material') is not None]
                name = 'body' if 'person' in mats or ('face' in mats and 'body' not in self.parts) else (mats[0] if mats else f'part{accessor}')
                if name in self.parts:
                    name = f'{name}{accessor}'
                self.parts[name] = Part(self.glb, name, accessor, prims, names)
                owners[name] = names
        if 'body' not in self.parts:
            raise EditError('The file has no body mesh (a primitive with the `person` material).')
        self.body = self.parts['body']
        self.target_names = next(iter(owners.values()), [])
        self.rig = Rig(self.glb)
        self.ground = float(self.body.pos[:, 1].min())
        self.top = float(self.body.pos[:, 1].max())
        self.H = self.top - self.ground
        self.log = []
        self.images = {}  # image index -> RGB(A) array being painted
        self._lm = None
        self.painted = []
        self.touched = np.zeros(len(self.body.pos), bool)

    def midline(self):
        """The x of the body's centre line: between the hip joints, else the middle of the surface."""
        try:
            return 0.5 * (self.rig.at('LeftUpLeg')[0] + self.rig.at('RightUpLeg')[0])
        except EditError:
            return float(self.body.pos[:, 0].mean())

    # units
    @property
    def mm_per_unit(self):
        return self.height_m * 1000.0 / self.H

    def mm(self, units):
        return np.asarray(units) * self.mm_per_unit

    # ---- the one way geometry moves
    def apply_map(self, F, joints=True, jacobian=True):
        """Moves everything through the space map F: every part's vertices (with the morph deltas through F's Jacobian), the eyes and teeth with them, and the joints."""
        h = 2e-4 * self.H
        eye = np.eye(3)
        for part in self.parts.values():
            p = part.pos
            new = F(p)
            J = None
            if jacobian:
                J = np.empty((len(p), 3, 3))
                for k in range(3):
                    step = eye[k] * h
                    J[:, :, k] = (F(p + step) - F(p - step)) / (2 * h)
                J[np.abs(J - eye).max(axis=(1, 2)) < 2e-6] = eye
            part.set(new, J)
        if joints:
            self.rig.set_positions({i: F(self.rig.world[i][:3, 3][None])[0] for i in self.rig.joints})
        self._lm = None

    def displace(self, delta, part='body'):
        """Moves one part's vertices by a field (file units): the morph deltas are left as they are."""
        p = self.parts[part]
        p.set(p.pos + delta, None)
        if part == 'body':
            self.touched |= np.linalg.norm(delta, axis=1) > 1e-9
        self._lm = None

    def ground_feet(self):
        """Puts the soles back where they stood: the whole character moves up or down as one."""
        shift = self.ground - float(self.body.pos[:, 1].min())
        if abs(shift) > 1e-9:
            self.apply_map(lambda p: p + np.array([0.0, shift, 0.0]), jacobian=False)
        return shift

    # ---- saving
    def write(self, path):
        glb = self.glb
        for part in self.parts.values():
            if not np.array_equal(part.pos, part.pos0):
                glb.write(part.acc['POSITION'], part.pos.astype(np.float32))
            if part.nrm is not None and not np.array_equal(part.nrm, part.nrm0):
                glb.write(part.acc['NORMAL'], part.nrm.astype(np.float32))
            if len(part.dpos) and not np.array_equal(part.dpos, part.dpos0):
                for t, accessor in part.t_pos.items():
                    if not np.array_equal(part.dpos[t], part.dpos0[t]):
                        glb.write(accessor, part.dpos[t])
            if part.dnrm is not None and not np.array_equal(part.dnrm, part.dnrm0):
                for t, accessor in part.t_nrm.items():
                    if not np.array_equal(part.dnrm[t], part.dnrm0[t]):
                        glb.write(accessor, part.dnrm[t])
        rig = self.rig
        if rig.skin and any(not np.array_equal(rig.world[i], rig.world0[i]) for i in rig.joints):
            glb.write(rig.skin['inverseBindMatrices'], rig.inverse_bind().transpose(0, 2, 1).reshape(-1, 16).astype(np.float32))
        for index, picture in self.images.items():
            glb.write_image(index, picture)
        return glb.save(path)


# ---- where things are on this body --------------------------------------------------------------------------------------------------------------------

SIDES = {'left': 1.0, 'right': -1.0}


class Landmarks:
    """The body's measurements, found from its own mesh and skeleton (never from a fixed template): everything the ops need to know where a waist or a bust is."""

    def __init__(self, ch):
        self.ch = ch
        rig, body = ch.rig, ch.body
        P = body.pos
        self.H = ch.H
        self.ground = float(P[:, 1].min())
        J = rig.at
        self.hips, self.spine1, self.spine2, self.neck, self.head = J('Hips'), J('Spine1'), J('Spine2'), J('Neck'), J('Head')
        self.cx = 0.5 * (J('LeftUpLeg')[0] + J('RightUpLeg')[0])
        slots = np.array([bone_key(n) for n in rig.names])
        dominant = slots[body.joints[np.arange(len(P)), body.weights.argmax(1)]]
        self.torso_mask = np.isin(dominant, ['Hips', 'Spine', 'Spine1', 'Spine2', 'LeftUpLeg', 'RightUpLeg'])
        y = P[:, 1]
        # the narrowest the trunk gets between the pelvis and the chest: the waist; the widest below it: the hips
        step = 0.012 * self.H
        lo, hi = self.hips[1], self.spine2[1] - 0.02 * self.H
        bins = np.arange(lo, hi, step)
        width = np.array([np.ptp(P[self.torso_mask & (y >= b) & (y < b + step), 0]) if (self.torso_mask & (y >= b) & (y < b + step)).any() else np.inf for b in bins])
        width = np.convolve(np.where(np.isfinite(width), width, np.nanmax(width[np.isfinite(width)])), np.ones(3) / 3, mode='same')
        inner = slice(int(0.25 * len(bins)), max(int(0.25 * len(bins)) + 1, len(bins) - 1))
        self.waist_y = float(bins[inner][np.argmin(width[inner])] + step / 2) if len(bins) > 4 else float(0.55 * lo + 0.45 * hi)
        self.waist_width = float(np.min(width[inner]))
        # the crotch: the lowest place the two legs still touch at the midline
        mid = (np.abs(P[:, 0] - self.cx) < 0.012 * self.H) & (y > self.ground + 0.25 * self.H) & (y < self.hips[1])
        self.crotch_y = float(np.sort(y[mid])[min(4, mid.sum() - 1)]) if mid.sum() > 5 else float(J('LeftUpLeg')[1] - 0.04 * self.H)
        step2 = 0.012 * self.H
        bins2 = np.arange(self.crotch_y + 0.06 * self.H, self.waist_y - 0.03 * self.H, step2)
        w2 = np.array([np.ptp(P[(y >= b) & (y < b + step2) & self.torso_mask, 0]) if ((y >= b) & (y < b + step2) & self.torso_mask).any() else 0.0 for b in bins2])
        self.hips_y = float(bins2[int(np.argmax(w2))] + step2 / 2) if len(bins2) else self.crotch_y + 0.05 * self.H
        self.hips_width = float(w2.max()) if len(w2) else 0.0
        face = body.material_vertices('face')
        self.chin_y = float(P[face, 1].min()) if len(face) else float(self.head[1] - 0.02 * self.H)
        self.top_y = float(P[:, 1].max())
        # the head: an ellipsoid around what stands above the chin
        up = y > self.chin_y + 0.01 * self.H
        self.head_centre = np.array([P[up, 0].mean(), 0.5 * (self.chin_y + self.top_y), 0.5 * (P[up, 2].min() + P[up, 2].max())])
        self.head_axes = np.array([0.5 * np.ptp(P[up, 0]) * 1.05, 0.5 * (self.top_y - self.chin_y) * 1.05, 0.5 * np.ptp(P[up, 2]) * 1.05])
        self.bust = self._bust()

    def _bust(self):
        ch, rig, P, body = self.ch, self.ch.rig, self.ch.body.pos, self.ch.body
        H = self.H
        found = {}
        for side, sign in SIDES.items():
            cap = side.capitalize()
            tip, root = rig.find(f'aistudio:{cap}BreastTip'), rig.find(f'aistudio:{cap}Breast')
            if tip is not None and root is not None:
                apex, pivot = rig.world[tip][:3, 3].copy(), rig.world[root][:3, 3].copy()
                radius = float(np.linalg.norm(apex - pivot) / 0.9)
                found[side] = {'apex': apex, 'pivot': pivot, 'R': max(radius, 0.04 * H), 'helpers': True}
                continue
            x = self.cx + sign * 0.056 * H
            y = self.spine2[1] - 0.03 * H
            near = self.torso_mask & (np.abs(P[:, 0] - x) < 0.02 * H) & (np.abs(P[:, 1] - y) < 0.025 * H) & (body.nrm[:, 2] > 0.2)
            z = float(P[near, 2].max()) if near.any() else float(self.spine2[2] + 0.05 * H)
            R = 0.055 * H
            apex = np.array([x, y, z])
            found[side] = {'apex': apex, 'pivot': apex - np.array([0, 0, 0.9 * R]), 'R': R, 'helpers': False}
        return found

    def limb(self, a, b):
        return rig_pair(self.ch.rig, a, b)


def rig_pair(rig, a, b):
    return rig.at(a), rig.at(b)


def capsule(P, a, b):
    """Along a segment: s (0 at a, 1 at b, unclipped), the distance from its axis, and the radial vector."""
    axis = b - a
    length = float(np.linalg.norm(axis))
    u = axis / length
    rel = P - a
    along = rel @ u
    radial = rel - along[:, None] * u
    return along / length, np.linalg.norm(radial, axis=1), radial, u, length


# ---- weights of regions and the maps built from them -------------------------------------------------------------------------------------------------

PART_ALIASES = {
    'bust': 'bust', 'breast': 'bust', 'breasts': 'bust', 'boobs': 'bust', 'chest size': 'bust', 'bosom': 'bust',
    'waist': 'waist', 'hips': 'hips', 'hip': 'hips', 'glutes': 'glutes', 'butt': 'glutes', 'bum': 'glutes', 'buttocks': 'glutes', 'ass': 'glutes',
    'thighs': 'thighs', 'thigh': 'thighs', 'calves': 'calves', 'calf': 'calves', 'lower legs': 'calves', 'upper arms': 'upper_arms', 'upper arm': 'upper_arms', 'upperarms': 'upper_arms', 'biceps': 'upper_arms',
    'forearms': 'forearms', 'forearm': 'forearms', 'hands': 'hands', 'hand': 'hands', 'feet': 'feet', 'foot': 'feet', 'head': 'head', 'neck': 'neck',
    'shoulders width': 'shoulders', 'shoulder width': 'shoulders', 'shoulders': 'shoulders', 'shoulder': 'shoulders',
    'leg length': 'leg_length', 'legs length': 'leg_length', 'legs': 'leg_length', 'arm length': 'arm_length', 'arms length': 'arm_length', 'arms': 'arm_length',
    'torso length': 'torso_length', 'torso': 'torso_length', 'neck length': 'neck_length', 'height': 'height',
}
PARTS = ['bust', 'waist', 'hips', 'glutes', 'thighs', 'calves', 'upper_arms', 'forearms', 'hands', 'feet', 'head', 'neck', 'shoulders', 'leg_length', 'arm_length', 'torso_length', 'neck_length', 'height']
PAIRED = {'bust', 'thighs', 'calves', 'upper_arms', 'forearms', 'hands', 'feet', 'shoulders', 'arm_length'}
FACTOR = (0.7, 1.4)


def part_name(text):
    key = str(text).strip().lower().replace('_', ' ').replace('-', ' ')
    if key in PART_ALIASES:
        return PART_ALIASES[key]
    raise EditError(f"Unknown part '{text}'. Parts: {', '.join(PARTS)}.")


def sides_of(part, side):
    side = (side or 'both').lower()
    if side not in ('both', 'left', 'right'):
        raise EditError("side is 'both', 'left' or 'right'.")
    if part not in PAIRED and side != 'both':
        raise EditError(f"'{part}' has no sides: leave side out.")
    return list(SIDES) if side == 'both' else [side]


def limb_radius(ch, lm, bones, a, b):
    """How far the skin of a limb stands from its axis: the 95th percentile of the vertices that mostly follow those bones."""
    body = ch.body
    slots = [s for s, n in enumerate(ch.rig.names) if bone_key(n) in bones]
    dom = body.joints[np.arange(len(body.pos)), body.weights.argmax(1)]
    own = np.isin(dom, slots)
    s, d, _, _, _ = capsule(body.pos[own], a, b)
    return float(np.quantile(d[(s > 0.05) & (s < 0.95)], 0.95)) if own.any() else 0.04 * ch.H


def scale_map(ch, part, f, side='both'):
    """The smooth space map of one named scale op, or a list of maps for the two sides."""
    lm = Landmarks(ch)
    H, rig = lm.H, ch.rig
    f = float(f)
    maps = []
    k = f - 1.0
    cx = lm.cx

    def radial(a, b, bones, profile=(0.04, 0.2, 0.8, 0.98), thick=None, only_side=None):
        r_ref = limb_radius(ch, lm, bones, a, b)
        r_in, r_out = 1.35 * r_ref, 2.8 * r_ref

        def F(P):
            s, d, radial_vec, _, _ = capsule(P, a, b)
            w = bump(s, profile[0], profile[1], profile[2], profile[3]) * (1 - smoothstep(r_in, r_out, d))
            if only_side is not None:
                w = w * smoothstep(-0.01 * H, 0.05 * H, only_side * (P[:, 0] - cx))
            return P + (k * w)[:, None] * radial_vec
        return F

    if part in ('thighs', 'calves', 'upper_arms', 'forearms'):
        chains = {'thighs': ('UpLeg', 'Leg', ('LeftUpLeg', 'RightUpLeg')), 'calves': ('Leg', 'Foot', ('LeftLeg', 'RightLeg')), 'upper_arms': ('Arm', 'ForeArm', ('LeftArm', 'RightArm')), 'forearms': ('ForeArm', 'Hand', ('LeftForeArm', 'RightForeArm'))}
        first, second, bones = chains[part]
        for side in sides_of(part, side):
            cap = side.capitalize()
            a, b = rig.at(cap + first), rig.at(cap + second)
            leg = part in ('thighs', 'calves')
            profile = (0.0, 0.3, 0.75, 1.0) if part == 'thighs' else (0.0, 0.25, 0.7, 1.0) if part == 'calves' else (0.04, 0.2, 0.8, 0.98) if part == 'upper_arms' else (0.04, 0.2, 0.75, 0.98)
            maps.append(radial(a, b, (bones[0 if side == 'left' else 1],), profile, only_side=SIDES[side] if leg else None))
    elif part == 'waist':
        y0 = lm.waist_y
        centre = np.array([cx, 0.0, float(ch.body.pos[lm.torso_mask & (np.abs(ch.body.pos[:, 1] - y0) < 0.015 * H), 2].mean())])

        def F(P):
            w = bump(P[:, 1], y0 - 0.085 * H, y0 - 0.03 * H, y0 + 0.03 * H, y0 + 0.085 * H)
            out = P.copy()
            out[:, 0] = P[:, 0] + k * w * (P[:, 0] - centre[0])
            out[:, 2] = P[:, 2] + 0.55 * k * w * (P[:, 2] - centre[2])
            return out
        maps.append(F)
    elif part == 'hips':
        y0 = lm.hips_y
        zc = float(ch.body.pos[lm.torso_mask & (np.abs(ch.body.pos[:, 1] - y0) < 0.02 * H), 2].mean())

        def F(P):
            w = bump(P[:, 1], y0 - 0.075 * H, y0 - 0.02 * H, y0 + 0.04 * H, y0 + 0.1 * H)
            out = P.copy()
            out[:, 0] = P[:, 0] + k * w * (P[:, 0] - cx)
            out[:, 2] = P[:, 2] + 0.6 * k * w * (P[:, 2] - zc)
            return out
        maps.append(F)
    elif part == 'glutes':
        y0 = lm.crotch_y + 0.45 * (lm.waist_y - lm.crotch_y)
        zc = float(ch.body.pos[lm.torso_mask & (np.abs(ch.body.pos[:, 1] - y0) < 0.02 * H), 2].mean())

        def F(P):
            w = bump(P[:, 1], y0 - 0.075 * H, y0 - 0.025 * H, y0 + 0.02 * H, y0 + 0.075 * H) * (1 - smoothstep(zc - 0.045 * H, zc + 0.005 * H, P[:, 2]))
            out = P.copy()
            out[:, 2] = P[:, 2] + 1.2 * k * w * (P[:, 2] - zc)
            out[:, 0] = P[:, 0] + 0.4 * k * w * (P[:, 0] - cx)
            return out
        maps.append(F)
    elif part == 'bust':
        for side in sides_of(part, side):
            info = lm.bust[side]
            apex, pivot, R = info['apex'], info['pivot'], info['R']
            sign = SIDES[side]
            # what the chest already stands out of its wall; a flat chest is given a least one, so it grows and a bigger bust never makes a dent when shrunk
            body = ch.body
            P0 = body.pos
            near = lm.torso_mask & (np.linalg.norm(P0 - apex, axis=1) < 1.0 * R) & (body.nrm[:, 2] > 0.1) & (P0[:, 2] > pivot[2])
            stands = float(P0[near, 2].max() - pivot[2]) if near.any() else 0.9 * R
            depth = max(stands, 0.55 * R) if f > 1 else max(stands, 0.1 * R)

            lat0 = abs(apex[0] - cx)
            base_z = pivot[2] - (depth - 0.9 * R) if depth > 0.9 * R else pivot[2]

            def F(P, apex=apex, pivot=pivot, R=R, sign=sign, base_z=base_z, lat0=lat0):
                d = np.linalg.norm((P - apex) * np.array([1.0, 1.15, 0.8]), axis=1)
                w = 1 - smoothstep(0.6 * R, 2.0 * R, d)
                w = w * smoothstep(pivot[2] - 1.2 * R, pivot[2] + 0.2 * R, P[:, 2])
                w = w * smoothstep(0.0, 0.9 * lat0, sign * (P[:, 0] - cx))
                w = w * (1 - smoothstep(apex[1] + 1.3 * R, apex[1] + 2.3 * R, P[:, 1]))
                # out along the chest's own directions from a point inside the chest wall: mostly forward, a little wider and taller
                return P + (k * w)[:, None] * np.stack([0.5 * (P[:, 0] - apex[0]), 0.5 * (P[:, 1] - apex[1]), P[:, 2] - base_z], axis=1)
            maps.append(F)
    elif part == 'head':
        c, a = lm.head_centre, lm.head_axes
        pivot = np.array([c[0], lm.chin_y, c[2]])

        def F(P):
            q = np.linalg.norm((P - c) / a, axis=1)
            w = 1 - smoothstep(1.0, 1.9, q)
            return P + (k * w)[:, None] * (P - pivot)
        maps.append(F)
    elif part == 'neck':
        nx, nz = lm.neck[0], 0.5 * (lm.neck[2] + lm.head[2])
        r_ref = 0.032 * H
        y_lo, y_hi = lm.neck[1] - 0.012 * H, lm.chin_y

        def F(P):
            w = bump(P[:, 1], y_lo - 0.02 * H, y_lo + 0.02 * H, y_hi - 0.012 * H, y_hi + 0.006 * H)
            r = np.hypot(P[:, 0] - nx, P[:, 2] - nz)
            w = w * (1 - smoothstep(1.2 * r_ref, 2.6 * r_ref, r))
            out = P.copy()
            out[:, 0] = P[:, 0] + k * w * (P[:, 0] - nx)
            out[:, 2] = P[:, 2] + k * w * (P[:, 2] - nz)
            return out
        maps.append(F)
    elif part == 'hands':
        for side in sides_of(part, side):
            cap = side.capitalize()
            wrist, elbow = rig.at(cap + 'Hand'), rig.at(cap + 'ForeArm')
            u = unit(wrist - elbow)

            def F(P, wrist=wrist, u=u):
                w = smoothstep(-0.03 * H, 0.012 * H, (P - wrist) @ u)
                return P + (k * w)[:, None] * (P - wrist)
            maps.append(F)
    elif part == 'feet':
        for side in sides_of(part, side):
            cap = side.capitalize()
            ankle = rig.at(cap + 'Foot')
            pivot = np.array([ankle[0], lm.ground, ankle[2]])
            sign = SIDES[side]

            def F(P, ankle=ankle, pivot=pivot, sign=sign):
                w = (1 - smoothstep(ankle[1] + 0.005 * H, ankle[1] + 0.07 * H, P[:, 1])) * smoothstep(-0.02 * H, 0.05 * H, sign * (P[:, 0] - cx))
                return P + (k * w)[:, None] * (P - pivot)
            maps.append(F)
    elif part == 'shoulders':
        half = abs(rig.at('LeftArm')[0] - cx)
        y_lo, y_hi = lm.spine2[1], lm.neck[1] + 0.03 * H

        def make(sign):
            def F(P):
                lateral = sign * (P[:, 0] - cx)
                w = smoothstep(0.75 * half, 1.3 * half, lateral) * bump(P[:, 1], y_lo - 0.05 * H, y_lo, y_hi, y_hi + 0.04 * H)
                out = P.copy()
                out[:, 0] = P[:, 0] + sign * k * half * w
                return out
            return F
        for side in sides_of(part, side):
            maps.append(make(SIDES[side]))
    elif part in ('leg_length', 'torso_length', 'neck_length'):
        g = lm.ground
        if part == 'leg_length':
            y1, y2 = lm.crotch_y - 0.03 * H, lm.crotch_y + 0.07 * H
            slope = lambda y: 1 + k * (1 - smoothstep(y1, y2, y))
            y_from = g
        elif part == 'torso_length':
            y_from, y_hi = lm.hips[1] - 0.03 * H, lm.spine2[1] + 0.01 * H
            slope = lambda y: 1 + k * bump(y, y_from, y_from + 0.05 * H, y_hi - 0.05 * H, y_hi)
        else:
            y_from, y_hi = lm.spine2[1] + 0.045 * H, lm.chin_y - 0.004 * H
            slope = lambda y: 1 + k * bump(y, y_from, y_from + 0.02 * H, y_hi - 0.02 * H, y_hi)
        grid = np.linspace(y_from, lm.top_y + 0.3 * H, 4000)
        mapped = y_from + np.concatenate([[0.0], np.cumsum(0.5 * (slope(grid[1:]) + slope(grid[:-1])) * np.diff(grid))])

        def F(P):
            out = P.copy()
            lateral = 1.0 if part != 'neck_length' else 1 - smoothstep(0.05 * H, 0.09 * H, np.abs(P[:, 0] - cx))
            below = P[:, 1] < y_from
            shifted = np.interp(P[:, 1], grid, mapped)
            out[:, 1] = np.where(below, P[:, 1], P[:, 1] + (shifted - P[:, 1]) * lateral)
            return out
        maps.append(F)
    elif part == 'arm_length':
        for side in sides_of(part, side):
            cap = side.capitalize()
            a, wrist = rig.at(cap + 'Arm'), rig.at(cap + 'Hand')
            u = unit(wrist - a)
            L = float(np.linalg.norm(wrist - a))
            r_ref = 0.05 * H
            grid = np.linspace(0.0, 1.6 * L, 2000)
            slope = 1 + k * smoothstep(0.02 * L, 0.12 * L, grid) * (1 - smoothstep(0.93 * L, 1.0 * L, grid))
            mapped = np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(grid))])

            def F(P, a=a, u=u, L=L, r_ref=r_ref, grid=grid, mapped=mapped):
                along = (P - a) @ u
                rel = (P - a) - along[:, None] * u
                d = np.linalg.norm(rel, axis=1)
                w = (1 - smoothstep(1.2 * r_ref, 2.0 * r_ref, d)) * (along > 0)
                new = np.interp(along, grid, mapped)
                return P + ((new - along) * w)[:, None] * u
            maps.append(F)
    elif part == 'height':
        pivot = np.array([cx, lm.ground, float(ch.body.pos[:, 2].mean())])
        maps.append(lambda P: pivot + f * (P - pivot))
    else:
        raise EditError(f"Unknown part '{part}'.")
    return maps


def check_monotone(F, ch, name):
    """A scale that folds the surface over itself is refused: the map's Jacobian must keep its orientation on every vertex of the body."""
    P = ch.body.pos
    h = 2e-4 * ch.H
    J = np.empty((len(P), 3, 3))
    for k in range(3):
        step = np.eye(3)[k] * h
        J[:, :, k] = (F(P + step) - F(P - step)) / (2 * h)
    det = np.linalg.det(J)
    if det.min() < 0.05:
        raise EditError(f"'{name}': that much change would fold the surface over itself (the map's volume factor falls to {det.min():.2f}); ask for less.")
    return float(det.min()), float(det.max())


# ---- displacement edits (not a map of space) -------------------------------------------------------------------------------------------------------

REGIONS = ['bust', 'bust_left', 'bust_right', 'belly', 'waist', 'hips', 'glutes', 'thighs', 'calves', 'upper_arms', 'forearms', 'hands', 'feet', 'head', 'face', 'neck', 'shoulders', 'shoulder_left', 'shoulder_right', 'chest', 'back']
REGION_ALIASES = {'breast': 'bust', 'breasts': 'bust', 'left breast': 'bust_left', 'right breast': 'bust_right', 'left shoulder': 'shoulder_left', 'right shoulder': 'shoulder_right', 'stomach': 'belly', 'tummy': 'belly',
                  'butt': 'glutes', 'upper arm': 'upper_arms', 'forearm': 'forearms', 'thigh': 'thighs', 'calf': 'calves', 'hand': 'hands', 'foot': 'feet', 'left thigh': 'thigh_left', 'right thigh': 'thigh_right',
                  'left calf': 'calf_left', 'right calf': 'calf_right', 'left upper arm': 'upper_arm_left', 'right upper arm': 'upper_arm_right', 'left forearm': 'forearm_left', 'right forearm': 'forearm_right',
                  'left hand': 'hand_left', 'right hand': 'hand_right', 'left foot': 'foot_left', 'right foot': 'foot_right', 'left hip': 'hip_left', 'right hip': 'hip_right', 'left glute': 'glute_left', 'right glute': 'glute_right'}


def _sphere(center, radius):
    center = np.asarray(center, float)

    def w(P):
        return 1 - smoothstep(0.35 * radius, radius, np.linalg.norm(P - center, axis=1))
    return w


def region_weights(ch, spec):
    """A region as a function of position (points -> weight 0..1): a name from REGIONS (also `left_`/`right_` forms of the paired ones), or a sphere {center: joint name or [x,y,z] in file units, offset: [dx,dy,dz] mm,
    radius: mm}."""
    lm = Landmarks(ch)
    H, rig, cx = lm.H, ch.rig, lm.cx
    if isinstance(spec, dict):
        centre = spec.get('center', spec.get('centre'))
        if centre is None:
            raise EditError('A sphere region needs `center` (a joint name, or [x, y, z]).')
        c = rig.at(centre) if isinstance(centre, str) else np.asarray(centre, float)
        off = np.asarray(spec.get('offset', [0, 0, 0]), float) / ch.mm_per_unit
        radius = float(spec.get('radius', 40.0))
        if not 5 <= radius <= 400:
            raise EditError('A sphere radius is 5 to 400 mm.')
        return _sphere(c + off, radius / ch.mm_per_unit)
    key = str(spec).strip().lower().replace('_', ' ')
    key = REGION_ALIASES.get(key, key).replace(' ', '_')
    side = None
    for prefix, sign in (('left_', 1), ('right_', -1)):
        if key.startswith(prefix):
            side, key = sign, key[len(prefix):]
    for suffix, sign in (('_left', 1), ('_right', -1)):
        if key.endswith(suffix):
            side, key = sign, key[:-len(suffix)]
    if key not in REGIONS and key not in ('thigh', 'calf', 'upper_arm', 'forearm', 'hand', 'foot', 'hip', 'glute', 'shoulder', 'bust'):
        raise EditError(f"Unknown region '{spec}'. Regions: {', '.join(REGIONS)}; or a sphere {{center: 'LeftShoulder', offset: [0,0,0], radius: 40}}.")
    key = {'thigh': 'thighs', 'calf': 'calves', 'upper_arm': 'upper_arms', 'hand': 'hands', 'foot': 'feet', 'hip': 'hips', 'glute': 'glutes', 'shoulder': 'shoulders'}.get(key, key)
    lat = (lambda P: smoothstep(-0.003 * H, 0.012 * H, side * (P[:, 0] - cx))) if side else (lambda P: np.ones(len(P)))

    def limb(first, second, profile=(0.0, 0.2, 0.8, 1.0), margin=1.8):
        parts = []
        for sd in ((side,) if side else (1, -1)):
            cap = 'Left' if sd > 0 else 'Right'
            a, b = rig.at(cap + first), rig.at(cap + second)
            r = limb_radius(ch, lm, (cap + first,), a, b)
            parts.append((a, b, r))

        def w(P):
            out = np.zeros(len(P))
            for a, b, r in parts:
                s, d, _, _, _ = capsule(P, a, b)
                out = np.maximum(out, bump(s, profile[0] - 0.05, profile[1], profile[2], profile[3] + 0.05) * (1 - smoothstep(1.0 * r, margin * r, d)))
            return out
        return w

    if key == 'bust':
        parts = [lm.bust[s] for s in (('left', 'right') if side is None else (('left',) if side > 0 else ('right',)))]

        def w(P):
            out = np.zeros(len(P))
            for info in parts:
                apex, R = info['apex'], info['R']
                d = np.linalg.norm((P - apex) * np.array([1.0, 1.15, 0.8]), axis=1)
                v = (1 - smoothstep(0.7 * R, 1.5 * R, d)) * smoothstep(info['pivot'][2] - 0.6 * R, info['pivot'][2] + 0.1 * R, P[:, 2]) * smoothstep(0.004 * H, 0.02 * H, np.sign(apex[0] - cx) * (P[:, 0] - cx))
                out = np.maximum(out, v)
            return out
        return w
    if key == 'belly':
        y0 = 0.5 * (lm.waist_y + lm.crotch_y)
        zf = float(ch.body.pos[lm.torso_mask & (np.abs(ch.body.pos[:, 1] - y0) < 0.02 * H), 2].max())
        return lambda P: bump(P[:, 1], y0 - 0.1 * H, y0 - 0.05 * H, y0 + 0.05 * H, y0 + 0.1 * H) * (1 - smoothstep(0.03 * H, 0.07 * H, np.abs(P[:, 0] - cx))) * smoothstep(zf - 0.08 * H, zf - 0.02 * H, P[:, 2])
    if key in ('waist', 'hips', 'glutes'):
        y0 = {'waist': lm.waist_y, 'hips': lm.hips_y, 'glutes': lm.crotch_y + 0.45 * (lm.waist_y - lm.crotch_y)}[key]
        half = {'waist': 0.075, 'hips': 0.085, 'glutes': 0.07}[key] * H
        zc = float(ch.body.pos[lm.torso_mask & (np.abs(ch.body.pos[:, 1] - y0) < 0.02 * H), 2].mean())
        back = (lambda P: 1 - smoothstep(zc - 0.04 * H, zc + 0.01 * H, P[:, 2])) if key == 'glutes' else (lambda P: np.ones(len(P)))
        return lambda P: bump(P[:, 1], y0 - 1.6 * half, y0 - half, y0 + half, y0 + 1.6 * half) * back(P) * lat(P) * (1 - smoothstep(0.3 * H, 0.4 * H, np.abs(P[:, 0] - cx)))
    if key == 'thighs':
        return limb('UpLeg', 'Leg', (0.0, 0.3, 0.75, 1.0))
    if key == 'calves':
        return limb('Leg', 'Foot', (0.0, 0.25, 0.7, 1.0))
    if key == 'upper_arms':
        return limb('Arm', 'ForeArm', (0.0, 0.15, 0.85, 1.0))
    if key == 'forearms':
        return limb('ForeArm', 'Hand', (0.0, 0.15, 0.85, 1.0))
    if key == 'hands':
        ws = [(rig.at(('Left' if sd > 0 else 'Right') + 'Hand'), rig.at(('Left' if sd > 0 else 'Right') + 'ForeArm')) for sd in ((side,) if side else (1, -1))]
        return lambda P: np.max([smoothstep(-0.03 * H, 0.012 * H, (P - w) @ unit(w - e)) * (1 - smoothstep(0.12 * H, 0.2 * H, np.linalg.norm(P - w, axis=1))) for w, e in ws], axis=0)
    if key == 'feet':
        ankles = [rig.at(('Left' if sd > 0 else 'Right') + 'Foot') for sd in ((side,) if side else (1, -1))]
        return lambda P: np.max([(1 - smoothstep(a[1] + 0.005 * H, a[1] + 0.07 * H, P[:, 1])) * (1 - smoothstep(0.1 * H, 0.16 * H, np.hypot(P[:, 0] - a[0], P[:, 2] - a[2]))) for a in ankles], axis=0)
    if key in ('head', 'face'):
        c, a = lm.head_centre, lm.head_axes
        face_only = key == 'face'
        return lambda P: (1 - smoothstep(1.0, 1.45, np.linalg.norm((P - c) / a, axis=1))) * (smoothstep(c[2] - 0.15 * a[2], c[2] + 0.35 * a[2], P[:, 2]) if face_only else 1.0)
    if key == 'neck':
        nx, nz = lm.neck[0], 0.5 * (lm.neck[2] + lm.head[2])
        y_lo, y_hi = lm.neck[1] - 0.025 * H, lm.chin_y
        return lambda P: bump(P[:, 1], y_lo - 0.02 * H, y_lo + 0.02 * H, y_hi - 0.012 * H, y_hi + 0.006 * H) * (1 - smoothstep(0.045 * H, 0.075 * H, np.hypot(P[:, 0] - nx, P[:, 2] - nz)))
    if key == 'shoulders':
        half = abs(rig.at('LeftArm')[0] - cx)
        ys = (lm.spine2[1] + lm.neck[1]) / 2
        arm = rig.at('LeftArm')[1]
        return lambda P: lat(P) * smoothstep(0.35 * half, 1.0 * half, np.abs(P[:, 0] - cx)) * (1 - smoothstep(1.4 * half, 2.2 * half, np.abs(P[:, 0] - cx))) * bump(P[:, 1], ys - 0.04 * H, ys, arm + 0.05 * H, arm + 0.09 * H)
    if key == 'chest':
        y0 = lm.spine2[1]
        zf = float(ch.body.pos[lm.torso_mask & (np.abs(ch.body.pos[:, 1] - y0) < 0.02 * H), 2].max())
        return lambda P: bump(P[:, 1], y0 - 0.1 * H, y0 - 0.04 * H, y0 + 0.07 * H, y0 + 0.1 * H) * (1 - smoothstep(0.07 * H, 0.14 * H, np.abs(P[:, 0] - cx))) * smoothstep(zf - 0.1 * H, zf - 0.02 * H, P[:, 2])
    if key == 'back':
        y0 = lm.spine2[1]
        zb = float(ch.body.pos[lm.torso_mask & (np.abs(ch.body.pos[:, 1] - y0) < 0.02 * H), 2].min())
        return lambda P: bump(P[:, 1], y0 - 0.15 * H, y0 - 0.05 * H, y0 + 0.08 * H, y0 + 0.12 * H) * (1 - smoothstep(0.1 * H, 0.2 * H, np.abs(P[:, 0] - cx))) * (1 - smoothstep(zb + 0.02 * H, zb + 0.1 * H, P[:, 2]))
    raise EditError(f"Unknown region '{spec}'.")


def welded(ch, part='body'):
    """Vertex ids where split vertices (seams, hard edges) become one: so a field computed on them can never open a crack."""
    p = ch.parts[part]
    key = np.round(p.pos0 / (1e-6 * ch.H)).astype(np.int64)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    return inverse.reshape(-1)


def welded_normals(ch, part='body'):
    p = ch.parts[part]
    ids = welded(ch, part)
    count = ids.max() + 1
    face = np.cross(p.pos[p.tris[:, 1]] - p.pos[p.tris[:, 0]], p.pos[p.tris[:, 2]] - p.pos[p.tris[:, 0]])
    total = np.zeros((count, 3))
    for k in range(3):
        np.add.at(total, ids[p.tris[:, k]], face)
    return unit(total)[ids]


def welded_graph(ch, part='body'):
    p = ch.parts[part]
    ids = welded(ch, part)
    t = ids[p.tris]
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
    b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    pair = np.unique(np.stack([np.concatenate([a, b]), np.concatenate([b, a])], 1), axis=0)
    pair = pair[pair[:, 0] != pair[:, 1]]
    return ids, pair[:, 0], pair[:, 1]


def inflate_field(ch, w, amount_mm):
    """Along the surface normal (the same for split vertices): positive pushes out."""
    pts = ch.body.pos
    return (amount_mm / ch.mm_per_unit) * (w(pts))[:, None] * welded_normals(ch)


def smooth_field(ch, w, strength, iterations=None):
    """Taubin smoothing (it does not shrink the volume) of the welded surface, weighted by the region; `strength` 0..1 sets how many rounds."""
    ids, one, two = welded_graph(ch)
    n = ids.max() + 1
    first = np.zeros(n, int)
    first[ids] = np.arange(len(ids))
    P = np.zeros((n, 3))
    P[ids] = ch.body.pos
    wt = np.zeros(n)
    wt[ids] = w(ch.body.pos)
    deg = np.bincount(one, minlength=n).astype(float)
    rounds = int(iterations or round(4 + 36 * float(strength)))
    Q = P.copy()
    for r in range(rounds):
        lam = 0.55 if r % 2 == 0 else -0.58
        mean = np.zeros_like(Q)
        for k in range(3):
            mean[:, k] = np.bincount(one, weights=Q[two, k], minlength=n) / np.maximum(deg, 1)
        Q = Q + (lam * wt)[:, None] * (mean - Q) * (deg > 0)[:, None]
    return (Q - P)[ids]


def flatten_field(ch, w, strength):
    """Toward the best plane through the region: strength 0..1 of the distance to it."""
    pts = ch.body.pos
    wt = w(pts)
    if wt.sum() < 1e-6:
        raise EditError('The region holds no part of the surface.')
    mean = (wt[:, None] * pts).sum(0) / wt.sum()
    cov = ((pts - mean) * wt[:, None]).T @ (pts - mean)
    normal = np.linalg.eigh(cov)[1][:, 0]
    distance = (pts - mean) @ normal
    return -(float(strength) * wt * distance)[:, None] * normal[None]


# ---- symmetry ----------------------------------------------------------------------------------------------------------------------------------------

def mirror_partner(ch, part='body'):
    """On the welded surface, for every distinct position the position nearest to its mirror image across the midline: (welded ids, unique positions, partner of each unique, distance)."""
    p = ch.parts[part]
    ids = welded(ch, part)
    n = ids.max() + 1
    first = np.zeros(n, int)
    first[ids] = np.arange(len(ids))
    P = p.pos0[first]
    cx = Landmarks(ch).cx
    mirrored = P.copy()
    mirrored[:, 0] = 2 * cx - P[:, 0]
    try:
        from scipy.spatial import cKDTree
        d, idx = cKDTree(P).query(mirrored)
    except ImportError:
        cell = 0.004 * ch.H
        key = lambda a: (np.floor(a / cell).astype(np.int64))
        table = {}
        for i, k in enumerate(map(tuple, key(P))):
            table.setdefault(k, []).append(i)
        idx = np.zeros(n, int)
        d = np.zeros(n)
        for i, (m, k) in enumerate(zip(mirrored, key(mirrored))):
            best, bd = 0, 1e9
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for j in table.get((k[0] + dx, k[1] + dy, k[2] + dz), ()):
                            dd = float(((P[j] - m) ** 2).sum())
                            if dd < bd:
                                best, bd = j, dd
            idx[i], d[i] = best, math.sqrt(bd)
    return ids, P, idx, d


def symmetrize_field(ch, w, keep=None, strength=1.0):
    """Moves each position toward the mirror image of its mirror partner: half way (both sides meet), or all the way to one side (`keep` 'left' or 'right': that side is the model). Split vertices move together."""
    ids, P, idx, dist = mirror_partner(ch)
    cx = Landmarks(ch).cx
    target = P[idx].copy()
    target[:, 0] = 2 * cx - target[:, 0]
    if keep is None:
        amount = np.full(len(P), 0.5)
    else:
        amount = np.where(np.sign(P[:, 0] - cx) == SIDES[keep.lower()], 0.0, 1.0)
    # a partner further off than a couple of millimetres is not a partner (the surface is not mirrored there)
    amount = np.where(dist < 0.002 * ch.H, amount, 0.0)
    move = (np.asarray(strength) * w(P) * amount)[:, None] * (target - P)
    # neighbours that found different partners must not be pulled apart: the field itself is evened out over the surface
    _, one, two = welded_graph(ch)
    n = len(P)
    deg = np.maximum(np.bincount(one, minlength=n), 1).astype(float)
    for _ in range(8):
        mean = np.stack([np.bincount(one, weights=move[two, k], minlength=n) for k in range(3)], axis=1) / deg[:, None]
        move = 0.4 * move + 0.6 * mean
    return move[ids]


# ---- paint --------------------------------------------------------------------------------------------------------------------------------------------

COLOURS = {
    'black': '#141414', 'white': '#f2f2f0', 'grey': '#808080', 'gray': '#808080', 'silver': '#b5b8bd', 'red': '#b3202a', 'crimson': '#8f1530', 'burgundy': '#6e1228', 'pink': '#e58aa6', 'rose': '#d9728f', 'hot pink': '#e0408a',
    'coral': '#e8735f', 'orange': '#d9782b', 'amber': '#c98a24', 'gold': '#c9a227', 'yellow': '#e3c93a', 'lime': '#8dc63f', 'green': '#2f8f4e', 'emerald': '#1f9c6b', 'forest green': '#2a6b3c', 'olive': '#6b7a2e', 'teal': '#1f8f8f',
    'turquoise': '#2fb5b0', 'cyan': '#35b6d9', 'sky blue': '#5aa9e6', 'blue': '#2f5fb8', 'navy': '#1f2f6b', 'violet': '#7a4bb3', 'purple': '#7a3b9c', 'lavender': '#a58bd0', 'magenta': '#b32a86', 'brown': '#5c3a21',
    'hazel': '#8a6a2f', 'chestnut': '#6b3b22', 'chocolate': '#4a2a1a', 'tan': '#c69c6d', 'beige': '#d9bfa0', 'nude': '#d9a089', 'peach': '#f0b79a', 'ivory': '#f2dfc9', 'porcelain': '#f3d9c8', 'pale': '#f1d3c0', 'fair': '#eec9b0',
    'light': '#eec9b0', 'medium': '#d1a07c', 'olive skin': '#b88a5a', 'dark': '#7a4f33', 'ebony': '#4a2f22', 'berry': '#8c2a4a', 'plum': '#6b2d5c', 'mauve': '#a8707f', 'cherry': '#a3122b', 'ruby': '#9b111e',
}


def parse_colour(value):
    if isinstance(value, (list, tuple)) and len(value) == 3:
        v = [float(c) for c in value]
        return np.array(v) / (255.0 if max(v) > 1 else 1.0)
    text = str(value).strip().lower()
    text = COLOURS.get(text, text)
    if text.startswith('#') and len(text) in (4, 7):
        if len(text) == 4:
            text = '#' + ''.join(c * 2 for c in text[1:])
        return np.array([int(text[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    raise EditError(f"Unknown colour '{value}'. Use a colour word ({', '.join(sorted(COLOURS)[:18])} ...) or a hex like #2f8f4e.")


def srgb_to_lab(rgb):
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_srgb(lab):
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    m = np.linalg.inv(np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]]))
    lin = np.clip(xyz @ m.T, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


class Paint:
    """The textures of a character as arrays, and masks of regions of them drawn from the mesh's own UV layout."""

    def __init__(self, ch):
        self.ch = ch
        self.arrays = {}
        self.dirty = set()

    def material_image(self, material, slot='baseColorTexture'):
        g = self.ch.glb.g
        for m in g['materials']:
            if m['name'] == material:
                tex = m.get('pbrMetallicRoughness', {}).get(slot)
                if tex is None:
                    raise EditError(f"The material '{material}' has no {slot}.")
                return g['textures'][tex['index']]['source']
        raise EditError(f"The file has no material '{material}'. Materials: {', '.join(m['name'] for m in g['materials'])}.")

    def get(self, index):
        if index not in self.arrays:
            from PIL import Image
            picture = Image.open(io.BytesIO(self.ch.glb.image(index)))
            self.mode = getattr(self, 'mode', {})
            self.mode[index] = picture.mode
            if picture.mode not in ('RGB', 'RGBA'):
                picture = picture.convert('RGBA' if 'A' in picture.mode else 'RGB')
            self.arrays[index] = np.asarray(picture).copy()
        return self.arrays[index]

    def put(self, index, array):
        self.arrays[index] = array
        self.dirty.add(index)

    def encode(self):
        from PIL import Image
        out = {}
        for index in self.dirty:
            buffer = io.BytesIO()
            Image.fromarray(self.arrays[index]).save(buffer, 'PNG', compress_level=3)
            out[index] = buffer.getvalue()
        return out

    def uv_mask(self, part, tris, weight, size=1024, blur=0.0035):
        """A mask in UV space: each triangle filled with the mean of its vertices' weights, the layout's islands softened a little."""
        from PIL import Image, ImageDraw, ImageFilter
        uv = part.uv
        picture = Image.new('L', (size, size), 0)
        draw = ImageDraw.Draw(picture)
        px = np.stack([uv[:, 0] * size, uv[:, 1] * size], axis=1)
        mean = weight[tris].mean(axis=1)
        for t in np.nonzero(mean > 0.004)[0]:
            a, b, c = tris[t]
            draw.polygon([tuple(px[a]), tuple(px[b]), tuple(px[c])], fill=int(round(255 * min(1.0, mean[t]))))
        if blur:
            picture = picture.filter(ImageFilter.GaussianBlur(blur * size))
        return np.asarray(picture, dtype=np.float32) / 255.0

    def resize_mask(self, mask, shape):
        from PIL import Image
        return np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((shape[1], shape[0]), Image.BILINEAR), dtype=np.float32) / 255.0


def sample_rows(array, step=8):
    return array[::step, ::step].reshape(-1, array.shape[-1])[:, :3].astype(np.float32) / 255.0


def skin_reference(rgb, coverage=None, rounds=3):
    """The skin colour of a texture in Lab: the median of the pixels near the median, refined; pixels of other things (cloth, lashes, lips) fall away on their distance."""
    lab = srgb_to_lab(rgb)
    if coverage is not None:
        lab = lab[coverage]
    centre = np.median(lab, axis=0)
    for _ in range(rounds):
        near = np.linalg.norm(lab - centre, axis=1) < 22
        if near.sum() < 50:
            break
        centre = np.median(lab[near], axis=0)
    return centre


def skin_weight(lab, ref, low=12.0, high=30.0):
    return 1.0 - smoothstep(low, high, np.linalg.norm(lab - ref, axis=-1))


def shift_lab(picture, weight, delta=None, lighter=None, chunk=256):
    """Applies a Lab shift (or a lightening) to the pixels in proportion to `weight` (an array, or a function of the chunk's Lab values and rows): the picture's own detail rides on top of it. Returns a new uint8 array."""
    out = picture.copy()
    rows = picture.shape[0]
    for start in range(0, rows, chunk):
        sl = slice(start, min(rows, start + chunk))
        rgb = picture[sl, :, :3].astype(np.float32) / 255.0
        lab = srgb_to_lab(rgb)
        w = (weight(lab, sl) if callable(weight) else weight[sl])[..., None].astype(np.float32)
        if not w.any():
            continue
        new = lab.copy()
        if lighter is not None:
            t = float(lighter)
            new[..., 0] = np.clip(lab[..., 0] + 14 * t, 0, 98)
            new[..., 1] = lab[..., 1] * (1 - 0.06 * t)
            new[..., 2] = lab[..., 2] * (1 - 0.05 * t)
        if delta is not None:
            new = new + np.asarray(delta, np.float32)
            new[..., 0] = np.clip(new[..., 0], 0, 100)
        mixed = lab + w * (new - lab)
        out[sl, :, :3] = np.clip(np.round(lab_to_srgb(mixed) * 255), 0, 255).astype(np.uint8)
    return out


def hsv_of(rgb):
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    return s, mx


RECOLOR_REGIONS = ['skin', 'iris', 'lips', 'brows', 'underwear']


def _morph_weight(ch, names, ids, low=0.12, high=0.5):
    """Where the face moves for these ARKit shapes, as a weight per vertex of the body part (0 outside `ids`): how lips, brows and lids are found without any region file."""
    body = ch.body
    want = [i for i, n in enumerate(ch.target_names) if n in names]
    if not want or not len(body.dpos):
        raise EditError(f"The face has none of the shapes {', '.join(names)}; this region cannot be located.")
    mag = np.zeros(len(body.pos))
    for i in want:
        mag = np.maximum(mag, np.linalg.norm(body.dpos0[i], axis=1))
    mask = np.zeros(len(body.pos), bool)
    mask[ids] = True
    # each side by its own strongest movement: a brow that one shape moves less than the other is still a brow
    cx = float(body.pos[ids, 0].mean())
    out = np.zeros(len(mag))
    for side in (body.pos[:, 0] >= cx, body.pos[:, 0] < cx):
        on = mask & side
        if on.any():
            top = float(mag[on].max())
            out[on] = smoothstep(low * top, high * top, mag[on])
    return out


def recolor(ch, paint, region, color=None, lighter=None, amount=1.0, log=None):
    """One of skin, iris, lips, brows, underwear painted a new colour in the albedo textures only (the ORM and normal maps stay), inside the region's own UV mask with a soft edge."""
    region = {'eyes': 'iris', 'eye': 'iris', 'lip': 'lips', 'mouth': 'lips', 'brow': 'brows', 'eyebrows': 'brows', 'eyebrow': 'brows', 'underpants': 'underwear', 'bra': 'underwear', 'briefs': 'underwear', 'clothes': 'underwear'}.get(str(region).lower(), str(region).lower())
    if region not in RECOLOR_REGIONS:
        raise EditError(f"recolor region is one of: {', '.join(RECOLOR_REGIONS)}.")
    amount = float(amount)
    if not 0.0 < amount <= 1.0:
        raise EditError('amount is 0 to 1.')
    if color is None and lighter is None:
        raise EditError("recolor needs `color` (a colour word or #hex)" + (" or `lighter` (-1 to 1)" if region == 'skin' else '') + '.')
    if lighter is not None and region != 'skin':
        raise EditError('`lighter` is for skin; give a `color` for the others.')
    if lighter is not None and not -1.0 <= float(lighter) <= 1.0:
        raise EditError('lighter is -1 (darker) to 1 (lighter).')
    target = srgb_to_lab(parse_colour(color)) if color is not None else None
    body = ch.body
    info = {'region': region}
    g = ch.glb.g
    if region == 'skin':
        from PIL import Image
        # one shift for both textures: the skin of the body's atlas moves to the target, the face's follows with its own reference
        for material in ('person', 'face'):
            index = paint.material_image(material)
            picture = paint.get(index)
            prim = [i for i, (_, name) in enumerate(body.materials) if name == material][0]
            cover = paint.uv_mask(body, body.prim_tris[prim], np.ones(len(body.pos)), size=1024, blur=0) > 0.5
            thumb = np.asarray(Image.fromarray(picture[..., :3]).resize((1024, 1024), Image.BILINEAR), dtype=np.float32) / 255.0
            ref = skin_reference(thumb, cover)
            delta = (target - ref) * amount if target is not None else None
            weight = lambda lab, sl, ref=ref: skin_weight(lab, ref)
            paint.put(index, shift_lab(picture, weight, delta=delta, lighter=None if lighter is None else float(lighter) * amount))
            info[material] = {'reference': [round(float(v), 1) for v in ref], 'image': index}
        return info
    if region == 'iris':
        for side in ('left', 'right'):
            index = paint.material_image(f'iris_{side}')
            picture = paint.get(index)
            rgb = picture[..., :3].astype(np.float32) / 255.0
            s, v = hsv_of(rgb)
            iris = smoothstep(0.2, 0.4, s) * smoothstep(0.08, 0.25, v)
            lab = srgb_to_lab(rgb)
            keep = iris > 0.5
            if keep.sum() < 20:
                raise EditError('The iris texture has no coloured iris to change.')
            median = np.median(lab[keep], axis=0)
            delta = (target - median) * amount
            paint.put(index, shift_lab(picture, iris, delta=delta))
            info[f'iris_{side}'] = {'was': [round(float(v), 1) for v in median], 'pixels': int(keep.sum())}
        return info
    # lips, brows and underwear live in one texture each
    if region == 'underwear':
        index = paint.material_image('person')
        picture = paint.get(index)
        prim = [i for i, (_, name) in enumerate(body.materials) if name == 'person'][0]
        tris = body.prim_tris[prim]
        lm = Landmarks(ch)
        dom = body.joints[np.arange(len(body.pos)), body.weights.argmax(1)]
        torso = lm.torso_mask.astype(float)
        mask = paint.uv_mask(body, tris, torso * (body.pos[:, 1] < lm.spine2[1] + 0.09 * lm.H) * (body.pos[:, 1] > lm.crotch_y - 0.03 * lm.H), size=1024, blur=0.002)
        mask = paint.resize_mask(mask, picture.shape[:2])
        from PIL import Image
        thumb = np.asarray(Image.fromarray(picture[..., :3]).resize((1024, 1024), Image.BILINEAR), dtype=np.float32) / 255.0
        cover = paint.uv_mask(body, tris, np.ones(len(body.pos)), size=1024, blur=0) > 0.5
        ref = skin_reference(thumb, cover)
        small_mask = paint.uv_mask(body, tris, torso, size=1024, blur=0.002)
        lab_small = srgb_to_lab(thumb)
        cloth = (small_mask > 0.5) & (np.linalg.norm(lab_small - ref, axis=-1) > 24)
        if cloth.sum() < 200:
            raise EditError('No underwear was found on the body texture (everything there reads as skin).')
        median = np.median(lab_small[cloth], axis=0)
        delta = (target - median) * amount
        weight = lambda lab, sl: mask[sl] * (1.0 - skin_weight(lab, ref, 16.0, 30.0))
        paint.put(index, shift_lab(picture, weight, delta=delta))
        info['was'] = [round(float(v), 1) for v in median]
        return info
    # lips and brows: the face texture
    index = paint.material_image('face')
    picture = paint.get(index)
    prim = [i for i, (_, name) in enumerate(body.materials) if name == 'face'][0]
    tris = body.prim_tris[prim]
    ids = body.material_vertices('face')
    names = ('mouthRollUpper', 'mouthRollLower', 'mouthPucker', 'mouthFunnel', 'mouthPressLeft', 'mouthPressRight') if region == 'lips' else ('browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight')
    verts = _morph_weight(ch, names, ids, 0.2 if region == 'lips' else 0.15, 0.55)
    mask = paint.uv_mask(body, tris, verts, size=1024, blur=0.0015)
    from PIL import Image
    thumb = np.asarray(Image.fromarray(picture[..., :3]).resize((1024, 1024), Image.BILINEAR), dtype=np.float32) / 255.0
    cover = paint.uv_mask(body, tris, np.ones(len(body.pos)), size=1024, blur=0) > 0.5
    ref = skin_reference(thumb, cover)
    lab_small = srgb_to_lab(thumb)
    if region == 'lips':
        gate_small = smoothstep(7, 18, np.linalg.norm(lab_small - ref, axis=-1))
        gate = lambda lab: smoothstep(7, 18, np.linalg.norm(lab - ref, axis=-1))
    else:
        # a brow is whatever differs from the skin around it, however faintly it is drawn
        gate_small = smoothstep(4, 14, np.linalg.norm(lab_small - ref, axis=-1))
        gate = lambda lab: smoothstep(4, 14, np.linalg.norm(lab - ref, axis=-1))
    sample = (mask * gate_small) > (0.5 if region == 'lips' else 0.35)
    if sample.sum() < 60:
        raise EditError(f'No {region} were found in the face texture.')
    median = np.median(lab_small[sample], axis=0)
    delta = (target - median) * amount
    big = paint.resize_mask(mask, picture.shape[:2])
    paint.put(index, shift_lab(picture, lambda lab, sl: big[sl] * gate(lab), delta=delta))
    info['was'] = [round(float(v), 1) for v in median]
    info['maskPixels'] = int(sample.sum())
    return info


# ---- the operations Bit can call by name ----------------------------------------------------------------------------------------------------------------

OP_ARGS = {
    'scale_part': {'part', 'factor', 'side'},
    'inflate': {'region', 'amount'},
    'smooth': {'region', 'strength'},
    'flatten': {'region', 'strength'},
    'move_joint': {'joint', 'by'},
    'recolor': {'region', 'color', 'lighter', 'amount'},
    'symmetrize': {'region', 'keep', 'strength'},
}
LIMITS = {'inflate_mm': 25.0, 'joint_mm': 40.0}


def _need(spec, *keys):
    for key in keys:
        if key not in spec:
            raise EditError(f"'{spec['op']}' needs `{key}`. Example: {EXAMPLES[spec['op']]}")


EXAMPLES = {
    'scale_part': "{op:'scale_part', part:'bust', factor:1.2}", 'inflate': "{op:'inflate', region:'belly', amount:-6}", 'smooth': "{op:'smooth', region:{center:'LeftShoulder', radius:60}, strength:0.6}",
    'flatten': "{op:'flatten', region:'back', strength:0.5}", 'move_joint': "{op:'move_joint', joint:'LeftKnee', by:[0,0,5]}", 'recolor': "{op:'recolor', region:'iris', color:'green'}",
    'symmetrize': "{op:'symmetrize', region:'face', keep:'left'}",
}


def region_label(spec):
    return spec if isinstance(spec, str) else f"sphere at {spec.get('center')} r={spec.get('radius', 40)} mm"


class Editor:
    """Runs ops on a character one after another, measuring what each one moved."""

    def __init__(self, ch, log=print):
        self.ch = ch
        self.paint = Paint(ch)
        self.log = log
        self.reports = []
        self.regions = []
        self.changed_boxes = []
        self.recolored = []

    def _before(self):
        return {name: p.pos.copy() for name, p in self.ch.parts.items()}, {i: self.ch.rig.world[i][:3, 3].copy() for i in self.ch.rig.joints}

    def _after(self, before, label, extra=None):
        ch = self.ch
        pos, joints = before
        moved_all = np.zeros(len(ch.body.pos), bool)
        report = {'op': label}
        for name, p in ch.parts.items():
            d = np.linalg.norm(p.pos - pos[name], axis=1) * ch.mm_per_unit
            on = d > 0.05
            if name == 'body':
                moved_all = on
                report['vertices'] = int(on.sum())
                report['maxMm'] = round(float(d.max()), 2)
                report['meanMm'] = round(float(d[on].mean()), 2) if on.any() else 0.0
            elif on.any():
                report.setdefault('alsoMoved', {})[name] = {'maxMm': round(float(d.max()), 2)}
        jd = {bone_key(ch.rig.names[ch.rig.joints.index(i)]): round(float(np.linalg.norm(ch.rig.world[i][:3, 3] - joints[i]) * ch.mm_per_unit), 2) for i in ch.rig.joints}
        jd = {k: v for k, v in jd.items() if v > 0.05}
        if jd:
            report['jointsMovedMm'] = dict(sorted(jd.items(), key=lambda kv: -kv[1])[:8])
            report['jointsMoved'] = len(jd)
        if moved_all.any():
            ch.touched |= moved_all
            d_body = np.linalg.norm(ch.body.pos - pos['body'], axis=1)
            main = d_body >= 0.3 * d_body.max()
            pts = np.concatenate([pos['body'][main], ch.body.pos[main]])
            cx = ch.midline()
            left, right = pts[pts[:, 0] > cx + 0.02 * ch.H], pts[pts[:, 0] < cx - 0.02 * ch.H]
            # an edit of both sides is shown on one: the character's left
            if len(left) > 0.25 * len(pts) and len(right) > 0.25 * len(pts):
                pts = left
            self.changed_boxes.append((pts.min(0), pts.max(0)))
        if extra:
            report.update(extra)
        self.reports.append(report)
        self.log(f"{label}: {report.get('vertices', 0)} vertices moved, max {report.get('maxMm', 0)} mm")
        return report

    def run(self, spec):
        if not isinstance(spec, dict) or 'op' not in spec:
            raise EditError("Each op is an object with an `op`: " + ', '.join(OP_ARGS) + '.')
        op = str(spec['op'])
        if op not in OP_ARGS:
            raise EditError(f"Unknown op '{op}'. Ops: {', '.join(OP_ARGS)}.")
        extra = set(spec) - OP_ARGS[op] - {'op'}
        if extra:
            raise EditError(f"'{op}' has no argument {', '.join(sorted(extra))}. Its arguments: {', '.join(sorted(OP_ARGS[op]))}. Example: {EXAMPLES[op]}")
        return getattr(self, f'op_{op}')(spec)

    def op_scale_part(self, spec):
        _need(spec, 'part', 'factor')
        ch = self.ch
        part = part_name(spec['part'])
        factor = float(spec['factor'])
        if not FACTOR[0] <= factor <= FACTOR[1]:
            raise EditError(f'factor is {FACTOR[0]} to {FACTOR[1]} (1 = no change); a bigger change takes several calls.')
        before = self._before()
        maps = scale_map(ch, part, factor, spec.get('side'))
        lo = 1.0
        for F in maps:
            lo = min(lo, check_monotone(F, ch, part)[0])
        for F in maps:
            ch.apply_map(F)
        shift = ch.ground_feet()
        label = f"scale_part {part} x{factor:g}" + (f" ({spec['side']})" if spec.get('side') and spec['side'] != 'both' else '')
        return self._after(before, label, {'volumeFactorMin': round(float(lo), 3), **({'feetGroundedMm': round(float(shift * ch.mm_per_unit), 2)} if abs(shift * ch.mm_per_unit) > 0.05 else {})})

    def _field_op(self, spec, make, label):
        _need(spec, 'region')
        ch = self.ch
        before = self._before()
        w = region_weights(ch, spec['region'])
        field = make(w)
        ch.displace(field)
        return self._after(before, f"{label} {region_label(spec['region'])}")

    def op_inflate(self, spec):
        _need(spec, 'amount')
        amount = float(spec['amount'])
        if abs(amount) > LIMITS['inflate_mm']:
            raise EditError(f"amount is -{LIMITS['inflate_mm']:g} to {LIMITS['inflate_mm']:g} mm (positive pushes the surface out).")
        return self._field_op(spec, lambda w: inflate_field(self.ch, w, amount), f'inflate {amount:+g} mm')

    def op_smooth(self, spec):
        strength = float(spec.get('strength', 0.5))
        if not 0 < strength <= 1:
            raise EditError('strength is 0 to 1.')
        return self._field_op(spec, lambda w: smooth_field(self.ch, w, strength), f'smooth {strength:g}')

    def op_flatten(self, spec):
        strength = float(spec.get('strength', 0.5))
        if not 0 < strength <= 1:
            raise EditError('strength is 0 to 1.')
        return self._field_op(spec, lambda w: flatten_field(self.ch, w, strength), f'flatten {strength:g}')

    def op_symmetrize(self, spec):
        keep = spec.get('keep')
        if keep not in (None, 'left', 'right'):
            raise EditError("keep is 'left' or 'right' (the side that is the model), or leave it out to meet half way.")
        strength = float(spec.get('strength', 1.0))
        region = spec.get('region', 'all')
        if region == 'all':
            spec = {**spec, 'region': {'center': 'Hips', 'radius': 400}}
            ch = self.ch
            w_all = lambda P: np.ones(len(P))
            before = self._before()
            ch.displace(symmetrize_field(ch, w_all, keep, strength))
            return self._after(before, 'symmetrize all')
        return self._field_op({**spec, 'region': region}, lambda w: symmetrize_field(self.ch, w, keep, strength), f"symmetrize ({keep or 'half way'})")

    def op_move_joint(self, spec):
        _need(spec, 'joint', 'by')
        ch = self.ch
        by = np.asarray(spec['by'], float)
        if by.shape != (3,) or np.abs(by).max() > LIMITS['joint_mm']:
            raise EditError(f"by is [x, y, z] in mm, each at most {LIMITS['joint_mm']:g}.")
        node = ch.rig.find(str(spec['joint']))
        if node is None:
            raise EditError(f"The skeleton has no joint '{spec['joint']}'. Joints: {', '.join(bone_key(n) for n in ch.rig.names)}.")
        before = self._before()
        ch.rig.set_positions({node: ch.rig.world[node][:3, 3] + by / ch.mm_per_unit})
        return self._after(before, f"move_joint {spec['joint']} by {by.tolist()} mm")

    def op_recolor(self, spec):
        _need(spec, 'region')
        info = recolor(self.ch, self.paint, spec['region'], spec.get('color'), spec.get('lighter'), spec.get('amount', 1.0), self.log)
        self.recolored.append(info['region'])
        report = {'op': f"recolor {info['region']}" + (f" {spec['color']}" if spec.get('color') is not None else f" lighter {spec.get('lighter')}"), **info}
        self.reports.append(report)
        self.log(report['op'])
        return report


# ---- checks ----------------------------------------------------------------------------------------------------------------------------------------------

def compare(before_path, after_path, ch_before, ch_after=None):
    """The edited file read back against the one it came from: what an edit must keep, and what it must not break. Returns (checks, errors, warnings)."""
    a = ch_before
    b = Character(after_path, a.height_m)
    errors, warnings, checks = [], [], {}
    if list(b.parts) != list(a.parts):
        errors.append(f'The parts changed: {list(a.parts)} -> {list(b.parts)}.')
    for name, pa in a.parts.items():
        pb = b.parts.get(name)
        if pb is None:
            continue
        if len(pa.pos) != len(pb.pos):
            errors.append(f'{name}: vertex count changed {len(pa.pos)} -> {len(pb.pos)}.')
            continue
        for key in ('tris', 'uv', 'joints', 'weights'):
            if pa.hash[key] != pb.hash[key]:
                errors.append(f'{name}: {key} changed.')
        if len(pa.dpos) != len(pb.dpos) or pa.target_names != pb.target_names:
            errors.append(f'{name}: morph targets changed.')
        for label, arr in (('positions', pb.pos), ('normals', pb.nrm if pb.nrm is not None else np.zeros(1)), ('morph deltas', pb.dpos.astype(np.float64) if len(pb.dpos) else np.zeros(1))):
            if not np.isfinite(arr).all():
                errors.append(f'{name}: {label} hold NaN or infinity.')
    if a.rig.names != b.rig.names:
        errors.append('The joint names changed.')
    if a.target_names != b.target_names:
        errors.append('The morph target names changed.')
    w = b.body.weights
    sums = w.sum(1)
    checks['weightsNormalised'] = bool(np.abs(sums - np.where(a.body.weights.sum(1) > 0, 1.0, 0.0)).max() < 1e-3) or bool(np.abs(sums - a.body.weights.sum(1)).max() < 1e-6)
    checks['maxWeightInfluences'] = int((w > 1e-6).sum(1).max())
    ibm = b.rig.ibm
    if ibm is not None:
        err = max(float(np.abs(b.rig.world[i] @ ibm[s] - np.eye(4)).max()) for s, i in enumerate(b.rig.joints))
        checks['bindPoseConsistency'] = err
        if err > 5e-4:
            errors.append(f'The inverse bind matrices no longer match the joints (error {err:.5f}).')
    drop = float(abs(b.body.pos[:, 1].min() - a.ground))
    checks['feetOnGroundMm'] = round(drop * a.mm_per_unit, 3)
    if drop > 2e-3 * a.H:
        errors.append(f'The feet are {drop * a.mm_per_unit:.1f} mm off the ground.')
    pa, pb = a.body, b.body
    tri = pa.tris
    na = np.cross(pa.pos0[tri[:, 1]] - pa.pos0[tri[:, 0]], pa.pos0[tri[:, 2]] - pa.pos0[tri[:, 0]])
    nb = np.cross(pb.pos[tri[:, 1]] - pb.pos[tri[:, 0]], pb.pos[tri[:, 2]] - pb.pos[tri[:, 0]])
    flipped = ((na * nb).sum(1) < 0) & (np.linalg.norm(na, axis=1) > 2e-9 * a.H ** 2 * 1e3)
    checks['flippedTriangles'] = int(flipped.sum())
    if flipped.mean() > 0.003:
        errors.append(f'{int(flipped.sum())} triangles turned inside out: the surface folded.')
    elif flipped.any():
        warnings.append(f'{int(flipped.sum())} triangles turned inside out.')
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    la = np.linalg.norm(pa.pos0[e[:, 0]] - pa.pos0[e[:, 1]], axis=1)
    lb = np.linalg.norm(pb.pos[e[:, 0]] - pb.pos[e[:, 1]], axis=1)
    # an edge of a hair's breadth (a closed lip, a lid) is judged against a millimetre, not against itself
    ratio = lb / np.maximum(la, 6e-4 * a.H)
    checks['edgeStretch'] = {'max': round(float(ratio.max()), 3), 'min': round(float(ratio.min()), 3)}
    if ratio.max() > 3.5:
        errors.append(f'An edge stretched {ratio.max():.1f} times: the surface tore.')
    elif ratio.max() > 2.0:
        warnings.append(f'An edge stretched {ratio.max():.1f} times.')
    box_a = np.stack([pa.pos0.min(0), pa.pos0.max(0)])
    box_b = np.stack([pb.pos.min(0), pb.pos.max(0)])
    checks['boundingBoxMm'] = {'before': [round(float(v), 1) for v in a.mm(box_a[1] - box_a[0])], 'after': [round(float(v), 1) for v in a.mm(box_b[1] - box_b[0])]}
    checks['heightMm'] = {'before': round(float(a.mm(box_a[1][1] - box_a[0][1])), 1), 'after': round(float(a.mm(box_b[1][1] - box_b[0][1])), 1)}
    checks['vertices'] = {name: len(p.pos) for name, p in b.parts.items()}
    checks['morphTargets'] = len(b.target_names)
    checks['joints'] = len(b.rig.names)
    return checks, errors, warnings, b


# ---- what a script sees --------------------------------------------------------------------------------------------------------------------------------

class Pb:
    """The `pb` of a script: the character as numpy arrays and the same operations the named ops use. File units are about one unit for the whole body; `pb.mm(x)` and `pb.units(mm)` convert at the character's real height."""

    def __init__(self, editor):
        self._e = editor
        self.ch = editor.ch
        self.np = np
        self.parts = self.ch.parts
        self.body = self.ch.body
        self.rig = self.ch.rig
        self.armature = self.ch.rig
        self.joint_names = [bone_key(n) for n in self.ch.rig.names]
        self.paint_store = editor.paint
        self.target_names = list(self.ch.target_names)
        self.H = self.ch.H

    def mm(self, units):
        return self.ch.mm(units)

    def units(self, mm):
        return np.asarray(mm) / self.ch.mm_per_unit

    def joint(self, name):
        return self.ch.rig.at(name)

    def region(self, name):
        """Weights (0..1) per body vertex for a region name or a sphere dict."""
        return region_weights(self.ch, name)(self.body.pos)

    def region_fn(self, name):
        return region_weights(self.ch, name)

    def vertices_of(self, material):
        return self.body.material_vertices(material)

    def landmarks(self):
        return Landmarks(self.ch)

    def apply_map(self, F):
        """Moves everything (all parts, joints, morph deltas) through a function of points (N,3) -> (N,3)."""
        self.ch.apply_map(F)

    def move(self, delta, part='body'):
        """Adds a per-vertex displacement (file units, shape (N,3)) to a part; its morph deltas stay as they are."""
        self.ch.displace(np.asarray(delta, float), part)

    def keep_morphs(self):
        """For base-shape edits made by assigning to `pb.body.pos` yourself: brings the normals along. The morph deltas stay as they were, which is right for a displacement (every shape then sits on the new base);
        for a stretch use pb.apply_map, which carries them through the map. Called for you when the script ends."""
        for name, part in self.ch.parts.items():
            snap = self._snapshot[name]
            if not np.array_equal(part.pos, snap) and np.array_equal(part.nrm, self._nsnap[name]):
                part.fix_normals(snap)
                self._nsnap[name] = part.nrm.copy() if part.nrm is not None else None
            self._snapshot[name] = part.pos.copy()

    def scale_part(self, part, factor, side='both'):
        return self._e.op_scale_part({'op': 'scale_part', 'part': part, 'factor': factor, 'side': side})

    def inflate(self, region, amount):
        return self._e.op_inflate({'op': 'inflate', 'region': region, 'amount': amount})

    def smooth(self, region, strength=0.5):
        return self._e.op_smooth({'op': 'smooth', 'region': region, 'strength': strength})

    def flatten(self, region, strength=0.5):
        return self._e.op_flatten({'op': 'flatten', 'region': region, 'strength': strength})

    def symmetrize(self, region='all', keep=None):
        return self._e.op_symmetrize({'op': 'symmetrize', 'region': region, 'keep': keep})

    def move_joint(self, joint, by_mm):
        return self._e.op_move_joint({'op': 'move_joint', 'joint': joint, 'by': list(by_mm)})

    def recolor(self, region, color=None, lighter=None, amount=1.0):
        return self._e.op_recolor({'op': 'recolor', 'region': region, 'color': color, 'lighter': lighter, 'amount': amount})

    def image(self, material, slot='baseColorTexture'):
        """A material's texture as a uint8 array (H, W, 3), a copy; give it back with pb.set_image."""
        index = self.paint_store.material_image(material, slot)
        return self.paint_store.get(index).copy()

    def set_image(self, material, array, slot='baseColorTexture'):
        index = self.paint_store.material_image(material, slot)
        array = np.asarray(array)
        if array.dtype != np.uint8 or array.shape != self.paint_store.get(index).shape:
            raise EditError(f'set_image wants uint8 of shape {self.paint_store.get(index).shape}.')
        self.paint_store.put(index, array)

    def uv_mask(self, weights, material='person', size=1024, blur=0.0035):
        """A UV-space mask (size x size, 0..1) from per-vertex weights over the triangles of one material."""
        prim = [i for i, (_, name) in enumerate(self.body.materials) if name == material][0]
        return self.paint_store.uv_mask(self.body, self.body.prim_tris[prim], np.asarray(weights, float), size, blur)

    def srgb_to_lab(self, rgb):
        return srgb_to_lab(np.asarray(rgb, np.float32))

    def lab_to_srgb(self, lab):
        return lab_to_srgb(np.asarray(lab, np.float32))

    def colour(self, value):
        return parse_colour(value)


def run_script(editor, source):
    """Runs a script with `pb`, `np` and `math`; an error gives its traceback with the script's own line numbers and nothing is kept."""
    import traceback
    pb = Pb(editor)
    pb._snapshot = {name: p.pos.copy() for name, p in editor.ch.parts.items()}
    pb._nsnap = {name: (p.nrm.copy() if p.nrm is not None else None) for name, p in editor.ch.parts.items()}
    before = editor._before()
    scope = {'pb': pb, 'np': np, 'math': math, '__name__': 'script'}
    try:
        exec(compile(source, '<script>', 'exec'), scope)
    except EditError:
        raise
    except Exception:
        text = traceback.format_exc()
        keep = [line for line in text.splitlines() if '<script>' in line or not line.startswith('  File')]
        raise EditError('The script failed:\n' + '\n'.join(keep[-14:]))
    pb.keep_morphs()
    return editor._after(before, 'script')
