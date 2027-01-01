"""A skinned GLB read as a skeleton, a mesh and skin weights, and written back with an animation on its joints.
No Blender and no glTF library: a GLB is a JSON chunk and a binary chunk. The rig is Y-up with its front toward +Z, as every mesh in this app is."""
import base64
import json
import struct

import numpy as np

_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}


class RigError(Exception):
    """The rig cannot be used; the message says what to change."""


def read_glb(path):
    data = open(path, 'rb').read()
    if len(data) < 20 or data[:4] != b'glTF':
        raise RigError('rig.glb is not a binary GLB file. Export the skinned rig as .glb.')
    position, doc, blob = 12, None, b''
    while position + 8 <= len(data):
        size, kind = struct.unpack_from('<I4s', data, position)
        body = data[position + 8:position + 8 + size]
        position += 8 + size
        if kind == b'JSON':
            doc = json.loads(body.decode('utf-8'))
        elif kind == b'BIN\x00' and not blob:
            blob = body
    if doc is None:
        raise RigError('rig.glb has no JSON chunk.')
    return doc, blob


def accessor(doc, blob, index):
    spec = doc['accessors'][index]
    dtype = np.dtype(_DTYPES[spec['componentType']])
    width = _WIDTH[spec['type']]
    count = spec['count']
    if 'bufferView' not in spec:
        out = np.zeros((count, width), dtype)
    else:
        view = doc['bufferViews'][spec['bufferView']]
        offset = view.get('byteOffset', 0) + spec.get('byteOffset', 0)
        stride = view.get('byteStride') or dtype.itemsize * width
        out = np.ndarray((count, width), dtype, blob, offset, (stride, dtype.itemsize)).copy()
    if spec.get('normalized') and dtype.kind in 'iu':
        out = np.maximum(out / float(np.iinfo(dtype).max), -1.0)
    if spec['type'] == 'MAT4':
        out = out.reshape(count, 4, 4).transpose(0, 2, 1)
    return out


def quat_to_mat(q):
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                  2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                  2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


def mat_to_quat(m):
    """Rotation matrices (..., 3, 3) to unit quaternions (..., 4) as x, y, z, w."""
    m = np.asarray(m, np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.zeros((len(m), 4))
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = (m[:, i, j] for i in range(3) for j in range(3))
    trace = m00 + m11 + m22
    c0 = trace > 0
    c1 = ~c0 & (m00 >= m11) & (m00 >= m22)
    c2 = ~c0 & ~c1 & (m11 >= m22)
    c3 = ~(c0 | c1 | c2)
    s = np.sqrt(np.maximum(trace[c0] + 1.0, 1e-12)) * 2
    q[c0] = np.stack([(m21 - m12)[c0] / s, (m02 - m20)[c0] / s, (m10 - m01)[c0] / s, 0.25 * s], axis=-1)
    s = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 1e-12))[c1] * 2
    q[c1] = np.stack([0.25 * s, (m01 + m10)[c1] / s, (m02 + m20)[c1] / s, (m21 - m12)[c1] / s], axis=-1)
    s = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, 1e-12))[c2] * 2
    q[c2] = np.stack([(m01 + m10)[c2] / s, 0.25 * s, (m12 + m21)[c2] / s, (m02 - m20)[c2] / s], axis=-1)
    s = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, 1e-12))[c3] * 2
    q[c3] = np.stack([(m02 + m20)[c3] / s, (m12 + m21)[c3] / s, 0.25 * s, (m10 - m01)[c3] / s], axis=-1)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q.reshape(shape + (4,))


def _trs(node):
    """Translation, rotation (x, y, z, w) and scale of a node, from its matrix when it has one."""
    if 'matrix' in node:
        m = np.array(node['matrix'], np.float64).reshape(4, 4).T
        scale = np.linalg.norm(m[:3, :3], axis=0)
        rot = m[:3, :3] / np.where(scale > 0, scale, 1)
        if np.linalg.det(rot) < 0:
            raise RigError('A rig node has a mirrored matrix. Apply its scale in Blender and export again.')
        return m[:3, 3], mat_to_quat(rot), scale
    return (np.array(node.get('translation', [0, 0, 0]), np.float64), np.array(node.get('rotation', [0, 0, 0, 1]), np.float64),
            np.array(node.get('scale', [1, 1, 1]), np.float64))


def _local(t, q, s):
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(q) * s
    m[:3, 3] = t
    return m


class Rig:
    pass


def load_rig(path):
    doc, blob = read_glb(path)
    nodes = doc.get('nodes', [])
    if not doc.get('skins'):
        raise RigError('rig.glb has no skin. It must be a skinned mesh with a skeleton.')
    parent = {c: i for i, n in enumerate(nodes) for c in n.get('children', [])}
    scene = doc['scenes'][doc.get('scene', 0)]
    world, rigid = {}, {}
    stack = [(r, np.eye(4), np.eye(3)) for r in scene['nodes']]
    while stack:
        i, pw, pr = stack.pop()
        t, q, s = _trs(nodes[i])
        world[i] = pw @ _local(t, q, s)
        rigid[i] = pr @ quat_to_mat(q)
        stack += [(c, world[i], rigid[i]) for c in nodes[i].get('children', [])]
    users = [n for n in nodes if 'skin' in n and 'mesh' in n]
    if not users:
        raise RigError('rig.glb has no skinned mesh.')
    counts = {}
    for n in users:
        counts[n['skin']] = len(doc['skins'][n['skin']]['joints'])
    skin_index = max(counts, key=counts.get)
    skin = doc['skins'][skin_index]
    mesh_nodes = [n for n in users if n['skin'] == skin_index]
    joint_set = set(skin['joints'])
    order = []

    def visit(i):
        if i in joint_set:
            order.append(i)
        for c in nodes[i].get('children', []):
            visit(c)

    for r in scene['nodes']:
        visit(r)
    if len(order) != len(joint_set):
        raise RigError('Some joints of the skin are not in the scene. Remove the unused skin joints.')
    index = {n: k for k, n in enumerate(order)}
    count = len(order)
    anc = np.full(count, -1)
    up_rot = np.zeros((count, 3, 3))
    for k, n in enumerate(order):
        p = parent.get(n)
        chain = []
        while p is not None and p not in joint_set:
            chain.append(p)
            p = parent.get(p)
        anc[k] = index[p] if p is not None else -1
        if p is None:
            up_rot[k] = rigid[parent[n]] if n in parent else np.eye(3)
        else:
            r = np.eye(3)
            for c in reversed(chain):
                r = r @ quat_to_mat(_trs(nodes[c])[1])
            up_rot[k] = r
    roots = [k for k in range(count) if anc[k] < 0]
    if len(roots) != 1:
        raise RigError(f'The skeleton has {len(roots)} root joints; it needs exactly one. Parent all the joints under one root in Blender and export again.')
    if count > 150:
        raise RigError(f'The skeleton has {count} joints; at most 150 are supported.')
    checked = set()
    for n in order:
        i = n
        while i is not None and i not in checked:
            checked.add(i)
            s = _trs(nodes[i])[2]
            if s.min() <= 0 or s.max() / s.min() > 1.001:
                raise RigError('A joint (or a node above it) has non-uniform or negative scale. Apply the scale in Blender and export again.')
            i = parent.get(i)
    rig = Rig()
    rig.doc, rig.blob, rig.path = doc, blob, path
    rig.nodes = order
    rig.count = count
    rig.parent_node = [parent.get(n) for n in order]
    rig.anc = anc
    rig.up_rot = up_rot
    rig.parents = np.array([int(anc[k]) if anc[k] >= 0 else -1 for k in range(count)])
    names, seen = [], set()
    for k, n in enumerate(order):
        name = nodes[n].get('name') or f'joint{k}'
        while name in seen:
            name += '_'
        seen.add(name)
        names.append(name)
    rig.names = names
    rig.positions = np.array([world[n][:3, 3] for n in order])
    rig.rest_world_rot = np.array([rigid[n] for n in order])
    rig.rest_local = [_trs(nodes[n]) for n in order]
    rig.world = world
    rig.root_parent_world = world[parent[order[roots[0]]]] if order[roots[0]] in parent else np.eye(4)
    # skinned mesh at the bind pose, in the same world as the joints
    ibm = accessor(doc, blob, skin['inverseBindMatrices']) if 'inverseBindMatrices' in skin else np.tile(np.eye(4), (len(skin['joints']), 1, 1))
    skin_matrices = np.array([world[n] @ ibm[k] for k, n in enumerate(skin['joints'])])
    column = np.array([index[n] for n in skin['joints']])
    verts, faces, uvs, weights, prim_info, base = [], [], [], [], [], 0
    for mn in mesh_nodes:
        for prim in doc['meshes'][mn['mesh']]['primitives']:
            if prim.get('mode', 4) != 4 or 'JOINTS_0' not in prim['attributes']:
                continue
            at = prim['attributes']
            pos = accessor(doc, blob, at['POSITION']).astype(np.float64)
            joints = np.concatenate([accessor(doc, blob, at[f'JOINTS_{c}']).astype(np.int64) for c in range(4) if f'JOINTS_{c}' in at], axis=1)
            wts = np.concatenate([accessor(doc, blob, at[f'WEIGHTS_{c}']).astype(np.float64) for c in range(4) if f'WEIGHTS_{c}' in at], axis=1)
            total = wts.sum(axis=1, keepdims=True)
            wts = wts / np.where(total > 1e-8, total, 1.0)
            homog = np.concatenate([pos, np.ones((len(pos), 1))], axis=1)
            moved = np.zeros_like(pos)
            for c in range(joints.shape[1]):
                moved += wts[:, c:c + 1] * np.einsum('vij,vj->vi', skin_matrices[joints[:, c]], homog)[:, :3]
            dense = np.zeros((len(pos), count), np.float32)
            for c in range(joints.shape[1]):
                np.add.at(dense, (np.arange(len(pos)), column[joints[:, c]]), wts[:, c].astype(np.float32))
            idx = accessor(doc, blob, prim['indices']).reshape(-1).astype(np.int64) if 'indices' in prim else np.arange(len(pos))
            verts.append(moved)
            faces.append(idx.reshape(-1, 3) + base)
            uvs.append(accessor(doc, blob, at['TEXCOORD_0']).astype(np.float64) if 'TEXCOORD_0' in at else None)
            weights.append(dense)
            prim_info.append((base, len(pos), len(idx) // 3, prim.get('material')))
            base += len(pos)
    if not verts:
        raise RigError('The skinned mesh has no triangles with joint weights.')
    rig.vertices = np.concatenate(verts)
    rig.faces = np.concatenate(faces)
    rig.weights = np.concatenate(weights)
    rig.uvs = np.concatenate([u if u is not None else np.zeros((len(v), 2)) for u, v in zip(uvs, verts)]) if any(u is not None for u in uvs) else None
    rig.prims = prim_info
    return rig


def _material_image(rig, material):
    """Base colour factor and image bytes of a glTF material, or (None, None, None)."""
    if material is None:
        return [0.8, 0.8, 0.8], None, None
    mat = rig.doc['materials'][material]
    pbr = mat.get('pbrMetallicRoughness', {})
    color = pbr.get('baseColorFactor', [0.8, 0.8, 0.8, 1])[:3]
    tex = pbr.get('baseColorTexture')
    if tex is None:
        return color, None, None
    image = rig.doc['images'][rig.doc['textures'][tex['index']]['source']]
    mime = image.get('mimeType', 'image/png')
    if 'bufferView' in image:
        view = rig.doc['bufferViews'][image['bufferView']]
        start = view.get('byteOffset', 0)
        return color, rig.blob[start:start + view['byteLength']], mime
    if image.get('uri', '').startswith('data:'):
        return color, base64.b64decode(image['uri'].split(',', 1)[1]), mime
    return color, None, None


def write_obj(rig, folder):
    """base_mesh.obj (Y-up, front +Z) with its .mtl and textures, as the skinned mesh stands at the bind pose; vertices no face uses are dropped,
    and skinning_weights.npy has a row for each kept vertex and a column for each joint."""
    used = np.zeros(len(rig.vertices), bool)
    used[rig.faces] = True
    remap = np.cumsum(used) - 1
    vertices, faces, weights = rig.vertices[used], remap[rig.faces], rig.weights[used]
    uvs = rig.uvs[used] if rig.uvs is not None else None
    lines = ['mtllib base_mesh.mtl']
    mtl, textures = [], {}
    for v in vertices:
        lines.append('v %.6f %.6f %.6f' % tuple(v))
    if uvs is not None:
        for u in uvs:
            lines.append('vt %.6f %.6f' % (u[0], 1.0 - u[1]))
    start = 0
    for number, (base, vcount, fcount, material) in enumerate(rig.prims):
        color, image, mime = _material_image(rig, material)
        name = f'mat{number}'
        mtl += [f'newmtl {name}', 'Kd %.4f %.4f %.4f' % tuple(color), 'Ka 0 0 0', 'Ks 0 0 0']
        if image is not None:
            key = (material, mime)
            if key not in textures:
                textures[key] = f"texture{len(textures)}{'.jpg' if 'jpeg' in mime else '.png'}"
                open(f'{folder}/{textures[key]}', 'wb').write(image)
            mtl.append(f'map_Kd {textures[key]}')
        mtl.append('')
        lines.append(f'usemtl {name}')
        for f in faces[start:start + fcount] + 1:
            lines.append('f ' + ' '.join(f'{i}/{i}' if uvs is not None else f'{i}' for i in f))
        start += fcount
    open(f'{folder}/base_mesh.obj', 'w').write('\n'.join(lines) + '\n')
    open(f'{folder}/base_mesh.mtl', 'w').write('\n'.join(mtl))
    np.save(f'{folder}/skinning_weights.npy', weights.astype(np.float32))


def node_quats(rig, world_rot):
    """Node-local rotations (T, J, 4) that put every joint's bone frame at world_rot (T, J, 3, 3), as glTF animation wants them."""
    frames = world_rot.shape[0]
    out = np.zeros((frames, rig.count, 4))
    for j in range(rig.count):
        a = rig.anc[j]
        above = world_rot[:, a] @ rig.up_rot[j] if a >= 0 else np.broadcast_to(rig.up_rot[j], (frames, 3, 3))
        out[:, j] = mat_to_quat(np.swapaxes(above, 1, 2) @ world_rot[:, j])
    for t in range(1, frames):
        flip = (out[t] * out[t - 1]).sum(axis=-1) < 0
        out[t][flip] *= -1
    return out


def rot6d_columns(x):
    """The first two columns of a rotation, kept as two contiguous columns (CAST's convention), back to matrices."""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-9)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-9)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-1)


def rot6d_rows(x):
    """The first two rows of a rotation (the 6D layout of MoCapAnything), back to matrices."""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-9)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-9)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-2)


def write_clip(rig, path, quats, fps, root_delta=None):
    """The rig's GLB with one animation: a rotation track per joint, and the root's translation when root_delta (T, 3, metres, world) is given."""
    doc = json.loads(json.dumps(rig.doc))
    blob = bytearray(rig.blob)
    frames = quats.shape[0]

    def add(array, kind, minmax=False):
        while len(blob) % 4:
            blob.append(0)
        array = np.ascontiguousarray(array, np.float32)
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': array.nbytes})
        blob.extend(array.tobytes())
        spec = {'bufferView': len(doc['bufferViews']) - 1, 'componentType': 5126, 'count': len(array), 'type': kind}
        if minmax:
            spec['min'], spec['max'] = [float(array.min())], [float(array.max())]
        doc.setdefault('accessors', []).append(spec)
        return len(doc['accessors']) - 1

    doc.setdefault('bufferViews', [])
    if not doc.get('buffers'):
        doc['buffers'] = [{'byteLength': 0}]
    times = add(np.arange(frames) / float(fps), 'SCALAR', True)
    samplers, channels = [], []
    for j, n in enumerate(rig.nodes):
        node = doc['nodes'][n]
        if 'matrix' in node:
            t, q, s = rig.rest_local[j]
            del node['matrix']
            node['translation'], node['rotation'], node['scale'] = [float(x) for x in t], [float(x) for x in q], [float(x) for x in s]
        samplers.append({'input': times, 'output': add(quats[:, j], 'VEC4'), 'interpolation': 'LINEAR'})
        channels.append({'sampler': len(samplers) - 1, 'target': {'node': n, 'path': 'rotation'}})
    if root_delta is not None:
        root = next(k for k in range(rig.count) if rig.anc[k] < 0)
        rest = np.asarray(rig.rest_local[root][0], np.float64)
        local = np.linalg.inv(rig.root_parent_world[:3, :3]) @ np.asarray(root_delta, np.float64).T
        samplers.append({'input': times, 'output': add(rest[None] + local.T, 'VEC3'), 'interpolation': 'LINEAR'})
        node = doc['nodes'][rig.nodes[root]]
        node.setdefault('translation', [float(x) for x in rest])
        channels.append({'sampler': len(samplers) - 1, 'target': {'node': rig.nodes[root], 'path': 'translation'}})
    doc['animations'] = [{'name': 'clip', 'samplers': samplers, 'channels': channels}]
    while len(blob) % 4:
        blob.append(0)
    doc['buffers'][0]['byteLength'] = len(blob)
    doc['buffers'][0].pop('uri', None)
    text = json.dumps(doc, separators=(',', ':')).encode('utf-8')
    text += b' ' * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(blob)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<I4s', len(text), b'JSON') + text)
        f.write(struct.pack('<I4s', len(blob), b'BIN\x00') + bytes(blob))


def curves(rig, quats, fps, extra=None):
    """The curves as plain data: bone names, fps, per-frame node-local rotations (x, y, z, w) and the root's translation."""
    frames = quats.shape[0]
    return {'bones': rig.names, 'parents': rig.parents.tolist(), 'fps': float(fps), 'frames': int(frames),
            'rotationOrder': 'xyzw quaternion, local to the glTF node, one per bone per frame',
            'rest': [{'translation': [round(float(x), 6) for x in t], 'rotation': [round(float(x), 6) for x in q], 'scale': [round(float(x), 6) for x in s]} for t, q, s in rig.rest_local],
            'rotations': np.round(quats, 6).tolist(),
            'rootTranslation': [[0.0, 0.0, 0.0]] * int(frames), **(extra or {})}
