"""Reads and edits a binary glTF in place with pygltflib: accessors in and out, sparse morph targets, new primitives, and a compaction
that drops the buffers nothing points at any more (the primitive we rewrite leaves its old arrays behind)."""
import numpy as np
from pygltflib import GLTF2, Accessor, AccessorSparseIndices as SparseIndices, AccessorSparseValues as SparseValues, Buffer, BufferView, Sparse

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
CODE = {np.dtype(v): k for k, v in CT.items()}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
TYPE = {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4', 16: 'MAT4'}
ATTRS = ('POSITION', 'NORMAL', 'TANGENT', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'JOINTS_0', 'WEIGHTS_0')


class Doc:
    def __init__(self, path):
        self.g = GLTF2().load_binary(path)
        self.buf = bytearray(self.g.binary_blob() or b'')

    # ---- reading
    def read(self, index):
        a = self.g.accessors[index]
        if a.sparse is not None:
            raise ValueError('The mesh uses sparse accessors; export it without them.')
        dt = np.dtype(CT[a.componentType])
        n = NC[a.type]
        if a.bufferView is None:
            return np.zeros((a.count, n), dt)
        bv = self.g.bufferViews[a.bufferView]
        off = (bv.byteOffset or 0) + (a.byteOffset or 0)
        size = dt.itemsize * n
        stride = bv.byteStride or size
        raw = np.frombuffer(bytes(self.buf), np.uint8) if not hasattr(self, '_raw') else self._raw
        self._raw = raw
        if stride == size:
            return np.frombuffer(raw, dt, a.count * n, off).reshape(a.count, n).copy()
        rows = np.arange(a.count, dtype=np.int64)[:, None] * stride + off + np.arange(size)[None]
        return np.ascontiguousarray(raw[rows]).view(dt).reshape(a.count, n)

    def invalidate(self):
        self.__dict__.pop('_raw', None)

    # ---- writing
    def view(self, data, target=None):
        while len(self.buf) % 4:
            self.buf.append(0)
        off = len(self.buf)
        self.buf += data
        self.g.bufferViews.append(BufferView(buffer=0, byteOffset=off, byteLength=len(data), target=target))
        self.invalidate()
        return len(self.g.bufferViews) - 1

    def add(self, arr, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        n = arr.shape[1] if arr.ndim == 2 else 1
        bv = self.view(arr.tobytes(), target)
        acc = Accessor(bufferView=bv, byteOffset=0, componentType=CODE[arr.dtype], count=len(arr), type=TYPE[n])
        if normalized:
            acc.normalized = True
        if minmax:
            acc.min = arr.min(0).astype(float).tolist() if arr.ndim == 2 else [float(arr.min())]
            acc.max = arr.max(0).astype(float).tolist() if arr.ndim == 2 else [float(arr.max())]
        self.g.accessors.append(acc)
        return len(self.g.accessors) - 1

    def add_sparse(self, count, index, delta):
        """A VEC3 float accessor of `count` zeros with `delta` rows at the ascending vertex numbers `index`."""
        lo = np.minimum(delta.min(0), 0).astype(float).tolist()
        hi = np.maximum(delta.max(0), 0).astype(float).tolist()
        iv = self.view(np.ascontiguousarray(index, np.uint32).tobytes())
        vv = self.view(np.ascontiguousarray(delta, np.float32).tobytes())
        acc = Accessor(componentType=5126, count=int(count), type='VEC3', min=lo, max=hi,
                       sparse=Sparse(count=int(len(index)), indices=SparseIndices(bufferView=iv, componentType=5125), values=SparseValues(bufferView=vv)))
        self.g.accessors.append(acc)
        return len(self.g.accessors) - 1

    def add_zero(self, count):
        self.g.accessors.append(Accessor(componentType=5126, count=int(count), type='VEC3', min=[0.0] * 3, max=[0.0] * 3))
        return len(self.g.accessors) - 1

    # ---- scene
    def node_matrix(self, node):
        m = np.eye(4)
        if node.matrix:
            return np.array(node.matrix, float).reshape(4, 4).T
        r = np.eye(3)
        if node.rotation:
            x, y, z, w = node.rotation
            r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        s = np.diag(node.scale) if node.scale else np.eye(3)
        m[:3, :3] = r @ s
        if node.translation:
            m[:3, 3] = node.translation
        return m

    def world(self, node_index):
        parent = {c: p for p, n in enumerate(self.g.nodes) for c in (n.children or [])}
        m = np.eye(4)
        i = node_index
        while i is not None:
            m = self.node_matrix(self.g.nodes[i]) @ m
            i = parent.get(i)
        return m

    # ---- compaction
    def compact(self):
        g = self.g
        used = set()

        def refs(visit):
            for m in g.meshes:
                for p in m.primitives:
                    p.indices = visit(p.indices)
                    for k in ATTRS:
                        if getattr(p.attributes, k, None) is not None:
                            setattr(p.attributes, k, visit(getattr(p.attributes, k)))
                    for t in p.targets or []:
                        for k in list(t):
                            t[k] = visit(t[k])
            for s in g.skins or []:
                s.inverseBindMatrices = visit(s.inverseBindMatrices)
            for an in g.animations or []:
                for s in an.samplers:
                    s.input = visit(s.input)
                    s.output = visit(s.output)

        def mark(i):
            if i is not None:
                used.add(i)
            return i

        refs(mark)
        order = sorted(used)
        remap = {o: n for n, o in enumerate(order)}
        accessors = [g.accessors[i] for i in order]
        refs(lambda i: None if i is None else remap[i])
        g.accessors = accessors
        views = set()
        for a in accessors:
            if a.bufferView is not None:
                views.add(a.bufferView)
            if a.sparse is not None:
                views.add(a.sparse.indices.bufferView)
                views.add(a.sparse.values.bufferView)
        for im in g.images or []:
            if im.bufferView is not None:
                views.add(im.bufferView)
        vorder = sorted(views)
        vmap = {o: n for n, o in enumerate(vorder)}
        blob = bytearray()
        new = []
        for o in vorder:
            bv = g.bufferViews[o]
            while len(blob) % 4:
                blob.append(0)
            start = bv.byteOffset or 0
            data = bytes(self.buf[start:start + bv.byteLength])
            bv.byteOffset = len(blob)
            blob += data
            new.append(bv)
        g.bufferViews = new
        for a in accessors:
            if a.bufferView is not None:
                a.bufferView = vmap[a.bufferView]
            if a.sparse is not None:
                a.sparse.indices.bufferView = vmap[a.sparse.indices.bufferView]
                a.sparse.values.bufferView = vmap[a.sparse.values.bufferView]
        for im in g.images or []:
            if im.bufferView is not None:
                im.bufferView = vmap[im.bufferView]
        while len(blob) % 4:
            blob.append(0)
        g.buffers = [Buffer(byteLength=len(blob))]
        self.buf = blob
        self.invalidate()

    def save(self, path):
        self.compact()
        self.g.set_binary_blob(bytes(self.buf))
        self.g.save_binary(path)
