"""ICT-FaceKit's FaceXModel (MIT, USC-ICT): the neutral head, its 53 expression meshes (same 26719 vertices each), the 68 landmark vertices,
the fitting vertices, and the table that turns ICT's names into ARKit's 52."""
import json
import os

import numpy as np

ROOT = os.environ.get('ICT_DIR', '/opt/ict/FaceXModel')
# vertex ranges [start, end) and face ranges of every part, from the kit's README table
VERT = {'face': (0, 9409), 'head': (9409, 11248), 'mouth': (11248, 13294), 'eyeL': (13294, 13678), 'eyeR': (13678, 14062),
        'gums': (14062, 17039), 'teeth': (17039, 21451), 'scleraL': (21451, 22221), 'irisL': (22221, 23021),
        'scleraR': (23021, 23791), 'irisR': (23791, 24591)}
FACE = {'face': (0, 9230), 'head': (9230, 11144), 'mouth': (11144, 13226), 'eyeL': (13226, 13630), 'eyeR': (13630, 14034),
        'gums': (14034, 17006), 'teeth': (17006, 21496), 'scleraL': (21496, 22296), 'irisL': (22296, 23094),
        'scleraR': (23094, 23894), 'irisR': (23894, 24692)}

ARKIT = ('browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight',
         'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight',
         'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen',
         'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel', 'mouthLeft',
         'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower',
         'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight',
         'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight', 'tongueOut')
assert len(ARKIT) == 52 and len(set(ARKIT)) == 52


def read_obj(path, faces=False):
    v, f, poly = [], [], []
    count = 0
    with open(path) as file:
        for line in file:
            if line.startswith('v '):
                v.append(line.split()[1:4])
            elif faces and line.startswith('f '):
                idx = [int(p.split('/')[0]) - 1 for p in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    f.append((idx[0], idx[k], idx[k + 1]))
                    poly.append(count)
                count += 1
    v = np.array(v, np.float64)
    return (v, np.array(f, np.int64), np.array(poly, np.int64)) if faces else v


def file_for(name):
    """ARKit name -> ICT file stem (ICT splits most shapes into _L and _R; a few keep ARKit's own name)."""
    if os.path.exists(f'{ROOT}/{name}.obj'):
        return name
    for side, suffix in (('Left', '_L'), ('Right', '_R')):
        if name.endswith(side) and os.path.exists(f'{ROOT}/{name[:-len(side)]}{suffix}.obj'):
            return name[:-len(side)] + suffix
    return None


class Ict:
    def __init__(self):
        self.v0, self.f, self.fpoly = read_obj(f'{ROOT}/generic_neutral_mesh.obj', True)
        meta = json.load(open(f'{ROOT}/vertex_indices.json'))
        self.landmarks = np.array(meta['idx_to_landmark_verts'], np.int64)
        self.fitting = np.array(sorted(set(i for i in meta['idx_to_fitting_verts'] if i < VERT['face'][1])), np.int64)
        self.face_tris = self.faces_of('face')
        self.delta = {}
        self.swapped = []

    def faces_of(self, part):
        """Triangles of one part (the OBJ's quads split in two), as indices into the full 26719 vertices."""
        a, b = FACE[part]
        return self.f[(self.fpoly >= a) & (self.fpoly < b)]

    def load_shapes(self):
        """Displacement of every vertex for each of the 51 ICT-backed ARKit shapes. ICT's _L is the side at +X (the subject's left with the
        face toward +Z, as ARKit's Left); a pair measured the other way round is swapped, and so are jaw/mouth Left and Right."""
        raw = {}
        for name in ARKIT:
            stem = file_for(name)
            if stem:
                raw[name] = (read_obj(f'{ROOT}/{stem}.obj') - self.v0).astype(np.float32)
            elif os.path.exists(f'{ROOT}/{name}_L.obj') and os.path.exists(f'{ROOT}/{name}_R.obj'):
                # ARKit has one shape where ICT has a side each (browInnerUp, cheekPuff): both sides together
                raw[name] = (read_obj(f'{ROOT}/{name}_L.obj') + read_obj(f'{ROOT}/{name}_R.obj') - 2 * self.v0).astype(np.float32)
        side = 0.0
        for name, d in raw.items():
            if name.endswith(('Left', 'Right')) and (file_for(name) or '').endswith(('_L', '_R')):
                moved = np.abs(d).max(1) > 1e-4
                x = float(self.v0[moved, 0].mean())
                side += x if name.endswith('Left') else -x
        flip = side < 0
        if flip:
            swapped = {}
            for name in raw:
                if (file_for(name) or '').endswith(('_L', '_R')):
                    swapped[name] = raw[name[:-4] + 'Right'] if name.endswith('Left') else raw[name[:-5] + 'Left']
                    self.swapped.append(name)
                else:
                    swapped[name] = raw[name]
            raw = swapped
        for a, b in (('jawLeft', 'jawRight'), ('mouthLeft', 'mouthRight')):
            if float(raw[a][:, 0].sum()) < float(raw[b][:, 0].sum()):
                raw[a], raw[b] = raw[b], raw[a]
                self.swapped += [a, b]
        self.delta = raw
        return raw
