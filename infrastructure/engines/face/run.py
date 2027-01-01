"""Face (research step 12): ARKit's 52 shape keys on the person's own head.
ICT-FaceKit's neutral head is registered onto the person's head (landmarks first, then closest points with a stiffness term, Amberg non-rigid ICP), its lid rims go onto the lids as painted and every vertex onto the
person's surface. ICT's 51 expression meshes are carried onto that registered head by Sumner & Popovic deformation transfer. Then the registered face itself replaces the retopology's face and is sewn in (wrap.py):
its loops around the eyes and mouth are what lets lids and lips close and part cleanly. ICT's mouth interior, eyes, teeth, gums and tongue are fitted to the head as separate primitives.

Tool face. Args: mesh (default mesh.glb), landmarks (default head_landmarks.json), irisColor (default: as painted).
head_landmarks.json (optional): {"kind": "ibug68" | "mediapipe478", "points": [...], "space": "mesh" | "image", "view": {"x": [min, max],
"y": [min, max]}}; mesh space points are [x, y, z] on the mesh, image space points are [u, v] in 0..1 of an orthographic front view of that
x/y window. Without it the front view is rendered here and MediaPipe's Face Landmarker reads it."""
import io
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree

import fit
import ict as ictmod
import body
import portrait
import render
from references import foot, hand_landmarks
import wrap
from appearance import likeness
from deformation.morph_normals import normal_deltas
from deformation.jaw_transfer import extend_jaw, relax_jaw
from engine_job import IN, OUT, main, result, say, log
from gltfio import ATTRS, Doc
from pygltflib import Attributes, Image as GltfImage, Material, PbrMetallicRoughness, Primitive, Texture, TextureInfo

# MediaPipe's 478 landmarks at the 68 iBUG positions (the usual dlib-order table)
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, 71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
        168, 197, 5, 4, 75, 97, 2, 326, 305, 33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380, 61, 39, 37, 0, 267, 269, 291, 405,
        314, 17, 84, 181, 78, 82, 13, 312, 308, 317, 14, 87]
assert len(MP68) == 68
# MediaPipe's rim of each eye, corner to corner around, and its iris: the centre, then four points on the edge. eyeR is the person's right, the left of the picture
LIDS = {'eyeR': [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246], 'eyeL': [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]}
IRISES = {'eyeR': [468, 469, 470, 471, 472], 'eyeL': [473, 474, 475, 476, 477]}
# (MediaPipe: the lower edge of each brow)
BROWS = {'eyeR': [46, 53, 52, 65, 55], 'eyeL': [276, 283, 282, 295, 285]}
SKIN = np.array([204, 158, 132], float)
LOOK = 25.0  # degrees of an eyeLook shape
# ICT's eyes, in its centimetres: the iris and pupil radii, and how far the eye map reaches from the eye's axis
IRIS = 0.6
PUPIL = 0.21
EYE_MAP = 1.7
# the pixels across the sharp view of the head that the eyes are read from
EYE_VIEW = 2048


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def idw(tree, values, q, k=4):
    d, i = tree.query(q, k=k)
    w = 1.0 / np.maximum(d, 1e-9)
    w /= w.sum(1, keepdims=True)
    return (values[i] * w[..., None]).sum(1)


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# ---------------------------------------------------------------- the person's mesh

def load_hero(doc):
    g = doc.g
    best = None
    for ni, node in enumerate(g.nodes):
        if node.mesh is None:
            continue
        for pi, p in enumerate(g.meshes[node.mesh].primitives):
            if p.mode not in (None, 4):
                continue
            n = g.accessors[p.attributes.POSITION].count
            if best is None or n > best[0]:
                best = (n, ni, node.mesh, pi)
    if best is None:
        raise ValueError('No triangle mesh in the file.')
    _, ni, mi, pi = best
    prim = g.meshes[mi].primitives[pi]
    attrs = {k: doc.read(getattr(prim.attributes, k)) for k in ATTRS if getattr(prim.attributes, k, None) is not None}
    flags = {k: bool(g.accessors[getattr(prim.attributes, k)].normalized) for k in attrs}
    index = doc.read(prim.indices).ravel().astype(np.int64) if prim.indices is not None else np.arange(len(attrs['POSITION']))
    skinned = g.nodes[ni].skin is not None
    m = np.eye(4) if skinned else doc.world(ni)
    return dict(node=ni, mesh=mi, prim=pi, attrs=attrs, flags=flags, faces=index.reshape(-1, 3), skinned=skinned, m=m)


def submesh(f, mask):
    keep = mask[f].all(1)
    vid = np.where(mask)[0]
    remap = np.full(len(mask), -1, np.int64)
    remap[vid] = np.arange(len(vid))
    return vid, remap[f[keep]]


# ---------------------------------------------------------------- landmarks

def closed_curve(points, between=4):
    """A closed loop of points as a smooth Catmull-Rom curve through them."""
    p0, p1, p2, p3 = np.roll(points, 1, axis=0), points, np.roll(points, -1, axis=0), np.roll(points, -2, axis=0)
    out = []
    for t in np.arange(between) / between:
        out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return np.stack(out, axis=1).reshape(-1, points.shape[1])


def eyes_seen(found, picture, depth, bounds, width):
    """Each eye as the texture step painted it, read off MediaPipe's landmarks: the rim of the lids on the mesh, where the iris sits and how big it is, the colours of the iris and of the white."""
    h, w = depth.shape
    scale = width / (bounds[1] - bounds[0])
    size = np.array([w, h], float)
    out = {}
    for name in LIDS:
        lid = render.lift_pixels(found[LIDS[name]], depth, bounds, width)
        centre = render.lift_pixels(found[IRISES[name][:1]], depth, bounds, width)[0]
        if not np.isfinite(lid).all() or not np.isfinite(centre).all():
            log(f'  {name}: MediaPipe\'s lids are off the mesh')
            continue
        rim = found[LIDS[name]] * size
        ring = found[IRISES[name]] * size
        radius = float(np.linalg.norm(ring[1:] - ring[0], axis=1).mean())
        x0, y0 = np.floor(rim.min(axis=0)).astype(int)
        x1, y1 = np.ceil(rim.max(axis=0)).astype(int) + 1
        ys, xs = np.mgrid[y0:y1, x0:x1]
        points = np.c_[xs.ravel() + 0.5, ys.ravel() + 0.5]
        inside = inside_outline(points, closed_curve(rim))
        rho = np.linalg.norm(points - ring[0], axis=1) / max(radius, 1e-6)
        pixels = picture[y0:y1, x0:x1].reshape(-1, 3).astype(float)

        def middle(mask, low, high):
            rows = pixels[mask]
            if len(rows) < 8:
                return None
            light = rows.sum(axis=1)
            rows = rows[(light >= np.percentile(light, low)) & (light <= np.percentile(light, high))]
            return [float(c) for c in np.median(rows, axis=0)]
        # the iris without its pupil, lash shadow or highlight; the white's lit half
        out[name] = dict(lid=closed_curve(lid), centre=centre, radius=radius / scale,
                         iris=middle(inside & (rho > 0.45) & (rho < 0.95), 15, 60), white=middle(inside & (rho > 1.15), 50, 95))
        log(f"  {name}: iris {out[name]['iris']}, white {out[name]['white']}, radius {radius / scale:.5f}, {len(rim)} rim points")
    return out


def landmarks(doc, hero, pw, head_vid, head_f, neck_y, top, xc, a, hh):
    """68 iBUG landmarks on the mesh (world), or None; where they came from; the eyes as painted, when MediaPipe read them on the painted face; and that reading itself
    (MediaPipe's points, the depth under them, the window and its width), for a portrait to be laid over."""
    path = f"{IN}/{a.get('landmarks', 'head_landmarks.json')}"
    bounds = (xc - 0.6 * hh, xc + 0.6 * hh, neck_y, top + 0.02 * hh)
    width = 768
    hp = pw[head_vid]
    colors = None
    if 'TEXCOORD_0' in hero['attrs']:
        prim = doc.g.meshes[hero['mesh']].primitives[hero['prim']]
        colors = render.texture_colors(doc, prim, hero['attrs']['TEXCOORD_0'].astype(float))
    col = (colors[head_vid] if colors is not None else np.tile(SKIN, (len(head_vid), 1)))
    inv, centre, f2, cnt = render.cluster(hp, head_f, hh / 300)
    cc = np.stack([np.bincount(inv, col[:, k], minlength=len(cnt)) / cnt for k in range(3)], 1)
    img, depth = render.raster(centre, f2, cc[f2].mean(1), width, bounds)
    # the painted face itself, sharp: the lids and irises are read from what the texture step drew
    painted = render.texture_image(doc, doc.g.meshes[hero['mesh']].primitives[hero['prim']]) if 'TEXCOORD_0' in hero['attrs'] else None
    sharp, sharp_depth = None, None
    if painted is not None:
        sharp, sharp_depth = render.textured(hp, head_f, hero['attrs']['TEXCOORD_0'][head_vid].astype(float), painted, EYE_VIEW, bounds)
    if a.get('debug'):
        from PIL import Image
        Image.fromarray((sharp if sharp is not None else img).astype(np.uint8)).save(f'{OUT}/face_view.png')

    def to68(pts, kind):
        pts = np.asarray(pts, float)
        if kind == 'ibug68' or len(pts) == 68:
            return pts
        if len(pts) in (468, 478):
            return pts[MP68]
        raise ValueError(f'head_landmarks.json has {len(pts)} points: expected 68 or 478.')

    if os.path.exists(path):
        d = json.load(open(path))
        pts = to68(d['points'], d.get('kind', ''))
        if d.get('space', 'mesh') == 'mesh' and pts.shape[1] == 3:
            return pts, 'caller', None, None
        view = d['view']
        b = (view['x'][0], view['x'][1], view['y'][0], view['y'][1])
        img2, depth2 = render.raster(centre, f2, cc[f2].mean(1), width, b)
        return render.lift_pixels(pts, depth2, b, width), 'caller', None, None
    say('Reading the face with MediaPipe')
    found, seen = None, None
    for picture_now, depth_now, size_now in ((sharp, sharp_depth, EYE_VIEW), (img, depth, width)):
        if picture_now is None:
            continue
        try:
            found = render.mediapipe_landmarks(picture_now)
        except Exception as e:
            log(f'MediaPipe failed: {e}')
            found = None
        if found is not None:
            if size_now == EYE_VIEW:
                seen = eyes_seen(found, picture_now, depth_now, bounds, size_now)
            return render.lift_pixels(found[MP68], depth_now, bounds, size_now), 'mediapipe', seen, (found, depth_now, bounds, size_now)
    return None, 'heuristic', None, None


def inside_outline(points, outline):
    """Which of `points` fall inside a closed outline, seen from the front (x, y)."""
    x, y = points[:, 0], points[:, 1]
    x0, y0 = outline[:, 0], outline[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    crossings = ((y0[None] > y[:, None]) != (y1[None] > y[:, None])) & (x[:, None] < (x1 - x0)[None] * (y[:, None] - y0[None]) / np.where(y1 == y0, 1e-12, y1 - y0)[None] + x0[None])
    return crossings.sum(1) % 2 == 1


def roundness(lid, centre, radius):
    """How round the ball under these lids is: 1 a sphere, as a real eye; less on a drawn face, whose lids lie nearly flat and would stand off a sphere at the corners. Read off the lids themselves:
    how their depth follows a sphere's around the pupil. Returns it and the depth of the ball's middle."""
    under = np.sqrt(np.maximum(radius ** 2 - ((lid[:, :2] - centre[:2]) ** 2).sum(axis=1), 0))
    spread = under - under.mean()
    slope = float((spread * (lid[:, 2] - lid[:, 2].mean())).sum() / max(float((spread ** 2).sum()), 1e-18))
    flat = float(np.clip(slope, 0.2, 1.0))
    return flat, float((lid[:, 2] - flat * under).mean()), under


def lids_on_ball(lid, centre, radius):
    """The lids laid on the ball they close over, as round as they are themselves: what depth a rim point had beyond that was the head's guess, and a lid that stands off its eye shows the dark behind it."""
    flat, middle, under = roundness(lid, centre, radius)
    out = lid.copy()
    out[:, 2] = middle + flat * under
    return out, flat


def seat_eye(glass, ball, eye, ict_scale, socket, under_skin, most=1.2):
    """The eye where the painted one is, whole, and looking straight ahead as the painted one does whatever the head's tilt. Its pupil takes the painted iris's centre and its iris that iris's size; its sphere goes
    back or forward until it passes through the rim of the lids, as a real eye lies under its lids. Where the rim is not a circle on the ball the white bends to it, and the hidden parts stay under the skin."""
    shell = glass['ict']
    solved = np.linalg.lstsq(np.c_[2 * shell, np.ones(len(shell))], (shell ** 2).sum(1), rcond=None)[0]
    centre = solved[:3]
    scale = float(np.clip(eye['radius'] / (IRIS * ict_scale), 0.85, most))
    # what of the iris the ball's own size could not take, its picture takes: a drawn iris is far bigger than an eye of that size could hold, and a ball that big stands out of the face
    ball['iris_fit'] = float(eye['radius'] / (IRIS * ict_scale * scale))
    size = ict_scale * scale
    radius = float(np.sqrt(solved[3] + (centre ** 2).sum())) * size
    placed = np.array([eye['centre'][0] - (ball['pupil'][0] - centre[0]) * size, eye['centre'][1] - (ball['pupil'][1] - centre[1]) * size, 0.0])
    lid = eye['lid']
    # the ball's front is as round as its lids: a sphere under a real eye's, flatter under a drawn one's
    flat, middle, under = roundness(lid, placed, radius)
    placed[2] = middle - radius * 0.02
    # a rim is not a circle on a ball: its corners run well behind the ball's front. Where the ball would stand proud of the rim, the white curves back to meet it, fading toward the iris
    on_ball = placed[2] + flat * under
    proud = np.maximum(on_ball - lid[:, 2] + radius * 0.02, 0)
    # and a drawn eye is wider and flatter than any ball: toward its corners the ball falls away behind the lids, and there the white comes forward to them
    short = np.maximum(lid[:, 2] - on_ball - radius * 0.03, 0)
    # (its far corner lies further from the pupil than the ball is wide: the white is drawn out sideways until it passes every corner)
    wider = max(float(np.linalg.norm(lid[:, :2] - placed[:2], axis=1).max()) * 1.18 / radius - 1, 0.0)
    rim_tree = cKDTree(lid[:, :2])

    def bend(pos, white=None):
        """white: how much each vertex is the eye's white and not its iris, on the ball before it turns: a turned iris must not be drawn out or forward as the white is."""
        pos = pos.copy()
        front = pos[:, 2] > placed[2]
        pos[front, 2] = placed[2] + (pos[front, 2] - placed[2]) * flat
        if white is None:
            white = smooth(eye['radius'] * 1.02, eye['radius'] * 1.5, np.linalg.norm(pos[:, :2] - placed[:2], axis=1))
        if wider > 0:
            off = pos[:, :2] - placed[:2]
            grow = 1 + wider * smooth(eye['radius'] * 1.5, radius, np.linalg.norm(off, axis=1)) * front * white
            pos[:, :2] = placed[:2] + off * grow[:, None]
        reach, nearest = rim_tree.query(pos[:, :2])
        hidden = ~inside_outline(pos, lid)
        # (the iris itself keeps its shape: nothing bends inside its edge)
        from_axis = np.linalg.norm(pos[:, :2] - placed[:2], axis=1)
        pull = np.where(hidden, 1.0, (1 - smooth(0.0, radius * 0.4, reach)) * smooth(eye['radius'] * 1.1, eye['radius'] * 1.8, from_axis))
        pos[front, 2] -= (proud[nearest] * pull)[front]
        # (a ramp from the iris's edge, where the ball is a ball, out to the rim, where the white meets the lid; past the rim it stays as far forward and the skin holds it back)
        ramp = np.where(hidden, 1.0, np.clip((from_axis - eye['radius'] * 1.02) / np.maximum(from_axis + reach - eye['radius'] * 1.02, 1e-9), 0, 1) ** 1.5)
        pos[front, 2] += (short[nearest] * ramp * white)[front]
        # what lies past the lids stays under the skin: this face's hollows are not ICT's, and the ball must not show through them
        pos[hidden, 2] -= under_skin(pos[hidden], radius * 0.06)
        # (the white a little further still, and deeper the further past the rim it lies: a cheek that rises in a smile must not meet the edge of a flat eye under it. Not from the rim itself:
        # the ball's faces are large out there, and one corner sunk at the rim would dent the white inside it)
        pos[hidden, 2] -= ((radius * 0.07 * smooth(0.0, radius * 0.1, reach) + np.minimum(np.maximum(reach - radius * 0.12, 0) * 1.5, radius * 0.6)) * white)[hidden]
        return pos

    glass['lid'] = lid
    for item in (glass, ball):
        item['whole'] = (item['ict'] - centre) * size + placed
        own_white = smooth(eye['radius'] * 1.02, eye['radius'] * 1.5, np.linalg.norm(item['whole'][:, :2] - placed[:2], axis=1))
        item['bend'] = lambda pos, own_white=own_white: bend(pos, own_white)
        item['pos'] = item['bend'](item['whole'])
        item['ds'] = {name: value * scale for name, value in item['ds'].items()}
        item['turn'] = (placed, radius)
        item['flat'] = flat
        item['iris'] = float(eye['radius'])
    # the socket's lining goes behind the ball wherever the opening shows it: ICT's eye sat further forward
    lining = socket['pos']
    behind = placed[2] + flat * np.sqrt(np.maximum(radius ** 2 - ((lining[:, :2] - placed[:2]) ** 2).sum(axis=1), 0)) - radius * 0.04
    pushed = inside_outline(lining, lid) & (lining[:, 2] > behind)
    lining[pushed, 2] = behind[pushed]
    log(f"  eye seated: scale {scale:.3f}, radius {radius:.5f}, {int(pushed.sum())} of the lining behind it; as round as {flat:.2f} of a sphere, the white drawn out by {wider * 100:.0f} %, forward by up to {float(short.max()):.5f}; "
        f"rim reaches {float(np.linalg.norm(lid[:, :2] - placed[:2], axis=1).max()):.5f} from the pupil, the ball {float(np.linalg.norm(ball['pos'][:, :2] - placed[:2], axis=1).max()):.5f}")


def parse_color(text):
    text = str(text).lstrip('#')
    return [int(text[i:i + 2], 16) for i in (0, 2, 4)]


def eye_texture(color, white=(190, 184, 176), size=1024, lid_shadow=0.45):
    """An eyeball seen from the front: pupil, iris fibres in the given colour, a dark limbal ring, the white in its measured colour going warm toward the corners, and the upper lid's shadow, which stays close enough through the eye's small turns."""
    from PIL import Image
    v, u = np.mgrid[0:size, 0:size]
    dx, dy = (u + 0.5) / size * 2 - 1, (v + 0.5) / size * 2 - 1
    rho = np.hypot(dx, dy) * EYE_MAP
    angle = np.arctan2(dy, dx)
    rng = np.random.default_rng(7)
    fibres = sum(rng.normal() * np.sin(angle * n + rng.uniform(0, 6.28)) for n in rng.integers(24, 220, 48)) / 7
    near_pupil = np.clip(1 - (rho - PUPIL) / (IRIS - PUPIL), 0, 1)
    base = np.asarray(color, float) / 255
    light = base * (1.0 + 0.45 * near_pupil[..., None] * 0.6 + 0.16 * fibres[..., None] * (rho[..., None] < IRIS))
    iris = np.clip(light, 0, 1)
    limbal = smooth(IRIS * 0.84, IRIS * 1.0, rho)
    iris = iris * (1 - 0.65 * limbal[..., None])
    sclera = np.asarray(white, float) / 255 * (1 - 0.1 * smooth(0.9, 1.5, rho))[..., None] + np.array([0.05, 0.0, -0.02]) * smooth(0.9, 1.5, rho)[..., None]
    edge = smooth(IRIS * 0.97, IRIS * 1.07, rho)[..., None]
    out = iris * (1 - edge) + sclera * edge
    pupil = smooth(PUPIL * 0.92, PUPIL * 1.08, rho)[..., None]
    out = out * pupil + np.array([0.012, 0.012, 0.014]) * (1 - pupil)
    out = out * (1 - lid_shadow * smooth(0.05, 0.6, -dy * EYE_MAP))[..., None]
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))


def lash_card(size=(1024, 128), color=(26, 20, 18)):
    """Lashes on a clear card, roots along the top: tapered, curved hairs in small clumps, each with its own length and lean, on a dark line where they leave the lid."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(11)
    width, height = size[0] * 2, size[1] * 2
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    clumps = 56
    for clump in range(clumps):
        middle = (clump + rng.uniform(0.1, 0.9)) / clumps * width
        lean = rng.uniform(-0.12, 0.12)
        for _ in range(int(rng.integers(3, 6))):
            start = middle + rng.normal(0, width / clumps * 0.35)
            length = rng.uniform(0.55, 1.0) * height
            bend = lean + rng.normal(0, 0.03)
            along = np.linspace(0, 1, 9)
            xs = start + bend * length * along ** 1.6
            ys = length * along
            half = rng.uniform(3.0, 4.8) * (1 - along) ** 0.8 + 0.25
            draw.polygon(list(zip(xs - half, ys)) + list(zip((xs + half)[::-1], ys[::-1])), fill=255)
    draw.rectangle((0, 0, width, int(height * 0.05)), fill=210)
    out = Image.new('RGBA', size, tuple(color) + (0,))
    out.putalpha(mask.resize(size, Image.LANCZOS))
    return out


def lash_part(rims, at, dt, moves, xc):
    """Lash cards along each eye's rims: they rise and fall with the lid they grow from, in every shape. ICT's kit comes without lashes, and without them no painted lid line holds up close."""
    # the arc's share of the eye's width as lash length, then how each row leaves the rim: (forward, outward), of that length
    kinds = ((0.24, (0.62, 0.20), (0.86, 0.52), 1.0, 1.0), (0.09, (0.62, 0.20), (0.86, 0.42), -1.0, 0.55))
    columns = 24
    rows_pos, rows_uv, rows_face, deltas, base = [], [], [], {name: [] for name in ictmod.ARKIT}, 0
    for loop in rims:
        points = at[loop]
        span = float(np.ptp(points[:, 0]))
        middle = points.mean(axis=0)
        arcs = wrap.rim_arcs(points)
        for arc, (share, mid, tip, side, card) in zip(arcs, kinds):
            ordered = loop[arc]
            where = wrap.fractions(at[ordered])
            place = np.linspace(0, 1, columns + 1)
            root = np.stack([np.interp(place, where, at[ordered][:, axis]) for axis in range(3)], 1)
            inner_first = abs(at[ordered[0], 0] - xc) < abs(at[ordered[-1], 0] - xc)
            outward = place if inner_first else 1 - place
            taper = smooth(0.0, 0.16, outward) * (0.7 + 0.3 * smooth(0.25, 0.8, outward)) * (1 - 0.55 * smooth(0.92, 1.0, outward))
            if side < 0:
                taper = taper * smooth(0.15, 0.4, outward)
            radial = (root - middle) * np.array([1.0, 1.0, 0.0])
            radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
            away = radial * 0.5 + np.array([0.0, side, 0.0])
            away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
            ahead = np.array([0.0, 0.0, 1.0])
            length = (share * span * taper)[:, None]
            tucked = root - ahead * span * 0.01
            rows_pos += [tucked, root + length * (mid[0] * ahead + mid[1] * away), root + length * (tip[0] * ahead + tip[1] * away)]
            rows_uv += [np.c_[place * card, np.full(columns + 1, row)] for row in (0.0, 0.6, 1.0)]
            for name in deltas:
                moved = dt[name][ordered] * moves[ordered][:, None]
                sampled = np.stack([np.interp(place, where, moved[:, axis]) for axis in range(3)], 1)
                deltas[name] += [sampled, sampled, sampled]
            step = columns + 1
            for row in range(2):
                for column in range(columns):
                    one, two = base + row * step + column, base + (row + 1) * step + column
                    rows_face += [[one, two, one + 1], [one + 1, two, two + 1]]
            base += 3 * step
    pos = np.vstack(rows_pos)
    return dict(name='lashes', f=np.array(rows_face, np.int64), pos=pos, ds={name: np.vstack(value) for name, value in deltas.items()}, color=[0.1, 0.08, 0.07], lower=np.zeros(len(pos), bool),
                uv=np.vstack(rows_uv), lash=True)


def nonmanifold(f):
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c > 2).sum())


# ---------------------------------------------------------------- the tool

def face(a):
    t0 = time.time()
    say('Reading the mesh')
    doc = Doc(f"{IN}/{a.get('mesh', 'mesh.glb')}")
    hero = load_hero(doc)
    g = doc.g
    attrs, f0 = hero['attrs'], hero['faces']
    m3 = hero['m'][:3, :3]
    minv = np.linalg.inv(m3)
    p0 = attrs['POSITION'].astype(np.float64)
    pw = p0 @ m3.T + hero['m'][:3, 3]
    marks = body.measure(np.c_[pw[:, 0], -pw[:, 2], pw[:, 1]], f0)
    neck_y, top, xc = marks['neck_base'], marks['top'], marks['center_x']
    hh = top - neck_y
    mask0 = pw[:, 1] > neck_y
    head_vid, head_f = submesh(f0, mask0)
    if len(head_f) < 500:
        return result({'ok': False, 'error': 'No head found: the mesh has to stand with its head up (+Y) and face +Z.'})
    log(f'head: {len(head_vid)} vertices, {len(head_f)} triangles, neck at y={neck_y:.4f}, top {top:.4f}')

    say('Finding landmarks')
    lm, source, seen, view = landmarks(doc, hero, pw, head_vid, head_f, neck_y, top, xc, a, hh)
    seen = seen or {}
    # ---- the portrait leads: its features say where this face's are, the head only how deep they lie
    lead, drawn_eyes = None, {}
    portrait_image = portrait_marks = None
    portrait_path = f'{IN}/portrait.png'
    if os.path.exists(portrait_path):
        from PIL import Image
        portrait_image = np.asarray(Image.open(portrait_path).convert('RGB'))
        portrait_marks = render.mediapipe_landmarks(portrait_image)
    if view is not None and portrait_marks is not None and len(portrait_marks) >= 478 and a.get('portraitLeads', True) is not False:
        found, view_depth, view_bounds, view_width = view
        view_h, view_w = view_depth.shape
        view_scale = view_width / (view_bounds[1] - view_bounds[0])
        view_xy = np.c_[view_bounds[0] + found[:, 0] * view_w / view_scale, view_bounds[3] - found[:, 1] * view_h / view_scale]
        candidate = likeness.Lead(portrait_marks, portrait_image.shape, found, view_xy)
        log(f'  portrait against the head: {candidate.error / max(candidate.face_width, 1e-9) * 100:.2f} % of the face\'s width off on the nose, lips and eye corners')
        if candidate.error < 0.035 * candidate.face_width:
            lead = candidate
            picture_size = np.array([portrait_image.shape[1], portrait_image.shape[0]], float)

            def on_head(pixels):
                """Portrait pixels onto the head: its plane through the fit, its depth from the view MediaPipe read."""
                xy = lead.to_head(pixels)
                uv = np.c_[(xy[:, 0] - view_bounds[0]) * view_scale / view_w, (view_bounds[3] - xy[:, 1]) * view_scale / view_h]
                return render.lift_pixels(uv, view_depth, view_bounds, view_width)
            led = on_head(portrait_marks[MP68] * picture_size)
            if np.isfinite(led).all(axis=1).sum() >= 40:
                lm, source = led, 'portrait'
                colours = eyes_seen(portrait_marks, portrait_image, np.ones(portrait_image.shape[:2]), (0, portrait_image.shape[1], 0, portrait_image.shape[0]), portrait_image.shape[1])
                led_seen = {}
                for name in LIDS:
                    # (her right eye is on the picture's left, and its outer corner with it)
                    eye = likeness.drawn_eye(portrait_image, portrait_marks[LIDS[name]] * picture_size, portrait_marks[IRISES[name]] * picture_size, outer='left' if name == 'eyeR' else 'right')
                    lid, centre = on_head(eye['rim']), on_head(eye['centre'][None])[0]
                    if not np.isfinite(lid).all() or not np.isfinite(centre).all():
                        log(f'  {name}: the drawn lids are off the head')
                        continue
                    # (what is drawn over the lid, and where the brow begins: a blink carries the one down and stretches the skin up to the other)
                    eye.update(likeness.drawn_over(portrait_image, eye['rim'], portrait_marks[BROWS[name]] * picture_size))
                    drawn_eyes[name] = eye
                    led_seen[name] = dict(lid=closed_curve(lid), centre=centre, radius=eye['radius'] * lead.scale,
                                          iris=colours.get(name, {}).get('iris'), white=colours.get(name, {}).get('white'))
                    log(f"  {name}: drawn {'as read' if eye['read'] else 'as MediaPipe has it (' + str(eye.get('why')) + ')'}, iris radius {eye['radius'] * lead.scale:.5f}")
                if len(led_seen) == 2:
                    seen = led_seen
                else:
                    lead, drawn_eyes = None, {}
            else:
                lead = None
        else:
            log('  the portrait does not lie on this head; the head\'s own paint leads')
    skin_bounds = (xc - 0.6 * hh, xc + 0.6 * hh, neck_y, top + 0.02 * hh)
    skin_width = 1536
    skin_scale = skin_width / (skin_bounds[1] - skin_bounds[0])
    bad = ~np.isfinite(lm).all(1) if lm is not None else None
    if lm is not None and (~bad).sum() < 40:
        lm, source = None, 'heuristic'

    say('Loading ICT-FaceKit')
    k = ictmod.Ict()
    shapes = k.load_shapes()
    nface = ictmod.VERT['face'][1]
    v0 = k.v0[:nface]
    ftri = k.face_tris

    # ---- shelves a generator built for drawn lashes and brows are evened out of what the face is fitted to
    head_points = pw[head_vid]
    melted = 0.0
    if len(seen) == 2 and a.get('melt', True) is not False:
        head_points, melted = likeness.melt(head_points, head_f, [(seen[name]['centre'], float(np.ptp(seen[name]['lid'][:, 0]))) for name in seen], hh, hh * 1e-7)
        if melted:
            log(f'  shelves around the eyes evened out: the furthest point moved {melted / hh * 100:.2f} % of the head\'s height')
    # the evened head is the head from here on: what of it stays around the new face must not keep half a shelf
    evened = np.zeros(len(pw), bool)
    evened[head_vid] = np.linalg.norm(head_points - pw[head_vid], axis=1) > hh * 1e-6
    pw = pw.copy()
    pw[head_vid] = head_points
    hp = head_points / hh
    fit_faces = head_f
    if 'TEXCOORD_0' in attrs and lm is not None:
        anchors = lm[np.array([2, 4, 12, 14, 27, 30, 31, 35])]
        anchors = anchors[np.isfinite(anchors).all(axis=1)]
        if len(anchors) >= 3:
            chart = wrap.skin_uv_chart(pw[head_vid], head_f, attrs['TEXCOORD_0'][head_vid], anchors, hh * 1e-7)
            fit_faces = head_f[chart]
            log(f'  fitting to outer skin chart: {len(fit_faces)} triangles')
    target = fit.Surface(hp, fit_faces)
    lm_idx = lm_pts = None
    sim = None
    if lm is not None:
        ok = ~bad & (k.landmarks < nface)
        s = fit.umeyama(k.v0[k.landmarks[ok]], lm[ok] / hh)
        res = np.linalg.norm(fit.apply(s, k.v0[k.landmarks[ok]]) - lm[ok] / hh, axis=1)
        log(f'landmarks against the ICT layout: rms {np.sqrt((res ** 2).mean()):.4f} head heights')
        if np.sqrt((res ** 2).mean()) < 0.12:
            sim, lm_idx, lm_pts = s, k.landmarks[ok], lm[ok] / hh
        else:
            log('landmarks disagree with the ICT layout; ignoring them')
            source = 'heuristic'
    if sim is None:
        c = hp[(np.abs(hp[:, 0] - xc / hh) < 0.1) & (hp[:, 1] > neck_y / hh + 0.3) & (hp[:, 1] < neck_y / hh + 0.6)]
        nose = c[c[:, 2].argmax()] if len(c) else hp[hp[:, 2].argmax()]
        nose_ict = k.v0[:nface][k.v0[:nface, 2].argmax()]
        scale = (top / hh - 0.12 - nose[1]) / (k.v0[:nface, 1].max() - nose_ict[1])
        sim = (scale, np.eye(3), nose - scale * nose_ict)
    say('Fitting the head', 0, 100)
    sim = fit.rigid_icp(v0[k.fitting], target, sim)
    # the person's normals must face the same way as ICT's
    x = fit.apply(sim, v0)
    d, pt, nrm = target.query(x[k.fitting])
    vn = fit.vertex_normals(x, ftri)[k.fitting]
    if float(((vn * nrm).sum(1))[d < np.median(d) * 2].mean()) < 0:
        target.n = -target.n
    schedule = [(100, 10), (50, 5), (20, 2), (10, 1), (5, 0.5), (2, 0), (1, 0), (0.5, 0)]
    progress = {'n': 0}

    def reg_say(alpha, rms):
        progress['n'] += 1
        say('Fitting the head', min(progress['n'] * 100 // len(schedule), 99), 100)
        log(f'  stiffness {alpha}: rms {rms:.5f} head heights')

    rn, rms = fit.nricp(x, ftri, k.fitting, target, lm_idx, lm_pts, schedule, reg_say, stop=0.006)
    if rms > 0.03:
        return result({'ok': False, 'error': f'The head did not register (rms {rms * 100:.1f} % of head height). Check the head is upright, facing +Z, and has a face.'})
    r = rn * hh
    log(f'registered: rms {rms * hh * 1000:.2f} mm, landmarks from {source}')

    # ---- ICT's rims: its outline, its mouth, its two eyes. The lids go where they are painted, and every vertex onto the person's surface
    loops = fit.boundary_loops(ftri)
    sizes = sorted(loops, key=lambda L: -np.ptp(r[L], axis=0).max())
    if len(sizes) < 4:
        raise RuntimeError(f'ICT face has {len(sizes)} boundary loops, expected an outline, a mouth and two eyes.')
    inner = sorted(sizes[1:4], key=lambda L: -np.ptp(r[L][:, 0]))
    inner = sorted(inner, key=lambda L: r[L][:, 1].mean())
    mouth, eyes = inner[0], sorted(inner[1:], key=lambda L: r[L][:, 0].mean())
    eye_rims = {'eyeR': np.asarray(eyes[0]), 'eyeL': np.asarray(eyes[1])}
    if fit_faces is not head_f:
        for name in seen:
            original_lid = seen[name]['lid']
            seen[name]['lid'] = wrap.outer_lid_depth(original_lid, head_points, fit_faces)
            log(f"  {name}: outer skin lid depth lift median {np.median(seen[name]['lid'][:, 2] - original_lid[:, 2]):.6f}")
    # each lid lies on its eye: the ball it will close over is known from the iris already (ICT's ball at this face's scale, as much bigger as its iris is)
    shell = k.v0[np.arange(*ictmod.VERT['scleraL'])]
    solved = np.linalg.lstsq(np.c_[2 * shell, np.ones(len(shell))], (shell ** 2).sum(1), rcond=None)[0]
    ball_cm = float(np.sqrt(solved[3] + (solved[:3] ** 2).sum()))
    cm_now = float(fit.umeyama(v0[k.fitting], r[k.fitting])[0])
    eye_most = float(a.get('eyeScaleMost', 1.35 if lead is not None else 1.2))
    for name in seen:
        ball_radius = ball_cm * cm_now * float(np.clip(seen[name]['radius'] / (IRIS * cm_now), 0.85, eye_most))
        seen[name]['lid'], how_round = lids_on_ball(seen[name]['lid'], seen[name]['centre'], ball_radius)
        log(f'  {name}: its lids lie on a ball {how_round:.2f} as round as a sphere')
    r = wrap.settle_lids(r, [(eye_rims[name], seen[name]['lid']) for name in seen])
    rim_vertices = np.concatenate([eye_rims['eyeR'], eye_rims['eyeL'], np.asarray(mouth), np.asarray(sizes[0])])
    r = wrap.relax(r, ftri, [r[eye_rims[name]].mean(axis=0) for name in eye_rims], [np.ptp(r[eye_rims[name]][:, 0]) for name in eye_rims], rim_vertices)
    r = wrap.seal_lips(r, ftri, np.asarray(mouth))
    lip_crossings = wrap.projected_crossings(r[np.asarray(mouth), :2])
    r, folded = wrap.unfold(r, ftri, rim_vertices)
    log(f'  {folded} faces were folded over themselves, in the nostrils above all')
    # the new skin seen from the front: what belongs inside the head is kept behind it
    skin_depth = render.raster(r, ftri, np.tile(SKIN, (len(ftri), 1)), skin_width, skin_bounds)[1]

    def under_skin(pos, margin):
        """How far each point stands in front of the skin less a margin; 0 where it is behind it or off the head."""
        x = np.clip(((pos[:, 0] - skin_bounds[0]) * skin_scale).astype(int), 0, skin_depth.shape[1] - 1)
        y = np.clip(((skin_bounds[3] - pos[:, 1]) * skin_scale).astype(int), 0, skin_depth.shape[0] - 1)
        skin = skin_depth[y, x]
        return np.where(skin > -1e8, np.maximum(pos[:, 2] - (skin - margin), 0), 0)

    # ---- deformation transfer onto the registered head
    names = [n for n in ictmod.ARKIT if n in shapes]
    sim2 = fit.umeyama(v0[k.fitting], r[k.fitting])
    delta = np.stack([shapes[n][:nface].astype(np.float64) for n in names])
    has_mouth_corrective = 'jawOpen' in names and 'mouthClose' in names
    if has_mouth_corrective:
        delta = np.concatenate([delta, (shapes['jawOpen'][:nface] + shapes['mouthClose'][:nface])[None]], axis=0)
    anchors = sim2[0] * delta @ sim2[1].T
    pin = np.abs(delta).max((0, 2)) < 1e-5
    say('Transferring the 51 shapes', 0, 100)
    d_all = fit.deformation_transfer(v0, delta, r, ftri, anchors, pin)
    dt = {n: d_all[i] for i, n in enumerate(names)}
    if has_mouth_corrective:
        dt['mouthClose'] = d_all[-1] - dt['jawOpen']
    dt['tongueOut'] = 0.3 * dt['jawOpen']

    # (how far ICT's own blink reaches into the skin around each eye: the skin that may move when this face's lids close)
    blink_reach = {shape: np.linalg.norm(dt[shape], axis=1) for shape in ('eyeBlinkRight', 'eyeBlinkLeft')}
    # ---- the face itself goes in
    say('Sewing the face in')
    # Indexed glTF vertices split at UV and normal seams. Classify the graft on
    # the physical head while retaining the original face corners for sampling.
    render_head_vid, render_head_f = head_vid, head_f
    representative, head_f = wrap.weld_connectivity(pw[head_vid], head_f, hh * 1e-7)
    head_vid = head_vid[representative]
    head_normals = fit.vertex_normals(pw[head_vid], head_f)
    # (the evened head: where a shelf stood, the face no longer lies on it, and the nearest point of a shelf is anywhere)
    sewn = wrap.graft(head_points[representative], head_f, head_normals, r, v0, ftri, hh, sim2[0])
    log(f"  sewn in: {len(sewn['patch'])} of ICT's faces for {int(sewn['removed'].sum())} of the mesh's, a rim of {sewn['rim']} to one of {sewn['inner']}, holes {sewn['holes']}")
    in_head = np.nonzero(mask0[f0].all(axis=1))[0]
    ids = sewn['ids']
    # the band's own vertices come after ICT's, and take no part in any shape
    r = sewn['r']
    dt = {name: np.vstack([value, np.zeros((len(r) - len(value), 3))]) for name, value in dt.items()}
    base_count = len(pw)
    new_of = np.full(len(r), -1, np.int64)
    new_of[ids] = base_count + np.arange(len(ids))
    stitched = np.array([[int(head_vid[index]) if kind == 0 else int(new_of[index]) for kind, index in corner] for corner in sewn['stitch']], np.int64)
    closed = head_vid[np.array(sewn['small'], np.int64)] if sewn['small'] else np.zeros((0, 3), np.int64)
    before = nonmanifold(f0)
    f_cur = np.vstack([np.delete(f0, in_head[sewn['removed']], axis=0), new_of[sewn['patch']], stitched, closed])
    vn_all = np.vstack([pw, sewn['at'][ids]])
    # a vertex of the person keeps its index; one of ICT's is -1 - its place in ids
    src_all = np.r_[np.arange(base_count), -1 - np.arange(len(ids))]
    used = np.unique(f_cur)
    remap_v = np.full(len(vn_all), -1, np.int64)
    remap_v[used] = np.arange(len(used))
    f_cur = remap_v[f_cur]
    vn_all, src_all = vn_all[used], src_all[used]
    after = nonmanifold(f_cur)
    nv = len(vn_all)
    if after > before:
        log(f'  warning: {after - before} non-manifold edges came with the sewing')
    appearance_seen = seen
    if portrait_image is not None:
        if portrait_marks is not None and len(portrait_marks) >= 478:
            ph, pw_image = portrait_image.shape[:2]
            # The depth only satisfies the color sampler's lifting interface;
            # portrait points never participate in geometric registration.
            appearance_seen = eyes_seen(portrait_marks, portrait_image, np.ones((ph, pw_image)),
                                       (0, pw_image, 0, ph), pw_image)
            log('  eye appearance sampled from the supplied portrait')
        else:
            log('  no eye landmarks in supplied portrait; using head appearance')
    irises = [appearance_seen[name]['iris'] for name in appearance_seen if appearance_seen[name]['iris']]
    whites = [appearance_seen[name]['white'] for name in appearance_seen if appearance_seen[name]['white']]
    # the map's blur lifts a painted iris with the skin around it
    iris_color = parse_color(a.get('irisColor')) if a.get('irisColor') else [int(c * 0.88) for c in np.mean(irises, axis=0)] if irises else [70, 45, 28]
    # the white as painted is half in shadow and full of the lids' colour: a white's lightness, and a quarter of that hue
    neutral = np.array([170.0, 164.0, 157.0])
    measured = np.mean(whites, axis=0) if whites else neutral
    white_color = [int(np.clip(c, 120, 225)) for c in measured * neutral.mean() / max(measured.mean(), 1) * 0.25 + neutral * 0.75]
    if lead is not None:
        # a drawn white is as light as it was drawn
        white_color = [int(np.clip(c, 150, 242)) for c in measured * 0.45 + np.array([228.0, 224.0, 220.0]) * 0.55]
    log(f'  iris colour {iris_color}, white {white_color}')

    # ---- the shapes on those vertices, fading to nothing at the stitch
    hmask = vn_all[:, 1] > neck_y
    hv = remap_v[new_of[ids]]
    lift = {name: dt[name][ids] * sewn['moves'][ids][:, None] for name in ictmod.ARKIT}
    jaw_names = ('jawOpen', 'jawForward', 'jawLeft', 'jawRight', 'mouthClose', 'tongueOut')
    jaw_fields = np.stack([dt[name][:nface] for name in jaw_names])
    kept = np.flatnonzero((src_all >= 0) & (vn_all[:, 1] < r[np.asarray(mouth), 1].mean() + hh * .20) &
                          (vn_all[:, 1] > neck_y - hh * .20))
    grown = ids >= nface
    queries = np.vstack([vn_all[kept], sewn['at'][ids]])
    extension = extend_jaw(r[:nface], jaw_fields, queries, float(r[np.asarray(mouth), 1].mean()), neck_y, hh)
    jaw_kept = {}
    for index, name in enumerate(jaw_names):
        jaw_kept[name] = extension[index, :len(kept)]
        weight = sewn['moves'][ids, None]
        lift[name] = dt[name][ids] * weight + extension[index, len(kept):] * (1 - weight)
    jaw_dense = np.zeros((len(jaw_names), nv, 3))
    for index, name in enumerate(jaw_names):
        jaw_dense[index, hv] = lift[name]
        jaw_dense[index, kept] = jaw_kept[name]
    free = np.zeros(nv, bool)
    free[kept] = True
    free[hv] = sewn['moves'][ids] < .85
    jaw_dense = relax_jaw(vn_all, f_cur, jaw_dense, free, hh * 1e-7)
    for index, name in enumerate(jaw_names):
        lift[name] = jaw_dense[index, hv]
        jaw_kept[name] = jaw_dense[index, kept]
    jaw_extension_metrics = {name: {'retainedVertices': int((np.linalg.norm(jaw_kept[name], axis=1) > 1e-9).sum()),
                                    'maxDisplacement': float(np.linalg.norm(jaw_kept[name], axis=1).max()) if len(kept) else 0.0}
                             for name in jaw_names}
    biggest = max(float(np.linalg.norm(value, axis=1).max()) for value in lift.values())
    # the sheet's coarse picture must not weld lip to lip or lid to lid
    side_all = np.zeros(nv, np.int8)
    for loop in (np.asarray(mouth), eye_rims['eyeR'], eye_rims['eyeL']):
        middle = r[loop].mean(axis=0)
        close = np.linalg.norm(vn_all - middle, axis=1) < np.ptp(r[loop][:, 0])
        side_all[close] = np.where(vn_all[close, 1] >= middle[1], 1, -1)

    # ---- the interior: mouth socket, eyes, teeth, gums, tongue
    say('Fitting eyes, teeth and tongue')
    face_tree = cKDTree(v0)
    resid = r[:len(v0)] - fit.apply(sim2, v0)
    joints = None
    if hero['skinned'] and 'JOINTS_0' in attrs:
        j, wt = attrs['JOINTS_0'].astype(np.int64), attrs['WEIGHTS_0'].astype(np.float64)
        top_v = np.where(pw[:, 1] > top - 0.4 * hh)[0]
        tot = np.zeros(int(j.max()) + 1)
        for c in range(4):
            np.add.at(tot, j[top_v, c], wt[top_v, c])
        head_j = int(tot.argmax())
        jaw_j = head_j
        skin = g.skins[g.nodes[hero['node']].skin]
        for pos, node in enumerate(skin.joints):
            if 'jaw' in (g.nodes[node].name or '').lower():
                jaw_j = pos
        joints = (head_j, jaw_j)
        log(f'head joint {head_j}, jaw joint {jaw_j}')

    jaw_open = k.delta['jawOpen']
    tongue_dir = None
    parts = []

    def part(name, ranges, face_range, color, socket=False, eyeball=False):
        vid = np.concatenate([np.arange(a_, b_) for a_, b_ in ranges])
        remap = np.full(len(k.v0), -1, np.int64)
        remap[vid] = np.arange(len(vid))
        fr = k.f[(k.fpoly >= face_range[0]) & (k.fpoly < face_range[1])]
        # ICT's rim quads reach out to the face part: only what lies wholly inside these vertices belongs to this primitive
        fr = fr[(remap[fr] >= 0).all(1)]
        pos_ict = k.v0[vid]
        # an eye is rigid: the wrap moves it whole, or its iris crumples
        pos = fit.apply(sim2, pos_ict) + idw(face_tree, resid, pos_ict.mean(axis=0, keepdims=True) if eyeball else pos_ict, 8)
        if name == 'teeth':
            # Keep each dental arch rigid while seating it against the fitted face.
            lower_arch = np.linalg.norm(jaw_open[vid], axis=1) > 1.0
            rigid = fit.apply(sim2, pos_ict)
            for arch in (lower_arch, ~lower_arch):
                if arch.any():
                    rigid[arch] += (pos[arch] - rigid[arch]).mean(axis=0)
            pos = rigid
        ds = {}
        near_d = face_tree.query(pos_ict)[0]
        b = np.exp(-(near_d / 0.6) ** 2)[:, None] if socket else None
        for n_ in ictmod.ARKIT:
            if n_ in k.delta:
                base = sim2[0] * k.delta[n_][vid].astype(np.float64) @ sim2[1].T
                if socket:
                    base = (1 - b) * base + b * idw(face_tree, dt[n_], pos_ict, 4)
                ds[n_] = base
            else:
                ds[n_] = np.zeros((len(vid), 3))
        lower = np.linalg.norm(jaw_open[vid], axis=1) > 1.0
        parts.append(dict(name=name, vid=vid, f=remap[fr], pos=pos, ds=ds, color=color, lower=lower, ict=pos_ict, eyeball=eyeball))
        return parts[-1]

    V, F = ictmod.VERT, ictmod.FACE
    part('face_interior', [V['mouth']], F['mouth'], [0.45, 0.12, 0.12], socket=True)
    # the eyes' lining shows at their inner corners: pink flesh, not a mouth's red
    sockets = part('eye_socket', [V['eyeL'], V['eyeR']], (F['eyeL'][0], F['eyeR'][1]), [0.62, 0.38, 0.35], socket=True)
    teeth = part('teeth', [V['teeth']], F['teeth'], [0.92, 0.9, 0.82])
    gums = part('gums_tongue', [V['gums']], F['gums'], [0.75, 0.28, 0.3])
    # ICT's eye is two shells: the outer one, with the bulge of the cornea, is clear; the inner one carries the sclera and the iris
    scl_l = part('cornea_left', [V['scleraL']], F['scleraL'], [1.0, 1.0, 1.0], eyeball=True)
    iris_l = part('eye_left', [V['irisL']], F['irisL'], [0.92, 0.9, 0.87], eyeball=True)
    scl_r = part('cornea_right', [V['scleraR']], F['scleraR'], [1.0, 1.0, 1.0], eyeball=True)
    iris_r = part('eye_right', [V['irisR']], F['irisR'], [0.92, 0.9, 0.87], eyeball=True)
    for glass, ball in ((scl_l, iris_l), (scl_r, iris_r)):
        glass['cornea'] = True
        shell = glass['ict']
        solved = np.linalg.lstsq(np.c_[2 * shell, np.ones(len(shell))], (shell ** 2).sum(1), rcond=None)[0]
        ball['center'] = solved[:3]
        own = np.linalg.lstsq(np.c_[2 * ball['ict'], np.ones(len(ball['ict']))], (ball['ict'] ** 2).sum(1), rcond=None)[0]
        ball['pupil'] = own[:3]
        off = (ball['ict'] - own[:3])[:, :2] / EYE_MAP
        ball['uv'] = np.clip(off * np.array([0.5, -0.5]) + 0.5, 0, 1)
        eye = seen.get('eyeL' if glass['pos'][:, 0].mean() > xc else 'eyeR')
        if eye:
            seat_eye(glass, ball, eye, sim2[0], sockets, under_skin, most=eye_most)
    # this face's lips are not ICT's: the socket's walls stay behind the skin, and the teeth and gums go back behind the lips as a whole
    for interior in (parts[0], sockets):
        interior['pos'][:, 2] -= under_skin(interior['pos'], 0.002 * hh)
    excess = max(float(under_skin(item['pos'], 0.012 * hh).max()) for item in (teeth, gums))
    if excess > 0:
        for item in (teeth, gums):
            item['pos'][:, 2] -= excess
        log(f'  teeth and gums went back by {excess:.5f}')
    # the shared jaw movement of tongueOut, and the tongue itself (no tongue file in ICT: a rule on the gums-and-tongue mesh)
    for p_ in parts:
        p_['ds']['tongueOut'] = 0.3 * p_['ds']['jawOpen']
    q = gums['ict']
    low = gums['lower']
    ytop = np.percentile(q[low & (np.abs(q[:, 0]) < 1.0), 1], 95)
    tongue = low & (np.abs(q[:, 0]) < 2.2) & (q[:, 1] > ytop - 1.4)
    z0, z1 = q[tongue, 2].min(), q[tongue, 2].max()
    # The tongue and lower gum share a mesh. Fade the procedural extension
    # near the lower dental arch and at the spatial selection boundaries.
    lower_teeth = teeth['ict'][teeth['lower']]
    if len(lower_teeth) == 0:
        raise RuntimeError('Cannot separate tongue motion without a lower dental arch')
    tooth_distance = cKDTree(lower_teeth).query(q)[0]
    lateral = 1 - smooth(1.8, 2.2, np.abs(q[:, 0]))
    vertical = smooth(ytop - 1.4, ytop - .8, q[:, 1])
    jaw_weight = smooth(.5, 1.5, np.linalg.norm(jaw_open[gums['vid']], axis=1))
    arch_clearance = smooth(.15, .5, tooth_distance)
    wz = np.clip((q[:, 2] - (z0 + 0.15 * (z1 - z0))) / max(0.85 * (z1 - z0), 1e-6), 0, 1) ** 1.5
    wz *= lateral * vertical * jaw_weight * arch_clearance
    push = np.stack([np.zeros(len(q)), -0.12 * (z1 - z0) * wz, 0.45 * (z1 - z0) * wz], 1)
    gums['ds']['tongueOut'] = gums['ds']['tongueOut'] + sim2[0] * push @ sim2[1].T
    # eyes look: the balls turn about their centres (ICT's look shapes only move the lids)
    for balls, center_src in (((scl_l, iris_l), scl_l), ((scl_r, iris_r), scl_r)):
        c, reach = center_src.get('turn', (center_src['pos'].mean(0), None))
        left = c[0] > xc
        side = 'Left' if left else 'Right'
        inward = -1.0 if left else 1.0
        # how far an eye may look: as far as LOOK turns it, but never so far that its iris is lost under a lid. A drawn eye's ball is far bigger than its opening, and a turn that only tilts a real
        # eye carries a drawn iris clean out of sight: it goes as far as the white beside it reaches, and half its own width under the lid after that
        rim, iris = center_src.get('lid'), center_src.get('iris')
        turns = {'Up': LOOK, 'Down': LOOK, 'In': LOOK, 'Out': LOOK}
        if rim is not None and iris and reach:
            room = {'Up': float(rim[:, 1].max() - c[1]), 'Down': float(c[1] - rim[:, 1].min()),
                    'In': float(c[0] - rim[:, 0].min()) if left else float(rim[:, 0].max() - c[0]), 'Out': float(rim[:, 0].max() - c[0]) if left else float(c[0] - rim[:, 0].min())}
            for dirn in turns:
                most = max(room[dirn] - iris, 0.0) + 0.5 * iris
                turns[dirn] = min(LOOK, float(np.degrees(np.arcsin(np.clip(most / reach, 0.0, 1.0)))))
            log(f"  eye{side} looks up {turns['Up']:.1f}, down {turns['Down']:.1f}, in {turns['In']:.1f}, out {turns['Out']:.1f} degrees")
        for dirn, rotm in (('Up', rot('x', -turns['Up'])), ('Down', rot('x', turns['Down'])), ('In', rot('y', inward * turns['In'])), ('Out', rot('y', -inward * turns['Out']))):
            for ball in balls:
                # a turned iris goes under the lids at their corners as the white does: it must not ride over them
                turned = ball['bend']((ball['whole'] - c) @ rotm.T + c) - ball['pos'] if 'bend' in ball else (ball['pos'] - c) @ rotm.T + c - ball['pos']
                # the seated ball's rim rests under the skin and stays there; the iris and the white around it turn
                if reach is not None:
                    rim = center_src.get('lid')
                    if rim is not None:
                        # how far past the lids' rim a vertex lies, before the turn and after it: a drawn eye opens nearly as wide as its ball, and what shows in the opening must turn whole
                        rim_tree = cKDTree(rim[:, :2])
                        past = [np.where(inside_outline(where, rim), 0.0, rim_tree.query(where[:, :2])[0]) for where in (ball['pos'], ball['pos'] + turned)]
                        turned = turned * (1 - smooth(0.1 * reach, 0.35 * reach, np.minimum(*past)))[:, None]
                    else:
                        turned = turned * (1 - smooth(0.7 * reach, 1.0 * reach, np.linalg.norm((ball['pos'] - c)[:, :2], axis=1)))[:, None]
                ball['ds'][f'eyeLook{dirn}{side}'] = turned
    # ---- a blink of this face's own. ICT's lids close ICT's eye: carried over they stop short on a tall eye and cross on a narrow one, and no scale mends both. The rims of this eye say where its lids
    # meet; its drawing says what comes down with them and where the brow holds the skin
    for name, shape in (('eyeR', 'eyeBlinkRight'), ('eyeL', 'eyeBlinkLeft')):
        loop = eye_rims[name]
        where = sewn['at']
        if not np.isin(loop, ids).all():
            continue
        middle = where[loop].mean(axis=0)
        gap = float(np.ptp(where[loop, 1]))
        eye = drawn_eyes.get(name) if lead is not None else None
        riding = None
        if eye is not None and eye.get('brow', 0) > 0:
            # as it is drawn: the lash line, the lashes over it and a crease lie on the lid above its rim, and a closing lid would stretch them over the whole eye. They come down with the rim as one
            # piece, and the plain skin between them and the brow does the stretching; the brow stays
            brow = float(eye['brow']) * lead.scale
            band = min(max(float(eye.get('over', 0.0)), float(eye.get('lash', 0.0))) * 1.1 * lead.scale, 0.6 * brow)
            upper, _ = wrap.rim_arcs(where[loop])
            edge = loop[np.asarray(upper)]
            away = cKDTree(where[edge, :2]).query(where[:nface, :2])[0]
            # (over the upper rim as it runs from corner to corner: what lies under it, however near, is the lower lid's)
            above = where[:nface, 1] >= np.interp(where[:nface, 0], np.maximum.accumulate(where[edge, 0]), where[edge, 1]) - 0.02 * gap
            riding = np.flatnonzero((away <= band) & above & ~np.isin(np.arange(nface), loop))
            off = cKDTree(where[loop, :2]).query(where[:, :2])[0]
            held = np.where(where[:, 1] > middle[1], off > 0.85 * brow, off > 0.6 * gap) | (sewn['moves'] < 0.05)
        else:
            # no drawing to go by: the skin ICT's own blink moves is the skin that follows
            reach_of = np.r_[blink_reach[shape], np.zeros(len(where) - len(blink_reach[shape]))]
            held = (reach_of < 0.05 * reach_of.max()) | (sewn['moves'] < 0.05) | (np.linalg.norm((where - middle)[:, :2], axis=1) > 1.6 * np.ptp(where[loop, 0]))
        held[nface:] = True
        closes = wrap.closing(where, sewn['patch'], loop, held, riding)
        if a.get('debug'):
            np.savez(f'{OUT}/blink_sets_{name}.npz', held=held, riding=riding if riding is not None else np.zeros(0, np.int64), reach=np.zeros(1))
        dt[shape] = closes / np.maximum(sewn['moves'], 0.05)[:, None]
        lift[shape] = dt[shape][ids] * sewn['moves'][ids][:, None]
        log(f"  {shape}: the lids close a gap of {gap:.5f}; {int((np.linalg.norm(closes, axis=1) > 1e-9).sum())} vertices follow" + (f", {len(riding)} of them with what is drawn on the lid (up to {band:.5f} over its rim, the brow at {brow:.5f})" if riding is not None else ''))
    # a closing lid stays in front of the eye: of the ball all the way down, for a morph runs straight and a ball is round, and of the clear cornea at the end
    for glass, shape in ((scl_l, 'eyeBlinkLeft'), (scl_r, 'eyeBlinkRight')):
        if 'turn' not in glass:
            continue
        c, reach = glass['turn']
        how_flat = glass.get('flat', 1.0)
        start = sewn['at'][ids]
        moved = dt[shape][ids] * sewn['moves'][ids][:, None]
        needs = np.zeros(len(ids))
        for weight in (0.25, 0.5, 0.75, 1.0):
            there = start + moved * weight
            off_axis = np.linalg.norm(there[:, :2] - c[:2], axis=1)
            if weight < 1:
                front = c[2] + how_flat * np.sqrt(np.maximum((reach * 0.9) ** 2 - off_axis ** 2, 0)) + reach * 0.02
            else:
                front = c[2] + how_flat * np.sqrt(np.maximum(reach ** 2 - off_axis ** 2, 0)) + reach * (0.02 + 0.06 * (1 - smooth(0.0, reach * 0.6, off_axis)))
            # past the rim the ball has gone under the skin already
            needs = np.maximum(needs, np.where(inside_outline(there, glass['lid']), (front - there[:, 2]) / weight, 0.0))
        # spread over the moving lid so that no step shows
        field = np.zeros(len(r))
        field[ids] = needs
        held = field.copy()
        for _ in range(8):
            total, count = np.zeros(len(r)), np.zeros(len(r))
            for one, two in ((0, 1), (1, 2), (2, 0)):
                np.add.at(total, sewn['patch'][:, one], field[sewn['patch'][:, two]])
                np.add.at(count, sewn['patch'][:, one], 1)
            field = np.maximum(held, total / np.maximum(count, 1))
        needs = np.minimum(field[ids], reach * 0.25) * smooth(0.0, reach * 0.06, np.linalg.norm(moved, axis=1))
        dt[shape][ids, 2] += needs / np.maximum(sewn['moves'][ids], 1e-3)
        lift[shape] = dt[shape][ids] * sewn['moves'][ids][:, None]
        log(f'  {shape}: the lid comes forward by up to {needs.max():.5f} to pass the ball')
    if a.get('debug'):
        np.savez(f'{OUT}/blink_debug.npz', at=sewn['at'], ids=ids, patch=sewn['patch'], moves=sewn['moves'], rim_right=eye_rims['eyeR'], rim_left=eye_rims['eyeL'],
                 blink_right=lift['eyeBlinkRight'], blink_left=lift['eyeBlinkLeft'], nface=nface)
    # Measure the actual grafted and weighted rims. A negative blink ratio
    # indicates lid overlap; unavailable rims do not produce a score.
    def rim_gap(loop, shape):
        upper, lower = wrap.rim_arcs(sewn['at'][loop])
        over = loop[upper[len(upper) // 3:2 * len(upper) // 3 + 1]]
        under = loop[lower[len(lower) // 3:2 * len(lower) // 3 + 1]]
        if not np.isin(np.r_[over, under], ids).all():
            return None
        neutral = sewn['at']
        posed = neutral.copy()
        posed[ids] += lift[shape]
        gap = lambda points: float(points[over, 1].mean() - points[under, 1].mean())
        return gap(neutral), gap(posed)

    blink_gaps = {}
    for eye, shape in (('eyeR', 'eyeBlinkRight'), ('eyeL', 'eyeBlinkLeft')):
        gaps = rim_gap(eye_rims[eye], shape)
        blink_gaps[shape] = round(gaps[1] / gaps[0], 4) if gaps and gaps[0] > 1e-9 else None
    mouth_gaps = rim_gap(np.asarray(mouth), 'jawOpen')
    jaw_opening = round((mouth_gaps[1] - mouth_gaps[0]) / hh, 4) if mouth_gaps else None

    if a.get('lashes', lead is None) is not False:
        parts.append(lash_part([eye_rims['eyeR'], eye_rims['eyeL']], sewn['at'], dt, sewn['moves'], xc))

    # ---- write the glb
    say('Writing the mesh')
    prim = g.meshes[hero['mesh']].primitives[hero['prim']]
    linv = minv.T  # row vectors: world delta -> local delta

    # ICT's vertices read everything from where they landed on the person. Around the eyes and lips the map is read straight from the front, as MediaPipe saw it, so that a rim on the painted lid line reads the
    # painted lid line: the nearest point would crowd a whole lid onto the thin fold of the surface under it
    landed_on = render_head_vid[render_head_f[sewn['tri'][ids]]]
    landed_by = sewn['bary'][ids]
    front_tri, front_by = render.front_lookup(head_points[representative], head_f, r[ids])
    front_on = render_head_vid[render_head_f[front_tri]]
    near_feature = np.zeros(len(ids))
    for loop, inside, fade in ((eye_rims['eyeR'], 1.0, 1.6), (eye_rims['eyeL'], 1.0, 1.6), (np.asarray(mouth), 0.7, 1.1)):
        span = np.ptp(r[loop][:, 0])
        away = np.linalg.norm(((r[ids] - r[loop].mean(axis=0)) * np.array([1.0, 1.4, 0.0])), axis=1)
        near_feature = np.maximum(near_feature, 1 - smooth(inside * span, fade * span, away))
    near_feature[front_tri < 0] = 0
    own_normals = fit.vertex_normals(sewn['at'], sewn['patch'])[ids]
    even_map = None
    if 'TEXCOORD_0' in attrs:
        read_map = attrs['TEXCOORD_0'].astype(np.float64)
        anchor_ids = np.array([2, 4, 12, 14, 27, 30, 31, 35])
        anchors = lm[anchor_ids] if lm is not None else r[k.landmarks[anchor_ids]]
        anchors = anchors[np.isfinite(anchors).all(axis=1)]
        if len(anchors) < 3:
            raise RuntimeError('Face UV chart needs at least three valid skin landmarks')
        chart_ids = wrap.skin_uv_chart(pw[render_head_vid], render_head_f, read_map[render_head_vid], anchors, hh * 1e-7)
        chart_faces = render_head_f[chart_ids]
        chart_tri, chart_bary, chart_distance = fit.closest_on_mesh(r[ids], head_points, chart_faces)
        chart_on = render_head_vid[chart_faces[chart_tri]]
        read_at = (read_map[chart_on] * chart_bary[..., None]).sum(axis=1)
        log(f'  face UV chart: {len(chart_faces)} triangles, p95 surface distance {np.quantile(chart_distance / hh, .95):.4f} head heights')
        # everywhere a little: faces whose corners all landed on one point of the coarse mesh have no map at all, and a tangent-space normal map turns them black
        even_map = read_at.copy()
        patch_count = len(ids) - sewn['grown']
        even_map[:patch_count] = wrap.smooth_map(read_at[:patch_count], sewn['patch'], ids[:patch_count], [np.asarray(mouth), eye_rims['eyeR'], eye_rims['eyeL']], np.maximum(near_feature, 0.35)[:patch_count])
        even_map[:patch_count] = wrap.interpolate_feature_uv(even_map[:patch_count], ids[:patch_count],
            [np.asarray(mouth), eye_rims['eyeR'], eye_rims['eyeL']], r,
            head_points, read_map[render_head_vid], chart_faces, hh, canonical=v0)
        # the map may be cut anywhere under the new face: every new face goes to one of its islands, and vertices are split where their faces went to different ones
        new_count = len(sewn['patch']) + len(stitched) + len(closed)
        first_patch = len(f_cur) - new_count
        first_stitch = first_patch + len(sewn['patch'])
        # a face the portrait leads gets a map of its own (the person's is cut wherever its unwrap cut it, through an eye or along a lash, and a face laid over those cuts cannot borrow its
        # places from it): then only the stitch around it lies on the person's map
        own_face = lead is not None and bool(a.get('faceMap', 2048))
        first_closed = first_stitch + len(stitched)
        uv_final, f_cur, copy_of, islands_used = wrap.island_uvs(head_points, render_head_vid, render_head_f, read_map, chart_ids, vn_all, src_all, f_cur, first_closed if own_face else first_patch, even_map, hh * 1e-7)
        if len(copy_of):
            vn_all, src_all = np.vstack([vn_all, vn_all[copy_of]]), np.r_[src_all, src_all[copy_of]]
            side_all = np.r_[side_all, side_all[copy_of]]
        if not own_face:
            log(f'  the new face lies on {islands_used} of the map\'s islands; {len(copy_of)} vertices split between them')
        person_place = None
        if own_face:
            patch_final = hv[:patch_count]
            person_place = uv_final[patch_final].copy()
            uv_final[patch_final] = likeness.own_chart(v0, ids[:patch_count])[ids[:patch_count]]
            # the stitch is drawn on the face's map too: its own vertices get a place just past the face's edge, and the rim of the person's surface it is sewn to is split, one copy for the stitch
            block = f_cur[first_stitch:first_closed]
            in_patch = np.zeros(len(vn_all), bool)
            in_patch[patch_final] = True
            beyond = np.unique(block[~in_patch[block]])
            placed = likeness.chart_beyond(vn_all[beyond], vn_all[patch_final], uv_final[patch_final])
            person_side = src_all[beyond] >= 0
            uv_final[beyond[~person_side]] = placed[~person_side]
            shared = beyond[person_side]
            if len(shared):
                twin = np.full(len(vn_all), -1, np.int64)
                twin[shared] = len(vn_all) + np.arange(len(shared))
                f_cur[first_stitch:first_closed] = np.where(twin[block] >= 0, twin[block], block)
                uv_final = np.vstack([uv_final, placed[person_side]])
                vn_all, src_all = np.vstack([vn_all, vn_all[shared]]), np.r_[src_all, src_all[shared]]
                side_all = np.r_[side_all, side_all[shared]]
                copy_of = np.r_[copy_of, shared]
            log(f'  the face and its stitch on a map of their own; {len(shared)} vertices of the person\'s rim split for it')
        nv = len(vn_all)
    else:
        uv_final, copy_of, own_face, person_place = None, np.zeros(0, np.int64), False, None

    def attr_rows(key, arr):
        rows = arr[np.maximum(src_all, 0)].copy()
        grafted = src_all < 0
        which = -1 - src_all[grafted]
        if key in ('JOINTS_0', 'WEIGHTS_0'):
            rows[grafted] = arr[landed_on[which, landed_by[which].argmax(axis=1)]]
        else:
            nearest = (arr[landed_on[which]].astype(np.float64) * landed_by[which][..., None]).sum(axis=1)
            straight = (arr[front_on[which]].astype(np.float64) * front_by[which][..., None]).sum(axis=1)
            blend = near_feature[which][:, None]
            if key == 'TEXCOORD_0':
                return uv_final.astype(arr.dtype)
            if key == 'NORMAL':
                # the new face is lit as it lies: what it was laid on had its own relief (the shelf of a drawn brow, a lid's bulge), and a face that keeps those normals is lit as if they were still there.
                # Only its edge takes the head's own, so the stitch shows no step in the light
                local = own_normals[which] @ minv.T
                inside = np.maximum(blend, smooth(0.0, 0.35, sewn['moves'][ids][which])[:, None])
                value = nearest * (1 - inside) + local * inside
                value /= np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)
            else:
                value = nearest * (1 - blend) + straight * blend
            rows[grafted] = value.astype(arr.dtype)
        if key == 'NORMAL' and evened.any():
            # what was evened is lit as it now lies
            moved_now = (src_all >= 0) & evened[np.maximum(src_all, 0)]
            if moved_now.any():
                rows[moved_now] = (fit.vertex_normals(vn_all, f_cur)[moved_now] @ minv.T).astype(arr.dtype)
        if key == 'NORMAL':
            # a degenerate corner from the steps before has no normal, and renders black
            none = np.linalg.norm(rows, axis=1) < 0.5
            if none.any():
                rows[none] = (fit.vertex_normals(vn_all, f_cur)[none] @ minv.T).astype(arr.dtype)
                rows[np.linalg.norm(rows, axis=1) < 0.5] = np.array([0.0, 0.0, 1.0], arr.dtype)
        return rows

    # the painted eyes give way to skin and a lash line, along the rims as the map reads them
    material = g.materials[prim.material] if prim.material is not None else None
    base_texture = material.pbrMetallicRoughness.baseColorTexture if material is not None and material.pbrMetallicRoughness else None
    feature_uv_metrics = {}
    portrait_projection = {'applied': False, 'reason': 'portrait unavailable'}
    if base_texture is not None and 'TEXCOORD_0' in attrs:
        place_of = {int(vertex): at for at, vertex in enumerate(ids.tolist())}
        color_map = render.read_picture(doc, base_texture.index)
        normal_map = render.read_picture(doc, material.normalTexture.index) if material.normalTexture is not None else None
        occlusion_index = material.occlusionTexture.index if material.occlusionTexture is not None else None
        occlusion_map, face_color = None, None
        if lead is not None:
            say('Painting the face from the portrait')
            patch_ids = ids[:patch_count]
            local = np.full(len(r), -1, np.int64)
            local[patch_ids] = np.arange(len(patch_ids))
            try:
                oval = lead.to_head(portrait_marks[likeness.OVAL] * np.array([portrait_image.shape[1], portrait_image.shape[0]], float))
                around = [(seen[name]['centre'], float(np.ptp(seen[name]['lid'][:, 0]))) for name in seen]
                occlusion_map = render.read_picture(doc, occlusion_index) if occlusion_index is not None else None
                # the whole face, not ICT's part of it alone: the forehead over the brows and the cheeks beside it are still the person's own faces, and wear the same portrait
                uv_all = attr_rows('TEXCOORD_0', attrs['TEXCOORD_0']).astype(np.float64)
                middle_of = vn_all[f_cur].mean(axis=1)
                reach = 0.15 * lead.face_width
                near_face = ((middle_of[:, 0] > oval[:, 0].min() - reach) & (middle_of[:, 0] < oval[:, 0].max() + reach) & (middle_of[:, 1] > oval[:, 1].min() - reach) & (middle_of[:, 1] < oval[:, 1].max() + reach)
                             & (middle_of[:, 2] > float(np.median(sewn['at'][patch_ids, 2])) - 0.6 * lead.face_width))
                rebuilt = np.arange(len(f_cur)) >= len(f_cur) - (len(sewn['patch']) + len(stitched) + len(closed))
                rebuilt |= ((src_all >= 0) & evened[np.maximum(src_all, 0)])[f_cur].any(axis=1)
                rims = [(seen[name]['lid'][:, :2], float(drawn_eyes[name].get('lash', 0.0)) * lead.scale) for name in seen]
                tone, projected = None, None
                if own_face:
                    face_size = int(a.get('faceMap', 2048))
                    patch_rows = np.zeros(len(f_cur), bool)
                    patch_rows[first_patch:first_closed] = True
                    canvas, _ = likeness.own_map(face_size, vn_all, uv_all, f_cur[patch_rows], color_map, read_map, head_points, render_head_vid, render_head_f)
                    face_color, _, _, projected, tone, owned = likeness.paint(canvas, None, None, vn_all, uv_all, f_cur[patch_rows], np.ones(int(patch_rows.sum()), bool),
                                                                              portrait_image, lead, oval, around, relief=0.0, rims=rims)
                    face_color = likeness.spread(face_color, owned)
                    near_face &= ~patch_rows
                    projected = {**projected, 'ownMap': face_size}
                try:
                    # what of the face is still the person's own surface (the forehead over the brows, the cheeks beside the new face, the stitch) wears the same portrait in the same tone
                    color_map, normal_map, occlusion_map, rest, _, _ = likeness.paint(color_map, normal_map, occlusion_map, vn_all, uv_all, f_cur[near_face], rebuilt[near_face],
                                                                                      portrait_image, lead, oval, around, relief=0.0 if melted else 1.0, rims=rims, tone=tone)
                    projected = projected or rest
                except ValueError:
                    if projected is None:
                        raise
                portrait_projection = {'applied': True, 'led': True, **projected}
                log(f'  portrait painted: {projected}')
            except ValueError as error:
                occlusion_map, face_color = None, None
                portrait_projection = {'applied': False, 'reason': str(error)}
                log(f'  portrait painting unavailable: {error}')
        elif portrait_image is not None and portrait_marks is not None and len(portrait_marks) >= 478:
            from appearance.portrait import project_portrait
            patch_ids = ids[:patch_count]
            local = np.full(len(r), -1, np.int64)
            local[patch_ids] = np.arange(len(patch_ids))
            matched = [(index, int(vertex)) for index, vertex in enumerate(k.landmarks)
                       if vertex < len(local) and local[vertex] >= 0]
            try:
                if len(matched) < 3:
                    raise ValueError('Too few portrait landmarks remain on the facial patch')
                src = np.array([sewn['at'][vertex, :2] for _, vertex in matched])
                dst = np.array([portrait_marks[MP68[index]] for index, _ in matched])
                color_map, projected = project_portrait(color_map, portrait_image, sewn['at'][patch_ids],
                    even_map[:patch_count], local[sewn['patch']], src, dst)
                portrait_projection = {'applied': True, **projected}
                log(f'  portrait projection: {projected}')
            except ValueError as error:
                portrait_projection = {'applied': False, 'reason': str(error)}
                log(f'  portrait projection unavailable: {error}')
        size = np.array([color_map.shape[1], color_map.shape[0]], float)
        rims_uv = []
        for name in () if own_face and face_color is not None else eye_rims:
            loop = eye_rims[name]
            if not all(int(vertex) in place_of for vertex in loop.tolist()):
                log(f'  {name}: its rim is not all in the patch; its painted eye stays')
                continue
            at = np.array([place_of[int(vertex)] for vertex in loop.tolist()])
            uv_of_rim = even_map[at] * size
            span = float(np.ptp(uv_of_rim, axis=0).max())
            jumps = np.linalg.norm(np.diff(np.vstack([uv_of_rim, uv_of_rim[:1]]), axis=0), axis=1)
            feature_uv_metrics[name] = {'spanPixels': round(span, 2), 'maxEdgePixels': round(float(jumps.max()), 2),
                                        'cropBoundPixels': round(min(span * 2.2, max(size)), 2)}
            upper, lower = wrap.rim_arcs(r[loop])
            rims_uv.append((uv_of_rim[upper], uv_of_rim[lower]))
        if rims_uv:
            say('Repainting the lids')
            try:
                color_map, normal_map = wrap.repaint_lids(color_map, normal_map, rims_uv, drawn=lead is not None)
            except ValueError as error:
                if lead is None:
                    raise
                # (the portrait painted the lids already: a map cut through an eye only leaves the old relief around it)
                log(f'  lids not repainted: {error}')
            render.write_picture(doc, base_texture.index, color_map)
            if normal_map is not None:
                render.write_picture(doc, material.normalTexture.index, normal_map)
        elif portrait_projection.get('applied'):
            render.write_picture(doc, base_texture.index, color_map)
            if lead is not None and normal_map is not None:
                render.write_picture(doc, material.normalTexture.index, normal_map)
        if own_face and face_color is not None:
            for name in eye_rims:
                at = np.array([place_of[int(vertex)] for vertex in eye_rims[name].tolist() if int(vertex) in place_of])
                if len(at) >= 3:
                    rim_px = uv_final[hv[at]] * face_color.shape[0]
                    jumps = np.linalg.norm(np.diff(np.vstack([rim_px, rim_px[:1]]), axis=0), axis=1)
                    span = float(np.ptp(rim_px, axis=0).max())
                    feature_uv_metrics[name] = {'spanPixels': round(span, 2), 'maxEdgePixels': round(float(jumps.max()), 2), 'cropBoundPixels': round(min(span * 2.2, face_color.shape[0]), 2)}
        if occlusion_map is not None:
            render.write_picture(doc, occlusion_index, occlusion_map)

    new_attrs = Attributes()
    base_normals = None
    for key, arr in attrs.items():
        rows = attr_rows(key, arr)
        if key == 'POSITION':
            # the lid margins moved: the file takes the mesh as it is now
            rows = ((vn_all - hero['m'][:3, 3]) @ minv.T).astype(arr.dtype)
        if key == 'NORMAL':
            base_normals = rows.astype(np.float64)
        setattr(new_attrs, key, doc.add(rows, 34962, minmax=(key == 'POSITION'), normalized=hero['flags'][key]))
    prim.attributes = new_attrs
    if base_normals is not None:
        # a new face that came out turned the wrong way (a sliver in the stitch) is lit from behind and shows as a dark nick: it is turned to face as its corners do
        corners = vn_all[f_cur]
        outward = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        meant = (base_normals @ m3.T)[f_cur].sum(axis=1)
        turned = ((outward * meant).sum(axis=1) < 0) & (np.arange(len(f_cur)) >= len(f_cur) - (len(sewn['patch']) + len(stitched) + len(closed)))
        if turned.any():
            f_cur[turned] = f_cur[turned][:, [0, 2, 1]]
            log(f'  {int(turned.sum())} new faces were turned to face outward')
    face_on_own_map = own_face and base_texture is not None and 'TEXCOORD_0' in attrs and face_color is not None
    if not face_on_own_map and own_face:
        raise RuntimeError('The face was given a map of its own and nothing was painted on it.')
    prim.indices = doc.add((np.vstack([f_cur[:first_patch], f_cur[first_closed:]]) if face_on_own_map else f_cur).ravel().astype(np.uint32), 34963)
    prim.targets = []
    prim.extras = {'targetNames': list(ictmod.ARKIT)}
    all_maxdisp = biggest
    neutral_local = (vn_all - hero['m'][:3, 3]) @ minv.T
    for name in ictmod.ARKIT:
        loc = (lift[name] @ linv).astype(np.float32)
        indices = hv
        if name in jaw_kept:
            indices = np.r_[hv, kept]
            loc = np.vstack([loc, (jaw_kept[name] @ linv).astype(np.float32)])
        if len(copy_of):
            row_of = {int(vertex): row for row, vertex in enumerate(indices.tolist())}
            twins = [(nv - len(copy_of) + at, row_of[int(vertex)]) for at, vertex in enumerate(copy_of.tolist()) if int(vertex) in row_of]
            if twins:
                indices = np.r_[indices, np.array([twin for twin, _ in twins], np.int64)]
                loc = np.vstack([loc, loc[np.array([row for _, row in twins], np.int64)]])
        nz = np.abs(loc).max(1) > 1e-9
        if nz.any():
            order = np.argsort(indices[nz])
            acc = doc.add_sparse(nv, indices[nz][order], loc[nz][order])
        else:
            acc = doc.add_zero(nv)
        target = {'POSITION': acc}
        if base_normals is not None and nz.any():
            posed = neutral_local.copy()
            posed[indices] += loc
            dn = normal_deltas(neutral_local, posed, f_cur, base_normals).astype(np.float32)
            changed = np.flatnonzero(np.abs(dn).max(axis=1) > 1e-9)
            if len(changed):
                target['NORMAL'] = doc.add_sparse(nv, changed, dn[changed])
        prim.targets.append(target)
    mesh = g.meshes[hero['mesh']]
    for other in mesh.primitives:
        if other is prim:
            continue
        zero = doc.add_zero(g.accessors[other.attributes.POSITION].count)
        other.targets = [{'POSITION': zero} for _ in ictmod.ARKIT]
        other.extras = {'targetNames': list(ictmod.ARKIT)}
    if face_on_own_map:
        # the face: the same vertices, its own faces, its own map. No relief map (the face is its own shape), the skin as rough as the person's is around it
        packed = io.BytesIO()
        from PIL import Image as PilImage
        PilImage.fromarray(face_color).save(packed, format='PNG')
        g.images = g.images or []
        g.textures = g.textures or []
        g.images.append(GltfImage(bufferView=doc.view(packed.getvalue()), mimeType='image/png', name='face'))
        g.textures.append(Texture(source=len(g.images) - 1, sampler=g.textures[base_texture.index].sampler))
        rough = float(material.pbrMetallicRoughness.roughnessFactor if material.pbrMetallicRoughness.roughnessFactor is not None else 1.0)
        rough_texture = material.pbrMetallicRoughness.metallicRoughnessTexture
        if rough_texture is not None and person_place is not None:
            rough_map = render.read_picture(doc, rough_texture.index)
            at_px = np.clip((person_place * [rough_map.shape[1], rough_map.shape[0]]).astype(int), 0, [rough_map.shape[1] - 1, rough_map.shape[0] - 1])
            rough *= float(np.median(rough_map[at_px[:, 1], at_px[:, 0], 1])) / 255
        g.materials.append(Material(name='face', pbrMetallicRoughness=PbrMetallicRoughness(baseColorTexture=TextureInfo(index=len(g.textures) - 1), metallicFactor=0.0, roughnessFactor=round(float(np.clip(rough, 0.2, 1.0)), 3)),
                                    doubleSided=bool(material.doubleSided)))
        # (its own records of the same accessors: the file is compacted through each primitive's own)
        import copy
        mesh.primitives.append(Primitive(attributes=copy.copy(prim.attributes), indices=doc.add(f_cur[first_patch:first_closed].ravel().astype(np.uint32), 34963), material=len(g.materials) - 1, mode=4,
                                         targets=[dict(target) for target in prim.targets], extras={'targetNames': list(ictmod.ARKIT), 'name': 'face'}))
    new_parts = []
    picture = eye_texture(iris_color, white_color, lid_shadow=0.22 if lead is not None else 0.45)
    g.images = g.images or []
    g.textures = g.textures or []

    def keep_picture(image, name):
        packed = io.BytesIO()
        image.save(packed, format='PNG')
        g.images.append(GltfImage(bufferView=doc.view(packed.getvalue()), mimeType='image/png', name=name))
        g.textures.append(Texture(source=len(g.images) - 1, sampler=0 if g.samplers else None))
        return len(g.textures) - 1
    eye_texture_index = keep_picture(picture, 'eye')
    eye_pictures = {}
    if lead is not None:
        # each eye its own drawn iris, at the size its ball could not take
        for name, (ball, part_name) in {'eyeL': (iris_l, 'eye_left'), 'eyeR': (iris_r, 'eye_right')}.items():
            if name in drawn_eyes and 'iris_fit' in ball:
                eye_pictures[part_name] = keep_picture(likeness.eye_picture(picture, portrait_image, drawn_eyes[name], IRIS / EYE_MAP / 2 * ball['iris_fit']), part_name)
    packed = io.BytesIO()
    lash_card().save(packed, format='PNG')
    g.images.append(GltfImage(bufferView=doc.view(packed.getvalue()), mimeType='image/png', name='lashes'))
    g.textures.append(Texture(source=len(g.images) - 1, sampler=0 if g.samplers else None))
    lash_texture_index = len(g.textures) - 1
    for p_ in parts:
        pos_local = (p_['pos'] - hero['m'][:3, 3]) @ minv.T
        nvp = len(p_['pos'])
        nrm = fit.vertex_normals(pos_local, p_['f'])
        if p_.get('eyeball'):
            # ICT's iris dish folds over itself: lit as the smooth wet ball it is under the cornea
            from_centre = p_['pos'] - (p_['turn'][0] if 'turn' in p_ else p_['pos'].mean(axis=0))
            nrm = from_centre @ minv.T
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        elif p_.get('lash'):
            nrm = np.tile(np.array([0.0, 0.25, 0.97]) @ minv.T, (nvp, 1))
        at = Attributes(POSITION=doc.add(pos_local.astype(np.float32), 34962, minmax=True), NORMAL=doc.add(nrm.astype(np.float32), 34962))
        if joints is not None:
            jj = np.where(p_['lower'], joints[1], joints[0]).astype(np.uint16)
            jarr = np.zeros((nvp, 4), np.uint16)
            jarr[:, 0] = jj
            warr = np.zeros((nvp, 4), np.float32)
            warr[:, 0] = 1
            at.JOINTS_0 = doc.add(jarr, 34962)
            at.WEIGHTS_0 = doc.add(warr, 34962)
        if p_['name'] in ('face_interior', 'teeth', 'gums_tongue'):
            # a mouth is a cave: it darkens going back from the lips, as no engine's ambient light knows by itself
            shade = 0.1 + 0.85 * (1 - smooth(0.02 * hh, 0.22 * hh, r[np.asarray(mouth), 2].mean() - p_['pos'][:, 2]))
            at.COLOR_0 = doc.add(np.c_[shade, shade, shade].astype(np.float32), 34962)
        if p_.get('cornea'):
            g.materials.append(Material(name=p_['name'], alphaMode='BLEND', pbrMetallicRoughness=PbrMetallicRoughness(baseColorFactor=[0.0, 0.0, 0.0, 0.08], metallicFactor=0.0, roughnessFactor=0.05), doubleSided=False))
        elif p_.get('lash'):
            at.TEXCOORD_0 = doc.add(p_['uv'].astype(np.float32), 34962)
            g.materials.append(Material(name=p_['name'], alphaMode='BLEND', pbrMetallicRoughness=PbrMetallicRoughness(baseColorTexture=TextureInfo(index=lash_texture_index), metallicFactor=0.0, roughnessFactor=0.6), doubleSided=True))
        elif 'uv' in p_:
            at.TEXCOORD_0 = doc.add(p_['uv'].astype(np.float32), 34962)
            # wet: the lights show on it in any engine, as they would not through a nearly clear cornea
            g.materials.append(Material(name=p_['name'], pbrMetallicRoughness=PbrMetallicRoughness(baseColorTexture=TextureInfo(index=eye_pictures.get(p_['name'], eye_texture_index)), metallicFactor=0.0, roughnessFactor=0.2), doubleSided=True))
        else:
            g.materials.append(Material(name=p_['name'], pbrMetallicRoughness=PbrMetallicRoughness(baseColorFactor=list(p_['color']) + [1.0], metallicFactor=0.0, roughnessFactor=0.45), doubleSided=True))
        zero = doc.add_zero(nvp)
        targets = []
        for name in ictmod.ARKIT:
            dd = (p_['ds'][name] @ linv).astype(np.float32)
            nz = np.abs(dd).max(1) > 1e-9
            if nz.any():
                target = {'POSITION': doc.add_sparse(nvp, np.where(nz)[0], dd[nz])}
                if not p_.get('eyeball') and not p_.get('cornea') and not p_.get('lash'):
                    dn = normal_deltas(pos_local, pos_local + dd, p_['f'], nrm).astype(np.float32)
                    changed = np.flatnonzero(np.abs(dn).max(axis=1) > 1e-9)
                    if len(changed):
                        target['NORMAL'] = doc.add_sparse(nvp, changed, dn[changed])
                targets.append(target)
                all_maxdisp = max(all_maxdisp, float(np.linalg.norm(p_['ds'][name], axis=1).max()))
            else:
                targets.append({'POSITION': zero})
        mesh.primitives.append(Primitive(attributes=at, indices=doc.add(p_['f'].ravel().astype(np.uint32), 34963), material=len(g.materials) - 1, mode=4,
                                         targets=targets, extras={'targetNames': list(ictmod.ARKIT), 'name': p_['name']}))
    mesh.weights = [0.0] * 52
    mesh.extras = {'targetNames': list(ictmod.ARKIT)}
    doc.save(f'{OUT}/mesh.glb')

    def face_metrics():
        return {'shapes': 52, 'headVertices': int(len(hv)), 'maxDisplacement': round(all_maxdisp, 5),
                'seconds': round(time.time() - t0, 1), 'registrationRms': round(rms, 5), 'landmarks': source,
                'faceVertices': int(len(ids)), 'nonManifoldEdges': int(after), 'swappedSides': len(k.swapped),
                'blinkGapRatio': blink_gaps, 'jawOpeningHeadHeight': jaw_opening, 'eyeUv': feature_uv_metrics,
                'neutralLipProjectedCrossings': lip_crossings, 'portraitProjection': portrait_projection, 'portraitLeads': lead is not None, 'eyesAsDrawn': {name: bool(eye['read']) for name, eye in drawn_eyes.items()}, 'shelvesEvened': round(float(melted / hh), 5),
                'jawExtension': jaw_extension_metrics}

    if a.get('renderEvidence') is False:
        return result({'files': {'mesh': 'mesh.glb'}, 'metrics': face_metrics()})

    # ---- the contact sheet
    say('Drawing the contact sheet', 0, 53)
    head_all = np.where(hmask)[0]
    pos_h = vn_all[head_all]
    remap = np.full(nv, -1, np.int64)
    remap[head_all] = np.arange(len(head_all))
    fh = remap[f_cur]
    fh = fh[(fh >= 0).all(1)]
    inv, centre, f2, cnt = render.cluster(pos_h, fh, hh / 180, keys=side_all[head_all])
    skin_col = np.tile(SKIN, (len(f2), 1))
    bounds = (xc - 0.56 * hh, xc + 0.56 * hh, top - 1.12 * hh, top + 0.0 * hh)
    interior = []
    drawn_eye = np.asarray(picture)
    for p_ in parts:
        if p_.get('cornea') or p_.get('lash'):
            continue
        if 'uv' in p_:
            mid = p_['uv'][p_['f']].mean(1)
            look = drawn_eye[np.clip((mid[:, 1] * drawn_eye.shape[0]).astype(int), 0, drawn_eye.shape[0] - 1), np.clip((mid[:, 0] * drawn_eye.shape[1]).astype(int), 0, drawn_eye.shape[1] - 1)].astype(float)
        else:
            look = np.tile(np.array(p_['color']) * 255, (len(p_['f']), 1))
        interior.append((p_, p_['pos'], p_['f'], look))
    tiles = []
    detail_tiles = {}
    detail_shapes = {'neutral', 'jawOpen', 'mouthClose', 'eyeBlinkLeft', 'eyeBlinkRight', 'tongueOut', 'jawOpen+mouthClose'}
    preview_names = ('neutral',) + ictmod.ARKIT + ('jawOpen+mouthClose',)
    for index, name in enumerate(preview_names):
        active = name.split('+') if name != 'neutral' else []
        cp = centre.copy()
        full = pos_h
        if active:
            dense = np.zeros((nv, 3))
            dense[hv] = sum(lift[shape] for shape in active)
            for shape in active:
                if shape in jaw_kept:
                    dense[kept] += jaw_kept[shape]
            dh = dense[head_all]
            cp = centre + np.stack([np.bincount(inv, dh[:, c], minlength=len(cnt)) / cnt for c in range(3)], 1)
            full = pos_h + dh
        pos_l, face_l, col_l = [cp], [f2], [skin_col]
        base = len(cp)
        for p_, pp, ff, cc in interior:
            pos_l.append(pp + sum((p_['ds'][shape] for shape in active), start=np.zeros_like(pp)))
            face_l.append(ff + base)
            col_l.append(cc)
            base += len(pp)
        positions, faces, colors = np.vstack(pos_l), np.vstack(face_l), np.vstack(col_l)
        img, _ = render.raster(positions, faces, colors, 256, bounds)
        tiles.append((name, img))
        if name in detail_shapes:
            # Closeups retain the full surface: clustering can create false
            # triangles across open mouths and eye sockets.
            detail_positions = [full]
            detail_faces = [fh]
            detail_colors = [np.tile(SKIN, (len(fh), 1))]
            offset = len(full)
            for p_, pp, ff, cc in interior:
                detail_positions.append(pp + sum((p_['ds'][shape] for shape in active), start=np.zeros_like(pp)))
                detail_faces.append(ff + offset)
                detail_colors.append(cc)
                offset += len(pp)
            full_positions = np.vstack(detail_positions)
            full_faces, full_colors = np.vstack(detail_faces), np.vstack(detail_colors)
            center = np.array([xc, 0, (pos_h[:, 2].min() + pos_h[:, 2].max()) / 2])
            for angle in (-60, 0, 60):
                theta = np.deg2rad(angle)
                c, sn = np.cos(theta), np.sin(theta)
                rotation = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
                rotated = (full_positions - center) @ rotation.T + center
                detail, _ = render.raster(rotated, full_faces, full_colors, 512, bounds)
                detail_tiles.setdefault(name, []).append((f'{name} {angle:+d}', detail))
        say('Drawing the contact sheet', index + 1, len(preview_names))
    render.sheet(tiles, f'{OUT}/shapes.jpg')
    detail_groups = {'faceDetailJaw': ('neutral', 'jawOpen'), 'faceDetailEyes': ('eyeBlinkLeft', 'eyeBlinkRight'),
                     'faceDetailMouth': ('mouthClose', 'jawOpen+mouthClose', 'tongueOut')}
    detail_files = {}
    for role, names in detail_groups.items():
        filename = f'{role}.jpg'
        render.sheet([tile for name in names for tile in detail_tiles[name]], f'{OUT}/{filename}', size=512, cols=3)
        detail_files[role] = filename
    result({'files': {'mesh': 'mesh.glb', 'shapes': 'shapes.jpg', **detail_files}, 'metrics': face_metrics()})


def videoface(a):
    """MediaPipe's blendshape scores from a video of a face (the research's second way to drive the ARKit shapes): one curve per shape at the video's rate, in the form a spoken line's face takes."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    video = cv2.VideoCapture(f"{IN}/{a.get('video', 'video.mp4')}")
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    options = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=os.environ['FACE_LANDMARKER']), running_mode=vision.RunningMode.VIDEO, num_faces=1,
                                           output_face_blendshapes=True, min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    names, frames, missed = None, [], 0
    with vision.FaceLandmarker.create_from_options(options) as detector:
        index = 0
        while True:
            ok, picture = video.read()
            if not ok:
                break
            found = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)), int(index * 1000 / fps))
            if found.face_blendshapes:
                scores = [item for item in found.face_blendshapes[0] if item.category_name != '_neutral']
                names = names or [item.category_name for item in scores]
                frames.append([round(float(item.score), 5) for item in scores])
            else:
                # no face this frame: it holds the last one
                missed += 1
                frames.append(frames[-1] if frames else None)
            index += 1
            if index % 30 == 0:
                say('Reading the face', index, total)
    if not names:
        return result({'ok': False, 'error': 'No face was found in the video.'})
    first = next(row for row in frames if row)
    frames = [row or first for row in frames]
    with open(f'{OUT}/curves.json', 'w') as file:
        json.dump({'fps': fps, 'names': names, 'frames': frames}, file, separators=(',', ':'))
    result({'files': {'curves': 'curves.json'}, 'metrics': {'frames': len(frames), 'fps': fps, 'framesWithoutAFace': missed}})


if __name__ == '__main__':
    main({'face': face, 'videoface': videoface, 'portraitcrop': portrait.portraitcrop, 'portraitalign': portrait.portraitalign, 'headmarks': portrait.headmarks, 'handcrop': portrait.handcrop, 'handalign': portrait.handalign, 'footcrop': foot.footcrop, 'footalign': foot.footalign, 'hand-landmarks': hand_landmarks.hand_landmarks, 'faceseen': portrait.faceseen, 'heal-eyes': portrait.heal_eyes})
