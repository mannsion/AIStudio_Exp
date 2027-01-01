"""A small numpy z-buffer rasteriser (no GL, no GPU): the front view MediaPipe reads, and the contact sheet of the 52 shapes."""
import io
import os

import numpy as np

MODEL = os.environ.get('FACE_LANDMARKER', '/opt/mediapipe/face_landmarker.task')
LIGHT = np.array([0.3, 0.5, 0.8]) / np.linalg.norm([0.3, 0.5, 0.8])


def raster(p, f, colors, width, bounds):
    """Orthographic view down -Z (+X right, +Y up, +Z toward the viewer). bounds = (xmin, xmax, ymin, ymax). Flat-shaded, two-sided.
    Returns an (H, W, 3) uint8 picture and an (H, W) depth (-1e9 where empty)."""
    xmin, xmax, ymin, ymax = bounds
    scale = width / (xmax - xmin)
    height = max(int(round((ymax - ymin) * scale)), 1)
    img = np.full((height, width, 3), 245, np.uint8)
    depth = np.full((height, width), -1e9)
    c = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    shade = 0.3 + 0.7 * np.abs(c @ LIGHT)
    col = np.clip(colors * shade[:, None], 0, 255).astype(np.uint8)
    sx = ((p[:, 0] - xmin) * scale).tolist()
    sy = ((ymax - p[:, 1]) * scale).tolist()
    sz = p[:, 2].tolist()
    for t, (a, b, d) in enumerate(f.tolist()):
        x0, x1, x2 = sx[a], sx[b], sx[d]
        y0, y1, y2 = sy[a], sy[b], sy[d]
        i0, i1 = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, width)
        j0, j1 = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, height)
        if i1 <= i0 or j1 <= j0:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        xs = np.arange(i0, i1) + 0.5
        ys = (np.arange(j0, j1) + 0.5)[:, None]
        l0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / den
        l1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / den
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not m.any():
            continue
        z = l0 * sz[a] + l1 * sz[b] + l2 * sz[d]
        sub = depth[j0:j1, i0:i1]
        m &= z > sub
        sub[m] = z[m]
        img[j0:j1, i0:i1][m] = col[t]
    return img, depth


def front_lookup(p, f, q, width=2048):
    """For each (x, y) of q, the frontmost triangle of (p, f) seen straight down -Z there and the barycentrics in it. Triangle -1 where nothing is there."""
    xmin, xmax, ymin, ymax = p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()
    scale = width / (xmax - xmin)
    height = max(int(round((ymax - ymin) * scale)), 1)
    depth = np.full((height, width), -1e9)
    which = np.full((height, width), -1, np.int64)
    sx = ((p[:, 0] - xmin) * scale).tolist()
    sy = ((ymax - p[:, 1]) * scale).tolist()
    sz = p[:, 2].tolist()
    for t, (a, b, d) in enumerate(f.tolist()):
        x0, x1, x2 = sx[a], sx[b], sx[d]
        y0, y1, y2 = sy[a], sy[b], sy[d]
        i0, i1 = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, width)
        j0, j1 = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, height)
        if i1 <= i0 or j1 <= j0:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        xs = np.arange(i0, i1) + 0.5
        ys = (np.arange(j0, j1) + 0.5)[:, None]
        l0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / den
        l1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / den
        l2 = 1 - l0 - l1
        m = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
        if not m.any():
            continue
        z = l0 * sz[a] + l1 * sz[b] + l2 * sz[d]
        sub = depth[j0:j1, i0:i1]
        m &= z > sub
        sub[m] = z[m]
        which[j0:j1, i0:i1][m] = t
    px = np.clip(((q[:, 0] - xmin) * scale).astype(int), 0, width - 1)
    py = np.clip(((ymax - q[:, 1]) * scale).astype(int), 0, height - 1)
    tri = which[py, px]
    bary = np.zeros((len(q), 3))
    found = tri >= 0
    corners = p[f[tri[found]]][:, :, :2]
    v0, v1 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    v2 = q[found, :2] - corners[:, 0]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    den = np.where(np.abs(den) < 1e-18, 1e-18, den)
    second = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    third = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    bary[found] = np.c_[1 - second - third, second, third]
    return tri, bary


def cluster(p, f, voxel, keys=None):
    """Vertex-clustering decimation. `keys` (n,) splits clusters (the two sides of a cut stay apart). Returns the cluster index of every vertex,
    the cluster centres and the faces."""
    cell = np.floor((p - p.min(0)) / voxel).astype(np.int64)
    span = cell.max(0) + 1
    ids = (cell[:, 0] * span[1] + cell[:, 1]) * span[2] + cell[:, 2]
    if keys is not None:
        ids = ids * 4 + (keys.astype(np.int64) + 1)
    uniq, inv = np.unique(ids, return_inverse=True)
    inv = inv.ravel()
    cnt = np.bincount(inv, minlength=len(uniq)).astype(float)
    centre = np.stack([np.bincount(inv, p[:, k], minlength=len(uniq)) / cnt for k in range(3)], 1)
    f2 = inv[f]
    ok = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    f2 = np.unique(np.sort(f2[ok], 1), axis=0)
    return inv, centre, f2, cnt


def read_picture(doc, texture_index):
    """A texture of the file as an RGB array."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    g = doc.g
    image = g.images[g.textures[texture_index].source]
    start = g.bufferViews[image.bufferView].byteOffset or 0
    raw = bytes(doc.buf[start:start + g.bufferViews[image.bufferView].byteLength])
    return np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))


def write_picture(doc, texture_index, picture):
    """A new picture for a texture of the file."""
    from PIL import Image
    packed = io.BytesIO()
    Image.fromarray(picture).save(packed, format='PNG', compress_level=4)
    g = doc.g
    image = g.images[g.textures[texture_index].source]
    image.bufferView = doc.view(packed.getvalue())
    image.mimeType = 'image/png'


def texture_image(doc, prim):
    """The primitive's base-colour picture as an array; None when there is none."""
    try:
        return read_picture(doc, doc.g.materials[prim.material].pbrMetallicRoughness.baseColorTexture.index)
    except Exception:
        return None


def texture_colors(doc, prim, uv):
    """Per-vertex base colour of the primitive from its material's base-colour texture; None when there is none."""
    im = texture_image(doc, prim)
    if im is None:
        return None
    h, w = im.shape[:2]
    x = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(int)
    y = np.clip((uv[:, 1] % 1.0) * h, 0, h - 1).astype(int)
    return im[y, x].astype(float)


def textured(p, f, uv, picture, width, bounds):
    """raster's view, unshaded, with the texture read at every pixel: the face as the texture step painted it, which is what MediaPipe reads and where the eyes' colours are measured."""
    xmin, xmax, ymin, ymax = bounds
    scale = width / (xmax - xmin)
    height = max(int(round((ymax - ymin) * scale)), 1)
    img = np.full((height, width, 3), 245, np.uint8)
    depth = np.full((height, width), -1e9)
    th, tw = picture.shape[:2]
    sx = ((p[:, 0] - xmin) * scale).tolist()
    sy = ((ymax - p[:, 1]) * scale).tolist()
    sz = p[:, 2].tolist()
    u, v = (uv[:, 0] % 1.0) * tw, (uv[:, 1] % 1.0) * th
    for a, b, d in f.tolist():
        x0, x1, x2 = sx[a], sx[b], sx[d]
        y0, y1, y2 = sy[a], sy[b], sy[d]
        i0, i1 = max(int(min(x0, x1, x2)), 0), min(int(max(x0, x1, x2)) + 1, width)
        j0, j1 = max(int(min(y0, y1, y2)), 0), min(int(max(y0, y1, y2)) + 1, height)
        if i1 <= i0 or j1 <= j0:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        xs = np.arange(i0, i1) + 0.5
        ys = (np.arange(j0, j1) + 0.5)[:, None]
        l0 = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) / den
        l1 = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) / den
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not m.any():
            continue
        z = l0 * sz[a] + l1 * sz[b] + l2 * sz[d]
        sub = depth[j0:j1, i0:i1]
        m &= z > sub
        if not m.any():
            continue
        sub[m] = z[m]
        tx = np.clip((l0[m] * u[a] + l1[m] * u[b] + l2[m] * u[d]).astype(int), 0, tw - 1)
        ty = np.clip((l0[m] * v[a] + l1[m] * v[b] + l2[m] * v[d]).astype(int), 0, th - 1)
        img[j0:j1, i0:i1][m] = picture[ty, tx]
    return img, depth


def mediapipe_landmarks(rgb):
    """478 normalised (x, y) landmarks of the largest face in the picture, or None."""
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    options = vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=MODEL), running_mode=vision.RunningMode.IMAGE, num_faces=1,
                                           min_face_detection_confidence=0.2, min_face_presence_confidence=0.2)
    with vision.FaceLandmarker.create_from_options(options) as detector:
        out = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not out.face_landmarks:
        return None
    return np.array([[q.x, q.y] for q in out.face_landmarks[0]])


def lift_pixels(uv, depth, bounds, width, window=6):
    """Normalised picture coordinates -> mesh points through the depth buffer; (n,3) with NaN where nothing is near."""
    xmin, xmax, ymin, ymax = bounds
    scale = width / (xmax - xmin)
    h, w = depth.shape
    out = np.full((len(uv), 3), np.nan)
    for i, (u, v) in enumerate(uv):
        px, py = int(u * w), int(v * h)
        best = None
        for r in range(window + 1):
            ys, xs = slice(max(py - r, 0), min(py + r + 1, h)), slice(max(px - r, 0), min(px + r + 1, w))
            cut = depth[ys, xs]
            if (cut > -1e8).any():
                j, k = np.unravel_index(np.argmax(cut), cut.shape)
                best = (xs.start + k, ys.start + j, cut[j, k])
                break
        if best is not None:
            out[i] = [xmin + (u * w) / scale, ymax - (v * h) / scale, best[2]]
    return out


def sheet(tiles, path, size=256, cols=8):
    """tiles: list of (label, picture). Writes a labelled JPEG contact sheet."""
    from PIL import Image, ImageDraw, ImageFont
    rows = (len(tiles) + cols - 1) // cols
    label = 22
    canvas = Image.new('RGB', (cols * size, rows * (size + label)), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=15)
    except Exception:
        font = ImageFont.load_default()
    for i, (name, pic) in enumerate(tiles):
        x, y = (i % cols) * size, (i // cols) * (size + label)
        im = Image.fromarray(pic)
        im.thumbnail((size, size))
        canvas.paste(im, (x + (size - im.width) // 2, y + label))
        draw.text((x + 6, y + 3), name, fill=(20, 20, 20), font=font)
    canvas.save(path, quality=88)
