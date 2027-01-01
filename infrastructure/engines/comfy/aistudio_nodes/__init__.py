"""AIStudio's own node for UltraTex: the views a head pass starts from, and the face map that lays a portrait on the mesh."""
import json
import os
import sys
from dataclasses import replace

import numpy as np
import torch
from PIL import Image


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class FaceMap:
    """Where a point of the mesh lies in the portrait. A thin-plate spline fitted on well-spread landmarks (mesh x, y to portrait pixel) sits on top of a plain similarity fit of the same points, and fades into it a little
    beyond the landmarks, so the map is exact on the face and never folds outside it. It is evaluated once on a coarse grid and read back by bilinear lookup. `region` is the face's oval on the mesh, as a soft weight."""

    GRID = 192

    def __init__(self, mesh, portrait, count=150, smoothing=1e-3):
        from scipy.interpolate import RBFInterpolator
        from scipy.spatial import ConvexHull, cKDTree
        xy = np.asarray(mesh, dtype=np.float64)[:, :2]
        pixels = np.asarray(portrait, dtype=np.float64)
        self.centre = xy.mean(axis=0)
        self.unit = float(np.ptp(xy, axis=0).max())
        n = (xy - self.centre) / self.unit
        # the mesh's Y runs up and the portrait's down: a similarity of the complex plane takes x - iy to the pixel
        z = n[:, 0] - 1j * n[:, 1]
        w = pixels[:, 0] + 1j * pixels[:, 1]
        zc, wc = z - z.mean(), w - w.mean()
        self.scale = np.sum(np.conj(zc) * wc) / np.sum(np.abs(zc) ** 2)
        self.shift = w.mean() - self.scale * z.mean()
        residual = pixels - self._similarity(n)
        # the landmarks farthest from each other first: a spread, not the dense eye and mouth rings
        chosen = [int(np.argmax(np.linalg.norm(n - n.mean(axis=0), axis=1)))]
        gap = np.linalg.norm(n - n[chosen[0]], axis=1)
        while len(chosen) < min(count, len(n)):
            chosen.append(int(np.argmax(gap)))
            gap = np.minimum(gap, np.linalg.norm(n - n[chosen[-1]], axis=1))
        self.used = len(chosen)
        spline = RBFInterpolator(n[chosen], residual[chosen], kernel='thin_plate_spline', smoothing=smoothing)
        # the grid covers the landmarks and a margin; beyond it the similarity alone stands
        low, high = n.min(axis=0) - 0.6, n.max(axis=0) + 0.6
        self.low, self.step = low, float((high - low).max() / (self.GRID - 1))
        axis = np.arange(self.GRID)
        gx, gy = np.meshgrid(self.low[0] + axis * self.step, self.low[1] + axis * self.step)
        cells = np.stack([gx.ravel(), gy.ravel()], axis=-1)
        near = cKDTree(n).query(cells)[0]
        blend = 1 - _smooth((near - 0.04) / 0.2)
        self.grid = (spline(cells) * blend[:, None]).reshape(self.GRID, self.GRID, 2)
        # how well it lands on all of the landmarks, in pixels and in the mesh's own units
        error = np.linalg.norm(self.to_portrait(xy[:, 0], xy[:, 1], stacked=True) - pixels, axis=1)
        self.residual_pixels = float(np.sqrt((error ** 2).mean()))
        self.residual_mesh = self.residual_pixels / abs(self.scale) * self.unit
        # the face's oval on the mesh: the landmarks' hull, grown by about 8% from its middle
        middle = xy.mean(axis=0)
        hull = ConvexHull(middle + (xy - middle) * 1.08)
        self.hull = hull.equations
        self.face_hull = ConvexHull(xy).equations
        self.landmarks = len(xy)

    def _similarity(self, n):
        w = self.scale * (n[:, 0] - 1j * n[:, 1]) + self.shift
        return np.stack([w.real, w.imag], axis=-1)

    def to_portrait(self, x, y, stacked=False):
        from scipy import ndimage
        x = np.asarray(x, dtype=np.float64)
        shape = x.shape
        n = (np.stack([x.ravel(), np.asarray(y, dtype=np.float64).ravel()], axis=-1) - self.centre) / self.unit
        out = self._similarity(n)
        gx, gy = (n[:, 0] - self.low[0]) / self.step, (n[:, 1] - self.low[1]) / self.step
        inside = (gx >= 0) & (gx <= self.GRID - 1) & (gy >= 0) & (gy <= self.GRID - 1)
        if inside.any():
            for k in range(2):
                out[inside, k] += ndimage.map_coordinates(self.grid[..., k], [gy[inside], gx[inside]], order=1)
        if stacked:
            return out
        return out[:, 0].reshape(shape), out[:, 1].reshape(shape)

    def _region(self, x, y, feather, hull):
        points = np.stack([np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()], axis=-1)
        distance = np.full(len(points), -np.inf)
        for a, b, c in hull:
            distance = np.maximum(distance, points[:, 0] * a + points[:, 1] * b + c)
        return _smooth(-distance / feather).reshape(np.shape(x))

    def region(self, x, y, feather):
        """Soft region inside the expanded legacy face hull."""
        return self._region(x, y, feather, self.hull)

    def face_region(self, x, y, feather):
        """Soft region strictly inside the original face landmark hull."""
        return self._region(x, y, feather, self.face_hull)



def load_face_map(path):
    """The face map for a head_marks.json, or None when its face was not found."""
    if not path or not os.path.exists(path):
        return None
    marks = json.load(open(path))
    if not marks.get('ok'):
        return None
    return FaceMap(marks['mesh'], marks['portrait'])


class AIStudioHeadInit:
    """What is already known about a head, as views: the body pass's paint seen from the head pass's cameras, and on the front view the hero itself, laid on through the mesh. A head fills these cameras, close up in
    perspective, while the hero stands far off, so fitting the picture to the head's outline puts its eyes and mouth elsewhere than the mesh's: the sampler then invents ghost eyes, or loses the back of the head. So each
    pixel of the front view takes the hero's pixel for the very point of the mesh it shows. That also becomes the reference the sampler reads, and it only has to add the detail, as UltraTex's second pass does from its first.
    With a portrait and its face map, the picture is the portrait and a point finds its pixel through the map of the face's landmarks, so the eyes and mouth land on the mesh's own."""

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'prep': ('ULTRATEX_PREP',), 'texture': ('STRING', {'default': ''}), 'hero': ('STRING', {'default': ''}), 'figure': ('STRING', {'default': '[]', 'tooltip': 'left, right, top, bottom of the figure in the hero; x0, x1, y0, y1 of it on the mesh'}),
            'resolution': ('INT', {'default': 2048, 'min': 256, 'max': 4096, 'step': 16}),
        }, 'optional': {
            'face_map': ('STRING', {'default': '', 'tooltip': 'head_marks.json: the face landmarks on the mesh and in the portrait'}), 'portrait': ('STRING', {'default': '', 'tooltip': 'the portrait, with the head alone in its alpha'}),
        }}

    RETURN_TYPES = ('ULTRATEX_PREP', 'IMAGE')
    RETURN_NAMES = ('prep', 'init_views')
    FUNCTION = 'run'
    CATEGORY = 'AIStudio'

    def run(self, prep, texture, hero, figure, resolution, face_map='', portrait=''):
        import nodes
        ultratex = sys.modules[nodes.NODE_CLASS_MAPPINGS['UltraTexRenderViews'].__module__]
        bilinear = ultratex.bake_core.bilinear
        Image.MAX_IMAGE_PIXELS = None
        paint = np.asarray(Image.open(texture).convert('RGB'), dtype=np.float32) / 255
        baker = ultratex.bake_core.Baker(prep, max(2048, resolution))
        try:
            views, covers, _ = baker.render_views(paint, None, resolution, None)
            position, normal, _ = baker.renderer.render_view(0, resolution, None)
        finally:
            baker.release()
        where = position[..., :3] / float(prep.scale) + np.asarray(prep.centre)
        fmap = load_face_map(face_map) if face_map and portrait and os.path.exists(portrait) else None
        if fmap:
            u, v = fmap.to_portrait(where[..., 0], where[..., 1])
            picture = np.asarray(Image.open(portrait).convert('RGBA'), dtype=np.float32) / 255
            print(f'AIStudioHeadInit: the front view reads the portrait through {fmap.used} of {fmap.landmarks} landmarks, residual {fmap.residual_pixels:.2f} px', flush=True)
        else:
            left, right, top, bottom, x0, x1, y0, y1 = json.loads(figure)
            u = left + (where[..., 0] - x0) / (x1 - x0) * (right - left)
            v = top + (y1 - where[..., 1]) / (y1 - y0) * (bottom - top)
            picture = np.asarray(Image.open(hero).convert('RGBA'), dtype=np.float32) / 255
        sampled = bilinear(picture, (u - 0.5).ravel(), (v - 0.5).ravel()).reshape(resolution, resolution, 4)
        # as the hero saw it: not what turns away from its camera
        facing = np.nan_to_num(normal[..., 2] / np.maximum(np.linalg.norm(normal[..., :3], axis=-1), 1e-8))
        alpha = (sampled[..., 3] * np.clip((facing - 0.1) / 0.3, 0, 1) * covers[0])[..., None]
        views = np.array(views)
        views[0] = views[0] * (1 - alpha) + sampled[..., :3] * alpha
        reference = np.dstack([sampled[..., :3], alpha])
        reference = Image.fromarray((np.clip(reference, 0, 1) * 255 + 0.5).astype(np.uint8), 'RGBA').resize((prep.render_size, prep.render_size), Image.LANCZOS)
        return (replace(prep, reference_rgba=np.asarray(reference)), torch.from_numpy(views.astype(np.float32)))


def validate_uv_coverage(actual, expected):
    if not np.isfinite(actual) or not np.isfinite(expected) or expected <= 0 or expected > 1:
        raise ValueError('UV coverage validation requires finite expected and actual fractions.')
    if actual < expected * 0.85 or actual > min(1.0, expected * 1.15):
        raise ValueError(f'UltraTex UV raster coverage {actual:.4f} disagrees with the validated template coverage {expected:.4f}.')


class AIStudioUVValidate:
    """Check UltraTex's actual UV raster before either diffusion sampler starts."""
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'prep': ('ULTRATEX_PREP',), 'expected': ('FLOAT', {'default': 0.5, 'min': 0.0, 'max': 1.0}), 'size': ('INT', {'default': 4096, 'min': 512, 'max': 8192})}}

    RETURN_TYPES = ('ULTRATEX_PREP',)
    FUNCTION = 'validate'
    CATEGORY = 'AIStudio/3D'

    def validate(self, prep, expected, size):
        import nodes
        ultratex = sys.modules[nodes.NODE_CLASS_MAPPINGS['UltraTexBake'].__module__]
        baker = ultratex.bake_core.Baker(prep, int(size))
        try:
            actual = float(baker.cover.mean())
        finally:
            baker.release()
        validate_uv_coverage(actual, float(expected))
        print(f'AIStudio UV validation: UltraTex raster {actual:.6f}, template {float(expected):.6f}', flush=True)
        return (prep,)


class AIStudioLoadSmoothMesh:
    """Load a mesh for UltraTex without losing seam-consistent normals in Scene flattening."""
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'mesh_path': ('STRING', {'default': ''})}}

    RETURN_TYPES = ('TRIMESH',)
    FUNCTION = 'load'
    CATEGORY = 'AIStudio/3D'

    def load(self, mesh_path):
        import trimesh
        from skin.normals import welded_normals
        mesh = trimesh.load(mesh_path, force='mesh', process=False)
        mesh.vertex_normals = welded_normals(mesh)
        return (mesh,)


class AIStudioAtlasInit:
    """Render existing atlas paint into UltraTex's six canonical initial views."""
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'prep': ('ULTRATEX_PREP',), 'texture': ('STRING', {'default': ''}),
                             'resolution': ('INT', {'default': 1024, 'min': 256, 'max': 4096})}}

    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'render'
    CATEGORY = 'AIStudio/3D'

    def render(self, prep, texture, resolution):
        import nodes
        ultratex = sys.modules[nodes.NODE_CLASS_MAPPINGS['UltraTexRenderViews'].__module__]
        Image.MAX_IMAGE_PIXELS = None
        paint = np.asarray(Image.open(texture).convert('RGB'), dtype=np.float32) / 255
        baker = ultratex.bake_core.Baker(prep, max(2048, int(resolution)))
        try:
            views, _, _ = baker.render_views(paint, None, int(resolution), None)
        finally:
            baker.release()
        return (torch.from_numpy(np.asarray(views, dtype=np.float32)),)


NODE_CLASS_MAPPINGS = {'AIStudioHeadInit': AIStudioHeadInit, 'AIStudioUVValidate': AIStudioUVValidate, 'AIStudioLoadSmoothMesh': AIStudioLoadSmoothMesh, 'AIStudioAtlasInit': AIStudioAtlasInit}
NODE_DISPLAY_NAME_MAPPINGS = {'AIStudioHeadInit': 'AIStudio Head Init', 'AIStudioUVValidate': 'AIStudio UV Validate', 'AIStudioLoadSmoothMesh': 'AIStudio Load Smooth Mesh', 'AIStudioAtlasInit': 'AIStudio Atlas Init'}
