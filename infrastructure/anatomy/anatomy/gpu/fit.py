"""The surface fit (`surface_fit`, 3d-plan.md stage 4): the shell refined against every view by differentiable rendering.

The shell is remeshed isotropically to the fit's resolution (`remesh`, pymeshlab, about FIT_FACES triangles) and given its own
albedo atlas (`atlas`, xatlas; a vertex split along a seam keeps one geometric vertex, so the positions stay one manifold mesh).
Optimized together (`SurfaceFit`), with a cosine-decayed rate:
- the vertex positions through Large Steps (Nicolet et al. 2021): u = (I + λL) x is the parameter, x = (I + λL)⁻¹ u is solved by
  Cholesky every step and AdamUniform moves u, so a step is smooth over the surface and fine detail still converges (λ = LAMBDA),
- the albedo atlas (start: the view-weighted robust bake of every view, gpu/bake.py),
- a second-order SH light per view (9 × RGB, start: even ambient light, gpu/light.py; raster camera space),
- a small camera nudge per view: a rotation (axis-angle) and a translation in the view's raster camera space applied after its
  camera, pulled to zero by NUDGE_ROT_RAD and NUDGE_T_M.
Per step a random batch of up to BATCH views (only views with a weight above zero), each drawn at its fit resolution (long edge
OPT_LONG_EDGE): nvdiffrast rasterization, albedo × max(SH shading, 0), antialiased so the silhouette has gradients. Per view
(`view_terms`): a robust photometric loss (Charbonnier, CHARBONNIER_EPS) over the pixels the mask and the render share, the
silhouette 1 - soft IoU, and where a normal map is given the angular loss 1 - cos between the render's normal (raster camera space
turned to OpenGL camera space: +x right, +y up, +z toward the camera) and the map's ((n + 1) / 2 decoded). The surface and the
camera nudges move by the silhouettes and the normal maps alone: the colour is drawn a second time from the surface and the nudge
held still, so the photometric loss moves only the albedo and the light (measured on the bump fixture: with the colour moving the
surface too, a free albedo and light soak up the shading and the fit stalls at 93 % of its error, or diverges at a higher rate; with
the colour moving the nudges, they drift 10 mm and the surface chases them; held still, the error falls to 3.5 %). `assemble` sums the
views weighted by each view's `weight` (normalized over the batch) and adds the albedo's total variation and the nudge prior.

The scores are measured, never judged (`SurfaceFit.measure`): per view the mean absolute colour error over the mask and the
render, the hard silhouette IoU and the mean normal angle in degrees.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from anatomy.gpu import bake, light, losses
from anatomy.gpu import camera as cameras
from anatomy.gpu.raster import Rasterizer, sample_texture, vertex_normals

LIGHTS_SCHEMA = "aistudio.surface-lights/1"
FIT_FACES = 400_000
REMESH_ITERATIONS = 6
ATLAS_PADDING = 4
LAMBDA = 16.0
OPT_LONG_EDGE = 1024
BATCH = 6
BAKE_K = 4
CHARBONNIER_EPS = 1e-3
NORMAL_VALID = 0.5          # a decoded normal shorter than this is no normal (the map's background)

W_PHOTO = 1.0
W_SILHOUETTE = 0.5
W_NORMAL = 0.25
W_TV = 0.01
W_NUDGE = 1e-3
NUDGE_ROT_RAD = 0.02        # the nudge prior's scale: a 0.02 rad turn or a 1 cm shift costs W_NUDGE
NUDGE_T_M = 0.01

LR_POSITIONS = 0.002        # × the shell's bounding-box diagonal
LR_ALBEDO = 0.01
LR_LIGHT = 0.01
LR_NUDGE = 1e-3
LR_FLOOR = 0.05             # the cosine decays to this share of each rate

_S = np.diag([1.0, -1.0, -1.0])   # raster camera space <-> OpenGL camera space


# ---------------------------------------------------------------- losses (CPU-testable)

def charbonnier(x: torch.Tensor, eps: float = CHARBONNIER_EPS) -> torch.Tensor:
    """sqrt(x² + ε²) - ε: L1 away from zero, smooth at zero."""
    return torch.sqrt(x * x + eps * eps) - eps


def photometric(render: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Robust colour loss of an (H, W, 3) render against its target over the (H, W) mask in [0, 1]."""
    weight = mask.unsqueeze(-1)
    return (charbonnier(render - target) * weight).sum() / (weight.sum() * render.shape[-1]).clamp(min=1.0)


def soft_iou(coverage: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Soft IoU of (H, W) coverage against an (H, W) mask, both in [0, 1]."""
    inter = (coverage * mask).sum()
    union = (coverage + mask - coverage * mask).sum()
    return inter / union.clamp(min=1e-6)


def to_opengl(directions: torch.Tensor) -> torch.Tensor:
    """Raster camera space (+x right, +y down, +z away) to OpenGL camera space (+x right, +y up, +z toward the camera)."""
    return torch.stack([directions[..., 0], -directions[..., 1], -directions[..., 2]], dim=-1)


def decode_normal_map(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """An (H, W, 3) normal map in [0, 1] ((n + 1) / 2, OpenGL camera space) → unit normals (H, W, 3) and where one is given
    (H, W) float."""
    n = rgb * 2.0 - 1.0
    length = n.norm(dim=-1)
    valid = (length > NORMAL_VALID).float()
    return n / length.clamp(min=1e-6).unsqueeze(-1), valid


def normal_cosine(render_raster: torch.Tensor, target_gl: torch.Tensor) -> torch.Tensor:
    """Per pixel cosine between a render's normals (raster camera space, unit) and a map's (OpenGL camera space, unit)."""
    return (to_opengl(render_raster) * target_gl).sum(-1).clamp(-1.0, 1.0)


def normal_loss(render_raster: torch.Tensor, target_gl: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean 1 - cos over the (H, W) valid pixels."""
    cos = normal_cosine(render_raster, target_gl)
    return ((1.0 - cos) * valid).sum() / valid.sum().clamp(min=1.0)


def normal_degrees(render_raster: torch.Tensor, target_gl: torch.Tensor, valid: torch.Tensor) -> float | None:
    """Mean angle (degrees) over the valid pixels; None where no pixel is valid."""
    count = float(valid.sum())
    if count <= 0:
        return None
    angle = torch.rad2deg(torch.acos(normal_cosine(render_raster, target_gl)))
    return float((angle * valid).sum()) / count


@dataclass
class ViewTerms:
    """One view's losses in a step; `normal` None when the view has no normal map."""
    photometric: torch.Tensor
    silhouette: torch.Tensor
    normal: torch.Tensor | None = None


def view_weights(views: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Each view's confidence (`weight`, 1 when not given), checked: finite, not negative, not all zero."""
    out = []
    for view in views:
        raw = view.get("weight")
        value = 1.0 if raw is None else float(raw)
        camera = (view.get("camera") or {}).get("id")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"The view {camera!r} has a weight that is not a number at or above 0.")
        out.append(value)
    weights = np.asarray(out, np.float64)
    if not len(weights) or weights.sum() <= 0:
        raise ValueError("surface_fit needs at least one view with a weight above 0.")
    return weights


def assemble(terms: Sequence[ViewTerms], weights: Sequence[float], tv: torch.Tensor, nudge: torch.Tensor):
    """The step's loss: Σ wᵢ (W_PHOTO photometricᵢ + W_SILHOUETTE silhouetteᵢ + W_NORMAL normalᵢ) / Σ wᵢ over the batch, plus
    W_TV × the albedo's total variation and W_NUDGE × the nudge prior. Returns (loss, its parts)."""
    if len(terms) != len(weights):
        raise ValueError("Every view in the batch needs one weight.")
    total = float(sum(float(w) for w in weights))
    if total <= 0:
        raise ValueError("The batch has no view with a weight above 0.")
    data = tv * 0.0
    for term, weight in zip(terms, weights):
        view = W_PHOTO * term.photometric + W_SILHOUETTE * term.silhouette
        if term.normal is not None:
            view = view + W_NORMAL * term.normal
        data = data + float(weight) * view
    data = data / total
    loss = data + W_TV * tv + W_NUDGE * nudge
    return loss, {"data": data, "tv": tv, "nudge": nudge}


def nudge_prior(omega: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    """Mean over views of |ω|² / NUDGE_ROT_RAD² + |t|² / NUDGE_T_M²."""
    per = omega.pow(2).sum(-1) / NUDGE_ROT_RAD ** 2 + translation.pow(2).sum(-1) / NUDGE_T_M ** 2
    return per.mean()


# ---------------------------------------------------------------- the camera nudge

def _skew(w):
    zero = w[..., 0] * 0
    rows = [[zero, -w[..., 2], w[..., 1]], [w[..., 2], zero, -w[..., 0]], [-w[..., 1], w[..., 0], zero]]
    if isinstance(w, torch.Tensor):
        return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)
    return np.stack([np.stack(r, axis=-1) for r in rows], axis=-2)


def rodrigues(omega):
    """An axis-angle (3,) → its rotation (3, 3); smooth (and differentiable) through ω = 0. numpy or torch."""
    if isinstance(omega, torch.Tensor):
        theta = torch.sqrt(omega.pow(2).sum() + 1e-12)
        k = _skew(omega)
        eye = torch.eye(3, dtype=omega.dtype, device=omega.device)
        return eye + (torch.sin(theta) / theta) * k + ((1.0 - torch.cos(theta)) / theta ** 2) * (k @ k)
    omega = np.asarray(omega, np.float64)
    theta = math.sqrt(float(omega @ omega) + 1e-12)
    k = _skew(omega)
    return np.eye(3) + (math.sin(theta) / theta) * k + ((1.0 - math.cos(theta)) / theta ** 2) * (k @ k)


def nudge_points(points: torch.Tensor, omega: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    """Raster camera-space points (..., 3) under a view's nudge: R(ω) p + t."""
    return points @ rodrigues(omega).T + translation


def nudged_to_world(camera: Mapping[str, Any], omega, translation) -> list[float]:
    """The camera's toWorld (row-major, 16) with its nudge folded in: a world point seen through it lands where the fit drew it."""
    view = cameras.to_camera(camera)
    turn = _S @ rodrigues(np.asarray(omega, np.float64)) @ _S
    out = np.eye(4)
    out[:3, :3] = turn @ view[:3, :3]
    out[:3, 3] = turn @ view[:3, 3] + _S @ np.asarray(translation, np.float64)
    return [float(x) for x in np.linalg.inv(out).reshape(-1)]


def lights_document(camera_list: Sequence[Mapping[str, Any]], coeffs, omega, translation) -> dict:
    """lights.json: per camera its SH light (9 × RGB, raster camera space +x right +y down +z away, gpu/light.py's order) and
    its nudge (axis-angle radians and metres in the same space) with the nudged toWorld."""
    coeffs = np.asarray(coeffs, np.float64).reshape(len(camera_list), 9, 3)
    omega = np.asarray(omega, np.float64).reshape(len(camera_list), 3)
    translation = np.asarray(translation, np.float64).reshape(len(camera_list), 3)
    return {
        "schema": LIGHTS_SCHEMA,
        "space": "raster camera: +x right, +y down, +z away",
        "cameras": [
            {
                "camera": str(cam["id"]),
                "sh": coeffs[i].tolist(),
                "nudge": {"rotation": omega[i].tolist(), "translation": translation[i].tolist()},
                "toWorld": nudged_to_world(cam, omega[i], translation[i]),
            }
            for i, cam in enumerate(camera_list)
        ],
    }


# ---------------------------------------------------------------- the fit mesh

def edge_length_for(vertices: np.ndarray, faces: np.ndarray, target_faces: int) -> float:
    """The edge length of equilateral triangles that tile the mesh's area in `target_faces` triangles."""
    p = np.asarray(vertices, np.float64)[np.asarray(faces, np.int64)]
    area = float(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2)
    if area <= 0:
        raise ValueError("The shell has no area.")
    return math.sqrt(4.0 * area / (math.sqrt(3.0) * max(1, int(target_faces))))


def remesh(vertices: np.ndarray, faces: np.ndarray, target_faces: int = FIT_FACES) -> tuple[np.ndarray, np.ndarray]:
    """The shell remeshed isotropically (pymeshlab) to about `target_faces` triangles."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(vertices, np.float64),
                               face_matrix=np.ascontiguousarray(faces, np.int32)))
    value = getattr(pymeshlab, "PureValue", None) or getattr(pymeshlab, "AbsoluteValue")
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_isotropic_explicit_remeshing(iterations=REMESH_ITERATIONS,
                                            targetlen=value(edge_length_for(vertices, faces, target_faces)))
    ms.meshing_remove_unreferenced_vertices()
    m = ms.current_mesh()
    return np.asarray(m.vertex_matrix(), np.float64), np.asarray(m.face_matrix(), np.int64)


@dataclass
class Atlas:
    faces: np.ndarray       # (F, 3) geometric triangles
    corner_uv: np.ndarray   # (F, 3) into uv
    uv: np.ndarray          # (U, 2) glTF UVs (v down)
    vmapping: np.ndarray    # (U,) the geometric vertex of each UV vertex


def atlas(vertices: np.ndarray, faces: np.ndarray, size: int) -> Atlas:
    """The fit's own albedo atlas (xatlas, packed at `size` with ATLAS_PADDING texels between charts)."""
    import xatlas

    packer = xatlas.Atlas()
    packer.add_mesh(np.ascontiguousarray(vertices, np.float32), np.ascontiguousarray(faces, np.uint32))
    pack = xatlas.PackOptions()
    pack.resolution = int(size)
    pack.padding = ATLAS_PADDING
    packer.generate(pack_options=pack)
    vmapping, indices, uvs = packer[0]
    vmapping = np.asarray(vmapping, np.int64)
    indices = np.asarray(indices, np.int64)
    return Atlas(faces=vmapping[indices], corner_uv=indices, uv=np.asarray(uvs, np.float32), vmapping=vmapping)


def outward_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals turned to point away from the centroid on average."""
    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    if float(((v - v.mean(0)) * n).sum(1).mean()) < 0:
        n = -n
    return n


# ---------------------------------------------------------------- outputs

def to_u8(image) -> np.ndarray:
    array = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    return (np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def png_bytes(image_u8: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(image_u8)).save(buffer, format="PNG")
    return buffer.getvalue()


def compare_image(drawing: np.ndarray, render: np.ndarray, height: int = 512) -> np.ndarray:
    """The drawing beside the fit's render of the same view (both (H, W, 3) uint8), scaled to `height`."""
    from PIL import Image

    pair = np.concatenate([np.asarray(drawing, np.uint8), np.asarray(render, np.uint8)], axis=1)
    width = max(1, round(pair.shape[1] * height / pair.shape[0]))
    return np.asarray(Image.fromarray(pair).resize((width, int(height)), Image.BILINEAR))


def detail_glb(vertices: np.ndarray, mapping: Atlas, albedo_u8: np.ndarray) -> bytes:
    """detail.glb: the fitted surface (metres, character frame) split along the atlas's seams, with its UVs, normals and the albedo
    as its base colour."""
    import trimesh
    from PIL import Image
    from trimesh.exchange.gltf import export_glb

    v = np.asarray(vertices, np.float64)
    normals = outward_normals(v, mapping.faces)
    uv = np.asarray(mapping.uv, np.float64).copy()
    uv[:, 1] = 1.0 - uv[:, 1]   # trimesh keeps v up and flips it back on glTF export
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(np.ascontiguousarray(albedo_u8)),
                                                   metallicFactor=0.0, roughnessFactor=0.6)
    mesh = trimesh.Trimesh(vertices=v[mapping.vmapping], faces=mapping.corner_uv, vertex_normals=normals[mapping.vmapping],
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=material), process=False)
    return export_glb(mesh.scene(), include_normals=True)


# ---------------------------------------------------------------- views

@dataclass
class View:
    """One view at the fit's resolution, on the fit's device."""
    id: str
    camera: dict            # the CameraSpec as given
    scaled: dict            # the same camera at the fit's width and height
    image: torch.Tensor     # (H, W, 3) [0, 1]
    mask: torch.Tensor      # (H, W) [0, 1]
    normal: torch.Tensor | None = None    # (H, W, 3) unit, OpenGL camera space
    normal_valid: torch.Tensor | None = None
    weight: float = 1.0
    drawing: np.ndarray = field(default=None, repr=False)   # (H, W, 3) uint8, for the compare picture


def fit_size(camera: Mapping[str, Any], long_edge: int = OPT_LONG_EDGE) -> tuple[int, int]:
    w, h = int(camera["width"]), int(camera["height"])
    scale = min(1.0, float(long_edge) / max(w, h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def make_view(camera: Mapping[str, Any], picture: np.ndarray, mask: np.ndarray, normal: np.ndarray | None, weight: float,
              device, long_edge: int = OPT_LONG_EDGE) -> View:
    """A view from its uint8 pictures (any size; each resized to the camera's aspect at the fit's long edge)."""
    from PIL import Image

    w, h = fit_size(camera, long_edge)
    drawing = np.asarray(Image.fromarray(np.asarray(picture, np.uint8)).resize((w, h), Image.BOX))
    silhouette = np.asarray(Image.fromarray(np.asarray(mask, np.uint8)).resize((w, h), Image.BILINEAR))
    view = View(
        id=str(camera["id"]), camera=dict(camera), scaled={**camera, "width": w, "height": h},
        image=torch.as_tensor(drawing, device=device).float() / 255.0,
        mask=torch.as_tensor(silhouette, device=device).float() / 255.0,
        weight=float(weight), drawing=drawing,
    )
    if normal is not None:
        rgb = np.asarray(Image.fromarray(np.asarray(normal, np.uint8)).resize((w, h), Image.BILINEAR))
        view.normal, view.normal_valid = decode_normal_map(torch.as_tensor(rgb, device=device).float() / 255.0)
    return view


# ---------------------------------------------------------------- the fit

@dataclass
class Rendered:
    colour: torch.Tensor     # (H, W, 3)
    coverage: torch.Tensor   # (H, W) antialiased
    normals: torch.Tensor    # (H, W, 3) raster camera space, unit where covered
    covered: torch.Tensor    # (H, W) bool


def view_terms(view: View, out: Rendered, colour: Rendered | None = None) -> ViewTerms:
    """One view's losses: the silhouette and the normals from `out`, the photometric loss from `colour` (the same view drawn from
    the surface held still; `out` itself when not given)."""
    colour = out if colour is None else colour
    hard = (out.coverage.detach() > 0.5).float()
    shared = (colour.coverage.detach() > 0.5).float()
    terms = ViewTerms(photometric(colour.colour, view.image, view.mask * shared), 1.0 - soft_iou(out.coverage, view.mask))
    if view.normal is not None:
        terms.normal = normal_loss(out.normals, view.normal, view.normal_valid * (view.mask > 0.5).float() * hard)
    return terms


class SurfaceFit:
    """The optimization (see the module docstring). `vertices` are the remeshed shell's, `mapping` its atlas."""

    def __init__(self, vertices: np.ndarray, mapping: Atlas, views: Sequence[View], *, iterations: int, albedo_size: int,
                 device, rasterizer: Rasterizer | None = None, lam: float = LAMBDA, seed: int = 0):
        from largesteps.geometry import compute_matrix
        from largesteps.optimize import AdamUniform
        from largesteps.parameterize import to_differential

        self.device = torch.device(device)
        self.views = list(views)
        self.mapping = mapping
        self.rasterizer = rasterizer or Rasterizer(self.device)
        self.faces = torch.as_tensor(mapping.faces, dtype=torch.long, device=self.device)
        self.corner_uv = torch.as_tensor(mapping.corner_uv, dtype=torch.long, device=self.device)
        self.uv = torch.as_tensor(mapping.uv, dtype=torch.float32, device=self.device)
        start = torch.as_tensor(np.asarray(vertices, np.float32), device=self.device)
        normals = vertex_normals(start, self.faces)
        self.sign = 1.0 if float(((start - start.mean(0)) * normals).sum(-1).mean()) >= 0 else -1.0
        self.matrix = compute_matrix(start, self.faces, lam)
        self.u = to_differential(self.matrix, start).detach().clone().requires_grad_(True)
        self.weights = np.asarray([v.weight for v in self.views], np.float64)
        if not len(self.views) or self.weights.sum() <= 0:
            raise ValueError("surface_fit needs at least one view with a weight above 0.")
        self.active = np.flatnonzero(self.weights > 0)
        count = len(self.views)
        self.albedo = self.first_albedo(start, int(albedo_size)).detach().clone().requires_grad_(True)
        self.coeffs = light.ambient(count, device=self.device).requires_grad_(True)
        self.omega = torch.zeros(count, 3, device=self.device, requires_grad=True)
        self.translation = torch.zeros(count, 3, device=self.device, requires_grad=True)
        diagonal = float((start.max(0).values - start.min(0).values).norm())
        self.positions_optimizer = AdamUniform([self.u], lr=LR_POSITIONS * diagonal)
        self.optimizer = torch.optim.Adam([
            {"params": [self.albedo], "lr": LR_ALBEDO},
            {"params": [self.coeffs], "lr": LR_LIGHT},
            {"params": [self.omega, self.translation], "lr": LR_NUDGE},
        ])
        total = max(1, int(iterations))

        def cosine(step: int) -> float:
            return LR_FLOOR + (1 - LR_FLOOR) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))

        self.schedules = [torch.optim.lr_scheduler.LambdaLR(o, cosine) for o in (self.positions_optimizer, self.optimizer)]
        self.rng = np.random.default_rng(int(seed))
        self.last: dict[str, float] = {}

    # -- geometry

    def positions(self) -> torch.Tensor:
        from largesteps.parameterize import from_differential
        return from_differential(self.matrix, self.u, "Cholesky")

    def normals(self, verts: torch.Tensor) -> torch.Tensor:
        return vertex_normals(verts, self.faces) * self.sign

    def vertices(self) -> np.ndarray:
        with torch.no_grad():
            return self.positions().detach().cpu().numpy().astype(np.float64)

    # -- drawing

    def render(self, index: int, verts: torch.Tensor, normals: torch.Tensor, albedo: torch.Tensor | None = None, still: bool = False) -> Rendered:
        """One view drawn; `still` holds its camera nudge still too (the colour's own drawing: the nudge follows the silhouettes and
        the normals, as the surface does)."""
        view = self.views[index]
        cam = view.scaled
        omega, translation = (self.omega[index].detach(), self.translation[index].detach()) if still else (self.omega[index], self.translation[index])
        points = nudge_points(cameras.raster_points(cam, verts), omega, translation)
        directions = cameras.raster_directions(cam, normals) @ rodrigues(omega).T
        w, h = int(cam["width"]), int(cam["height"])
        raster = self.rasterizer.perspective(points[None], self.faces, cameras.focal_px(cam), w, h)
        uv = self.rasterizer.interpolate(self.uv[None], raster, self.corner_uv)
        pixel_normals = F.normalize(self.rasterizer.interpolate(directions[None].contiguous(), raster, self.faces), dim=-1, eps=1e-8)
        texture = (self.albedo if albedo is None else albedo).clamp(0, 1)
        colour = sample_texture(texture, uv) * light.shade(pixel_normals, self.coeffs[index]).clamp(min=0)
        covered = raster.covered.float()[..., None]
        out = self.rasterizer.antialias(torch.cat([colour * covered, covered], dim=-1), raster, self.faces)
        return Rendered(out[0, ..., :3], out[0, ..., 3], pixel_normals[0], raster.covered[0])

    def first_albedo(self, verts: torch.Tensor, size: int) -> torch.Tensor:
        """The view-weighted robust bake of every view at the start shape (gpu/bake.py), holes filled."""
        table = bake.texel_table(self.rasterizer, self.uv, self.corner_uv, size)
        top = bake.TopK(table.index.shape[0], BAKE_K, self.device)
        normals = self.normals(verts)
        with torch.no_grad():
            for view in self.views:
                if view.weight <= 0:
                    continue
                cam = view.scaled
                bake.gather_frame(self.rasterizer, table, top, cameras.raster_points(cam, verts),
                                  cameras.raster_directions(cam, normals), self.faces, cameras.focal_px(cam), view.image, view.mask)
            colour, count = top.reduce()
            texture = torch.zeros(size * size, 3, device=self.device)
            texture[table.index] = colour
            known = torch.zeros(size * size, dtype=torch.bool, device=self.device)
            known[table.index[count > 0]] = True
            if not bool(known.any()):
                texture[:] = 0.5
                return texture.view(size, size, 3)
            return bake.fill(texture.view(size, size, 3), known.view(size, size), iterations=16)

    # -- one step

    def step(self) -> float:
        picks = self.rng.choice(self.active, size=min(BATCH, len(self.active)), replace=False)
        verts = self.positions()
        normals = self.normals(verts)
        still, still_normals = verts.detach(), normals.detach()
        # the surface moves by the silhouettes and the normals; the colour, drawn from the surface held still, moves the rest
        terms = [view_terms(self.views[int(i)], self.render(int(i), verts, normals), self.render(int(i), still, still_normals, still=True)) for i in picks]
        loss, parts = assemble(terms, [float(self.weights[int(i)]) for i in picks], losses.texture_tv(self.albedo),
                               nudge_prior(self.omega, self.translation))
        self.positions_optimizer.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.positions_optimizer.step()
        self.optimizer.step()
        for schedule in self.schedules:
            schedule.step()
        with torch.no_grad():
            self.albedo.clamp_(0, 1)
        self.last = {key: float(value) for key, value in parts.items()} | {"loss": float(loss)}
        return float(loss)

    # -- measured

    @torch.no_grad()
    def measure(self) -> list[dict[str, Any]]:
        """Per view: `photometric` (mean absolute colour error in [0, 1] over the mask and the render), `iou` (hard silhouette IoU),
        `normalDeg` (mean normal angle, None without a normal map) and `render` ((H, W, 3) uint8)."""
        verts = self.positions()
        normals = self.normals(verts)
        rows = []
        for index, view in enumerate(self.views):
            out = self.render(index, verts, normals)
            hard = (out.coverage > 0.5).float()
            body = (view.mask > 0.5).float()
            inter = float((hard * body).sum())
            union = float(((hard + body) > 0).float().sum())
            degrees = None
            if view.normal is not None:
                degrees = normal_degrees(out.normals, view.normal, view.normal_valid * body * hard)
            rows.append({
                "camera": view.id,
                "photometric": float(losses.photometric_l1(out.colour[None], view.image[None], (view.mask * hard)[None])),
                "iou": inter / union if union > 0 else 0.0,
                "normalDeg": degrees,
                "render": to_u8(out.colour),
            })
        return rows

    def lights(self) -> dict:
        return lights_document([v.camera for v in self.views], self.coeffs.detach().cpu().numpy(),
                               self.omega.detach().cpu().numpy(), self.translation.detach().cpu().numpy())

    def albedo_u8(self) -> np.ndarray:
        return to_u8(self.albedo.detach())
