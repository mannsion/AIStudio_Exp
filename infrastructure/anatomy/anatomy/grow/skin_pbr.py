"""AAA PBR skin texture synthesis (CPU, deterministic):

1. `bake_orm`: glTF-packed ORM texture (R = ray-traced short-range cavity AO, G = anatomically zoned + albedo-modulated
   roughness, B = 0 metallic) for `character.glb`'s `skin` material (`occlusionTexture` + `metallicRoughnessTexture`).
2. `enhance_normal_map`: anatomically masked micro-skin pores, vertical lip micro-furrows, and gentle albedo-guided
   micro-detail blended via reoriented normal mapping onto `skin.normal.png` (eliminating sterile plastic flatness on
   `HELD` regions like the face, lips, and hands while keeping sculpt macro-relief clean and eye/mouth edges untouched).
"""
from __future__ import annotations

from typing import Any

import numpy as np

ORM_PX = 1024
AO_RAYS = 32
AO_REACH_M = 0.075       # short-range cavity radius (nostrils, eye sockets, ear folds, lips, clavicles, finger webs)
AO_FLOOR = 0.42          # darkest cavity AO (never crushed pitch black)
AO_SMOOTH_ROUNDS = 2     # gentle 1-ring mesh smoothing to remove hemisphere Monte Carlo noise

# Anatomical roughness baselines (glTF perceptual roughness 0..1)
ROUGH_BODY = 0.50
ROUGH_FACE = 0.44
ROUGH_TZONE = 0.35       # natural subtle sebum sheen on nose bridge, center forehead, upper cheekbones
ROUGH_LIPS = 0.23        # moist satin lips
ROUGH_LID_RIM = 0.16     # wet eyelid margin / waterline rim
ROUGH_NAILS = 0.14       # glossy keratin fingernails & toenails
ROUGH_EAR = 0.46
ROUGH_DRY = 0.58         # palms, soles, elbows, knees
ROUGH_ALBEDO_GAIN = 0.045  # subtle high-pass albedo grain contribution to roughness

# Fine sub-mm dermal micro-relief tilts (calibrated for natural silky skin, never coarse orange-peel pitting or pockmarked freckles)
PORE_FACE_TILT = 0.042   # fine biological skin micro-pores on face
PORE_BODY_TILT = 0.024   # soft dermal grain on neck/body/hands
LIP_CREASE_TILT = 0.095  # delicate vertical micro-furrows on lips
ALBEDO_MICRO_TILT = 0.025  # subtle albedo micro-relief (keeps freckles smooth pigment, never pitted craters)


def _sky(k: int) -> np.ndarray:
    """k cosine-weighted directions over the +z hemisphere (Fibonacci spiral)."""
    i = np.arange(k, dtype=np.float64) + 0.5
    r = np.sqrt(i / k)
    phi = i * np.pi * (3.0 - np.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(1.0 - r * r, 0.0))], axis=1)


def cavity_ao(V: np.ndarray, F: np.ndarray, occluders: list[tuple[np.ndarray, np.ndarray]] = (),
              rays: int = AO_RAYS, reach: float = AO_REACH_M) -> np.ndarray:
    """Short-range cosine-weighted hemisphere ambient occlusion per vertex (0..1, remapped to [AO_FLOOR, 1.0]).
    Only hits within `reach` metres occlude, so distant limbs or geometry do not cast false shadows."""
    import open3d as o3d

    from anatomy.grow import rig as R, skin as solver

    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    N = R.vertex_normals(V, F)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    for ov, of in occluders:
        if len(ov) and len(of):
            scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(ov, np.float32)),
                                o3d.core.Tensor(np.ascontiguousarray(of, np.uint32)))

    helper = np.where(np.abs(N[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    t1 = np.cross(N, helper)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(N, t1)
    sky = _sky(rays)
    dirs = sky[None, :, 0:1] * t1[:, None] + sky[None, :, 1:2] * t2[:, None] + sky[None, :, 2:3] * N[:, None]
    starts = np.repeat(V + 2e-4 * N, rays, axis=0)
    r = np.concatenate([starts, dirs.reshape(-1, 3)], axis=1).astype(np.float32)
    t_hit = scene.cast_rays(o3d.core.Tensor(r))["t_hit"].numpy().reshape(len(V), rays)
    # Soft distance falloff: very close crevices occlude strongly, hits near `reach` fade smoothly to 0
    hit_dist = np.where(np.isfinite(t_hit) & (t_hit < reach), t_hit, reach)
    occ = (1.0 - hit_dist / reach) ** 1.35
    ao = 1.0 - np.mean(occ, axis=1)

    A = solver.adjacency(len(V), F)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    for _ in range(AO_SMOOTH_ROUNDS):
        ao = 0.55 * ao + 0.45 * (A @ ao) / deg
    return np.clip(AO_FLOOR + (1.0 - AO_FLOOR) * np.clip(ao, 0.0, 1.0), AO_FLOOR, 1.0)


def anatomical_roughness(V: np.ndarray, F: np.ndarray, regions: dict[str, np.ndarray],
                         features: dict[str, np.ndarray] | None = None,
                         local_of: np.ndarray | None = None) -> np.ndarray:
    """Per-vertex anatomical PBR roughness (0..1) mapped from carrier regions and facial landmarks:
    moist glossy lips, wet eyelid rim, subtly oilier T-zone (nose/forehead/upper cheeks), natural satin cheeks
    and body skin, slightly drier hands/feet/joints, diffused cleanly across vertices so zero seam edges show.
    `local_of` maps carrier vertex indices to mesh indices (when V is already skin-only or subdivided)."""
    from anatomy.grow import skin as solver

    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    n = len(V)

    def idx(ids: np.ndarray | None) -> np.ndarray:
        if ids is None or not len(ids):
            return np.zeros(0, np.int64)
        a = np.asarray(ids, np.int64)
        if local_of is None:
            return a[(a >= 0) & (a < n)]
        mapped = local_of[a[(a >= 0) & (a < len(local_of))]]
        return mapped[mapped >= 0]

    rough = np.full(n, ROUGH_BODY, np.float64)
    face = idx(regions.get("face"))
    if len(face):
        rough[face] = ROUGH_FACE
        # T-zone: narrow vertical band on nose & center forehead + subtle sheen on upper cheekbones
        fp = V[face]
        cx = float(np.median(fp[:, 0]))
        f_w = max(float(np.ptp(fp[:, 0])), 1e-4)
        f_lo, f_hi = float(fp[:, 1].min()), float(fp[:, 1].max())
        f_h = max(f_hi - f_lo, 1e-4)
        nx = np.abs(fp[:, 0] - cx) / (0.5 * f_w)
        ny = (fp[:, 1] - f_lo) / f_h  # 0 chin .. 1 forehead top
        # Nose bridge/tip (central narrow band, middle height) + central forehead
        nose_t = np.exp(-((nx / 0.24) ** 2)) * np.exp(-(((ny - 0.50) / 0.20) ** 2))
        forehead_t = np.exp(-((nx / 0.58) ** 2)) * np.exp(-(((ny - 0.84) / 0.16) ** 2))
        cheek_t = np.exp(-(((nx - 0.44) / 0.24) ** 2)) * np.exp(-(((ny - 0.48) / 0.14) ** 2)) * 0.55
        tzone = np.clip(np.maximum.reduce([nose_t, forehead_t, cheek_t]), 0.0, 1.0)
        rough[face] = ROUGH_FACE * (1.0 - tzone) + ROUGH_TZONE * tzone

    for key in ("ear_l", "ear_r"):
        e = idx(regions.get(key))
        if len(e):
            rough[e] = ROUGH_EAR
    for key in ("hand_l", "hand_r", "foot_l", "foot_r", "armpit_l", "armpit_r", "crotch"):
        d = idx(regions.get(key))
        if len(d):
            rough[d] = ROUGH_DRY

    # Glossy keratin fingernails & toenails on the dorsal distal tips of fingers and toes
    from anatomy.grow import rig as R
    N_v = R.vertex_normals(V, F)
    nail_ids_all = []
    for key, axis_dir in (("fingers_l", (1.0, 0.0, 0.0)), ("fingers_r", (-1.0, 0.0, 0.0)),
                          ("toes_l", (0.0, 0.0, 1.0)), ("toes_r", (0.0, 0.0, 1.0))):
        f_ids = idx(regions.get(key))
        if len(f_ids) < 12:
            continue
        pts = V[f_ids]
        along = pts @ np.asarray(axis_dir, np.float64)
        # Distal 16% of finger/toe extent facing dorsally (upward for toes, back-of-hand -Z/+Y for T-pose fingers)
        distal = along >= np.quantile(along, 0.84)
        dorsal = (N_v[f_ids, 1] > 0.35) if key.startswith("toes") else (N_v[f_ids, 2] < -0.25) | (N_v[f_ids, 1] > 0.45)
        nails = f_ids[distal & dorsal]
        if len(nails):
            rough[nails] = ROUGH_NAILS
            nail_ids_all.append(nails)

    # Lips: moist satin vermilion (excluding deep mouth bag which stays matte/dark)
    lips_raw = regions.get("lips")
    mouth_raw = regions.get("mouth")
    if lips_raw is not None and len(lips_raw):
        lips_only = np.setdiff1d(lips_raw, mouth_raw) if mouth_raw is not None else lips_raw
        l_ids = idx(lips_only)
        if len(l_ids):
            rough[l_ids] = ROUGH_LIPS

    # Wet eyelid margins
    if features is not None:
        for key in ("eye_opening_L", "eye_opening_R"):
            rim = idx(features.get(key))
            if len(rim):
                rough[rim] = ROUGH_LID_RIM

    # Smooth transitions gently across mesh topology (preserve crisp wet lip & lid rim peaks by re-anchoring slightly)
    A = solver.adjacency(n, F)
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    for _ in range(3):
        rough = 0.55 * rough + 0.45 * (A @ rough) / deg
    if lips_raw is not None and len(lips_raw):
        lips_only = np.setdiff1d(lips_raw, mouth_raw) if mouth_raw is not None else lips_raw
        l_ids = idx(lips_only)
        if len(l_ids):
            rough[l_ids] = 0.65 * ROUGH_LIPS + 0.35 * rough[l_ids]
    if features is not None:
        for key in ("eye_opening_L", "eye_opening_R"):
            rim = idx(features.get(key))
            if len(rim):
                rough[rim] = 0.65 * ROUGH_LID_RIM + 0.35 * rough[rim]
    if nail_ids_all:
        nails_cat = np.concatenate(nail_ids_all)
        rough[nails_cat] = 0.72 * ROUGH_NAILS + 0.28 * rough[nails_cat]
    return np.clip(rough, 0.12, 0.85)


def _rasterize_scalars(uv: np.ndarray, fuv: np.ndarray, F: np.ndarray, arrays: list[np.ndarray], size: int,
                       defaults: list[float]) -> tuple[list[np.ndarray], np.ndarray]:
    """Rasterize one or more per-vertex scalar arrays onto a UV texture (size, size) in a single UV raster pass."""
    from anatomy.grow.paint import rasterise_uv

    texels = rasterise_uv(uv, fuv, size)
    covered = np.zeros(size * size, bool)
    covered[texels.index] = True
    tri = F[texels.face]
    bary = texels.bary.astype(np.float64)
    out = []
    for values, default in zip(arrays, defaults):
        img = np.full(size * size, default, np.float64)
        img[texels.index] = np.einsum("ij,ij->i", bary, values[tri])
        out.append(img.reshape(size, size))
    return out, covered.reshape(size, size)


def _highpass_luma(albedo: np.ndarray, size: int, sigma: float = 3.0) -> np.ndarray:
    """Zero-mean high-pass luminance detail from RGB uint8 `albedo`, resized to `size × size`."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    arr = np.asarray(albedo, np.uint8)
    if arr.shape[0] != size or arr.shape[1] != size:
        arr = np.asarray(Image.fromarray(arr).resize((size, size), Image.Resampling.BILINEAR), np.uint8)
    rgb = arr.astype(np.float64) / 255.0
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return luma - gaussian_filter(luma, sigma)


def _region_masks_uv(uv: np.ndarray, fuv: np.ndarray, F: np.ndarray, n_verts: int,
                     regions: dict[str, np.ndarray], local_of: np.ndarray | None,
                     size: int) -> dict[str, np.ndarray]:
    """Rasterize soft UV masks for face, lips, and excluded zones (eye sockets / mouth bag) in a single compact pass."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    def vert_mask(keys: tuple[str, ...], exclude: tuple[str, ...] = ()) -> np.ndarray:
        m = np.zeros(n_verts, np.float64)
        for k in keys:
            ids = regions.get(k)
            if ids is None or not len(ids):
                continue
            a = np.asarray(ids, np.int64)
            if local_of is None:
                m[a[(a >= 0) & (a < n_verts)]] = 1.0
            else:
                mapped = local_of[a[(a >= 0) & (a < len(local_of))]]
                m[mapped[mapped >= 0]] = 1.0
        for k in exclude:
            ids = regions.get(k)
            if ids is None or not len(ids):
                continue
            a = np.asarray(ids, np.int64)
            if local_of is None:
                m[a[(a >= 0) & (a < n_verts)]] = 0.0
            else:
                mapped = local_of[a[(a >= 0) & (a < len(local_of))]]
                m[mapped[mapped >= 0]] = 0.0
        return m

    mask_size = min(size, 512)
    vmasks = [
        vert_mask(("face",), exclude=("eye_socket_l", "eye_socket_r", "mouth", "lips")),
        vert_mask(("lips",), exclude=("mouth",)),
        vert_mask(("eye_socket_l", "eye_socket_r", "eye_l", "eye_r", "mouth")),
    ]
    imgs, _ = _rasterize_scalars(uv, fuv, F, vmasks, mask_size, [0.0, 0.0, 0.0])
    out = {}
    for name, img in zip(("face", "lips", "excluded"), imgs):
        soft = np.clip(gaussian_filter(img, max(1.0, mask_size / 256.0)), 0.0, 1.0)
        if mask_size != size:
            soft = np.asarray(Image.fromarray(soft.astype(np.float32), mode="F").resize((size, size), Image.Resampling.BILINEAR), np.float64)
        out[name] = np.clip(soft, 0.0, 1.0)
    return out


def bake_orm(V: np.ndarray, F: np.ndarray, uv: np.ndarray, fuv: np.ndarray,
             regions: dict[str, np.ndarray], features: dict[str, np.ndarray] | None = None,
             local_of: np.ndarray | None = None, albedo: np.ndarray | None = None,
             occluders: list[tuple[np.ndarray, np.ndarray]] = (), size: int = ORM_PX) -> tuple[np.ndarray, dict[str, float]]:
    """Bake a glTF ORM texture (size, size, 3) uint8: R = cavity AO, G = anatomical roughness, B = 0 metallic.
    Returns `(image, info)` with summary statistics."""
    from anatomy.grow.paint import gutter

    ao_v = cavity_ao(V, F, occluders=occluders)
    rough_v = anatomical_roughness(V, F, regions, features, local_of=local_of)
    (ao_img, rough_img), cov = _rasterize_scalars(uv, fuv, F, [ao_v, rough_v], size, [1.0, ROUGH_BODY])

    if albedo is not None:
        hp = _highpass_luma(albedo, size, sigma=2.5)
        # Darker micro-pores/creases are slightly rougher; brighter micro-ridges slightly smoother
        rough_img = np.clip(rough_img - np.clip(hp, -0.15, 0.15) * (ROUGH_ALBEDO_GAIN / 0.15), 0.12, 0.88)

    orm = np.stack([
        np.clip(np.rint(ao_img * 255.0), 0, 255),
        np.clip(np.rint(rough_img * 255.0), 0, 255),
        np.zeros((size, size)),
    ], axis=-1).astype(np.uint8)
    orm = gutter(orm, cov)
    info = {
        "sizePx": int(size),
        "aoMin": float(ao_img[cov].min()) if cov.any() else 1.0,
        "aoMean": float(ao_img[cov].mean()) if cov.any() else 1.0,
        "roughMin": float(rough_img[cov].min()) if cov.any() else ROUGH_BODY,
        "roughMax": float(rough_img[cov].max()) if cov.any() else ROUGH_BODY,
        "roughMean": float(rough_img[cov].mean()) if cov.any() else ROUGH_BODY,
    }
    return orm, info


def _procedural_skin_height(size: int, seed: int = 19) -> tuple[np.ndarray, np.ndarray]:
    """Tileable multi-scale micro-skin pore field and vertical lip-furrow field (size, size) in [-1, 1],
    synthesized cleanly in the Fourier domain for fast, isotropic micro-pores with zero grid artifacts."""
    rng = np.random.default_rng(seed)
    k = np.fft.fftfreq(size) * size
    ku, kv = np.meshgrid(k, k)
    kr = np.hypot(ku, kv)

    # Fine sub-millimetre skin micro-pores: high spatial frequency so pores read as delicate velvet texture, never orange-peel pits
    band1 = np.exp(-0.5 * ((kr - size * 0.28) / (size * 0.075)) ** 2) * (kr > 4.0)
    band2 = np.exp(-0.5 * ((kr - size * 0.42) / (size * 0.085)) ** 2) * (kr > 4.0)
    spec_pore = (0.55 * band1 + 0.45 * band2) * np.exp(2j * np.pi * rng.random((size, size)))
    pores = np.real(np.fft.ifft2(spec_pore))
    pores /= max(float(np.std(pores)), 1e-9)
    # Invert sharp peaks slightly so pores read as subtle recessed dimples rather than pimples
    pores = -np.tanh(0.85 * pores)

    # Lip micro-creases: anisotropic high frequency along U (across mouth), low frequency along V (vertical grooves)
    lip_amp = np.exp(-0.5 * ((np.abs(ku) - size * 0.14) / (size * 0.06)) ** 2) * np.exp(-((kv / (size * 0.018)) ** 2))
    spec_lip = lip_amp * np.exp(2j * np.pi * rng.random((size, size)))
    lip_h = np.real(np.fft.ifft2(spec_lip))
    lip_h /= max(float(np.std(lip_h)), 1e-9)
    lip_h = np.clip(lip_h, -2.5, 2.5) / 2.5
    return pores, lip_h


def enhance_normal_map(base_normal: np.ndarray | None, V: np.ndarray, F: np.ndarray, uv: np.ndarray, fuv: np.ndarray,
                       regions: dict[str, np.ndarray], local_of: np.ndarray | None = None,
                       albedo: np.ndarray | None = None, face_normal: np.ndarray | None = None,
                       size: int = 2048, seed: int = 19) -> np.ndarray:
    """Combine sculpt macro-relief normal map (`base_normal`, or flat tangent normal if None) with optional Marigold AI
    portrait facial normal detail (`face_normal`), anatomically masked micro-skin pores, vertical lip micro-furrows,
    and albedo-guided micro-detail via RNM blending."""
    from PIL import Image
    from anatomy.grow.paint import gutter, rasterise_uv

    if base_normal is not None:
        base = np.asarray(base_normal, np.float64) / 255.0 * 2.0 - 1.0
        size = base.shape[0]
    else:
        base = np.zeros((size, size, 3), np.float64)
        base[..., 2] = 1.0

    # Coverage mask so gutter stays crisp
    texels = rasterise_uv(uv, fuv, size)
    cov = np.zeros((size, size), bool)
    cov.ravel()[texels.index] = True

    masks = _region_masks_uv(uv, fuv, F, len(V), regions, local_of, size)
    keep = 1.0 - masks["excluded"]
    face_w = masks["face"] * keep
    lip_w = masks["lips"] * keep
    body_w = np.clip(1.0 - masks["face"] - masks["lips"], 0.0, 1.0) * keep

    # Blend Marigold AI portrait high-frequency facial normal detail cleanly onto the face/lips
    dx = np.zeros((size, size), np.float64)
    dy = np.zeros((size, size), np.float64)
    if face_normal is not None:
        fn_arr = np.asarray(face_normal, np.uint8)
        if fn_arr.shape[0] != size or fn_arr.shape[1] != size:
            fn_arr = np.asarray(Image.fromarray(fn_arr).resize((size, size), Image.Resampling.BILINEAR), np.uint8)
        fn = fn_arr.astype(np.float64) / 255.0 * 2.0 - 1.0
        fn_mask = np.clip(face_w + lip_w, 0.0, 1.0)
        dx += fn[..., 0] * fn_mask
        dy += fn[..., 1] * fn_mask

    pores, lip_h = _procedural_skin_height(size, seed=seed)
    # Tangent-space derivatives: +x along u (columns), +y up v (-rows)
    py_p, px_p = np.gradient(pores)
    py_l, px_l = np.gradient(lip_h)

    dx -= (PORE_FACE_TILT * face_w + PORE_BODY_TILT * body_w) * px_p + (LIP_CREASE_TILT * lip_w) * px_l
    dy += (PORE_FACE_TILT * face_w + PORE_BODY_TILT * body_w) * py_p + (LIP_CREASE_TILT * lip_w) * py_l

    if albedo is not None:
        hp = np.clip(_highpass_luma(albedo, size, sigma=2.2), -0.18, 0.18)
        hy, hx = np.gradient(hp)
        # Albedo micro-relief strongest on face (brows, stubble, skin texture), gentler on body, none on eye/mouth
        albedo_w = (1.0 * face_w + 0.55 * body_w + 0.45 * lip_w)
        dx -= np.clip(hx * (ALBEDO_MICRO_TILT / 0.035), -0.14, 0.14) * albedo_w
        dy += np.clip(hy * (ALBEDO_MICRO_TILT / 0.035), -0.14, 0.14) * albedo_w

    # Whiteout / Reoriented Normal Mapping blend preserving base macro-normals
    nx = base[..., 0] + dx
    ny = base[..., 1] + dy
    nz = np.maximum(base[..., 2], 0.1)
    n = np.stack([nx, ny, nz], axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    out = np.clip(np.rint((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return gutter(out, cov)
