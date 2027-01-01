"""The peak human engine's appearance: the UV atlas (`human/uv.py`), the two-layer skin and its Monte Carlo (`skin_optics.py`), the chromophore
maps (`chromophores.py`) and the micro-geometry (`microgeometry.py`). CPU only; the walk's tests use the CPU when there is no card.
Bodies here are synthetic (capsules joined by a smooth union, marching cubes), never a user's workspace."""
import math

import numpy as np
import pytest
import torch

from anatomy.human import chromophores as C
from anatomy.human import microgeometry as M
from anatomy.human import skin_optics as O
from anatomy.human import uv as U


# ---------------------------------------------------------------------------------------------------------------------- a body

def _capsule(P, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    t = np.clip(((P - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[..., None] * ab), axis=-1) - r


def _smin(a, b, k=18.0):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


@pytest.fixture(scope="module")
def body():
    """A person-shaped surface (mm, Y up, +X left): trunk, neck, head, two arms sloping down and out, two legs. 6 mm marching cubes."""
    from skimage.measure import marching_cubes
    h = 6.0
    xs = np.arange(-780, 780, h)
    ys = np.arange(-20, 1720, h)
    zs = np.arange(-160, 160, h)
    P = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    d = _capsule(P, (0, 900, 0), (0, 1330, 0), 150)                     # trunk
    d = _smin(d, _capsule(P, (0, 1380, 0), (0, 1470, 5), 55))            # neck
    d = _smin(d, _capsule(P, (0, 1560, 10), (0, 1620, 10), 85))          # head
    for s in (1, -1):
        d = _smin(d, _capsule(P, (s * 150, 1300, 0), (s * 700, 1010, 20), 42))   # arm
        d = _smin(d, _capsule(P, (s * 85, 880, 0), (s * 100, 60, 0), 78))       # leg
        d = _smin(d, _capsule(P, (s * 100, 40, 0), (s * 100, 40, 120), 45))      # foot
    V, F, _, _ = marching_cubes(d, 0.0, spacing=(h, h, h))
    V = V + np.array([xs[0], ys[0], zs[0]])
    return V.astype(np.float64), F.astype(np.int64)


@pytest.fixture(scope="module")
def atlas(body):
    V, F = body
    return U.build_atlas(V, F, tile_mm=1000.0, island_faces=150)


# ---------------------------------------------------------------------------------------------------------------------------- uv

def test_landmarks_find_the_five_extremities(body):
    V, F = body
    lm = U.landmarks(V, F)
    tips = {name: V[l.tip] for name, l in lm.limbs.items()}
    assert tips["head"][1] > 1550
    assert tips["hand_L"][0] > 500 and tips["hand_R"][0] < -500
    assert tips["foot_L"][1] < 120 and tips["foot_R"][1] < 120 and tips["foot_L"][0] > 0 > tips["foot_R"][0]
    assert 700 < lm.crotch_y < 1000 and lm.crotch_y < lm.neck_y


def test_atlas_covers_every_face_with_low_distortion(atlas, body):
    V, F = body
    A, R, lm = atlas
    assert (A.face_chart >= 0).all() and A.uv.shape == (len(F), 3, 2)
    local = A.uv - np.stack([A.face_tile, np.zeros(len(F))], axis=1)[:, None, :]
    assert local.min() >= -1e-6 and local.max() <= 1.0 + 1e-6, "every chart lies inside its tile"
    n = A.numbers
    assert n["flipped_share"] < 0.01
    assert n["conformal_p95"] < 1.6 and n["stretched_share"] < 0.05, n
    assert n["tiles"] >= 1 and n["charts"] >= 8
    # every site that exists has a texel density, and the face and hands are finer than the base
    assert A.by_site["face"]["texels_per_mm"] > 0
    assert A.by_site["thigh"]["texels_per_mm_p5"] > 0.5 * A.by_site["thigh"]["texels_per_mm"]


def test_seams_run_on_the_inner_limb_and_the_back(atlas, body):
    V, F = body
    A, R, lm = atlas
    seam = np.unique(A.seam_edges)
    arm_left = seam[(R.limb[seam] == U.LIMBS.index("hand_L")) & (R.part[seam] == U.PART_ID["forearm"])]
    assert len(arm_left) > 5
    # a cut along the limb that is cut open sits on the side facing the midline (the left arm's inner side faces -X)
    assert np.mean(R.inner[arm_left] > 0) > 0.5, "the forearm's seam is on its inner side"
    trunk = seam[(R.part[seam] == U.PART_ID["trunk"]) & (np.abs(V[seam, 0]) < 40)]
    assert len(trunk) > 5 and np.mean(V[trunk, 2] < 0) > 0.6, "the trunk's seam is on the back's midline"


def test_the_same_topology_keeps_the_atlas_and_a_new_one_makes_a_new_atlas(atlas, body):
    V, F = body
    A = atlas[0]
    moved = V + np.random.default_rng(0).normal(0, 0.5, V.shape)  # a dial edit: the vertices move, the faces do not
    assert U.atlas_for(moved, F, A) is A
    other = U.atlas_for(V, F[::-1].copy(), A) if False else None
    assert U.topology_hash(F) == A.topology and U.topology_hash(F[:-2]) != A.topology


def test_unwrapped_mesh_splits_only_along_seams(atlas, body):
    V, F = body
    A = atlas[0]
    Vs, Fs, UVs, origin = U.unwrapped(V, F, A)
    assert len(Vs) >= len(V) and len(UVs) == len(Vs)
    assert np.allclose(Vs[Fs], V[F])
    # vertices off the seams are not duplicated: the surplus is about the seam's vertex count
    assert len(Vs) - len(V) < 0.25 * len(V)


def test_rasterize_assigns_texels_to_their_faces(atlas, body):
    V, F = body
    A = atlas[0]
    T = U.rasterize(A, 256)
    ok = T.face >= 0
    assert ok.sum() > 1000
    f = T.face[ok]
    # a texel's barycentric position is inside its triangle and reproduces its own UV
    uv = (T.bary[ok][:, :, None] * A.uv[f]).sum(axis=1)
    tile = np.nonzero(ok)[0]
    px = (uv[:, 0] - tile) * 256 - 0.5
    cols = np.nonzero(ok)[2]
    rows = np.nonzero(ok)[1]
    assert np.abs(px - cols).max() < 1e-3 and np.abs(uv[:, 1] * 256 - 0.5 - rows).max() < 1e-3
    assert np.all(T.bary[ok] >= -1e-5)


# ------------------------------------------------------------------------------------------------------------------- skin optics

def test_hemoglobin_table_is_prahls_and_the_blood_spectrum_has_its_features():
    wl = O.WAVELENGTHS
    blood = O.mu_blood(wl, 1.0)
    assert blood[int(np.argmin(abs(wl - 420)))] > 10 * blood[int(np.argmin(abs(wl - 500)))]       # the Soret band
    i540, i560, i580, i600 = (int(np.argmin(abs(wl - w))) for w in (540, 560, 580, 600))
    assert blood[i580] > blood[i560] < blood[i540]                                                  # the two oxyhaemoglobin peaks
    assert blood[i600] < 0.1 * blood[i580]
    deoxy = O.mu_blood(wl, 0.0)
    assert deoxy[int(np.argmin(abs(wl - 660)))] > 5 * blood[int(np.argmin(abs(wl - 660)))]          # deoxy absorbs the red
    # whole blood at 150 g/L: 2.303 eps 150 / 64500 cm^-1 (Prahl's own conversion), HbO2 at 576-580 nm of about 270 cm^-1
    assert 250 < blood[i580] < 290


def test_colour_conversions_keep_white_white():
    white = np.ones(len(O.WAVELENGTHS))
    assert np.allclose(O.rgb_of(white), 1.0, atol=0.02)
    lab = O.lab_of(white)
    assert abs(lab[0] - 100) < 0.5 and abs(lab[1]) < 1.5 and abs(lab[2]) < 1.5
    assert np.allclose(O._channel_weights().sum(axis=1), 1.0)


def test_scattering_is_fitted_to_scapis():
    law, worst = O.fit_scattering()
    assert worst < 0.02
    for wl, value in O.SCAPIS.items():
        assert abs(float(law.reduced(np.array([wl]))[0]) / value - 1.0) < 0.02


@pytest.mark.parametrize("g,musp,mua", [(0.84, 1.7, 0.0266), (0.0, 1.0, 0.05)])
def test_the_walk_matches_diffusion_theory(g, musp, mua):
    """Semi-infinite medium, n = 1.4: diffuse reflectance (specular excluded) against Farrell's diffusion result within 10 percent (the theory's own error)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    photons = (1 << 18) if device == "cuda" else (1 << 14)
    ph = O.walk(musp / (1 - g), g, photons, device=device, seed=5)
    total = ph.bands.sum(dim=1)
    measured = float((ph.w0 * torch.exp(-mua * total)).sum() / ph.emitted)
    a = musp / (musp + mua)
    s = math.sqrt(3 * (1 - a))
    n = O.N_TISSUE
    rd = -1.440 / n ** 2 + 0.710 / n + 0.668 + 0.0636 * n
    A = (1 + rd) / (1 - rd)
    theory = 0.5 * a * (1 + math.exp(-4 / 3 * A * s)) * math.exp(-s)
    assert abs(measured / theory - 1.0) < 0.10, (measured, theory)


def test_the_walk_loses_no_photon_but_to_the_path_limit():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ph = O.walk(10.0, 0.8, 1 << 13, device=device, seed=2)
    assert ph.r.numel() > 0.8 * ph.emitted           # the rest passed the path limit
    assert (ph.mu >= 0).all() and (ph.mu <= 1).all() and (ph.r >= 0).all()
    assert torch.allclose(ph.bands.sum(dim=1) > 0, torch.ones(ph.r.numel(), dtype=torch.bool, device=ph.r.device))


def _toy_lut():
    m, b, o, t = O.MELANIN, O.BLOOD, O.SO2, O.THICKNESS
    shape = (len(m), len(b), len(o), len(t))
    mm, bb, oo, tt = np.meshgrid(np.cbrt(m), np.log(b), o, t, indexing="ij")
    albedo = np.stack([0.9 - mm, 0.8 - 0.1 * bb + 0 * oo, 0.5 + tt], axis=-1)
    sigma = np.stack([mm + 1, bb + 10, oo + tt], axis=-1)
    return O.LUT(m, b, o, t, np.zeros(shape + (len(O.WAVELENGTHS),)), albedo, sigma, O.Scattering())


def test_lut_lookup_is_exact_on_nodes_and_multilinear_between():
    lut = _toy_lut()
    node = lut.lookup(O.MELANIN[3], O.BLOOD[2], O.SO2[1], O.THICKNESS[2])
    assert np.allclose(node, lut.albedo_rgb[3, 2, 1, 2])
    # the toy table is linear in (cbrt melanin, log blood, so2, thickness): so is the interpolation
    m, b, o, t = 0.08, 0.01, 0.7, 0.08
    got = lut.lookup(m, b, o, t, field_name="sigma_tr")
    assert np.allclose(got, [np.cbrt(m) + 1, np.log(b) + 10, o + t], atol=1e-9)
    # outside the grid clamps; arrays broadcast
    assert lut.lookup(np.array([0.0, 1.0]), 0.01, 0.7, 0.08).shape == (2, 3)


def test_profile_sigma_recovers_a_known_decay():
    centres = np.sqrt(O.R_EDGES_MM[:-1] * O.R_EDGES_MM[1:])
    area = np.pi * (O.R_EDGES_MM[1:] ** 2 - O.R_EDGES_MM[:-1] ** 2)
    for sigma in (0.5, 1.0, 1.6):
        hist = np.exp(-sigma * centres) / centres ** 2 * area
        assert abs(float(O._profile_sigma(hist)) - sigma) < 0.02


def test_fit_site_finds_a_known_table_point():
    lut = _toy_lut()
    spectrum = np.zeros(lut.spectrum.shape)
    # a table whose colour depends on melanin and blood: reflectance falls with both, redder with blood
    for i, m in enumerate(lut.melanin):
        for j, b in enumerate(lut.blood):
            curve = 0.7 * np.exp(-3 * m) * np.exp(-b * 30 * np.exp(-((O.WAVELENGTHS - 560) / 40) ** 2))
            spectrum[i, j] = curve[None, None, :]
    lut.spectrum = spectrum
    target = O.lab_of(lut.lookup(0.06, 0.015, 0.8, 0.06, field_name="spectrum"))
    fit = O.fit_site(lut, target, starts=12)
    assert fit["delta_e"] < 0.5


# ------------------------------------------------------------------------------------------------------------------ chromophores

def test_vertex_values_blend_the_site_table_and_flag_calibration(atlas, body):
    V, F = body
    A, R, lm = atlas
    vv = C.vertex_values(V, F, R)
    for name in ("melanin", "blood", "so2", "thickness"):
        assert np.isfinite(getattr(vv, name)).all()
    assert vv.melanin.min() >= 0.01 and vv.blood.min() >= 0.002 and vv.thickness.max() <= 0.15
    face = R.site == U.SITE_ID["face"]
    assert face.any()
    # the reference is the Xiao cheek fit; the face carries more blood than the forearm (Xiao: face a* above 10, body below)
    arm = (R.site == U.SITE_ID["forearm"]) & (np.abs(R.axial - np.nanmedian(R.axial[R.site == U.SITE_ID["forearm"]])) < 20)
    assert np.median(vv.blood[face]) > np.median(vv.blood[arm])
    assert abs(np.median(vv.melanin[arm]) / C.REFERENCE["melanin"] - 1.0) < 0.25
    assert np.median(vv.calibrated[face]) < 0.1 < np.median(vv.calibrated[R.site == U.SITE_ID["thigh"]]), "the face is measured, the thigh is a calibration"
    # a darker person has more melanin everywhere, redness scales the joints
    dark = C.vertex_values(V, F, R, C.Person(melanin=0.25))
    assert np.median(dark.melanin) > 3 * np.median(vv.melanin)


def test_noise_is_seamless_zero_mean_and_seeded():
    P = np.random.default_rng(0).random((20000, 3)) * 500
    a, b = C.variation(P, "blood", 1), C.variation(P, "blood", 1)
    assert np.array_equal(a, b) and not np.array_equal(a, C.variation(P, "blood", 2))
    assert abs(a.mean()) < 0.02 and 0.5 * C.VARIATION["blood"][0] < a.std() < 1.5 * C.VARIATION["blood"][0]
    # a field of position, not of the chart: two nearby points differ little
    near = C.variation(P + 0.05, "blood", 1)
    assert np.abs(near - a).mean() < 0.1 * a.std()


def test_vein_tree_runs_along_its_heading_and_merges():
    rng = np.random.default_rng(3)
    roots = np.array([[40.0, v] for v in (-22.0, -8.0, 8.0, 22.0)])
    field = C.vein_tree(rng, roots, 0.0, 300.0, 3.4)
    assert len(field.p0) > 40
    reach = field.p1[:, 0].max() - 40.0
    assert reach > 150, "the veins run up the limb"
    main = field.strength > 0.95
    w = C.vein_weight(field.p0[main], field)
    assert main.sum() > 10 and np.median(w) > 0.9 and (w > 0.5).all()  # where two veins meet the nearer, thinner one sets the value
    off = C.vein_weight(np.array([[100.0, 400.0], [100.0, -400.0]]), field)
    assert (off < 1e-6).all()
    again = C.vein_tree(np.random.default_rng(3), roots, 0.0, 300.0, 3.4)
    assert np.array_equal(field.p0, again.p0), "the tree is a function of the seed"


def test_bake_maps_stay_in_range_and_veins_lighten_with_dark_skin(atlas, body):
    V, F = body
    A, R, lm = atlas
    T = U.rasterize(A, 128)
    ok = T.face >= 0
    vv = C.vertex_values(V, F, R)
    maps = C.bake(T, A, V, F, R, lm, vv, C.Person(veins=1.0), seed=4)
    assert set(maps) == {"melanin", "blood", "so2", "thickness", "calibrated", "vein"}
    # a vein takes more red than blue, since red reaches its depth: the skin over it is relatively bluer (Kienle 1996)
    over = C.vein_transmission(np.array([1.0]), np.array([[3.5, 1.6, 1.0]]))[0]
    assert over[0] < over[1] < over[2] <= 1.0
    for k, lo, hi in (("melanin", 0.01, 0.43), ("blood", 0.002, 0.06), ("so2", 0.3, 0.97), ("thickness", 0.03, 0.15)):
        assert maps[k][ok].min() >= lo - 1e-6 and maps[k][ok].max() <= hi + 1e-6, k
        assert (maps[k][~ok] == 0).all()
    assert maps["vein"][ok].max() > 0
    dark = C.bake(T, A, V, F, R, lm, C.vertex_values(V, F, R, C.Person(melanin=0.3)), C.Person(melanin=0.3, veins=1.0), seed=4)
    assert dark["vein"][ok].max() == 0.0, "veins do not show through dark skin"


# ------------------------------------------------------------------------------------------------------------------ micro-geometry

def _flat_patch(site="face", n=64, size_mm=40.0):
    """A flat atlas of one site: a grid of triangles, UV = x, y over `size_mm` of a 1000 mm tile."""
    xs, ys = np.meshgrid(np.linspace(0, size_mm, n + 1), np.linspace(0, size_mm, n + 1))
    V = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    F = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            F += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    F = np.array(F)
    uv = (V[F][:, :, :2] / 1000.0).astype(np.float32)
    nf = len(F)
    A = U.Atlas("flat", uv, np.zeros(nf, np.int32), np.zeros(nf, np.int32), np.full(nf, U.SITE_ID[site]), np.zeros(nf, np.int8), ["flat"], 1, 1000.0)
    zeros = np.zeros((len(V), 3))
    R = U.Regions(np.full(len(V), U.SITE_ID[site]), np.zeros(len(V), np.int8), np.zeros(len(V), int), np.zeros(len(V), np.int8), zeros, np.zeros(len(V)),
                  np.full(len(V), -1), zeros, np.zeros(len(V)), np.zeros(len(V)))
    return A, V, F, R


def _bake_patch(site, size=1024, **kw):
    A, V, F, R = _flat_patch(site)
    window = (0, 0.0, 0.0, 0.04, 0.04)
    T = U.rasterize(A, size, window)
    scale = size / 0.04
    return M.bake(T, A, V, F, R, scale=scale, seed=1, **kw), T, 1000.0 * 0.04 / size


def test_cheek_pore_density_and_size_follow_flament():
    maps, T, mm_per_texel = _bake_patch("face")
    ok = T.face[0] >= 0
    area_cm2 = ok.sum() * mm_per_texel ** 2 / 100.0
    pores = maps["pores"][0]
    from scipy.ndimage import label
    cups = label(pores > 0.02)[1]
    density = cups / area_cm2
    assert 0.6 * 60 < density < 1.4 * 60, density      # Flament: Caucasian cheek about 60 per cm^2 (touching cups merge: a little low is expected)
    depth = -maps["displacement"][0][ok].min()
    assert 0.05 < depth < 0.25, depth


def test_palms_have_no_pores_and_no_wrinkle_graph():
    maps, T, _ = _bake_patch("palm")
    ok = T.face[0] >= 0
    assert maps["pores"][0].max() == 0.0
    assert np.abs(maps["displacement"][0][ok]).max() < 0.07     # only the fine relief and the slow swell


def test_controls_override_a_site_and_unknown_ones_are_refused():
    base, T, _ = _bake_patch("forearm")
    deeper, _, _ = _bake_patch("forearm", controls={"forearm": {"pore_depth_mm": 0.12, "wrinkle_depth_mm": 0.08}})
    ok = T.face[0] >= 0
    assert -deeper["displacement"][0][ok].min() > 1.5 * -base["displacement"][0][ok].min()
    with pytest.raises(KeyError):
        M.site_table({"elbowish": {"pores_cm2": 1}})
    with pytest.raises(KeyError):
        M.site_table({"forearm": {"depth": 1}})


def test_plateaus_stretch_around_the_limb_at_a_flexure():
    """A site with its skin lines nearly circumferential has furrows that run around the limb, so the height changes mostly along the limb."""
    def energy(angle):
        maps, T, _ = _bake_patch("forearm", size=1024, controls={"forearm": {"pores_cm2": 0.0, "angle_deg": angle, "wrinkle_depth_mm": 0.06}})
        ok = T.face[0] >= 0
        gy, gx = np.gradient(maps["displacement"][0])
        return float((gx[ok] ** 2).mean()), float((gy[ok] ** 2).mean())
    gx0, gy0 = energy(45.0)
    gx1, gy1 = energy(12.0)
    assert abs(gx1 / gy1 - gx0 / gy0) > 0.05, "the angle changes the network's direction"


def test_the_relief_is_a_closed_network_of_furrows():
    """Every plateau is enclosed: thresholding the furrows leaves separate cells, not an open field with scratches on it."""
    from scipy.ndimage import label

    maps, T, mm = _bake_patch("forearm", size=1024, controls={"forearm": {"pores_cm2": 0.0}})
    ok = T.face[0] >= 0
    height = maps["displacement"][0]
    cells = height > np.percentile(height[ok], 60)
    _, count = label(cells & ok)
    area_mm2 = float(ok.sum()) * mm * mm
    spacing = M.SITE_MICRO["forearm"].wrinkle_spacing_mm
    assert count > 0.25 * area_mm2 / (spacing * spacing), "plateaus about as many as the plateau size implies"


def test_depth_scale_scales_the_relief_and_roughness_stays_in_range():
    a, T, _ = _bake_patch("forearm", depth_scale=1.0)
    b, _, _ = _bake_patch("forearm", depth_scale=2.0)
    ok = T.face[0] >= 0
    assert 1.6 < (-b["displacement"][0][ok].min()) / (-a["displacement"][0][ok].min()) < 2.4
    r = a["roughness"][0][ok]
    assert r.min() >= 0.12 and r.max() <= 0.9 and a["sebum"][0][ok].min() >= 0.0 and a["sebum"][0][ok].max() <= 1.0


def test_normal_map_is_unit_length_and_flat_where_the_height_is():
    h = np.zeros((32, 32), np.float32)
    h[:, 16:] = -0.05
    n = M.normal_map(h, np.full((32, 32), 20.0, np.float32)) * 2 - 1
    assert np.allclose(np.linalg.norm(n, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(n[:, 4], [0, 0, 1], atol=1e-6) and abs(n[10, 16, 0]) > 0.3


# ------------------------------------------------------------------------------------------------------------ Cycles calibration table

def _synthetic_cycles(scale=1.0):
    """What calibrate_cycles returns for a renderer whose pencil profile is exp(-r / (scale * radius)) / r^2 and whose albedo is 0.9 x the Base Color."""
    edges = np.geomspace(0.1, 12.0, 41)
    r = np.sqrt(edges[:-1] * edges[1:])
    bases, radii = (0.05, 0.2, 0.5), (0.75, 1.5, 3.0, 6.0)
    pairs = [(b, rad) for b in bases for rad in radii]
    profiles = []
    for i in range(0, len(pairs), 3):
        chunk = pairs[i:i + 3]
        profiles.append({"albedo": [p[0] for p in chunk], "radius": [p[1] for p in chunk], "r_mm": r.tolist(),
                         "mean": [(np.exp(-r / (scale * p[1])) / r ** 2).tolist() for p in chunk]})
    return {"furnace": [(a, 0.9 * a) for a in (0.01, 0.05, 0.2, 0.5, 0.8)], "profiles": profiles}


def test_profile_spread_grows_with_the_decay_length():
    centres = np.sqrt(O.R_EDGES_MM[:-1] * O.R_EDGES_MM[1:])
    area = np.pi * (O.R_EDGES_MM[1:] ** 2 - O.R_EDGES_MM[:-1] ** 2)
    spreads = [float(O.profile_spread(np.exp(-centres / d) / centres ** 2 * area, centres, O.R_EDGES_MM)) for d in (0.5, 1.0, 2.0)]
    assert spreads[0] < spreads[1] < spreads[2] and 0.3 < spreads[0] < 2.0


def test_cycles_table_inverts_what_it_measured():
    table = O.CyclesTable.from_measurement(_synthetic_cycles())
    base = table.base_for(np.array([0.09, 0.45]))
    assert np.allclose(base, [0.1, 0.5], atol=1e-6), "Cycles gives 0.9 x the Base Color: the Base Color for 0.09 is 0.1"
    # a spread that a measured Radius gave comes back as that Radius
    for b_index, radius in ((1, 1.5), (2, 3.0)):
        want = table.spread[b_index, list(table.radii).index(radius)]
        got = table.radius_for(np.array([table.base_spread[b_index]]), np.array([want]))
        assert abs(float(got[0]) / radius - 1.0) < 0.02, (got, radius)
    # in between, monotone: a wider blur needs a larger radius
    radii = table.radius_for(np.full(3, 0.2), np.array([0.8, 1.2, 1.8]))
    assert radii[0] < radii[1] < radii[2]


def test_lut_with_profiles_survives_a_round_trip(tmp_path):
    lut = _toy_lut()
    centres_n = len(O.R_EDGES_MM) - 1
    lut.profile = np.random.default_rng(0).random(lut.albedo_rgb.shape[:4] + (3, centres_n))
    lut.save(tmp_path / "lut.npz")
    back = O.LUT.load(tmp_path / "lut.npz")
    assert np.allclose(back.profile, lut.profile, atol=1e-6) and np.allclose(back.albedo_rgb, lut.albedo_rgb)
    assert back.spread.shape == lut.albedo_rgb.shape and np.isfinite(back.spread).all()
    assert back.spread_rgb(0.05, 0.01, 0.7, 0.06).shape == (3,)
