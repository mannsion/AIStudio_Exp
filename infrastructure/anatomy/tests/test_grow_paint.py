"""Paint (anatomy/grow/paint.py, paint_views.py): cameras, mattes, alignment, matching, fill, and the bake against a known truth.

The truth: the default carrier posed in a T, coloured by a smooth known function of position, rendered from the ten views of the
generator's rig by a small ray-cast renderer written here from view_cameras.camera_transform's own formula (Pixal3D's world,
turned into the generator's frame), so the paint's camera code is checked against an independent statement of the convention.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest
from PIL import Image

from anatomy.grow import paint, paint_views as pv

DISTANCE = 3.1192049980163574
RIG = ((0, 0), (90, 20), (180, 0), (270, 20), (45, 0), (135, 0), (225, 0), (315, 0), (45, 20), (315, 20))
PIXAL_TO_GENERATOR = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # glTF (x, y, z) = (x_p, z_p, -y_p)


def pixal_camera(azimuth, elevation=0.0):
    """infrastructure/engines/common/view_cameras.camera_transform, copied: Pixal3D's camera-to-world (Z up, front -Y)."""
    a, e = math.radians(azimuth), math.radians(elevation)
    sa, ca = round(math.sin(a), 10), round(math.cos(a), 10)
    se, ce = round(math.sin(e), 10), round(math.cos(e), 10)
    return np.array([[ca, -sa * se, sa * ce, DISTANCE * sa * ce],
                     [sa, ca * se, -ca * ce, -DISTANCE * ca * ce],
                     [0.0, ce, se, DISTANCE * se], [0.0, 0.0, 0.0, 1.0]])


def truth(p):
    p = np.asarray(p, np.float64)
    return np.clip(np.stack([0.55 + 0.25 * np.sin(5.0 * p[..., 0] + 1.0),
                             0.45 + 0.20 * np.sin(4.0 * p[..., 1]),
                             0.40 + 0.20 * np.cos(6.0 * p[..., 2] + 2.0 * p[..., 1])], axis=-1), 0, 1)


def yaw(deg, scale, translation):
    a = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = scale * np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    m[:3, 3] = translation
    return m


def render(V, F, transform, azimuth, elevation, size, *, shift=(0.0, 0.0), gain=1.0, background=1.0, colour=truth,
           first_hair_face=None):
    """The character-frame mesh drawn from the rig's camera (generator frame, composed with `transform`), picture pixel q
    showing what projects to q - shift; RGB uint8, background flat. Faces from `first_hair_face` on are hair (hair_truth)."""
    import open3d as o3d

    c = pixal_camera(azimuth, elevation)
    rot_g = PIXAL_TO_GENERATOR @ c[:3, :3]
    eye_g = PIXAL_TO_GENERATOR @ c[:3, 3]
    lin = transform[:3, :3]
    s = np.cbrt(np.linalg.det(lin))
    rot = (lin / s) @ rot_g
    eye = lin @ eye_g + transform[:3, 3]
    f = 0.5 * size / math.tan(math.radians(10.0))
    i, j = np.meshgrid(np.arange(size) + 0.5 - shift[0], np.arange(size) + 0.5 - shift[1])
    d = np.stack([(i - size / 2) / f, -(j - size / 2) / f, -np.ones_like(i)], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d @ rot.T
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(F, np.uint32)))
    rays = np.concatenate([np.broadcast_to(eye, d.shape), d], 1).astype(np.float32)
    cast = scene.cast_rays(o3d.core.Tensor(rays))
    t = cast["t_hit"].numpy()
    hit = np.isfinite(t)
    img = np.full((size * size, 3), background, np.float64)
    p = eye + d[hit] * t[hit, None]
    rgb = colour(p)
    if first_hair_face is not None:
        on_hair = cast["primitive_ids"].numpy()[hit].astype(np.int64) >= first_hair_face
        rgb[on_hair] = hair_truth(p[on_hair])
    img[hit] = np.clip(rgb * gain, 0, 1)
    return np.round(img.reshape(size, size, 3) * 255).astype(np.uint8)


def spec(k, az, el, size):
    return pv.ViewSpec(f"view{k:02d}", f"view{k:02d}.png", float(az), float(el), 20.0, DISTANCE, size, size)


@pytest.fixture(scope="module")
def body():
    from anatomy.grow import carrier

    c = carrier.load()
    V = carrier.pose(carrier.default_fit(1.62, "t")).vertices
    return c, V


# ---------------------------------------------------------------- cameras

def test_camera_matches_the_rig_formula():
    for az, el in RIG:
        c = pixal_camera(az, el)
        expect = np.eye(4)
        expect[:3, :3] = PIXAL_TO_GENERATOR @ c[:3, :3]
        expect[:3, 3] = PIXAL_TO_GENERATOR @ c[:3, 3]
        got = pv.generator_to_world(pv.ViewSpec("v", "v.png", az, el, 20.0, DISTANCE, 64, 64))
        assert np.allclose(got, expect, atol=1e-9)
    front = pv.generator_to_world(pv.ViewSpec("v", "v.png", 0, 0, 20.0, DISTANCE, 64, 64))
    assert np.allclose(front[:3, 3], [0, 0, DISTANCE])            # the front camera sits on +Z
    left = pv.generator_to_world(pv.ViewSpec("v", "v.png", 90, 0, 20.0, DISTANCE, 64, 64))
    assert np.allclose(left[:3, 3], [DISTANCE, 0, 0])             # azimuth 90 is the subject's left (+X)


def test_character_camera_projects_like_the_generator():
    from anatomy.gpu import camera as cam

    m = yaw(17.0, 1.7, [0.1, 0.8, -0.05])
    s = spec(0, 45, 20, 512)
    gen = {"toWorld": pv.generator_to_world(s).reshape(-1).tolist(), "fovX": math.radians(20), "width": 512, "height": 512}
    char = pv.character_camera(s, m, 512, 512)
    pts = np.random.default_rng(1).uniform(-0.4, 0.4, (50, 3))
    a, za = cam.project(gen, pts)
    b, zb = cam.project(char, pts @ m[:3, :3].T + m[:3, 3])
    assert np.allclose(a, b, atol=1e-6)
    assert np.allclose(zb, za * 1.7, atol=1e-9)
    centre, _ = cam.project(char, m[:3, 3][None])
    assert np.allclose(centre, [[256, 256]], atol=1e-6)            # the generator's origin is the picture's centre


def test_cameras_json_is_checked(tmp_path):
    good = [{"id": "view00", "file": "view00.png", "azimuthDeg": 0, "elevationDeg": 0, "fovDeg": 20, "distance": DISTANCE,
             "width": 1024, "height": 1024}]
    (tmp_path / "cameras.json").write_text(json.dumps(good))
    assert pv.read_cameras(tmp_path / "cameras.json")[0].fov_deg == 20.0
    (tmp_path / "cameras.json").write_text(json.dumps([{**good[0], "fovDeg": 0}]))
    with pytest.raises(ValueError):
        pv.read_cameras(tmp_path / "cameras.json")
    (tmp_path / "cameras.json").write_text(json.dumps([{k: v for k, v in good[0].items() if k != "distance"}]))
    with pytest.raises(ValueError):
        pv.read_cameras(tmp_path / "cameras.json")
    with pytest.raises(ValueError):
        pv.character_camera(spec(0, 0, 0, 1024), np.eye(4), 1024, 768)   # another aspect
    with pytest.raises(ValueError):
        pv.similarity(np.diag([1.0, 2.0, 1.0, 1.0]))


# ---------------------------------------------------------------- pictures

def test_matte_from_alpha_white_and_black():
    yy, xx = np.mgrid[:64, :64]
    disc = (xx - 32) ** 2 + (yy - 32) ** 2 < 20 ** 2
    for bg in (1.0, 0.0):
        rgb = np.where(disc[..., None], np.array([0.6, 0.4, 0.3]), bg).astype(np.float32)
        fg, kind, colour = pv.matte(rgb, None)
        assert kind == "background" and abs(colour[0] - bg) < 1e-6
        assert (fg ^ disc).sum() <= 8
    fg, kind, _ = pv.matte(np.zeros((64, 64, 3), np.float32), disc.astype(np.float32))
    assert kind == "alpha" and (fg == disc).all()


def test_alignment_recovers_a_shift_and_scale():
    yy, xx = np.mgrid[:512, :512] + 0.5
    ref = ((xx - 256) / 120) ** 2 + ((yy - 250) / 200) ** 2 < 1
    ref |= (np.abs(xx - 256) < 200) & (np.abs(yy - 200) < 12)
    k, d = 1.02, np.array([3.0, -2.0])
    # picture at q shows the reference at p = c + (q - c - d) / k
    px = 256 + (xx - 256 - d[0]) / k
    py = 256 + (yy - 256 - d[1]) / k
    pic = ((px - 256) / 120) ** 2 + ((py - 250) / 200) ** 2 < 1
    pic |= (np.abs(px - 256) < 200) & (np.abs(py - 200) < 12)
    a = pv.align(ref, pic)
    assert abs(a["dx"] - 3.0) <= 0.5 and abs(a["dy"] + 2.0) <= 0.5 and abs(a["scale"] - 1.02) <= 0.005
    assert a["after"] < a["before"]


# ---------------------------------------------------------------- texels, matching, fill

def test_uv_raster_covers_each_texel_once():
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float64)
    tx = paint.rasterise_uv(uvs, np.array([[0, 1, 2], [0, 2, 3]]), 32)
    assert len(tx.index) == 32 * 32 and len(np.unique(tx.index)) == 32 * 32
    assert np.allclose(tx.bary.sum(1), 1, atol=1e-5)
    # v up: the texel in the top row lies at v near 1
    top = tx.index < 32
    p = paint.interpolate(tx, np.array([[0, 1, 2], [0, 2, 3]]), np.c_[uvs, np.zeros(4)])
    assert p[top, 1].min() > 0.95


def test_match_recovers_a_gain_and_leaves_dark_colours_dark():
    rng = np.random.default_rng(0)
    base = rng.uniform(0.55, 0.85, (5000, 3)).astype(np.float32)     # skin: a narrow band of values
    index = np.arange(5000)
    a = paint.ViewResult("a", index, base.copy(), np.ones(5000, np.float32), {}, "alpha", 1.0, 5000)
    b = paint.ViewResult("b", index, (base * 0.85).astype(np.float32), np.ones(5000, np.float32), {}, "alpha", 1.0, 5000)
    stats = paint.match([a, b], 5000)
    assert stats["after"] < 0.5 < stats["before"]
    assert np.allclose(a.gain / (0.85 * b.gain), 1.0, atol=0.01)
    assert np.allclose((a.gain + b.gain) / 2, 1.0, atol=0.01)        # the common scale stays
    black = np.array([0.05, 0.04, 0.04])
    assert np.all(black * b.gain < 0.08)                              # no offset lifts a dark colour


def test_unlight_removes_shading_and_keeps_detail():
    rng = np.random.default_rng(1)
    n = rng.normal(size=(20000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    albedo = np.full((20000, 3), [0.75, 0.6, 0.5])
    spot = rng.random(20000) < 0.03                                    # small dark marks (a mole, a brow)
    albedo[spot] = [0.35, 0.25, 0.2]
    # a picture's light: the lit side about 2.5 times the side turned from it
    shade = 0.65 + 0.35 * np.clip(n @ np.array([0.3, 0.8, 0.5]) / np.linalg.norm([0.3, 0.8, 0.5]), -1, 1)
    lit = paint.linear_to_srgb(paint.srgb_to_linear(albedo) * shade[:, None])
    out, removed = paint.unlight(lit.astype(np.float32), n, np.ones(20000), 1.0)
    before = paint.delta_e(lit[~spot], albedo[~spot]).std()
    after = paint.delta_e(out[~spot], albedo[~spot] * 0 + out[~spot].mean(0)).std()
    assert removed > 10.0 and after < 0.3 * before
    assert paint.delta_e(out[spot].mean(0), out[~spot].mean(0)) > 20.0  # the marks stay marks
    same, none = paint.unlight(lit.astype(np.float32), n, np.ones(20000), 0.0)
    assert none == 0.0 and np.array_equal(same, lit.astype(np.float32))


def test_harmonic_fill_runs_between_known_ends():
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [5, 6]])
    known = np.array([True, False, False, False, True, False, False])
    values = np.zeros((7, 3))
    values[4] = 1.0
    out = paint.harmonic_fill(7, edges, known, values, np.array([0.5, 0.5, 0.5]))
    assert np.allclose(out[:5, 0], [0, 0.25, 0.5, 0.75, 1.0])
    assert np.allclose(out[5:], 0.5)                                # nothing known: the tone


# ---------------------------------------------------------------- the bake against the truth

def _texel_truth(body, size):
    c, V = body
    tx = paint.rasterise_uv(c.uvs, c.face_uvs, size)
    pos = paint.interpolate(tx, c.faces, V)
    return tx, truth(pos)


def _views(body, transform, size, gains=None, shifts=None):
    c, V = body
    out = []
    for k, (az, el) in enumerate(RIG):
        rgb = render(V, c.faces, transform, az, el, size, shift=(shifts or {}).get(k, (0.0, 0.0)), gain=(gains or {}).get(k, 1.0))
        out.append(paint.View(spec(k, az, el, size), rgb.astype(np.float32) / 255.0, None))
    return out


def test_bake_matches_the_truth(body):
    c, V = body
    m = yaw(10.0, 1.7, [0.0, 0.8, 0.1])
    size, view_px = 1024, 512
    views = _views(body, m, view_px, gains={2: 0.9}, shifts={4: (2.0, -1.0)})
    # the truth is drawn without light, so none is divided out (unlight is tested on its own)
    baked = paint.bake(vertices=V, trust=np.ones(len(V)), faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions,
                       tone="#c89a80", views=views, transform=m, mold=(V, c.faces), size=size, delight=0.0)
    tx, want = _texel_truth(body, size)
    got = baked.albedo.reshape(-1, 3)[tx.index].astype(np.float64) / 255.0
    err = paint.delta_e(got, want)
    m_ = {r["id"]: r["value"] for r in baked.metrics}
    skin = np.isin(c.faces[tx.face], c.regions["skin"]).all(1)
    fingers = np.isin(c.faces[tx.face], np.r_[c.regions["fingers_l"], c.regions["fingers_r"], c.regions["toes_l"],
                                             c.regions["toes_r"]]).any(1)
    open_skin = skin & ~fingers
    print(f"painted {m_['painted']:.1f}%  ΔE open skin mean {err[open_skin].mean():.2f} p95 {np.percentile(err[open_skin], 95):.2f}"
          f"  all {err[skin].mean():.2f}  views {m_['viewDeltaBefore']:.2f}->{m_['viewDelta']:.2f}  seams {m_['seamDelta']:.2f}"
          f"  shift4 {m_['shift.view04']:.2f}")
    assert m_["views"] == 10
    assert m_["painted"] >= 75.0
    assert err[open_skin].mean() <= 3.0
    assert np.percentile(err[open_skin], 95) <= 8.0
    assert m_["viewDelta"] < m_["viewDeltaBefore"]
    assert m_["seamDelta"] <= paint.GATE_SEAM_DE
    assert abs(baked.summary["alignment"]["view04"]["dx"] - 2.0) <= 0.75
    assert abs(baked.summary["alignment"]["view04"]["dy"] + 1.0) <= 0.75
    assert all(g["ok"] for g in baked.gates)


def test_low_trust_continues_the_tone_from_trusted_skin(body):
    c, V = body
    m = yaw(0.0, 1.7, [0.0, 0.8, 0.1])
    trust = np.ones(len(V))
    hand = c.regions["hand_l"]
    trust[hand] = 0.0
    # the hand is drawn bright green in the views; it must not take that colour
    green = lambda p: np.where((np.linalg.norm(p[..., None, :] - V[hand][None], axis=-1).min(-1) < 0.004)[..., None],
                               np.array([0.1, 0.9, 0.1]), truth(p))
    views = [paint.View(spec(k, az, el, 384), render(V, c.faces, m, az, el, 384, colour=green).astype(np.float32) / 255.0, None)
             for k, (az, el) in enumerate(RIG[:4])]
    baked = paint.bake(vertices=V, trust=trust, faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions, tone="#c89a80",
                       views=views, transform=m, mold=(V, c.faces), size=512)
    tx = paint.rasterise_uv(c.uvs, c.face_uvs, 512)
    on_hand = np.isin(c.faces[tx.face], hand).all(1)
    rgb = baked.albedo.reshape(-1, 3)[tx.index[on_hand]].astype(np.float64) / 255
    assert rgb[:, 1].mean() < 0.6                                  # not the green drawn on the mitten
    from scipy.spatial import cKDTree

    arm = np.setdiff1d(c.regions["arm_l"], hand)
    near = arm[cKDTree(V[hand]).query(V[arm])[0] < 0.03]           # the wrist's ring of trusted skin
    assert len(near) > 10
    # the hand continues the wrist's baked colour (the views here are drawn without light, so the light removal's lift is in
    # both; unlight is tested on its own)
    ring = np.isin(c.faces[tx.face], near).all(1)
    wrist = baked.albedo.reshape(-1, 3)[tx.index[ring]].astype(np.float64) / 255
    assert paint.delta_e(rgb.mean(0), wrist.mean(0)) < 6.0


def test_no_views_is_one_tone(body):
    from anatomy.grow import carrier

    c, V = body
    feats = carrier.features()
    baked = paint.bake(vertices=V, trust=np.ones(len(V)), faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions,
                       tone="#c89a80", size=256, features=feats)
    tx = paint.rasterise_uv(c.uvs, c.face_uvs, 256)
    nose = np.flatnonzero(np.linalg.norm(V - V[feats["nostrils"]].mean(0), axis=1) < paint.NOSTRIL_REACH_M + 0.01)
    skin = np.isin(c.faces[tx.face], c.regions["skin"]).all(1) & ~np.isin(c.faces[tx.face], c.regions["mouth"]).any(1) \
        & ~np.isin(c.faces[tx.face], nose).any(1)
    assert (baked.albedo.reshape(-1, 3)[tx.index[skin]] == [0xc8, 0x9a, 0x80]).all()
    # the cavities: the mouth's bag deep inside and the nostrils' insides take a dark warm tone of the skin's own colour
    rgb = baked.albedo.reshape(-1, 3)[tx.index].astype(np.float64) / 255
    bag = np.isin(c.faces[tx.face], c.regions["mouth"]).all(1)
    cavity = paint.cavity_colour(paint.hex_rgb("#c89a80"))
    assert paint.luminance(cavity) < 0.3 * paint.luminance(paint.hex_rgb("#c89a80"))
    deep = bag & (paint.delta_e(rgb, cavity[None]) < 3.0)
    assert deep.sum() > 0.2 * bag.sum()
    inside = np.isin(c.faces[tx.face], nose).all(1) & (paint.luminance(rgb) < 0.6 * paint.luminance(paint.hex_rgb("#c89a80")))
    assert inside.sum() > 0
    m_ = {r["id"]: r["value"] for r in baked.metrics}
    assert m_["views"] == 0 and m_["painted"] == 0.0
    assert all(g["ok"] for g in baked.gates)
    tongue = np.isin(c.faces[tx.face], c.regions["tongue"]).all(1)
    assert (baked.albedo.reshape(-1, 3)[tx.index[tongue]] == [0xb5, 0x52, 0x5a]).all()


# ---------------------------------------------------------------- hair

HAIR_LIFT = 0.025


def hair_cap(body):
    """A cap over the top of the head, lifted HAIR_LIFT off the skin: (V, F) in the character frame."""
    c, V = body
    head = c.regions["head"]
    top = V[head, 1].max()
    on = np.zeros(len(V), bool)
    on[head[V[head, 1] > top - 0.09]] = True
    faces = c.faces[on[c.faces].all(1)].astype(np.int64)
    used = np.unique(faces)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    hv = V[used] + paint.vertex_normals(V, c.faces)[used] * HAIR_LIFT
    return hv, remap[faces]


def hair_truth(p):
    p = np.asarray(p, np.float64)
    return np.clip(np.stack([0.45 + 0.15 * np.sin(20 * p[..., 0]), 0.22 + 0.05 * p[..., 2], 0.12 + 0.0 * p[..., 1]], -1), 0, 1)


def with_hair(body, cap):
    """The mold with the cap: (V, F, the first face of the cap)."""
    c, V = body
    return np.r_[V, cap[0]], np.r_[c.faces, cap[1] + len(V)], len(c.faces)


def test_hair_is_coloured_from_the_views_and_hides_the_scalp(body):
    c, V = body
    cap = hair_cap(body)
    mv, mf, first = with_hair(body, cap)
    m = yaw(0.0, 1.7, [0.0, 0.8, 0.1])
    views = [paint.View(spec(k, az, el, 512), render(mv, mf, m, az, el, 512, first_hair_face=first).astype(np.float32) / 255.0, None)
             for k, (az, el) in enumerate(RIG)]
    baked = paint.bake(vertices=V, trust=np.ones(len(V)), faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions,
                       tone="#c89a80", views=views, transform=m, mold=(mv, mf), hair=cap, size=512)
    values = {r["id"]: r["value"] for r in baked.metrics}
    assert values["hairPainted"] >= 70.0          # the crown is seen only by the two raised views, and slantwise
    got = baked.hair_colours.astype(np.float64) / 255
    assert paint.delta_e(got, hair_truth(cap[0])).mean() <= 4.0
    # the skin under the cap is not painted with the hair's colour
    tx = paint.rasterise_uv(c.uvs, c.face_uvs, 512)
    used = np.unique(cap[1])
    head = c.regions["head"]
    under = np.isin(c.faces[tx.face], head[V[head, 1] > V[head, 1].max() - 0.06]).all(1)
    scalp = baked.albedo.reshape(-1, 3)[tx.index[under]].astype(np.float64) / 255
    assert paint.delta_e(scalp, hair_truth(paint.interpolate(tx, c.faces, V)[under])).mean() > 15.0
    assert len(used) == len(cap[0])


def test_hair_without_views_is_its_tone(body):
    c, V = body
    cap = hair_cap(body)
    baked = paint.bake(vertices=V, trust=np.ones(len(V)), faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions,
                       tone="#c89a80", hair=cap, hair_tone="#201810", size=256)
    assert (baked.hair_colours == [0x20, 0x18, 0x10]).all()
    assert {r["id"]: r["value"] for r in baked.metrics}["hairPainted"] == 0.0


# ---------------------------------------------------------------- portrait

def render_camera(V, F, to_world, fov_x, size, colour=truth):
    """The mesh from a camera-to-world matrix (OpenGL axes) and a horizontal field of view; RGB 0..1, white background, and
    the hit mask."""
    import open3d as o3d

    f = 0.5 * size / math.tan(0.5 * fov_x)
    i, j = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    d = np.stack([(i - size / 2) / f, -(j - size / 2) / f, -np.ones_like(i)], -1).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d = d @ to_world[:3, :3].T
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(V, np.float32)), o3d.core.Tensor(np.asarray(F, np.uint32)))
    eye = to_world[:3, 3]
    t = scene.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(eye, d.shape), d], 1).astype(np.float32)))["t_hit"].numpy()
    hit = np.isfinite(t)
    img = np.ones((size * size, 3))
    img[hit] = colour(eye + d[hit] * t[hit, None])
    return img.reshape(size, size, 3).astype(np.float32), hit.reshape(size, size)


def synthetic_portrait(body, size=768):
    """A close portrait of the posed carrier from a slightly turned camera, with the 68-point names the fit reads placed by
    projecting the skin's own features (and jaw points from the head's silhouette below the mouth)."""
    from anatomy.gpu import camera as cam
    from anatomy.grow import carrier, paint_portrait as pp

    c, V = body
    feats = pp.skin_features(V, carrier.features())
    centre = np.mean(list(feats.values()), axis=0)
    eye = centre + np.array([0.08, 0.03, 0.55])
    camera = {"toWorld": cam.look_at(eye, centre), "fovX": math.radians(26.0), "width": size, "height": size}
    rgb, hit = render_camera(V, c.faces, np.asarray(camera["toWorld"]).reshape(4, 4), camera["fovX"], size)
    px = {k: cam.project(camera, v[None])[0][0] for k, v in feats.items()}
    points = {"nose_3": px["nose_tip"], "jaw_8": px["chin"], "mouth_outer_0": px["mouth_R"], "mouth_outer_6": px["mouth_L"],
              "right_eye_0": px["eye_R_outer"], "right_eye_3": px["eye_R_inner"], "left_eye_0": px["eye_L_inner"],
              "left_eye_3": px["eye_L_outer"]}
    points.update({f"mouth_inner_{k}": px["mouth"] for k in range(8)})
    top, bottom = int(px["mouth"][1]), int(px["chin"][1])
    rows = np.linspace(top, bottom - 4, 6).astype(int)
    for k, r in enumerate(rows):
        cols = np.flatnonzero(hit[r])
        points[f"jaw_{2 + k}"] = np.array([cols.min() + 0.5, r + 0.5])
        points[f"jaw_{14 - k}"] = np.array([cols.max() + 0.5, r + 0.5])
    return rgb, points, camera


def test_portrait_camera_is_found_and_paints_the_face(body):
    c, V = body
    from anatomy.grow import carrier

    m = yaw(0.0, 1.7, [0.0, 0.8, 0.1])
    rgb, points, true_camera = synthetic_portrait(body)
    # small views: the face is a few pixels across in them, so the portrait, sharper and squarer on, must decide there
    views = [paint.View(spec(k, az, el, 384), render(V, c.faces, m, az, el, 384).astype(np.float32) / 255.0, None)
             for k, (az, el) in enumerate(RIG[:4])]
    baked = paint.bake(vertices=V, trust=np.ones(len(V)), faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions,
                       tone="#c89a80", views=views, transform=m, mold=(V, c.faces), size=1024, delight=0.0,
                       portrait=paint.Portrait(rgb, None, points), features=carrier.features())
    fit = baked.summary["portrait"]
    assert fit["used"] and fit["errorPct"] < 1.0 and fit["jawPairs"] >= 8
    tx = paint.rasterise_uv(c.uvs, c.face_uvs, 1024)
    face = np.isin(c.faces[tx.face], c.regions["face"]).all(1) & ~np.isin(c.faces[tx.face], c.regions["eye_l"]).any(1) \
        & ~np.isin(c.faces[tx.face], c.regions["eye_r"]).any(1) & ~np.isin(c.faces[tx.face], c.regions["lips"]).any(1)
    got = baked.albedo.reshape(-1, 3)[tx.index[face]] / 255.0
    pos = paint.interpolate(tx, c.faces, V)[face]
    front = pos[:, 2] > np.percentile(pos[:, 2], 40)                # the part of the face the portrait sees squarely
    to_portrait = paint.delta_e(got[front], truth(pos[front])).mean()
    assert to_portrait < 3.0, to_portrait
    values = {r["id"]: r["value"] for r in baked.metrics}
    assert values["portraitUsed"] == 1 and "share.portrait" not in values
    # it decides the face's front (what it sees within about 45°); the face region's sides and underside are the views'
    assert values["faceCarried"] > 30.0 and values["faceTexelsPerMm"] > 0.5


def test_a_portrait_that_does_not_fit_is_left_out(body):
    c, V = body
    from anatomy.grow import carrier

    m = yaw(0.0, 1.7, [0.0, 0.8, 0.1])
    rgb, points, _ = synthetic_portrait(body)
    bad = dict(points)
    bad["nose_3"], bad["jaw_8"] = points["jaw_8"], points["nose_3"]   # nose and chin swapped: no camera explains it
    bad["mouth_outer_0"] = points["mouth_outer_0"] + np.array([0.0, 60.0])
    views = [paint.View(spec(k, az, el, 256), render(V, c.faces, m, az, el, 256).astype(np.float32) / 255.0, None)
             for k, (az, el) in enumerate(RIG[:4])]
    baked = paint.bake(vertices=V, trust=np.ones(len(V)), faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions,
                       tone="#c89a80", views=views, transform=m, mold=(V, c.faces), size=256,
                       portrait=paint.Portrait(rgb, None, bad), features=carrier.features())
    values = {r["id"]: r["value"] for r in baked.metrics}
    assert values["portraitUsed"] == 0 and values["portraitError"] > 8.0
    assert "share.portrait" not in values and all(g["ok"] for g in baked.gates)


def test_shared_alignment_is_used_as_given(body):
    c, V = body
    m = yaw(0.0, 1.7, [0.0, 0.8, 0.1])
    views = [paint.View(spec(0, 0, 0, 512), render(V, c.faces, m, 0, 0, 512, shift=(3.0, 0.0)).astype(np.float32) / 255.0, None)]
    common = dict(vertices=V, trust=np.ones(len(V)), faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions,
                  tone="#c89a80", views=views, transform=m, mold=(V, c.faces), size=256)
    own = paint.bake(**common).summary["alignment"]["view00"]
    assert own["source"] == "measured" and abs(own["dx"] - 3.0) <= 0.75
    given = paint.bake(**common, landmarks={"views": {"view00": {"shiftPx": [1.0, -2.0], "scale": 1.01}}}).summary["alignment"]
    assert given["view00"]["source"] == "landmarks"
    assert (given["view00"]["dx"], given["view00"]["dy"], given["view00"]["scale"]) == (1.0, -2.0, 1.01)


def test_alignment_is_not_driven_by_thin_parts_or_what_keep_leaves_out():
    """Body and legs agree; thin fingers and strands drawn 7 px off do not move it, and a part `keep` excludes does not either."""
    yy, xx = np.mgrid[:512, :512] + 0.5
    body = (np.abs(xx - 256) < 60) & (yy > 100) & (yy < 300)
    legs = (np.abs(np.abs(xx - 256) - 30) < 18) & (yy >= 300) & (yy < 490)
    head = (xx - 256) ** 2 + (yy - 70) ** 2 < 30 ** 2
    fingers = lambda lift: np.any([(np.abs(xx - x0) < 1.5) & (np.abs(yy - (200 - lift)) < 40) for x0 in (150, 160, 352, 362)], 0)
    ref = body | legs | head | fingers(0)
    pic = body | legs | head | fingers(7)
    a = pv.align(ref, pic)
    assert abs(a["dx"]) <= 0.5 and abs(a["dy"]) <= 0.5 and abs(a["scale"] - 1) <= 0.003
    bun = lambda lift: (xx - 256) ** 2 + (yy - (35 - lift)) ** 2 < 22 ** 2            # a bun drawn higher
    ref2, pic2 = body | legs | head | bun(0), body | legs | head | bun(8)
    keep = yy > 60                                                                       # the caller's trusted parts
    b = pv.align(ref2, pic2, keep=keep)
    assert abs(b["dx"]) <= 0.5 and abs(b["dy"]) <= 0.5 and abs(b["scale"] - 1) <= 0.003


# ---------------------------------------------------------------- eyes

def eye_picture(iris=(0.42, 0.26, 0.14), white=(0.93, 0.92, 0.9), share=0.45, size=400, rng_seed=0):
    """Two drawn eyes on skin: an almond opening with a black liner, the white, an iris of known colour (a little texture), a
    black pupil and a catch light; the vision record's eye points on the opening."""
    rng = np.random.default_rng(rng_seed)
    img = np.ones((size, size, 3)) * np.array([0.92, 0.78, 0.72])
    yy, xx = np.mgrid[:size, :size] + 0.5
    points = {}
    for side, cx in (("right", 0.3 * size), ("left", 0.7 * size)):
        cy, half_w, half_h = 0.5 * size, 0.12 * size, 0.05 * size
        t = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        poly = np.stack([cx - half_w * np.cos(t), cy - half_h * np.sin(t) * 1.15], 1)      # 0 and 3 are the corners
        for k in range(6):
            points[f"{side}_eye_{k}"] = poly[k]
        opening = pv.polygon_mask(poly, size, size)
        liner = opening & ~ndimage_erode(opening, 3)
        img[opening] = white
        r_iris = share * half_w
        d = np.hypot(xx - cx, yy - cy)
        iris_px = opening & (d < r_iris)
        img[iris_px] = np.clip(np.array(iris) * (1 + 0.08 * rng.standard_normal((iris_px.sum(), 1))), 0, 1)
        img[opening & (d < 0.4 * r_iris)] = 0.02
        img[np.hypot(xx - cx - 0.3 * r_iris, yy - cy + 0.3 * r_iris) < 0.15 * r_iris] = 1.0
        img[liner] = 0.03
    return img.astype(np.float32), points


def ndimage_erode(mask, n):
    from scipy import ndimage

    return ndimage.binary_erosion(mask, iterations=n)


def test_eye_colours_are_measured_from_a_picture():
    from anatomy.grow import paint_eyes as pe

    iris, white = (0.42, 0.26, 0.14), (0.93, 0.92, 0.9)
    img, points = eye_picture(iris, white, 0.45)
    found = pe.measure(img, pe.from_landmarks(points), "portrait")
    assert found["source"] == "portrait" and found["agree"]
    assert paint.delta_e(paint.hex_rgb(found["irisColor"]), np.array(iris)) < 4.0
    assert paint.delta_e(paint.hex_rgb(found["scleraColor"]), np.array(white)) < 3.0
    assert abs(found["irisShare"] - 0.45) < 0.04
    # two different eyes: reported, the clearer one kept
    other, _ = eye_picture((0.15, 0.35, 0.55), white, 0.45)
    mixed = img.copy()
    mixed[:, 200:] = other[:, 200:]
    differ = pe.measure(mixed, pe.from_landmarks(points), "portrait")
    assert differ["agree"] is False and differ["irisDelta"] > 10.0
    # nothing to read
    assert pe.measure(img, [], "view") == {"source": "none"}
    tiny = {k: v * 0.02 for k, v in points.items()}
    assert pe.measure(img, pe.from_landmarks(tiny), "portrait") == {"source": "none"}


# ---------------------------------------------------------------- the op

def _job_folder(tmp_path, body, views, hair):
    from anatomy.grow import meshio

    c, V = body
    m = yaw(0.0, 1.7, [0.0, 0.8, 0.1])
    src = tmp_path / "in"
    src.mkdir()
    np.savez(src / "skin.npz", vertices=V, trust=np.ones(len(V)))
    mv, mf, first = V, c.faces, None
    if hair:
        cap = hair_cap(body)
        mv, mf, first = with_hair(body, cap)
        meshio.write_glb(src / "hair.glb", [meshio.Part("hair", *cap)])
    meshio.write_glb(src / "mold.glb", [meshio.Part("mold", mv, mf)])
    (src / "mold.json").write_text(json.dumps({"transform": m.tolist()}))
    if views:
        rows = []
        for k, (az, el) in enumerate(RIG[:views]):
            Image.fromarray(render(mv, mf, m, az, el, 512, first_hair_face=first)).save(src / f"view{k:02d}.png")
            rows.append({"id": f"view{k:02d}", "file": f"view{k:02d}.png", "azimuthDeg": az, "elevationDeg": el, "fovDeg": 20,
                         "distance": DISTANCE, "width": 512, "height": 512})
        (src / "cameras.json").write_text(json.dumps(rows))
    return src


@pytest.mark.parametrize("views,hair", [(4, False), (0, False), (4, True), (0, True)])
def test_op_writes_its_files(tmp_path, body, views, hair):
    from anatomy.grow import meshio
    from anatomy.grow.cli import run

    out = tmp_path / "out"
    result = run("grow_paint", _job_folder(tmp_path, body, views, hair), out, {"tone": "#c89a80", "hairTone": "#201810"},
                 quiet=True)
    assert result["views"] == views
    with Image.open(out / "albedo.png") as albedo:
        assert albedo.size == (paint.SIZE, paint.SIZE)
    with Image.open(out / "look.png") as sheet:
        assert sheet.width > 1000
    report = json.loads((out / "paint.metrics.json").read_text())
    values = {r["id"]: r["value"] for r in report["metrics"]}
    assert values["views"] == views and all(g["ok"] for g in report["gates"])
    if views:
        assert values["painted"] > 50.0
    parts = meshio.read_parts(out / "painted.glb")
    named = {p.name: p for p in parts}
    # the preview's eyeballs (eye_l, eye_r) come when an eye colour was measured
    assert sorted(set(named) - {"eye_l", "eye_r"}) == (["hair", "skin"] if hair else ["skin"]) and named["skin"].uv is not None
    assert (out / "hair.painted.glb").exists() == hair
    eyes = json.loads((out / "eyes.json").read_text())
    # a full-body view shows each eye a few pixels across, too small to read: no colours are made up
    assert eyes["source"] in ("view", "none") and (views or eyes == {"source": "none"})
    assert eyes["source"] == "none" or {"irisColor", "irisShare"} <= set(eyes)
    assert ("hairPainted" in values) == hair
    if hair:
        coloured = meshio.read_parts(out / "hair.painted.glb")
        assert [p.name for p in coloured] == ["hair"] and coloured[0].colors is not None
        if not views:
            # glTF keeps vertex colours linear in 8 bits (meshio), so a dark tone comes back a few steps off
            assert paint.delta_e(coloured[0].colors[:, :3].astype(np.float64), np.array([0x20, 0x18, 0x10]) / 255).max() < 4.0
        else:
            assert values["hairPainted"] > 50.0
    with pytest.raises(ValueError):
        run("grow_paint", tmp_path / "in", tmp_path / "bad", {"tone": "pink"}, quiet=True)


# ---------------------------------------------------------------- light level, bands, hair, portrait warp

def test_unlight_lifts_the_skin_to_full_light_at_any_strength():
    """An albedo is the colour under full light: whatever the strength, the light-removed median sits at the lit skin's level
    (never at the picture's median), and the strength only sets how much of the shading's variation goes."""
    rng = np.random.default_rng(2)
    n = rng.normal(size=(30000, 3))
    n[:, 2] = np.abs(n[:, 2])                                          # the half a camera sees
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    albedo = np.array([0.78, 0.62, 0.55])
    light = np.array([0.2, 0.5, 0.85]) / np.linalg.norm([0.2, 0.5, 0.85])
    shade = 0.35 + 0.65 * np.clip(n @ light, 0, 1)
    lit = paint.linear_to_srgb(paint.srgb_to_linear(albedo)[None] * shade[:, None]).astype(np.float32)
    truth_lum = paint.luminance(albedo)
    for strength in (0.6, 1.0):
        out, _ = paint.unlight(lit, n, np.ones(len(n)), strength)
        level = np.median(paint.luminance(out))
        assert level > np.median(paint.luminance(lit)) * 1.1
        assert abs(level / truth_lum - 1) < 0.08, (strength, level / truth_lum)
    partial = paint.luminance(paint.unlight(lit, n, np.ones(len(n)), 0.6)[0]).std()
    full = paint.luminance(paint.unlight(lit, n, np.ones(len(n)), 1.0)[0]).std()
    assert full < partial < paint.luminance(lit).std()


def test_bands_hide_a_level_step_between_views(body):
    """Two views of the same skin at levels 18 % apart, each seeing its own side with an overlap: the winner-takes-the-texel
    blend shows the step across their boundary; the banded blend spreads it over the overlap."""
    c, V = body
    size = 512
    tx = paint.rasterise_uv(c.uvs, c.face_uvs, size)
    pos = paint.interpolate(tx, c.faces, V)
    truth_rgb = truth(pos) * 0.85
    truth_rgb[::7] *= 0.9                                              # fine detail every view shows
    x = pos[:, 0]
    results = []
    for k, (side, gain) in enumerate(((x < 0.03, 1.15), (x > -0.03, 0.97))):
        idx = np.flatnonzero(side)
        w = np.clip((0.03 + (x[idx] if k else -x[idx])) / 0.2, 0.05, 1.0).astype(np.float32)
        results.append(paint.ViewResult(f"v{k}", idx, np.clip(truth_rgb[idx] * gain, 0, 1).astype(np.float32), w, {}, "alpha",
                                        1.0, len(idx)))
    edges = paint.edges_of(c.faces)
    steps = {}
    for name in ("hard", "bands"):
        if name == "hard":
            colour, best, owner = paint.blend(results, len(tx.index))
        else:
            colour, best, owner = paint.blend_bands(results, tx, c.faces, len(V), edges)
        image = np.zeros((size * size, 3), np.float32)
        image[tx.index] = colour
        covered = np.zeros(size * size, bool)
        covered[tx.index] = True
        image = paint.gutter(image.reshape(size, size, 3), covered.reshape(size, size))
        painted = best > 0
        steps[name] = paint.owner_step(image, tx, owner, painted & (owner >= 0), c.faces, V)
    print(steps)
    assert steps["bands"][0] < 0.5 * steps["hard"][0] and steps["bands"][1] < 0.7 * steps["hard"][1]


def test_hair_matte_takes_the_hair_and_leaves_the_brows():
    """A picture: skin, a dark hair mass partly over where the hair solid shows (and hanging well past it), and a dark brow a
    few pixels from the hair: the matte takes all the hair and none of the brow."""
    size = 256
    yy, xx = np.mgrid[:size, :size] + 0.5
    rgb = np.ones((size, size, 3), np.float32) * np.array([0.92, 0.78, 0.72], np.float32)
    hair = (yy < 90) | ((xx < 40) & (yy < 200))
    brow = (np.abs(yy - 110) < 5) & (xx > 44) & (xx < 110)
    rgb[hair] = [0.08, 0.06, 0.05]
    rgb[brow] = [0.12, 0.09, 0.08]
    seeds = (yy < 70) | ((xx < 30) & (yy < 150))                       # the solid: a little smaller than the drawn hair
    fg = np.ones((size, size), bool)
    hair_lab = paint.srgb_to_lab(np.array([0.08, 0.06, 0.05]))
    skin_lab = paint.srgb_to_lab(np.array([0.92, 0.78, 0.72]))
    matte = pv.hair_matte(rgb, fg, seeds, skin_lab, hair_lab, 6.0)
    assert matte[hair].mean() > 0.99
    assert matte[brow & (xx > 50)].mean() < 0.01
    assert matte[~hair & ~brow & (yy > 130) & (xx > 60)].mean() == 0.0


def test_hair_hides_the_skin_behind_it(body):
    """The cap's hair in the views never colours the skin under it or around it; the share of hair-coloured skin near the hair
    is measured and gated (the skin here is one tone with a little variation, as a character's is)."""
    c, V = body
    cap = hair_cap(body)
    mv, mf, first = with_hair(body, cap)
    m = yaw(0.0, 1.7, [0.0, 0.8, 0.1])
    skin = lambda p: np.array([0.86, 0.7, 0.62]) + 0.03 * (truth(p) - 0.5)
    views = [paint.View(spec(k, az, el, 384), render(mv, mf, m, az, el, 384, colour=skin, first_hair_face=first)
                        .astype(np.float32) / 255.0, None) for k, (az, el) in enumerate(RIG)]
    baked = paint.bake(vertices=V, trust=np.ones(len(V)), faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions,
                       tone="#c89a80", views=views, transform=m, mold=(mv, mf), hair=cap, size=512)
    values = {r["id"]: r["value"] for r in baked.metrics}
    assert values["hairHidden"] > 0.5 and values["hairOnSkin"] <= paint.GATE_HAIR_PCT
    assert {g["id"]: g["ok"] for g in baked.gates}["hairOnSkin"]


def test_portrait_warp_lands_each_feature_on_the_skin(body):
    """A portrait whose mouth is drawn lower and wider than the skin's: no camera explains it, the warp lands the mouth's
    points on the skin's mouth, and a camera with one wrong point is refused with the reason."""
    from anatomy.grow import carrier, paint_portrait as pp

    c, V = body
    rgb, points, _ = synthetic_portrait(body)
    moved = dict(points)
    for name in ("mouth_outer_0", "mouth_outer_6"):
        moved[name] = points[name] + np.array([-14.0 if name.endswith("_0") else 14.0, 10.0])
    for k in range(8):
        moved[f"mouth_inner_{k}"] = points[f"mouth_inner_{k}"] + np.array([0.0, 10.0])
    image = pp.image_features(moved)
    fit = pp.fit(image, pp.skin_features(V, carrier.features()), rgb.shape[1], rgb.shape[0])
    assert fit["used"] and fit["groups"]["mouth"] > 2.0
    assert fit["warped"]["mouth"] < 0.5 * fit["groups"]["mouth"] and fit["warped"]["mouth"] < 2.0
    from anatomy.gpu import camera as cam

    skin = pp.skin_features(V, carrier.features())
    for name in ("mouth_R", "mouth_L"):
        q = fit["warp"](cam.project(fit["camera"], skin[name][None])[0])[0]
        assert np.linalg.norm(q - image[name]) < 0.03 * fit["eyeSpacingPx"]
    bad = dict(points)
    bad["nose_3"] = points["nose_3"] + np.array([0.0, -0.8 * fit["eyeSpacingPx"]])
    refused = pp.fit(pp.image_features(bad), skin, rgb.shape[1], rgb.shape[0])
    assert not refused["used"] and "nose_tip" in refused["reason"]


# ---------------------------------------------------------------- blotches: lone untrusted vertices, slanted rims, the portrait's edge, the brows

def test_trust_closing_lifts_a_lone_untrusted_vertex_and_keeps_a_region():
    """A grid of vertices: one untrusted vertex amid trusted skin is lifted (its ring of faces is not left out of every view);
    an untrusted region keeps its edge."""
    k = 12
    ids = np.arange(k * k).reshape(k, k)
    faces = np.concatenate([np.stack([ids[:-1, :-1].ravel(), ids[1:, :-1].ravel(), ids[:-1, 1:].ravel()], 1),
                            np.stack([ids[1:, :-1].ravel(), ids[1:, 1:].ravel(), ids[:-1, 1:].ravel()], 1)])
    edges = paint.edges_of(faces)
    values = np.ones(k * k)
    values[ids[3, 3]] = 0.0                                             # a lone dip
    values[ids[:, 7:]] = 0.0                                            # a region (a hand)
    out = paint.close_rings(values, edges)
    assert out[ids[3, 3]] == 1.0
    assert (out[ids[:, 7:]] == 0.0).all() and (out[ids[:, :6]] == 1.0).all()


def test_brow_lines_lie_on_the_skin_in_front():
    """Brow vertices in the fold behind the ridge are carried forward to the skin a picture sees."""
    xs, ys = np.meshgrid(np.linspace(-0.1, 0.1, 21), np.linspace(-0.1, 0.1, 21))
    V = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, 0.12)]
    ids = np.arange(xs.size).reshape(xs.shape)
    F = np.concatenate([np.stack([ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, :-1].ravel()], 1),
                        np.stack([ids[1:, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel()], 1)])
    hidden = np.array([[0.01, 0.0, 0.10], [0.02, 0.005, 0.098], [0.03, 0.0, 0.10]])  # a fold two centimetres behind
    V2 = np.r_[V, hidden]
    feats = {"brow_L": np.arange(len(V), len(V2))}
    lines = paint.brow_lines(V2, F, feats)
    assert len(lines) == 1 and np.allclose(lines[0][:, 2], 0.12, atol=1e-5)
    zone = paint.dark_zone(V2, F, {}, feats)
    near = np.linalg.norm(V[:, :2] - [0.02, 0.0], axis=1) < 0.012
    assert zone[:len(V)][near].all()                                     # the skin over the brow is the brows' zone


def _plane(k=40, size=0.2):
    xs, ys = np.meshgrid(np.linspace(0, size, k), np.linspace(0, size, k))
    V = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    ids = np.arange(xs.size).reshape(xs.shape)
    F = np.concatenate([np.stack([ids[:-1, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, :-1].ravel()], 1),
                        np.stack([ids[1:, :-1].ravel(), ids[:-1, 1:].ravel(), ids[1:, 1:].ravel()], 1)])
    uv = V[:, :2] / size
    return V, F, uv


def test_a_sharp_view_does_not_claim_skin_it_sees_at_a_slant():
    """View a, sharp (weight 1 where it sees square), sees a band at a slant (weight 0.05) and draws it pale (a rim light);
    view b sees the band squarely at a modest weight (0.25) with the skin's colour: the band takes b's colour."""
    V, F, uv = _plane()
    tx = paint.rasterise_uv(uv, F, 256)
    pos = paint.interpolate(tx, F, V)
    x = pos[:, 0]
    skin = np.array([0.7, 0.55, 0.5], np.float32)
    band = (x > 0.10) & (x < 0.13)
    ia = np.flatnonzero(x < 0.13)
    wa = np.where(band[ia], 0.05, 1.0).astype(np.float32)
    ca = np.where(band[ia, None], np.float32(0.95), skin[None]).astype(np.float32)
    ib = np.flatnonzero(x > 0.08)
    a = paint.ViewResult("a", ia, ca, wa, {}, "alpha", 1.0, len(ia))
    b = paint.ViewResult("b", ib, np.tile(skin, (len(ib), 1)), np.full(len(ib), 0.25, np.float32), {}, "alpha", 0.25, len(ib))
    colour, _, owner = paint.blend_bands([a, b], tx, F, len(V), paint.edges_of(F))
    mid_band = (x > 0.112) & (x < 0.12)
    assert paint.delta_e(colour[mid_band].mean(0), skin).max() < 3.0, colour[mid_band].mean(0)
    assert (owner[mid_band] == 1).mean() > 0.9


def test_a_closeup_takes_the_views_tone_and_keeps_its_detail_without_an_edge():
    """A close-up (the portrait) of the middle of a plane, drawn 25 % brighter and pinker than the views, with fine detail they
    lack, its share ramping from its edge: the baked level at its edge and inside is the views' (no step), its detail is there
    in the middle, and a mark of its own colour a centimetre across keeps its colour against the skin about it."""
    V, F, uv = _plane(60, 0.2)
    tx = paint.rasterise_uv(uv, F, 384)
    pos = paint.interpolate(tx, F, V)
    skin = np.array([0.6, 0.65, 0.8])
    every = np.arange(len(tx.index))
    view = paint.ViewResult("v", every, np.tile(skin, (len(every), 1)).astype(np.float32), np.full(len(every), 0.5, np.float32),
                            {}, "alpha", 1.0, len(every))
    r = np.linalg.norm(pos[:, :2] - 0.1, axis=1)
    inside = np.flatnonzero(r < 0.07)
    detail = 0.04 * np.sign(np.sin(pos[inside, 0] * 900.0))
    mark = np.linalg.norm(pos[inside, :2] - [0.1, 0.1], axis=1) < 0.005
    drawn = np.clip(skin * np.array([1.3, 1.2, 1.15]) + detail[:, None], 0, 1)
    drawn[mark] = [0.3, 0.2, 0.2]
    close = paint.ViewResult("portrait", inside, drawn.astype(np.float32), np.ones(len(inside), np.float32), {}, "alpha", 1.0,
                             len(inside))
    share = paint.portrait_share(np.clip((0.07 - r[inside]) / 0.03, 0, 1))
    colour, _, owner = paint.blend_bands([view, close], tx, F, len(V), paint.edges_of(F), closeup=(1, share), vertices=V)
    ring = (r > 0.035) & (r < 0.045)
    edge = (r > 0.06) & (r < 0.075)
    for part in (ring, edge):
        assert paint.delta_e(colour[part].mean(0), skin) < 3.0, colour[part].mean(0)
    middle = (r < 0.03) & (np.linalg.norm(pos[:, :2] - 0.1, axis=1) > 0.01)
    assert colour[middle].std(axis=0).max() > 0.025                      # its detail is kept
    # the mark keeps its contrast against the skin about it (both take the same gain toward the views' tone)
    d = np.linalg.norm(pos[:, :2] - [0.1, 0.1], axis=1)
    baked = paint.luminance(colour[d < 0.003].mean(0)) / paint.luminance(colour[(d > 0.008) & (d < 0.012)].mean(0))
    dd = np.linalg.norm(pos[inside, :2] - [0.1, 0.1], axis=1)
    want = paint.luminance(drawn[dd < 0.003].mean(0)) / paint.luminance(drawn[(dd > 0.008) & (dd < 0.012)].mean(0))
    assert abs(baked / want - 1.0) < 0.2, (baked, want)
    assert (owner[r < 0.03] == 1).mean() > 0.9 and (owner[r > 0.07] == 0).all()


def test_a_view_that_draws_something_else_there_gives_way():
    """Three views of the same skin; the heaviest draws a dark eye on a patch where the other two draw skin (its drawn eye lands
    beside the skin's): the patch takes the skin's colour, measured against the views' median, not their mean."""
    V, F, uv = _plane()
    tx = paint.rasterise_uv(uv, F, 256)
    pos = paint.interpolate(tx, F, V)
    skin = np.array([0.7, 0.75, 0.85], np.float32)
    every = np.arange(len(tx.index))
    patch = np.linalg.norm(pos[:, :2] - 0.1, axis=1) < 0.02
    drawn = np.tile(skin, (len(every), 1))
    drawn[patch] = [0.1, 0.08, 0.06]
    views = [paint.ViewResult("eye", every, drawn.astype(np.float32), np.full(len(every), 0.3, np.float32), {}, "alpha", 1.0,
                              len(every))]
    views += [paint.ViewResult(f"v{k}", every, np.tile(skin, (len(every), 1)), np.full(len(every), 0.2, np.float32), {}, "alpha",
                               1.0, len(every)) for k in range(2)]
    colour, _, _ = paint.blend_bands(views, tx, F, len(V), paint.edges_of(F))
    core = np.linalg.norm(pos[:, :2] - 0.1, axis=1) < 0.012
    assert paint.delta_e(colour[core].mean(0), skin) < 4.0, colour[core].mean(0)


def test_what_the_openings_show_is_left_out_of_the_portrait():
    """The portrait's eye openings and the mouth between the lips (its own points) are masked, grown over the rim; the lids and
    the lips about them are not."""
    t = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    points = {f"right_eye_{k}": np.array([100 - 30 * np.cos(a), 100 - 12 * np.sin(a)]) for k, a in enumerate(t)}
    points.update({f"left_eye_{k}": np.array([200 - 30 * np.cos(a), 100 - 12 * np.sin(a)]) for k, a in enumerate(t)})
    m = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    points.update({f"mouth_inner_{k}": np.array([150 - 40 * np.cos(a), 200 - 4 * np.sin(a)]) for k, a in enumerate(m)})
    mask = paint.openings_portrait(points, 300, 300)
    assert mask[100, 100] and mask[100, 200] and mask[200, 150]
    assert not mask[80, 100] and not mask[120, 100]                     # the lids above and below
    assert not mask[190, 150] and not mask[210, 150]                    # the lips


# ---------------------------------------------------------------- the brows, the lids, the eyes of the preview, the lines in the albedo

def test_the_warp_carries_the_brows_onto_the_skins_brow_line(body):
    """Brows drawn a tenth of the eyes' spacing above the skin's brow line, as a sculpt's ridge differs from a drawing's: the
    camera is not bent by them (they are never fitted to it), the warp lands them on the brow line, and the eyes stay put."""
    from anatomy.gpu import camera as cam
    from anatomy.grow import carrier, paint_portrait as pp

    c, V = body
    feats = carrier.features()
    rgb, points, true_camera = synthetic_portrait(body)
    skin = pp.skin_features(V, feats)
    assert "brow_R_0" in skin and "brow_L_4" in skin
    shifted = dict(points)
    iod = float(np.linalg.norm(points["right_eye_0"] - points["left_eye_3"]))
    for side, label in (("R", "right"), ("L", "left")):
        for k in range(5):
            shifted[f"{label}_brow_{k}"] = cam.project(true_camera, skin[f"brow_{side}_{k}"][None])[0][0] \
                + np.array([0.0, -0.12 * iod])
    fit = pp.fit(pp.image_features(shifted), skin, rgb.shape[1], rgb.shape[0])
    assert fit["used"]
    assert fit["groups"]["brows"] > 8.0, fit["groups"]            # the camera alone misses them by a tenth of the eyes' spacing
    assert fit["warped"]["brows"] < 2.0, fit["warped"]            # the warp lands them on the brow line
    assert fit["warped"]["eyes"] < 2.0                            # and does not carry the eyes off theirs


def test_eyeball_colours_draw_a_white_an_iris_and_a_pupil():
    from anatomy.grow import paint_eyes as pe

    angle = pe.iris_angle(0.6, 0.030, 0.012)
    assert angle == pytest.approx(math.asin(0.75))
    assert pe.iris_angle(5.0, 0.030, 0.012) <= pe.IRIS_MAX_RAD             # a mismeasured iris is capped
    iris = np.array([0.25, 0.45, 0.30])
    white = np.array([0.9, 0.9, 0.88])
    theta = np.array([0.0, 0.5 * angle, 0.93 * angle, 1.3 * angle])
    pts = np.stack([np.sin(theta), np.zeros(4), np.cos(theta)], axis=1)
    got = pe.eyeball_colours(pts, np.zeros(3), np.array([0.0, 0.0, 1.0]), iris, white, angle)
    assert got[0].max() < 0.1                                              # the pupil
    assert paint.delta_e(got[1], iris) < 25.0 and got[1].argmax() == 1      # the iris, in its colour
    assert got[2].sum() < got[1].sum()                                      # the dark limbal edge
    assert np.allclose(got[3], white, atol=0.02)                            # the white
    verts, faces, uv, texture = pe.eyeball_mesh(0.012, iris, white, angle)
    assert verts.shape[1] == 3 and faces.max() < len(verts) and uv.min() >= 0.0 and uv.max() <= 1.0
    assert np.linalg.norm(verts, axis=1).max() == pytest.approx(0.012 * pe.BALL_GROW)
    assert texture.shape == (*pe.BALL_TEXTURE, 3) and texture[0].max() < 30        # the pole, the gaze, is the pupil


def test_the_liner_is_read_from_the_ring_about_the_openings():
    from anatomy.grow import paint_eyes as pe

    t = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    poly = np.array([[150 - 40 * np.cos(a), 150 - 14 * np.sin(a)] for a in t])
    plain = np.full((300, 300, 3), 0.8, np.float32)
    assert pe.measure_liner(plain, [(poly, (poly[0], poly[3]))]) == {}      # a ring of one tone has no liner
    drawn = plain.copy()
    centre = poly.mean(axis=0)
    ring = pv.polygon_mask(centre + 1.35 * (poly - centre), 300, 300) & ~pv.polygon_mask(centre + 1.12 * (poly - centre), 300, 300)
    drawn[ring] = [0.08, 0.06, 0.05]
    found = pe.measure_liner(drawn, [(poly, (poly[0], poly[3]))])
    assert found["linerColor"] == "#140f0d" and 0.01 < found["linerShare"] < pe.LINER_MAX_SHARE


def test_edge_steps_find_a_line_and_not_noise():
    rng = np.random.default_rng(1)
    base = np.full((96, 96, 3), 0.6) + rng.normal(0, 0.01, (96, 96, 3))
    covered = np.ones((96, 96), bool)
    none = np.zeros((96, 96), bool)
    share, count = paint.edge_steps(np.clip(base, 0, 1).astype(np.float32), covered, none)
    assert share < 0.01, share                                              # noise and pores average out
    lined = base.copy()
    lined[:, 48:] += 0.08                                                    # a tone step of about 6 dE down the middle
    share, count = paint.edge_steps(np.clip(lined, 0, 1).astype(np.float32), covered, none)
    assert 0.03 < share < 0.15 and count > 96                                 # a band the width of the windows about the line
    ex = np.zeros((96, 96), bool)
    ex[:, 30:70] = True
    img = np.clip(lined, 0, 1).astype(np.float32)
    assert (paint.step_hits(img, covered) & ~ex)[:, 40:56].sum() < 20 and paint.edge_steps(img, covered, ex)[1] < 100     # the features' own edges are left out
    holes = covered.copy()
    holes[:, 44:52] = False                                                  # a step across a gap in the layout is a seam, not this
    assert paint.step_hits(np.clip(lined, 0, 1).astype(np.float32), holes)[:, 36:60].sum() < 100      # (a few noise hits; the line's band is 700)


def test_a_smear_past_the_lash_line_is_measured(body):
    """measure_albedo: skin everywhere has no dark lid; the lid darkened past the lash band does, the band itself does not."""
    from anatomy.grow import carrier

    c, V = body
    feats = carrier.features()
    tx = paint.rasterise_uv(c.uvs, c.face_uvs, 2048)
    skin = np.tile(np.array([200, 160, 140], np.uint8), (2048 * 2048, 1))
    rows, _, dist = paint._rim_distance(V, c.faces, tx, c.regions, feats)
    assert len(rows) > 50
    clean = paint.measure_albedo(skin.reshape(2048, 2048, 3), tx, V, c.faces, c.regions, feats)
    assert clean["lidDarkPct"] == 0.0 and clean["stepPct"] < 0.5
    smeared = skin.copy()
    smeared[tx.index[rows[dist > paint.LASH_BAND_M + paint.LASH_RAMP_M]]] = [60, 50, 45]
    dirty = paint.measure_albedo(smeared.reshape(2048, 2048, 3), tx, V, c.faces, c.regions, feats)
    assert dirty["lidDarkPct"] > 90.0, dirty
    lashes = skin.copy()
    lashes[tx.index[rows[dist <= paint.LASH_BAND_M]]] = [20, 18, 16]
    assert paint.measure_albedo(lashes.reshape(2048, 2048, 3), tx, V, c.faces, c.regions, feats)["lidDarkPct"] == 0.0


# ---------------------------------------------------------------- the dense face (paint_face)

def full_points(body, size=768):
    """`synthetic_portrait`'s portrait with the eyes' six points, the brows' five (15 mm over each eye's middle) and the mouth's
    twelve outer points, all projected from the skin by the true camera."""
    from anatomy.gpu import camera as cam
    from anatomy.grow import carrier, paint_portrait as pp

    rgb, points, camera = synthetic_portrait(body, size)
    c, V = body
    feats = carrier.features()
    seam = V[feats["lip_line_upper"]]
    seam = seam[np.argsort(seam[:, 0])]
    at = lambda share: seam[min(int(share * (len(seam) - 1)), len(seam) - 1)]  # noqa: E731
    # the picture's lip line: corners and three points along it, above and below (the lips meet along one line)
    for k, share in enumerate((0.0, 0.25, 0.5, 0.75, 1.0, 0.75, 0.5, 0.25)):
        points[f"mouth_inner_{k}"] = cam.project(camera, at(share)[None])[0][0]
    for side, label in (("R", "right"), ("L", "left")):
        rim = V[feats[f"eye_opening_{side}"]]
        a, b = rim[np.argmin(rim[:, 0])], rim[np.argmax(rim[:, 0])]
        mid_y = 0.5 * (a[1] + b[1])
        upper, lower = rim[rim[:, 1] > mid_y], rim[rim[:, 1] <= mid_y]
        pick = lambda ring, share: ring[np.argmin(np.abs(ring[:, 0] - (a[0] + share * (b[0] - a[0]))))]  # noqa: E731
        ring = [a, pick(upper, 1 / 3), pick(upper, 2 / 3), b, pick(lower, 2 / 3), pick(lower, 1 / 3)]
        for k, v in enumerate(ring):
            points[f"{label}_eye_{k}"] = cam.project(camera, v[None])[0][0]
        centre = rim.mean(axis=0)
        for k in range(5):
            over = np.array([centre[0] + (k - 2) * 0.009, centre[1] + 0.015 + 0.002 * (2 - abs(k - 2)), centre[2]])
            points[f"{label}_brow_{k}"] = cam.project(camera, over[None])[0][0]
    return rgb, points, camera


def test_eye_arcs_pair_the_opening_with_the_liner_outside_it(body):
    from anatomy.grow import carrier, paint_face as pf

    c, V = body
    _, points, _ = full_points(body)
    up, low = pf.eye_arcs_image(points, "R")
    assert up.shape == low.shape == (pf.ARC_POINTS, 2)
    p = np.array([points[f"right_eye_{k}"] for k in range(6)])
    width = np.linalg.norm(p[3] - p[0])
    # the arcs run from the picture's left corner to its right and the upper lies above the lower
    assert (np.diff(up[:, 0]) > 0).all() and (np.diff(low[:, 0]) > 0).all() and (up[:, 1] < low[:, 1]).all()
    # the upper arc is moved in (down the picture) by the liner's share of the width at its middle; the lower barely
    plain = pf._closed_arc(p[[0, 1, 2, 3]], np.arange(1, pf.ARC_POINTS + 1) / (pf.ARC_POINTS + 1.0))
    assert abs((up - plain)[:, 1].max() - pf.LINER_DROP * width) < 0.05 * pf.LINER_DROP * width * 3
    su, sl, lo, hi = pf.eye_arcs_skin(V, carrier.features()["eye_opening_R"])
    assert su.shape == sl.shape == (pf.ARC_POINTS, 3) and (np.diff(su[:, 0]) > 0).all() and (su[:, 1] > sl[:, 1]).all()
    assert lo[0] < su[0, 0] and su[-1, 0] < hi[0]


def test_brows_are_paired_over_the_eyes_at_the_portraits_offset(body):
    from anatomy.grow import carrier, paint, paint_portrait as pp, paint_face as pf

    c, V = body
    _, points, _ = full_points(body)
    feats = carrier.features()
    scene = paint.make_scene(V, c.faces)
    matched = pf.pairs(points, pp.image_features(points), pp.skin_features(V, feats), V, feats, None,
                       lambda p: paint.front_surface(V, c.faces, p, scene))
    assert matched["brows"] == "the portrait's proportions" and matched["jaw"] is None
    for side in ("R", "L"):
        eye_y = V[feats[f"eye_opening_{side}"]][:, 1].mean()
        height = np.mean([matched["skin"][f"brow_{side}_{k}"][1] for k in range(5)]) - eye_y
        assert abs(height - 0.0165) < 0.002, height          # 15 mm plus the arch's mean, whatever the carrier's own brow lies at
    assert all(f"eye_R_u{k}" in matched["skin"] and f"eye_R_l{k}" in matched["image"] for k in range(pf.ARC_POINTS))
    assert "eye_R_1" not in matched["image"] and f"lip_seam_{pf.SEAM_POINTS - 1}" in matched["skin"]


def test_a_marked_portrait_pixel_lands_on_its_face_vertex(body):
    """The fitted warp carries each skin point to the portrait pixel it is drawn at; a mark painted there is what the skin's
    vertex takes through `paint_face.paint`."""
    from anatomy.grow import carrier, paint, paint_portrait as pp, paint_face as pf
    from anatomy.gpu import camera as cam

    c, V = body
    rgb, points, true_camera = full_points(body)
    feats = carrier.features()
    scene = paint.make_scene(V, c.faces)
    matched = pf.pairs(points, pp.image_features(points), pp.skin_features(V, feats), V, feats, None,
                       lambda p: paint.front_surface(V, c.faces, p, scene))
    vn = paint.vertex_normals(V, c.faces)
    head = np.flatnonzero(np.isin(np.arange(len(V)), np.concatenate([c.regions["head"], c.regions["face"]])))
    fit = pp.fit(matched["image"], matched["skin"], rgb.shape[1], rgb.shape[0], contour=(V, vn, head))
    assert fit["used"], fit["reason"]
    # a cheek vertex (in no pair): the warp puts it where the true camera draws it
    cheek = int(np.argmin(np.linalg.norm(V - (V[feats["nose_tip"]].mean(axis=0) + [0.04, -0.02, -0.02]), axis=1)))
    want = cam.project(true_camera, V[cheek][None])[0][0]
    got = pf.carry(fit, V[cheek][None])[0]
    assert np.linalg.norm(got - want) < 0.02 * fit["eyeSpacingPx"]
    # a mark there is the vertex's colour
    marked = rgb.copy()
    x, y = int(got[0]), int(got[1])
    marked[y - 6:y + 6, x - 6:x + 6] = [0.0, 0.8, 0.0]
    rays = pv.pixel_rays(fit["camera"])
    depth, _ = pv.depth_map(scene, fit["camera"], rays)
    ids = np.array([cheek] + list(c.regions["face"][:50]))
    res = pf.paint(rgb=marked, points=points, fit=fit, px_per_mm=0.5 * fit["eyeSpacingPx"] / 29.0, positions=V[ids], normals=vn[ids],
                   skin_depth=depth, excluded=np.zeros(len(ids)), base=np.full((len(ids), 3), 0.5, np.float32), delight=0.0)
    assert res["share"][0] > 0.9 and res["colour"][0][1] > res["colour"][0][0] + 0.2


def test_face_paint_leaves_the_views_without_an_edge_and_keeps_the_detail():
    """A flat patch facing the camera, the portrait darker than the views and with a thin dark stripe, the left of it hair: the
    portrait comes to the views' level, the stripe stays a dark line in it, and the hair's edge is a ramp, not a step."""
    from anatomy.gpu import camera as cam
    from anatomy.grow import paint_face as pf

    size = 400
    eye, centre = np.array([0.0, 0.0, 0.5]), np.array([0.0, 0.0, 0.0])
    camera = {"toWorld": cam.look_at(eye, centre), "fovX": math.radians(20.0), "width": size, "height": size}
    xs, ys = np.meshgrid(np.linspace(-0.05, 0.05, 101), np.linspace(-0.05, 0.05, 101))
    P = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    N = np.tile([0.0, 0.0, 1.0], (len(P), 1))
    rgb = np.full((size, size, 3), 0.50, np.float32)
    mid = size // 2
    rgb[mid - 2:mid + 2, :] = 0.05                                                  # a dark stripe along the picture's middle row
    hair = np.zeros((size, size), bool)
    hair[:, :int(cam.project(camera, np.array([[-0.02, 0.0, 0.0]]))[0][0, 0])] = True
    px_per_mm = 0.5 * size / math.tan(math.radians(10.0)) / 500.0
    res = pf.paint(rgb=rgb, points={}, fit={"camera": camera, "warp": lambda q: q}, px_per_mm=px_per_mm, positions=P, normals=N,
                   skin_depth=np.full((size, size), 0.5, np.float32), excluded=np.zeros(len(P)),
                   base=np.full((len(P), 3), 0.62, np.float32), delight=0.0, hair=hair)
    colour = res["colour"].reshape(101, 101, 3)
    share = res["share"].reshape(101, 101)
    assert (share[:, 90:] > 0.99).all() and (share[:, :20] < 0.01).all()
    assert np.allclose(res["gain"], paint.srgb_to_linear(np.array([0.62])) / paint.srgb_to_linear(np.array([0.50])), atol=0.01)   # in linear light
    plain = colour[10, 70:, 1]
    assert np.allclose(plain, 0.62, atol=0.02)                                      # the portrait, brought to the views' level
    assert colour[50, 70:, 1].max() < 0.2                                          # the stripe is a dark line, crisp
    # the hair's edge is a ramp: share rises over about a millimetre and a half, not in one column
    assert 3 <= int(((share[10] > 0.02) & (share[10] < 0.98)).sum()) <= 40


def test_views_are_read_where_the_skin_was_before_the_head_moved_and_a_mirrored_ear_reads_its_twin(body, monkeypatch):
    c, V = body
    m = yaw(10.0, 1.7, [0.0, 0.8, 0.1])
    size, view_px = 512, 384
    views = _views(body, m, view_px)
    kw = dict(trust=np.ones(len(V)), faces=c.faces, uvs=c.uvs, face_uvs=c.face_uvs, regions=c.regions, tone="#c89a80", views=views,
              transform=m, mold=(V, c.faces), size=size, delight=0.0)
    first = paint.bake(vertices=V, **kw)
    same = paint.bake(vertices=V, premap=V.copy(), **kw)
    assert np.array_equal(first.albedo, same.albedo)  # a map that moved nothing changes nothing, byte for byte
    head = np.unique(np.concatenate([c.regions["head"], c.regions["face"], c.regions["scalp"]]))
    moved = V.copy()
    moved[head] += np.array([0.012, 0.008, 0.0])  # the head moved a centimetre after the views were drawn
    plain = paint.bake(vertices=moved, **kw)
    reread = paint.bake(vertices=moved, premap=V, **kw)
    tx = paint.rasterise_uv(c.uvs, c.face_uvs, size)
    on_head = np.isin(c.faces[tx.face], head).all(axis=1)
    pick = lambda b: b.albedo.reshape(-1, 3)[tx.index].astype(np.float64) / 255.0
    d_read = paint.delta_e(pick(reread), pick(first))[on_head]
    d_plain = paint.delta_e(pick(plain), pick(first))[on_head]
    print(f"head texels against the unmoved skin's: read where it was {d_read.mean():.2f} dE, read where it is {d_plain.mean():.2f} dE")
    assert d_read.mean() < 0.5 and d_read.mean() < 0.5 * d_plain.mean()
    # an ear replaced by the other one's mirror image: it sits on its twin's place and reads the twin's colours (its own are not the pictures')
    ear = c.regions["ear_r"]
    flip = np.zeros(len(V), bool)
    flip[ear] = True
    premap = V.copy()
    premap[ear] = V[c.mirror[ear]]
    swapped = V.copy()
    swapped[ear] = V[c.mirror[ear]] * np.array([-1.0, 1.0, 1.0])  # (the twin mirrored: where the replaced ear stands)
    inside = np.isin(c.faces[tx.face], ear).all(axis=1)
    taken = []
    real = paint.sample_view

    def record(*args, **kwargs):
        result = real(*args, **kwargs)
        taken.append(result)
        return result

    monkeypatch.setattr(paint, "sample_view", record)
    paint.bake(vertices=swapped, premap=premap, mirrored=flip, twin=c.mirror, **kw)
    monkeypatch.undo()
    want = truth(paint.interpolate(tx, c.faces, premap))
    mine = np.flatnonzero(inside)
    errors = []
    for r in taken:  # what each view read for the ear's texels, before the blend: the colours of the place the pictures show (the twin's)
        on = np.isin(r.index, mine)
        if on.sum() > 50:
            errors.append(paint.delta_e(r.colour[on].astype(np.float64), want[r.index[on]]).mean())
    print(f"the replaced ear's texels read {len(errors)} views at {np.round(errors, 2).tolist()} dE from the twin's truth")
    assert len(errors) >= 3 and max(errors) < 1.5  # (the blend then mixes them with the head's colours about the root, which the truth here varies across)


def test_project_normal_extracts_tangent_space_high_frequency_relief(body):
    from anatomy.grow import paint_face as pf

    c, V = body
    size = 512
    tx = paint.rasterise_uv(c.uvs, c.face_uvs, size)
    # Build synthetic frontal camera looking at the head along -Z
    face_ids = c.regions["face"]
    centre = V[face_ids].mean(axis=0)
    to_world = np.eye(4)
    to_world[:3, 3] = centre + np.array([0.0, 0.0, 0.65])
    camera = {"toWorld": to_world.reshape(-1).tolist(), "fovX": math.radians(32.0), "width": 256, "height": 256}
    # Synthetic camera-space normal map with crisp high-frequency micro-creases
    yy, xx = np.mgrid[:256, :256].astype(np.float64)
    nx = 0.35 * np.sin(xx * 1.1)
    ny = 0.35 * np.cos(yy * 1.1)
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.05))
    cam_n = np.stack([nx, ny, nz], axis=-1)
    cam_rgb = np.round((0.5 + 0.5 * cam_n) * 255.0).astype(np.uint8)
    face_tx = np.isin(c.faces[tx.face], face_ids).all(axis=1)
    q = np.full((len(tx.index), 2), -10.0, np.float64)
    share = np.zeros(len(tx.index), np.float64)
    from anatomy.gpu import camera as cam
    from anatomy.grow import rig as R
    pos = paint.interpolate(tx, c.faces, V)
    vnormals = R.vertex_normals(V, c.faces)
    fnormals = paint.interpolate(tx, c.faces, vnormals)
    fnormals /= np.maximum(np.linalg.norm(fnormals, axis=1, keepdims=True), 1e-12)
    face_rows = np.flatnonzero(face_tx)
    uv_cam, _ = cam.project(camera, pos[face_rows])
    q = uv_cam
    share = np.ones(len(face_rows), np.float64)
    out = pf.project_normal(
        normal_rgb=cam_rgb, fit={"camera": camera}, q=q, share=share, texels=tx,
        face_rows=face_rows, face_normals=fnormals[face_rows], V=V, F=c.faces,
        uvs=c.uvs, face_uvs=c.face_uvs, vnormals=vnormals, out_size=size,
    )
    assert out.shape == (size, size, 3) and out.dtype == np.uint8
    # Uncovered texels stay flat tangent normal (128, 128, 255); covered face texels carry non-trivial high-frequency perturbation
    flat = out.reshape(-1, 3)[tx.index[~face_tx]]
    assert np.abs(flat.astype(float) - np.array([128, 128, 255])).max() <= 1
    covered = out.reshape(-1, 3)[tx.index[face_tx]]
    assert float(np.std(covered[:, 0])) > 2.0 and float(covered[:, 2].mean()) > 235.0
