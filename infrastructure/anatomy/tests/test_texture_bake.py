"""texture_bake: the tile and UV arithmetic, lights.json, the delighting maths, the displacement encoding, the fit blend and the
normal compositing on the CPU; on CUDA (with nvdiffrast and Open3D) a known pattern drawn into two lit views bakes back."""

import json
import math

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from anatomy.gpu import bake, light  # noqa: E402
from anatomy.ops import texture_bake as tb  # noqa: E402


# ---------------------------------------------------------------- tiles and UVs

def test_udim_tiles_follow_gltf_v_down():
    assert tb.udim_tile(0.5, 0.5) == 1001
    assert tb.udim_tile(1.5, 0.5) == 1002
    assert tb.udim_tile(9.5, 0.5) == 1010
    # glTF v runs down: the row above (v_up in [1, 2)) has v in [-1, 0)
    assert tb.udim_tile(0.5, -0.5) == 1011
    assert tb.udim_tile(2.25, -1.25) == 1023


def test_tile_origin_and_local_round_trip():
    assert tb.tile_origin(1001) == (0, 0)
    assert tb.tile_origin(1012) == (1, 1)
    with pytest.raises(ValueError):
        tb.tile_origin(1000)
    with pytest.raises(ValueError):
        tb.tile_origin(1101)
    uv = np.array([[1.25, -0.75], [1.9, -0.1]])
    local = tb.tile_local(uv, 1012)
    assert np.allclose(local, [[0.25, 0.25], [0.9, 0.9]])
    assert (tb.udim_tile(uv[:, 0], uv[:, 1]) == 1012).all()


def test_face_tiles_by_centroid():
    uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9], [1.1, 0.1], [1.9, 0.1], [1.5, 0.9]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    assert tb.face_tiles(uv, faces).tolist() == [1001, 1002]


def test_texel_size_of_a_square():
    # a 0.1 m square on the whole tile at 1000 texels: 0.1 mm per texel
    positions = np.array([[0, 0, 0], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]], float)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    assert tb.texel_mm(positions, faces, uv, 1000) == pytest.approx(0.1, rel=1e-6)


def test_welded_normals_ignore_uv_seams():
    # two triangles of a flat square with the shared edge split (a seam): every copy has the same normal
    positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    n = tb.welded_normals(positions, faces)
    assert np.allclose(n, [0, 0, 1])


# ---------------------------------------------------------------- lights

def test_light_table_reads_every_shape():
    flat = list(np.arange(27, dtype=float))
    rows = np.arange(27, dtype=float).reshape(9, 3).tolist()
    for doc in ({"views": [{"camera": "front", "sh": flat}]},
                {"lights": {"front": rows}},
                {"lights": [{"camera": "front", "coeffs": flat}]},
                {"schema": "x", "front": {"sh": rows}},
                {"front": flat}):
        table = tb.light_table(doc)
        assert set(table) == {"front"}
        assert np.allclose(table["front"], np.arange(27).reshape(9, 3))
    with pytest.raises(ValueError):
        tb.light_table({"front": [1.0, 2.0]})
    with pytest.raises(ValueError):
        tb.light_table([{"sh": flat}])


# ---------------------------------------------------------------- delighting

def test_delight_inverts_the_sh_shading():
    g = torch.Generator().manual_seed(3)
    normals = torch.nn.functional.normalize(torch.randn(500, 3, generator=g), dim=-1)
    coeffs = light.ambient(1)[0] + 0.15 * torch.randn(9, 3, generator=g)
    albedo = 0.2 + 0.6 * torch.rand(500, 3, generator=g)
    shading = light.shade(normals, coeffs)
    keep = (shading > bake.SHADE_FLOOR).all(-1)
    seen = albedo * shading
    out = bake.delight(seen, normals, coeffs)
    assert torch.allclose(out[keep], albedo[keep], atol=1e-5)


def test_delight_under_even_light_is_identity():
    normals = torch.nn.functional.normalize(torch.randn(50, 3), dim=-1)
    colours = torch.rand(50, 3)
    assert torch.allclose(bake.delight(colours, normals, light.ambient(1)[0]), colours, atol=1e-6)


def test_delight_floor_keeps_dark_shading_finite():
    normals = torch.tensor([[0.0, 0.0, 1.0]])
    coeffs = torch.zeros(9, 3)
    out = bake.delight(torch.tensor([[0.1, 0.1, 0.1]]), normals, coeffs)
    assert torch.allclose(out, torch.full((1, 3), 0.1 / bake.SHADE_FLOOR))


# ---------------------------------------------------------------- fit blend, displacement

def test_blend_fit_by_agreement():
    view = torch.tensor([[1.0, 1.0, 1.0]] * 4)
    fit = torch.tensor([[0.0, 0.0, 0.0]] * 4)
    inliers = torch.tensor([0, 1, 2, 5])
    fit_ok = torch.tensor([True, True, True, False])
    colour, known = tb.blend_fit(view, inliers, fit, fit_ok)
    assert torch.allclose(colour[:, 0], torch.tensor([0.0, 0.5, 1.0, 1.0]))
    assert known.tolist() == [True, True, True, True]
    colour, known = tb.blend_fit(view, torch.tensor([0, 0, 0, 0]), fit, torch.tensor([False] * 4))
    assert known.tolist() == [False] * 4
    assert float(colour.abs().max()) == 0.0


def test_displacement_encoding():
    d = np.linspace(-0.5, 0.5, 1001)
    scale = tb.displacement_scale(d)
    assert scale == pytest.approx(0.5, abs=0.002)
    enc = tb.encode_displacement(np.array([0.0, scale, -scale, 10 * scale]), scale)
    assert enc.dtype == np.uint16
    assert enc.tolist() == [32768, 65535, 1, 65535]
    back = (tb.encode_displacement(d, scale).astype(float) - 32768) / 32767 * scale
    assert np.abs(back - d).max() < scale / 32767 + 1e-9
    assert tb.displacement_scale(np.zeros(10)) == tb.DISPLACEMENT_FLOOR_MM


def test_pores_are_deterministic_dents():
    rng = np.random.default_rng(0)
    p = rng.uniform(-50, 50, (2000, 3))
    a = tb.pore_height(p, tb.PORE_CELL_MM)
    b = tb.pore_height(p, tb.PORE_CELL_MM)
    assert np.array_equal(a, b)
    assert (a <= 0).all() and a.min() >= -1.4 * tb.PORE_DEPTH_MM - 1e-6
    assert a.min() < -0.2 * tb.PORE_DEPTH_MM


# ---------------------------------------------------------------- normal compositing

def tilt(a: float, axis: int = 0) -> torch.Tensor:
    v = [0.0, 0.0, math.cos(a)]
    v[axis] = math.sin(a)
    return torch.tensor(v)


def test_reoriented_keeps_either_when_the_other_is_flat():
    flat = torch.tensor([0.0, 0.0, 1.0])
    d = torch.nn.functional.normalize(torch.tensor([0.3, -0.2, 0.9]), dim=0)
    assert torch.allclose(bake.reoriented(flat, d), d, atol=1e-6)
    assert torch.allclose(bake.reoriented(d, flat), d, atol=1e-6)


def test_reoriented_adds_tilts_in_one_plane():
    out = bake.reoriented(tilt(0.3), tilt(0.2))
    assert torch.allclose(out, tilt(0.5), atol=1e-6)
    out = bake.reoriented(tilt(0.25, 1), tilt(-0.1, 1))
    assert torch.allclose(out, tilt(0.15, 1), atol=1e-6)


def test_reoriented_on_images():
    base = tilt(0.4).expand(4, 5, 3).clone()
    detail = tilt(0.1).expand(4, 5, 3).clone()
    out = bake.reoriented(base, detail)
    assert out.shape == (4, 5, 3)
    assert torch.allclose(out, tilt(0.5).expand(4, 5, 3), atol=1e-6)


def test_highpass_drops_a_uniform_tilt_and_keeps_a_bump():
    uniform = tilt(0.3).expand(16, 16, 3).clone()
    assert torch.allclose(bake.highpass(uniform, 3), torch.tensor([0.0, 0.0, 1.0]).expand(16, 16, 3), atol=1e-6)
    bump = torch.tensor([0.0, 0.0, 1.0]).expand(16, 16, 3).clone()
    bump[8, 8] = tilt(0.4)
    out = bake.highpass(bump, 3)
    assert float(out[8, 8, 0]) > 0.3
    assert torch.allclose(out[0, 0], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)


def test_height_normals_of_a_ramp():
    texel = 0.2
    cols = torch.arange(32, dtype=torch.float32)
    height = (0.05 * cols * texel).expand(32, 32).clone()  # rises 0.05 mm per mm to the right
    n = bake.height_normals(height, texel)
    want = torch.nn.functional.normalize(torch.tensor([-0.05, 0.0, 1.0]), dim=0)
    assert torch.allclose(n[5:-5, 5:-5], want.expand(22, 22, 3), atol=1e-5)
    rows = torch.arange(32, dtype=torch.float32)[:, None]
    n = bake.height_normals((0.05 * rows * texel).expand(32, 32).clone(), texel)
    # height rising down the image tilts the normal up the image (+y)
    assert float(n[16, 16, 1]) > 0.04


def test_best_sample_keeps_the_most_confident():
    best = bake.BestSample(3, "cpu")
    best.add(torch.tensor([0, 1]), torch.tensor([[1.0, 0, 0], [0, 1.0, 0]]), torch.tensor([0.5, 0.5]))
    best.add(torch.tensor([0, 2]), torch.tensor([[0, 0, 1.0], [0, 0, 1.0]]), torch.tensor([0.9, 0.1]))
    best.add(torch.tensor([1]), torch.tensor([[1.0, 1.0, 1.0]]), torch.tensor([0.2]))
    assert best.values.float().tolist() == [[0, 0, 1], [0, 1, 0], [0, 0, 1]]
    assert best.seen.tolist() == [True, True, True]


# ---------------------------------------------------------------- GPU: a known pattern bakes back

def _gpu_ready() -> bool:
    from anatomy.gpu import device
    if not device.has_cuda() or not device.has_nvdiffrast():
        return False
    try:
        import open3d  # noqa: F401
        import trimesh  # noqa: F401
    except Exception:
        return False
    return True


def pattern(u, v):
    return np.stack([0.15 + 0.7 * u, 0.15 + 0.7 * v, np.full_like(u, 0.5)], axis=-1)


def plane_glb(path, n=8):
    import trimesh
    from PIL import Image
    xs = np.linspace(-0.5, 0.5, n + 1)
    X, Y = np.meshgrid(xs, xs)
    V = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)
    faces = []
    for r in range(n):
        for c in range(n):
            a, b, d, e = r * (n + 1) + c, r * (n + 1) + c + 1, (r + 1) * (n + 1) + c, (r + 1) * (n + 1) + c + 1
            faces += [[a, b, e], [a, e, d]]
    uv_gltf = np.stack([V[:, 0] + 0.5, 0.5 - V[:, 1]], axis=1)
    visual = trimesh.visual.TextureVisuals(uv=np.stack([uv_gltf[:, 0], 1.0 - uv_gltf[:, 1]], axis=1),
                                           image=Image.new("RGB", (4, 4)))
    mesh = trimesh.Trimesh(vertices=V, faces=np.array(faces), visual=visual, process=False)
    mesh.export(str(path), file_type="glb")


def draw_view(cam, coeffs):
    """The plane's pattern seen from `cam`, lit by `coeffs` (raster camera space), and its mask."""
    from anatomy.gpu import camera as cameras
    w, h = cam["width"], cam["height"]
    f = cameras.focal_px(cam)
    m = cameras.to_world(cam)
    jj, ii = np.mgrid[0:h, 0:w]
    d_cam = np.stack([(ii + 0.5 - w / 2) / f, -(jj + 0.5 - h / 2) / f, -np.ones_like(ii, float)], axis=-1)
    d = d_cam @ m[:3, :3].T
    eye = m[:3, 3]
    t = -eye[2] / d[..., 2]
    p = eye + t[..., None] * d
    u, v = p[..., 0] + 0.5, 0.5 - p[..., 1]
    inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    n_cam = cameras.raster_directions(cam, np.array([0.0, 0.0, 1.0]))
    shade = light.basis(n_cam) @ coeffs
    colour = np.clip(pattern(u, v) * shade, 0, 1)
    colour[~inside] = 0
    return (colour * 255 + 0.5).astype(np.uint8), (inside * 255).astype(np.uint8)


@pytest.mark.skipif(not _gpu_ready(), reason="needs CUDA, nvdiffrast and Open3D")
def test_known_pattern_bakes_back(tmp_path):
    from PIL import Image

    from anatomy.gpu import camera as cameras
    from anatomy.job import Job

    plane_glb(tmp_path / "body.glb")
    plane_glb(tmp_path / "detail.glb")
    Image.new("RGB", (64, 64), (128, 128, 128)).save(tmp_path / "albedo.png")
    fov = 2 * math.atan(0.6 / 1.5)
    shots = {"front": ((0.0, 0.0, 1.5), -0.15), "side": ((0.25, 0.1, 1.48), 0.1)}
    views, lights = [], []
    for name, (eye, c) in shots.items():
        cam = {"id": name, "toWorld": cameras.look_at(eye, (0, 0, 0)), "fovX": fov, "width": 768, "height": 768}
        coeffs = np.zeros((9, 3))
        coeffs[0] = 1.0 / light.C0
        coeffs[2] = c / light.C1  # shade = 1 + c n_z; the plane faces the camera, n_z ≈ -1
        picture, mask = draw_view(cam, coeffs)
        Image.fromarray(picture).save(tmp_path / f"{name}.png")
        Image.fromarray(mask).save(tmp_path / f"{name}_mask.png")
        views.append({"camera": cam, "picture": f"{name}.png", "mask": f"{name}_mask.png"})
        lights.append({"camera": name, "sh": coeffs.reshape(-1).tolist()})
    (tmp_path / "lights.json").write_text(json.dumps({"views": lights}))
    inputs = ["body.glb", "detail.glb", "albedo.png", "lights.json"] + [x for v in views for x in (v["picture"], v["mask"])]
    params = {"body": "body.glb", "detail": "detail.glb", "albedo": "albedo.png", "lights": "lights.json", "views": views,
              "size": 2048, "micro": False}
    job = Job(id="t", op=tb.OP, params=params, inputs=inputs, folder=tmp_path)
    result = tb.run(job)

    assert result["tiles"] == [1001]
    assert result["coverage"] > 0.98
    for name in ("albedo", "normal", "displacement", "roughness", "subsurface"):
        assert f"{name}_1001.png" in job.outputs
    assert "preview.png" in job.outputs

    albedo = np.asarray(Image.open(tmp_path / "albedo_1001.png").convert("RGB")).astype(float) / 255
    s = albedo.shape[0]
    centres = (np.arange(s) + 0.5) / s
    u, v = np.meshgrid(centres, centres)
    want = pattern(u, v)
    inner = slice(int(0.03 * s), int(0.97 * s))
    err = np.abs(albedo[inner, inner] - want[inner, inner])
    assert err.mean() < 0.02
    assert np.percentile(err, 99) < 0.06

    normal = np.asarray(Image.open(tmp_path / "normal_1001.png").convert("RGB")).astype(int)
    assert np.abs(normal[inner, inner] - [128, 128, 255]).max() <= 2
    report = json.loads((tmp_path / "report.json").read_text())
    scale = report["perTile"]["1001"]["displacementScaleMm"]
    disp = np.asarray(Image.open(tmp_path / "displacement_1001.png")).astype(float)
    assert np.abs((disp[inner, inner] - 32768) / 32767 * scale).max() < 0.005  # the detail is the body: no offset


def test_lights_read_the_surface_fits_document_and_its_nudged_cameras():
    sh = [[0.1 * k, 0.2, 0.3] for k in range(9)]
    pose = [1.0, 0.0, 0.0, 0.01, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.0]
    doc = {"schema": "aistudio.lights/1", "space": "raster camera: +x right, +y down, +z away",
           "cameras": [{"camera": "front", "sh": sh, "nudge": {"rotation": [0, 0, 0], "translation": [0, 0, 0]}, "toWorld": pose},
                       {"camera": "back", "sh": sh}]}
    table = tb.light_table(doc)
    assert set(table) == {"front", "back"} and table["front"].shape == (9, 3)
    assert table["front"][4, 0] == pytest.approx(0.4)
    assert tb.nudged_cameras(doc) == {"front": pose}
    assert tb.nudged_cameras({"views": [{"camera": "front", "sh": sh}]}) == {}

