"""`surface_fit` (anatomy/gpu/fit.py, anatomy/ops/surface_fit.py): the loss assembly, the view weighting, the normal-map and camera
nudge conventions and the outputs' shapes on the CPU; on a CUDA GPU with nvdiffrast and Large Steps, a sphere with a known bump
field drawn from six cameras is fitted from a smooth sphere and the bumps come back."""

import io
import math

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from anatomy.gpu import camera as cameras  # noqa: E402
from anatomy.gpu import fit, light  # noqa: E402


def camera(id_, eye, size=64, fov=math.radians(40)):
    return {"id": id_, "toWorld": cameras.look_at(eye, (0, 0, 0)), "fovX": fov, "width": size, "height": size}


def terms(p, s, n=None):
    t = lambda x: torch.tensor(float(x))  # noqa: E731
    return fit.ViewTerms(t(p), t(s), None if n is None else t(n))


# ---------------------------------------------------------------- losses

def test_charbonnier_is_smooth_l1():
    x = torch.tensor([0.0, 1e-6, 0.5, -2.0])
    out = fit.charbonnier(x)
    assert float(out[0]) == 0.0
    assert abs(float(out[2]) - 0.5) < 2e-3 and abs(float(out[3]) - 2.0) < 2e-3


def test_photometric_counts_only_masked_pixels():
    render = torch.zeros(4, 4, 3)
    target = torch.zeros(4, 4, 3)
    target[:, 2:] = 1.0
    mask = torch.zeros(4, 4)
    mask[:, :2] = 1.0
    assert float(fit.photometric(render, target, mask)) == 0.0
    mask[:] = 1.0
    assert abs(float(fit.photometric(render, target, mask)) - 0.5) < 2e-3


def test_soft_iou():
    a = torch.zeros(4, 4)
    a[:2] = 1
    b = torch.zeros(4, 4)
    b[1:3] = 1
    assert abs(float(fit.soft_iou(a, b)) - 1 / 3) < 1e-6
    assert abs(float(fit.soft_iou(a, a)) - 1.0) < 1e-6


def test_assembly_weights_views_and_adds_the_priors():
    tv, nudge = torch.tensor(2.0), torch.tensor(3.0)
    loss, parts = fit.assemble([terms(0.1, 0.2), terms(0.3, 0.4, 0.5)], [1.0, 3.0], tv, nudge)
    first = fit.W_PHOTO * 0.1 + fit.W_SILHOUETTE * 0.2
    second = fit.W_PHOTO * 0.3 + fit.W_SILHOUETTE * 0.4 + fit.W_NORMAL * 0.5
    data = (first + 3.0 * second) / 4.0
    assert abs(float(parts["data"]) - data) < 1e-6
    assert abs(float(loss) - (data + fit.W_TV * 2.0 + fit.W_NUDGE * 3.0)) < 1e-6
    # scaling every weight changes nothing; a zero weight drops its view
    scaled, _ = fit.assemble([terms(0.1, 0.2), terms(0.3, 0.4, 0.5)], [10.0, 30.0], tv, nudge)
    assert abs(float(scaled) - float(loss)) < 1e-6
    alone, _ = fit.assemble([terms(0.1, 0.2), terms(9.0, 9.0, 9.0)], [1.0, 0.0], tv * 0, nudge * 0)
    assert abs(float(alone) - first) < 1e-6
    with pytest.raises(ValueError):
        fit.assemble([terms(0.1, 0.2)], [0.0], tv, nudge)
    with pytest.raises(ValueError):
        fit.assemble([terms(0.1, 0.2)], [1.0, 1.0], tv, nudge)


def test_assembly_carries_gradients():
    p = torch.tensor(0.5, requires_grad=True)
    loss, _ = fit.assemble([fit.ViewTerms(p, torch.tensor(0.0))], [2.0], torch.tensor(0.0), torch.tensor(0.0))
    loss.backward()
    assert abs(float(p.grad) - fit.W_PHOTO) < 1e-6


def test_view_weights():
    views = [{"camera": {"id": "a"}}, {"camera": {"id": "b"}, "weight": 0.25}, {"camera": {"id": "c"}, "weight": 0}]
    assert fit.view_weights(views).tolist() == [1.0, 0.25, 0.0]
    with pytest.raises(ValueError):
        fit.view_weights([{"camera": {"id": "a"}, "weight": -1}])
    with pytest.raises(ValueError):
        fit.view_weights([{"camera": {"id": "a"}, "weight": 0}])
    with pytest.raises(ValueError):
        fit.view_weights([{"camera": {"id": "a"}, "weight": float("nan")}])


def test_nudge_prior_is_zero_at_rest():
    assert float(fit.nudge_prior(torch.zeros(3, 3), torch.zeros(3, 3))) == 0.0
    one = fit.nudge_prior(torch.tensor([[fit.NUDGE_ROT_RAD, 0, 0]]), torch.zeros(1, 3))
    assert abs(float(one) - 1.0) < 1e-5


# ---------------------------------------------------------------- normals

def test_normal_map_round_trip_and_angles():
    raster = torch.nn.functional.normalize(torch.randn(8, 8, 3), dim=-1)
    gl = fit.to_opengl(raster)
    assert torch.allclose(gl[..., 1], -raster[..., 1]) and torch.allclose(gl[..., 2], -raster[..., 2])
    decoded, valid = fit.decode_normal_map((gl + 1) / 2)
    assert torch.allclose(decoded, gl, atol=1e-5) and bool((valid == 1).all())
    assert fit.normal_degrees(raster, decoded, valid) < 0.1
    assert abs(fit.normal_degrees(-raster, decoded, valid) - 180.0) < 0.5
    assert float(fit.normal_loss(raster, decoded, valid)) < 1e-5
    # the map's flat background ((0.5, 0.5, 0.5): n = 0) is no normal
    _, none = fit.decode_normal_map(torch.full((2, 2, 3), 0.5))
    assert float(none.sum()) == 0.0
    assert fit.normal_degrees(raster[:2, :2], decoded[:2, :2], none) is None


def test_camera_facing_normal_reads_toward_the_camera():
    cam = camera("front", (0, 0, 3))
    toward = cameras.raster_directions(cam, torch.tensor([[0.0, 0.0, 1.0]]))
    assert torch.allclose(fit.to_opengl(toward), torch.tensor([[0.0, 0.0, 1.0]]), atol=1e-6)


# ---------------------------------------------------------------- the nudge

def test_rodrigues_matches_between_numpy_and_torch():
    w = np.array([0.1, -0.2, 0.05])
    r = fit.rodrigues(w)
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(r) - 1) < 1e-9
    assert np.allclose(fit.rodrigues(torch.tensor(w)).numpy(), r, atol=1e-9)
    zero = torch.zeros(3, requires_grad=True)
    fit.rodrigues(zero)[0, 1].backward()
    assert torch.isfinite(zero.grad).all() and abs(float(zero.grad[2]) + 1.0) < 1e-4


def test_nudged_camera_projects_where_the_fit_drew():
    cam = camera("side", (2.5, 0.3, 0.4), size=200)
    omega, t = np.array([0.01, -0.02, 0.015]), np.array([0.005, -0.01, 0.02])
    points = np.random.default_rng(1).normal(size=(20, 3)) * 0.3
    drawn = fit.nudge_points(cameras.raster_points(cam, torch.tensor(points)), torch.tensor(omega), torch.tensor(t)).numpy()
    moved = {**cam, "toWorld": fit.nudged_to_world(cam, omega, t)}
    assert np.allclose(cameras.raster_points(moved, points), drawn, atol=1e-9)
    assert np.allclose(fit.nudged_to_world(cam, np.zeros(3), np.zeros(3)), cam["toWorld"], atol=1e-6)


# ---------------------------------------------------------------- outputs

def test_lights_document_shapes():
    cams = [camera("a", (0, 0, 3)), camera("b", (3, 0, 0))]
    doc = fit.lights_document(cams, light.ambient(2).numpy(), np.zeros((2, 3)), np.zeros((2, 3)))
    assert doc["schema"] == fit.LIGHTS_SCHEMA
    assert [c["camera"] for c in doc["cameras"]] == ["a", "b"]
    for entry in doc["cameras"]:
        assert np.asarray(entry["sh"]).shape == (9, 3)
        assert len(entry["nudge"]["rotation"]) == 3 and len(entry["nudge"]["translation"]) == 3
        assert len(entry["toWorld"]) == 16


def test_compare_image_puts_drawing_beside_render():
    out = fit.compare_image(np.zeros((100, 80, 3), np.uint8), np.full((100, 80, 3), 255, np.uint8), height=50)
    assert out.shape == (50, 80, 3)
    assert out[:, :30].max() == 0 and out[:, 50:].min() == 255


def octahedron():
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float64) * 0.5
    f = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    return v, f


def test_atlas_keeps_the_geometric_triangles():
    pytest.importorskip("xatlas")
    v, f = octahedron()
    mapping = fit.atlas(v, f, 256)
    assert mapping.corner_uv.shape == f.shape and mapping.uv.shape[1] == 2
    assert len(mapping.vmapping) == len(mapping.uv)
    assert np.array_equal(mapping.vmapping[mapping.corner_uv], mapping.faces)
    assert {tuple(sorted(t)) for t in mapping.faces.tolist()} == {tuple(sorted(t)) for t in f.tolist()}
    assert mapping.uv.min() >= 0 and mapping.uv.max() <= 1


def test_detail_glb_carries_uvs_normals_and_albedo():
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("xatlas")
    pytest.importorskip("PIL")
    v, f = octahedron()
    mapping = fit.atlas(v, f, 64)
    albedo = np.zeros((64, 64, 3), np.uint8)
    albedo[..., 0] = 200
    data = fit.detail_glb(v, mapping, albedo)
    scene = trimesh.load(io.BytesIO(data), file_type="glb", process=False)
    mesh = next(iter(scene.geometry.values()))
    assert len(mesh.faces) == len(f) and len(mesh.vertices) == len(mapping.uv)
    assert mesh.visual.uv.shape == (len(mapping.uv), 2)
    assert np.allclose(mesh.visual.uv[:, 1], 1.0 - mapping.uv[:, 1], atol=1e-5)
    assert mesh.visual.material.baseColorTexture.size == (64, 64)
    # normals point out of the solid
    n = mesh.vertex_normals
    assert ((mesh.vertices * n).sum(1) > 0).all()


def test_png_and_u8():
    from PIL import Image
    image = fit.to_u8(torch.tensor([[[0.0, 0.5, 2.0]]]))
    assert image.tolist() == [[[0, 128, 255]]]
    assert Image.open(io.BytesIO(fit.png_bytes(np.zeros((3, 5, 3), np.uint8)))).size == (5, 3)


def test_make_view_scales_to_the_fit_long_edge():
    pytest.importorskip("PIL")
    cam = {**camera("a", (0, 0, 3)), "width": 2048, "height": 1024}
    normal = np.full((512, 1024, 3), 128, np.uint8)
    view = fit.make_view(cam, np.zeros((1024, 2048, 3), np.uint8), np.full((1024, 2048), 255, np.uint8), normal, 0.5, "cpu",
                         long_edge=512)
    assert view.image.shape == (256, 512, 3) and view.mask.shape == (256, 512) and view.normal.shape == (256, 512, 3)
    assert view.scaled["width"] == 512 and view.scaled["height"] == 256 and view.camera["width"] == 2048
    assert abs(cameras.focal_px(view.scaled) - cameras.focal_px(cam) / 4) < 1e-9
    assert float(view.mask.min()) == 1.0 and view.weight == 0.5


def test_remesh_reaches_the_target_resolution():
    pytest.importorskip("pymeshlab")
    trimesh = pytest.importorskip("trimesh")
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
    v, f = fit.remesh(np.asarray(sphere.vertices), np.asarray(sphere.faces), 4000)
    assert 2000 < len(f) < 8000
    assert np.allclose(np.linalg.norm(v, axis=1), 0.5, atol=0.02)


def test_op_params_are_checked():
    from anatomy.ops import surface_fit as op
    good = {"mesh": "shell.glb", "views": [{"camera": {"id": "a"}, "picture": "a.png", "mask": "a_mask.png"}],
            "iterations": 10, "liveEvery": 5, "albedoSize": 2048}
    assert op.checked(good)["albedoSize"] == 2048
    for bad in ({"views": []}, {"iterations": 0}, {"liveEvery": 0}, {"albedoSize": 3000}, {"mesh": ""},
                {"views": [{"camera": {"id": "a"}}, {"camera": {"id": "a"}}]}):
        with pytest.raises(ValueError):
            op.checked({**good, **bad})
    assert op.compare_name("level 0/a") == "compare-level_0_a.png"


# ---------------------------------------------------------------- the fit on the GPU

def _gpu():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    pytest.importorskip("nvdiffrast.torch")
    pytest.importorskip("largesteps")
    pytest.importorskip("pymeshlab")
    pytest.importorskip("xatlas")
    return pytest.importorskip("trimesh")


def bump(directions: np.ndarray) -> np.ndarray:
    """A known radial bump field (metres) on the unit sphere."""
    x, y, z = directions[:, 0], directions[:, 1], directions[:, 2]
    theta, phi = np.arccos(np.clip(y, -1, 1)), np.arctan2(z, x)
    return 0.02 * np.sin(4 * theta) * np.cos(3 * phi)


def test_fit_recovers_a_bump_field():
    trimesh = _gpu()
    from anatomy.gpu.raster import Rasterizer, vertex_normals

    device = torch.device("cuda:0")
    rasterizer = Rasterizer(device)
    target = trimesh.creation.icosphere(subdivisions=6, radius=1.0)
    d = np.asarray(target.vertices)
    tv = torch.as_tensor(d * (0.5 + bump(d))[:, None], dtype=torch.float32, device=device)
    tf = torch.as_tensor(np.asarray(target.faces), device=device)
    tn = vertex_normals(tv, tf)
    coeffs = torch.zeros(9, 3, device=device)
    coeffs[0] = 0.75 / light.C0
    coeffs[1] = -0.45 / light.C1     # light from above (raster +y is down)
    coeffs[3] = 0.25 / light.C1
    size, distance = 256, 2.2
    eyes = [(distance, 0, 0), (-distance, 0, 0), (0, distance, 0.01), (0, -distance, 0.01), (0, 0, distance), (0, 0, -distance)]
    views = []
    for k, eye in enumerate(eyes):
        cam = camera(f"c{k}", eye, size=size)
        raster = rasterizer.perspective(cameras.raster_points(cam, tv)[None], tf, cameras.focal_px(cam), size, size)
        normals = torch.nn.functional.normalize(rasterizer.interpolate(cameras.raster_directions(cam, tn)[None], raster, tf), dim=-1)[0]
        covered = raster.covered[0]
        colour = (0.7 * light.shade(normals, coeffs)).clamp(0, 1) * covered[..., None]
        normal_map = torch.where(covered[..., None], (fit.to_opengl(normals) + 1) / 2, torch.full_like(normals, 0.5))
        views.append(fit.make_view(cam, fit.to_u8(colour), fit.to_u8(covered.float()), fit.to_u8(normal_map), 1.0, device,
                                   long_edge=size))

    start = trimesh.creation.icosphere(subdivisions=5, radius=0.5)
    vertices, faces = fit.remesh(np.asarray(start.vertices), np.asarray(start.faces), 20_000)
    mapping = fit.atlas(vertices, faces, 512)
    fitter = fit.SurfaceFit(vertices, mapping, views, iterations=400, albedo_size=512, device=device, rasterizer=rasterizer)

    def radial_error(points):
        r = np.linalg.norm(points, axis=1)
        return r - (0.5 + bump(points / r[:, None]))

    before = float(np.sqrt(np.mean(radial_error(vertices) ** 2)))
    for _ in range(400):
        fitter.step()
    out = fitter.vertices()
    after = float(np.sqrt(np.mean(radial_error(out) ** 2)))
    r = np.linalg.norm(out, axis=1)
    recovered = np.corrcoef(r - 0.5, bump(out / r[:, None]))[0, 1]
    assert after < 0.5 * before, (before, after)
    assert recovered > 0.7, recovered
    rows = fitter.measure()
    assert len(rows) == 6 and all(row["iou"] > 0.97 for row in rows)
    assert all(row["normalDeg"] is not None and row["normalDeg"] < 10 for row in rows)
    assert fitter.albedo_u8().shape == (512, 512, 3)
    doc = fitter.lights()
    assert len(doc["cameras"]) == 6
    assert all(np.linalg.norm(c["nudge"]["translation"]) < 0.02 for c in doc["cameras"])
