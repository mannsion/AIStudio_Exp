"""The canonical frame and the ray-cast passes, against a marker: a unit cube at a known position whose +X, +Y and +Z faces are
marked (triangles 0–1, 2–3, 4–5). The camera's projection of the faces' corners must agree with where the triangle and position
buffers put them, the decoded depth must unproject back onto the hit, and +X must land on the image's right from the front."""

import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from anatomy.camera import camera_of, project, unproject  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.ops import raycast  # noqa: E402

CENTRE = np.array([0.2, 0.5, -0.1])
FACES = {  # face normal, then two tangents with t1 × t2 = normal
    "+x": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    "+y": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "+z": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "-x": ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
    "-y": ((0, -1, 0), (0, 0, -1), (1, 0, 0)),
    "-z": ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
}
MARKED = ("+x", "+y", "+z")


def cube(centre=CENTRE, size=1.0):
    vertices, faces, quads = [], [], {}
    for name, (n, t1, t2) in FACES.items():
        n, t1, t2 = (np.asarray(x, np.float64) for x in (n, t1, t2))
        base = len(vertices)
        corners = [centre + (n + a * t1 + b * t2) * size / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        vertices += corners
        faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        quads[name] = (np.asarray(corners), n)
    return np.asarray(vertices), np.asarray(faces, np.int64), quads


def shot(id, eye, target=(0.2, 0.5, -0.1), up=(0, 1, 0), width=160, height=120, kind="triangle"):
    return {
        "id": id, "width": width, "height": height, "eye": list(map(float, eye)), "target": list(map(float, target)),
        "up": list(map(float, up)), "lensMm": 50.0, "sensorMm": 36.0, "nearM": 0.1, "farM": 100.0, "pass": kind,
    }


SHOTS = [
    shot("front", (0.2, 0.5, 4.0)),
    shot("front-right-top", (3.0, 2.5, 3.0)),
    shot("back-left", (-3.0, 1.0, -3.0), width=128, height=200),
    shot("above", (0.5, 5.0, 0.6), up=(0, 0, -1)),
]


def signed_distance(points, polygon):
    """Signed pixel distance of 2D points to a convex polygon's edges, positive inside (the smallest over the edges)."""
    area = sum(polygon[i, 0] * polygon[(i + 1) % len(polygon), 1] - polygon[(i + 1) % len(polygon), 0] * polygon[i, 1] for i in range(len(polygon)))
    sign = 1.0 if area > 0 else -1.0
    out = np.full(len(points), np.inf)
    for i in range(len(polygon)):
        a, b = polygon[i], polygon[(i + 1) % len(polygon)]
        e = b - a
        d = sign * (e[0] * (points[:, 1] - a[1]) - e[1] * (points[:, 0] - a[0])) / np.hypot(*e)
        out = np.minimum(out, d)
    return out


@pytest.fixture(scope="module")
def marker():
    vertices, faces, quads = cube()
    scene = raycast.make_scene(vertices, faces)
    return vertices, faces, quads, {s["id"]: raycast.cast(vertices, faces, s, scene) for s in SHOTS}


@pytest.mark.parametrize("s", SHOTS, ids=lambda s: s["id"])
def test_projected_corners_agree_with_the_triangle_buffer(marker, s):
    _, _, quads, casts = marker
    found = casts[s["id"]]
    camera = found["camera"]
    h, w = s["height"], s["width"]
    jj, ii = np.mgrid[0:h, 0:w]
    centres = np.stack([ii.ravel() + 0.5, jj.ravel() + 0.5], axis=1)
    triangle = found["triangle"].ravel()
    seen = facing = 0
    for index, name in enumerate(MARKED):
        corners, n = quads[name]
        u, v, depth = project(camera, corners)
        assert (depth > 0).all()
        distance = signed_distance(centres, np.stack([u, v], axis=1))
        labelled = np.isin(triangle, (2 * index, 2 * index + 1))
        # Every pixel the buffer gives this face lies within half a pixel of its projected outline.
        assert (distance[labelled] >= -0.5).all()
        if np.dot(n, np.asarray(camera["eye"]) - corners.mean(axis=0)) > 0:
            # A face turned to the camera owns every pixel centre more than half a pixel inside its outline.
            inside = distance > 0.5
            assert labelled[inside].all()
            facing += 1
            seen += int(inside.any())
        else:
            assert not labelled.any()
    # A camera that faces no marked face (from behind) must see none of them; one that faces some sees at least one.
    assert seen >= 1 if facing else seen == 0


@pytest.mark.parametrize("s", SHOTS, ids=lambda s: s["id"])
def test_positions_project_to_their_pixel_centres(marker, s):
    found = marker[3][s["id"]]
    hit = found["hit"]
    jj, ii = np.nonzero(hit)
    u, v, depth = project(found["camera"], found["position"][hit])
    assert np.abs(u - (ii + 0.5)).max() < 1e-3 and np.abs(v - (jj + 0.5)).max() < 1e-3
    assert np.abs(depth - found["depth"][hit]).max() < 1e-5
    assert np.isnan(found["position"][~hit]).all() and (found["triangle"][~hit] == raycast.BACKGROUND_TRIANGLE).all()


def decode_png16(data: bytes) -> np.ndarray:
    """The ray-caster's own unfiltered 16-bit grey PNG back to its values."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, idat, size = 8, b"", None
    while at < len(data):
        (length,) = struct.unpack(">I", data[at:at + 4])
        kind, body = data[at + 4:at + 8], data[at + 8:at + 8 + length]
        if kind == b"IHDR":
            size = struct.unpack(">IIBB", body[:10])
        elif kind == b"IDAT":
            idat += body
        at += 12 + length
    w, h, bits, color = size
    assert (bits, color) == (16, 0)
    rows = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + 2 * w)
    assert (rows[:, 0] == 0).all()
    return rows[:, 1:].copy().view(">u2").astype(np.uint16)


@pytest.mark.parametrize("s", SHOTS, ids=lambda s: s["id"])
def test_unprojecting_the_decoded_depth_reproduces_the_hit(marker, s):
    found = marker[3][s["id"]]
    mm = decode_png16(raycast.png_bytes(raycast.depth_mm(found)))
    hit = found["hit"]
    assert (mm[~hit] == raycast.BACKGROUND_DEPTH).all() and (mm[hit] < raycast.BACKGROUND_DEPTH).all()
    jj, ii = np.nonzero(hit)
    back = unproject(found["camera"], ii + 0.5, jj + 0.5, mm[hit] / 1000.0)
    assert np.linalg.norm(back - found["position"][hit], axis=1).max() < 1e-3


def test_canonical_axes_from_the_front():
    camera = camera_of(shot("front", (0.0, 1.0, 5.0), target=(0.0, 1.0, 0.0)))
    u, v, depth = project(camera, np.array([[1.0, 1.0, 0.0], [0.0, 2.0, 0.0], [0.0, 1.0, 1.0]]))
    assert u[0] > 80 and abs(v[0] - 60) < 1e-9  # +X on the image's right
    assert v[1] < 60  # +Y up (v grows down)
    assert depth[2] == pytest.approx(4.0)  # +Z toward the front camera
    # The front camera ray-casts a small cube placed at +X onto the right half of the image, and at +Y onto the upper half.
    for offset, check in (((0.8, 1.0, 0.0), lambda jj, ii: (ii + 0.5 > 80).all()), ((0.0, 1.8, 0.0), lambda jj, ii: (jj + 0.5 < 60).all())):
        vertices, faces, _ = cube(np.asarray(offset), 0.2)
        found = raycast.cast(vertices, faces, shot("front", (0.0, 1.0, 5.0), target=(0.0, 1.0, 0.0)))
        jj, ii = np.nonzero(found["hit"])
        assert len(ii) > 0 and check(jj, ii)
        # The front sees the +Z face (triangles 4–5), whose normal points at the camera (+Z in camera space).
        front = np.isin(found["triangle"], (4, 5))
        assert front.any() and (found["normal"][front][:, 2] > 0.99).all()


def test_camera_record_matches_the_app():
    s = shot("front", (0.0, 1.0, 5.0), target=(0.0, 1.0, 0.0))
    camera = camera_of(s)
    assert camera["focalPx"] == pytest.approx(50 / 36 * 160)
    assert camera["view"] == pytest.approx([1, 0, 0, 0, 0, 1, 0, -1, 0, 0, 1, -5, 0, 0, 0, 1])
    vp = np.asarray(camera["viewProjection"]).reshape(4, 4)
    clip = vp @ np.array([0.0, 1.0, 0.0, 1.0])
    assert clip[:2] == pytest.approx([0, 0]) and -1 < clip[2] / clip[3] < 1


def test_run_writes_every_pass(tmp_path, monkeypatch):
    vertices, faces, _ = cube()
    monkeypatch.setattr(raycast, "load_mesh", lambda path: (vertices, faces))
    (tmp_path / "mesh.glb").write_bytes(b"glb")
    shots = [shot(f"s{k}", (0.2, 0.5, 4.0), kind=k) for k in raycast.PASSES]
    progress = []
    job = Job("j", "raycast", {"meshGlb": "mesh.glb", "shots": shots, "world": {"frame": "canonical", "heightM": 1.0}, "samples": 1},
              ["mesh.glb"], tmp_path, report=lambda stage, value, maximum: progress.append((stage, value, maximum)))
    result = raycast.run(job)
    by = {r["pass"]: r for r in result["shots"]}
    assert set(by) == set(raycast.PASSES) and all(r["stats"] == {"vertices": 24, "triangles": 12} for r in by.values())
    assert by["clay"]["png"] == "sclay-clay.png" and by["depth"]["depth"]["file"] == "sdepth-depth.png"
    assert by["triangle"]["png"] == "striangle-mask.png" and by["triangle"]["triangle"]["file"] == "striangle-triangle.bin"
    assert (tmp_path / "sposition-position.bin").stat().st_size == 160 * 120 * 12
    triangles = np.frombuffer((tmp_path / "striangle-triangle.bin").read_bytes(), "<u4")
    assert set(np.unique(triangles)) == {4, 5, raycast.BACKGROUND_TRIANGLE}
    assert by["clay"]["camera"] == camera_of(shots[0])
    assert ("raycast", len(shots), len(shots)) in progress and all(name in job.outputs for name in ("sclay-clay.png", "smask-mask.png"))


def test_beauty_is_refused():
    job = Job("j", "raycast", {"meshGlb": "mesh.glb", "shots": [shot("b", (0, 0, 4), kind="beauty")]}, ["mesh.glb"], Path("."))
    with pytest.raises(ValueError, match="Blender"):
        raycast.run(job)
