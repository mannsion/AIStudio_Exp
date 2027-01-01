import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("pymeshlab")
pytest.importorskip("manifold3d")
pytest.importorskip("open3d")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import shell_prepare  # noqa: E402

"""The shell_prepare op: a capsule person turned, scaled and shifted lands on its keypoints within 2 mm; a torus reports genus 1;
every landmark lies on the written surface; a generated soup comes back one closed surface with nothing spanning a gap."""

STATURE = 1700.0
RADIUS = 0.1


def person():
    """A Y-up capsule of the stature, soles at y = 0, and keypoints on its surface (both poles, rings at three heights)."""
    cap = trimesh.creation.capsule(height=STATURE / 1000 - 2 * RADIUS, radius=RADIUS, count=(48, 48))
    v = np.asarray(cap.vertices)[:, [0, 2, 1]] + [0, STATURE / 2000, 0]  # z-axis capsule to y-up, then stood on y = 0
    f = np.asarray(cap.faces)[:, [0, 2, 1]]
    mid = STATURE / 2000
    keypoints = [("nose", [0, STATURE / 1000, 0]), ("left_ankle", [0, 0, 0])]
    for k, y in enumerate((0.4, mid, 1.2)):
        for j, a in enumerate((0.0, 1.5, 3.1, 4.7)):
            keypoints.append((f"p{k}_{j}", [RADIUS * np.sin(a), y, RADIUS * np.cos(a)]))
    return v, f, keypoints


def turned(v):
    a, b = np.radians(1.5), np.radians(25)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return (v @ rx.T @ ry.T) * 0.37 + [0.4, -0.2, 0.3]


def run_on(tmp_path, v, f, keypoints, proxy=500):
    save_glb(tmp_path / "raw.glb", v, f)
    params = {"mesh": "raw.glb", "source": "pixal3d", "statureMm": STATURE,
              "keypoints": [{"id": i, "point": list(map(float, p))} for i, p in keypoints], "proxyFaces": proxy}
    job = Job("j", "shell_prepare", params, ["raw.glb"], tmp_path)
    return shell_prepare.run(job), job


def test_capsule_aligns_within_two_millimetres(tmp_path):
    v, f, keypoints = person()
    result, job = run_on(tmp_path, turned(v), f, keypoints)
    sv, sf = load_mesh(job.output("shell.glb"))
    pts = np.array([p for _, p in keypoints])
    gap = np.linalg.norm(shell_prepare.nearest_surface(sv, sf, pts) - pts, axis=1)
    assert gap.max() < 0.002
    assert result["watertight"] is True and result["genus"] == 0 and result["pieces"] == 1
    assert abs(result["statureMm"] - STATURE) < 20
    assert job.output("shell.proxy.glb").is_file() and len(load_mesh(job.output("shell.proxy.glb"))[1]) <= 800


def test_torus_reports_genus_one(tmp_path):
    torus = trimesh.creation.torus(major_radius=0.5, minor_radius=0.15, major_sections=48, minor_sections=24)
    v = np.asarray(torus.vertices)[:, [0, 2, 1]]
    f = np.asarray(torus.faces)
    result, _ = run_on(tmp_path, v, f, [])
    assert result["genus"] == 1 and result["watertight"] is True


def test_every_landmark_lies_on_the_surface(tmp_path):
    v, f, keypoints = person()
    # keypoints a little off the surface, as triangulation leaves them
    off = [(i, np.asarray(p) + [0.004, 0, -0.003]) for i, p in keypoints]
    result, job = run_on(tmp_path, v, f, off)
    data = json.loads(job.output("landmarks.json").read_text())
    assert data["schema"] == "aistudio.landmarks/1" and set(data["points"]) == {i for i, _ in keypoints}
    sv, sf = load_mesh(job.output("shell.glb"))
    pts = np.array(list(data["points"].values()))
    assert np.linalg.norm(shell_prepare.nearest_surface(sv, sf, pts) - pts, axis=1).max() < 1e-4


def test_a_soup_comes_back_one_closed_surface_with_nothing_across_the_gap_between_the_legs(tmp_path):
    import open3d as o3d

    rng = np.random.default_rng(0)
    parts = []
    for x in (-0.06, 0.06):  # two legs 4 cm apart
        leg = trimesh.creation.capsule(height=0.8, radius=0.04, count=(24, 24))
        parts.append((np.asarray(leg.vertices)[:, [0, 2, 1]] + [x, 0.45, 0], np.asarray(leg.faces)[:, [0, 2, 1]]))
    trunk = trimesh.creation.capsule(height=0.6, radius=0.12, count=(32, 32))
    parts.append((np.asarray(trunk.vertices)[:, [0, 2, 1]] + [0, 1.25, 0], np.asarray(trunk.faces)[:, [0, 2, 1]]))
    soup_v, soup_f, n = [], [], 0
    for v, f in parts:
        f = f.copy()
        flip = rng.random(len(f)) < 0.3  # a third wound backwards
        f[flip] = f[flip][:, [0, 2, 1]]
        f = f[rng.random(len(f)) > 0.02]  # a few missing
        axis = v.mean(axis=0)
        inner = (v - axis) * [0.85, 1.0, 0.85] + axis  # an inner layer, wound inward
        soup_v += [v, inner]
        soup_f += [f + n, f[:, [0, 2, 1]] + n + len(v)]
        n += 2 * len(v)
    floater = trimesh.creation.icosphere(subdivisions=1, radius=0.02)
    soup_v.append(np.asarray(floater.vertices) + [0.4, 1.0, 0])
    soup_f.append(np.asarray(floater.faces) + n)
    result, job = run_on(tmp_path, np.vstack(soup_v), np.vstack(soup_f), [])
    assert result["watertight"] is True and result["pieces"] > 1
    sv, sf = load_mesh(job.output("shell.glb"))
    assert len(trimesh.Trimesh(sv, sf, process=False).split(only_watertight=False)) == 1  # the floater is gone
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(sv.astype(np.float32)), o3d.core.Tensor(sf.astype(np.uint32)))
    scale = STATURE / 1000 / (1.25 + 0.42 - 0.01)  # the soup's height to the stature
    gap = np.array([[0.0, 0.45 * scale, 0.0]], np.float32)  # half way between the legs
    assert float(scene.compute_signed_distance(o3d.core.Tensor(gap)).numpy()[0]) > 0.015  # outside, far from any membrane
    leg = np.array([[0.06 * scale, 0.45 * scale, 0.0]], np.float32)
    assert float(scene.compute_signed_distance(o3d.core.Tensor(leg)).numpy()[0]) < -0.03  # inside a leg
