import numpy as np
import pytest
import trimesh

pytest.importorskip("open3d")

from anatomy.mesh import save_glb  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.ops import fit_cameras  # noqa: E402
from anatomy.ops.raycast import make_scene  # noqa: E402

SHOT = {"id": "front", "width": 96, "height": 96, "eye": [0.0, 1.0, 3.0], "target": [0.0, 1.0, 0.0], "up": [0.0, 1.0, 0.0],
        "lensMm": 50.0, "sensorMm": 36.0, "nearM": 0.1, "farM": 10.0, "pass": "mask"}


def figure():
    body = trimesh.creation.box(extents=[0.5, 1.6, 0.3])
    body.apply_translation([0, 0.8, 0])
    arm = trimesh.creation.box(extents=[0.9, 0.15, 0.15])
    arm.apply_translation([0.2, 1.3, 0])
    return trimesh.util.concatenate([body, arm])


def test_a_perturbed_prior_is_fitted_back_onto_the_silhouette(tmp_path):
    mesh = figure()
    scene = make_scene(mesh.vertices, mesh.faces)
    target = fit_cameras.silhouette(scene, SHOT)
    prior = {**SHOT, "eye": [0.25, 1.1, 3.3], "target": [0.05, 0.95, 0.0]}
    start = fit_cameras.iou(fit_cameras.silhouette(scene, prior), target)
    result = fit_cameras.fit(scene, target, prior, iterations=150)
    assert result["iou"] > max(0.97, start)


def test_the_op_reads_masks_and_answers_per_view(tmp_path):
    mesh = figure()
    save_glb(tmp_path / "body.glb", mesh.vertices, mesh.faces)
    scene = make_scene(mesh.vertices, mesh.faces)
    fit_cameras.silhouette(scene, SHOT).astype(np.uint8).tofile(tmp_path / "mask-front.u8")
    job = Job(id="j", op="fit_cameras", params={"mesh": "body.glb", "shots": [{"view": "front", "prior": SHOT, "mask": "mask-front.u8"}], "iterations": 30},
              inputs=["body.glb", "mask-front.u8"], folder=tmp_path)
    result = fit_cameras.run(job)
    assert result["fits"][0]["view"] == "front" and result["fits"][0]["iou"] > 0.99


def test_every_camera_tried_is_reported_with_the_best_so_far(tmp_path):
    mesh = figure()
    scene = make_scene(mesh.vertices, mesh.faces)
    target = fit_cameras.silhouette(scene, SHOT)
    prior = {**SHOT, "eye": [0.25, 1.1, 3.3], "target": [0.05, 0.95, 0.0]}
    seen = []
    result = fit_cameras.fit(scene, target, prior, iterations=40, report=seen.append)
    assert seen and [s["evals"] for s in seen] == list(range(1, len(seen) + 1))
    assert all(set(s["shot"]) == set(fit_cameras.SHOT_KEYS) for s in seen)
    bests = [s["best"] for s in seen]
    assert bests == sorted(bests) and bests[0] >= seen[0]["start"]
    assert {s["level"] for s in seen} == {0, 1, 2, 3}
    assert max(s["iou"] for s in seen) >= result["iou"] - 1e-9


def test_the_op_shows_each_view_as_it_fits_and_its_end(tmp_path):
    mesh = figure()
    save_glb(tmp_path / "body.glb", mesh.vertices, mesh.faces)
    scene = make_scene(mesh.vertices, mesh.faces)
    fit_cameras.silhouette(scene, SHOT).astype(np.uint8).tofile(tmp_path / "mask-front.u8")
    shown = []
    job = Job(id="j", op="fit_cameras", params={"mesh": "body.glb", "shots": [{"view": "front", "prior": SHOT, "mask": "mask-front.u8"}], "iterations": 30},
              inputs=["body.glb", "mask-front.u8"], folder=tmp_path, publish=shown.append)
    fit_cameras.run(job)
    assert shown and all(s["op"] == "fit_cameras" and s["view"] == "front" for s in shown)
    assert shown[-1]["done"] is True and shown[-1]["iou"] > 0.99


def test_a_large_view_is_fitted_at_capped_sizes_and_answered_at_its_own(tmp_path):
    mesh = figure()
    scene = make_scene(mesh.vertices, mesh.faces)
    big = {**SHOT, "width": 1600, "height": 1200}
    target = fit_cameras.silhouette(scene, big)
    prior = {**big, "eye": [0.2, 1.05, 3.2]}
    seen = []
    result = fit_cameras.fit(scene, target, prior, iterations=15, report=seen.append)
    coarse = [s["shot"] for s in seen if s["level"] < 2]
    fine = [s["shot"] for s in seen if s["level"] >= 2]
    assert coarse and max(max(s["width"], s["height"]) for s in coarse) <= fit_cameras.COARSE_MAX
    assert fine and {(s["width"], s["height"]) for s in fine} == {(768, 576)}
    assert result["shot"]["width"] == 1600 and result["shot"]["height"] == 1200 and result["iou"] > max(0.95, result["start"])
