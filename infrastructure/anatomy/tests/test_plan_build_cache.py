"""The build cache (anatomy/plan/build_cache.py): a step's key holds only the plan files that step reads (an edit of the skin's
design keeps the skeleton's key, it changes the soft step's), and the meshes of a step outlive the process on disk."""

import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import build_cache  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PLANS, load_plan  # noqa: E402


def keys_of(plan):
    res = resolve(plan, {"sex": "F"})
    return build_cache.step_keys(plan, res, seed=0, pose={}, dtype=torch.float32, envelope_voxel=2.5, parts=("bone", "muscle", "volume", "fat", "skin"))


def test_a_skin_design_edit_keeps_the_skeleton_key(tmp_path):
    folder = tmp_path / "human"
    shutil.copytree(PLANS / "human", folder)
    before = keys_of(load_plan(folder))
    path = folder / "skin" / "shell.json"
    doc = json.loads(path.read_text())
    doc["shell"]["blend"]["base"] = doc["shell"]["blend"]["base"] + 1.0
    path.write_text(json.dumps(doc))
    after = keys_of(load_plan(folder))
    assert after["skeleton"] == before["skeleton"] and after["muscles"] == before["muscles"]
    assert after["soft"] != before["soft"]


def test_a_bone_edit_changes_every_key(tmp_path):
    folder = tmp_path / "human"
    shutil.copytree(PLANS / "human", folder)
    before = keys_of(load_plan(folder))
    path = sorted((folder / "bones").glob("*.json"))[0]
    path.write_text(path.read_text() + "\n")  # the bytes changed, the content not: the key follows the bytes
    after = keys_of(load_plan(folder))
    assert all(after[s] != before[s] for s in ("skeleton", "muscles", "soft"))


def test_meshes_outlive_the_process_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("ANATOMY_DATA", str(tmp_path))
    build_cache.clear()
    keys = {"skeleton": "k1", "muscles": "k2", "soft": "k3"}
    V = np.random.default_rng(0).normal(size=(10, 3))
    F = np.array([[0, 1, 2], [2, 3, 4]])
    build_cache.keep_mesh(keys, "skeleton", "femur_L", 0.6, V, F)
    build_cache.clear()  # a new worker: nothing in memory
    got = build_cache.mesh(keys, "skeleton", "femur_L", 0.6)
    assert got is not None and np.array_equal(got[0], V) and np.array_equal(got[1], F)
    assert build_cache.mesh(keys, "skeleton", "femur_L", 1.0) is None
    assert build_cache.mesh(keys, "muscles", "femur_L", 0.6) is None


def test_old_keys_leave_the_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("ANATOMY_DATA", str(tmp_path))
    monkeypatch.setattr(build_cache, "DISK_KEYS", 2)
    for i in range(4):
        build_cache.keep_mesh({"skeleton": f"k{i}"}, "skeleton", "bone", 1.0, np.zeros((3, 3)), np.array([[0, 1, 2]]))
    assert len(list((tmp_path / "cache" / "meshes").iterdir())) == 2
