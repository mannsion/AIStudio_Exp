"""The live feed (anatomy/live.py) in a temporary job folder: part files parse back in the exact format, decimation caps the
faces, replaces and seq numbering, the watch state's shape, the log capped at 400 lines; grid.extract's chunks cover the
surface and leave the result unchanged; the files route serves live parts and nothing outside the job folder."""

import inspect
import json
import struct

import numpy as np
import pytest

from anatomy import live
from anatomy.job import Job


def make_job(tmp_path, states):
    folder = tmp_path / "job"
    folder.mkdir()
    return Job("j", "plan_build", {}, [], folder, publish=states.append)


def grid_mesh(n: int) -> tuple[np.ndarray, np.ndarray]:
    """A flat (n+1) × (n+1) vertex sheet in mm: 2 n² triangles."""
    x, y = np.meshgrid(np.arange(n + 1, dtype=np.float64), np.arange(n + 1, dtype=np.float64), indexing="ij")
    V = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1) * 10.0
    i = np.arange(n)[:, None] * (n + 1) + np.arange(n)[None]
    a, b, c, d = i.ravel(), i.ravel() + n + 1, i.ravel() + n + 2, i.ravel() + 1
    return V, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def test_a_part_file_parses_back_in_the_exact_format(tmp_path):
    states = []
    feed = live.Feed(make_job(tmp_path, states))
    V = np.array([[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [0.0, 500.0, -250.0]])
    feed.part("bone", "femur_L", V, np.array([[0, 1, 2]]), max_faces=4000)
    data = (feed.folder / "00000.part").read_bytes()
    (h,) = struct.unpack_from("<I", data, 0)
    assert (4 + h) % 4 == 0
    header = json.loads(data[4:4 + h].decode("utf-8"))
    assert header == {"seq": 0, "layer": "bone", "name": "femur_L", "vertices": 3, "faces": 1, "replaces": None}
    assert len(data) == 4 + h + 3 * 3 * 4 + 1 * 3 * 4
    verts = np.frombuffer(data, "<f4", 9, 4 + h).reshape(3, 3)
    faces = np.frombuffer(data, "<u4", 3, 4 + h + 36).reshape(1, 3)
    np.testing.assert_allclose(verts, V * 0.001, rtol=1e-6)  # metres, as layers.glb
    assert faces.tolist() == [[0, 1, 2]]
    header2, V2, F2 = live.decode(data)
    assert header2 == header and np.array_equal(V2, verts) and np.array_equal(F2, faces)


def test_the_unit_is_the_layer_glbs():
    from anatomy.plan import export

    assert inspect.signature(export.write_glb).parameters["scale"].default == live.SCALE


def test_header_padding_holds_for_every_name_length():
    for k in range(12):
        data = live.encode(3, "muscle", "m" * k, np.zeros((3, 3)), np.array([[0, 1, 2]]), "x" * (k % 3) or None)
        (h,) = struct.unpack_from("<I", data, 0)
        assert (4 + h) % 4 == 0
        assert live.decode(data)[0]["name"] == "m" * k


def test_decimation_caps_the_faces(tmp_path):
    pytest.importorskip("open3d")
    V, F = grid_mesh(40)  # 3200 triangles
    feed = live.Feed(make_job(tmp_path, []))
    feed.part("muscle", "biceps_L", V, F, max_faces=500)
    feed.part("fat", "fat:chunk:0", V, F, max_faces=300)
    for seq, cap in ((0, 500), (1, 300)):
        header, _, faces = live.decode((feed.folder / f"{seq:05d}.part").read_bytes())
        assert 0 < header["faces"] <= cap and len(faces) == header["faces"]
        assert faces.max() < header["vertices"]


def test_a_mesh_under_the_cap_is_written_whole(tmp_path):
    V, F = grid_mesh(4)
    feed = live.Feed(make_job(tmp_path, []))
    feed.part("volume", "lung_L", V, F, max_faces=4000)
    header, verts, faces = live.decode((feed.folder / "00000.part").read_bytes())
    assert header["faces"] == len(F) and np.array_equal(faces, F.astype(np.uint32))


def test_seq_numbering_replaces_and_chunks(tmp_path):
    states = []
    feed = live.Feed(make_job(tmp_path, states))
    V, F = grid_mesh(2)
    piece = feed.chunks("fat", 6000)
    piece(V, F)
    piece(V, F)
    feed.part("fat", "fat", V, F, max_faces=150000, replaces="fat:chunk")
    feed.part("fat", "empty", np.zeros((0, 3)), np.zeros((0, 3), np.int64), max_faces=10)  # nothing to draw: no part
    headers = [live.decode(p.read_bytes())[0] for p in sorted(feed.folder.glob("*.part"))]
    assert [h["seq"] for h in headers] == [0, 1, 2]
    assert [h["name"] for h in headers] == ["fat:chunk:0", "fat:chunk:1", "fat"]
    assert [h["replaces"] for h in headers] == [None, None, "fat:chunk"]
    assert states[-1]["live"] == {"parts": 3, "run": "j"}
    assert [x["text"] for x in states[-1]["log"]] == ["fat: 8 faces"]  # chunks are not logged
    with pytest.raises(ValueError):
        feed.part("hair", "x", V, F, max_faces=10)


def test_ligaments_are_a_live_layer_between_bone_and_muscle(tmp_path):
    assert live.LAYERS.index("bone") < live.LAYERS.index("ligament") < live.LAYERS.index("muscle")
    states = []
    feed = live.Feed(make_job(tmp_path, states))
    V, F = grid_mesh(1)
    feed.part("ligament", "acl_L", V, F, max_faces=100)
    data = (feed.folder / "00000.part").read_bytes()
    header, _, _ = live.decode(data)
    assert header["layer"] == "ligament" and header["name"] == "acl_L"


def test_a_new_feed_starts_from_an_empty_live_folder(tmp_path):
    job = make_job(tmp_path, [])
    V, F = grid_mesh(1)
    live.Feed(job).part("bone", "a", V, F, max_faces=10)
    assert not list(live.Feed(job).folder.iterdir())


def test_watch_state_shape_and_throttle(tmp_path, monkeypatch):
    states = []
    clock = [100.0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(live.time, "time", lambda: 1_700_000_000.0)
    feed = live.Feed(make_job(tmp_path, states))
    feed.step("bones", "Bones", 0, 10)
    assert len(states) == 1
    state = states[-1]
    assert set(state) == {"live", "step", "log"}
    assert state["live"] == {"parts": 0, "run": "j"}
    assert state["step"] == {"name": "bones", "label": "Bones", "done": 0, "total": 10, "startedAt": 1_700_000_000_000}
    feed.step("bones", "Bones", 1, 10)  # within the throttle: held back
    feed.log("held")
    assert len(states) == 1
    clock[0] += live.THROTTLE_S
    feed.step("bones", "Bones", 2, 10)
    assert len(states) == 2 and states[-1]["step"]["done"] == 2
    assert states[-1]["log"] == [{"at": 1_700_000_000_000, "text": "held"}]
    V, F = grid_mesh(1)
    feed.part("bone", "femur_L", V, F, max_faces=10, seconds=0.42)  # a part publishes at once
    assert len(states) == 3 and states[-1]["live"]["parts"] == 1
    assert states[-1]["log"][-1]["text"] == "bone femur_L: 2 faces, 0.4 s"
    feed.log("last")
    feed.flush()
    assert states[-1]["log"][-1]["text"] == "last"


def test_started_at_changes_with_the_step(tmp_path, monkeypatch):
    states = []
    now = [1_000.0]
    monkeypatch.setattr(live.time, "time", lambda: now[0])
    feed = live.Feed(make_job(tmp_path, states))
    feed.step("a", "A", 0, 1)
    now[0] = 2_000.0
    feed.step("a", "A", 1, 1)
    assert feed.current["startedAt"] == 1_000_000
    feed.step("b", "B", 0, 1)
    assert feed.current["startedAt"] == 2_000_000


def test_the_log_keeps_the_last_400_lines(tmp_path):
    states = []
    feed = live.Feed(make_job(tmp_path, states))
    for i in range(1000):
        feed.log(f"line {i}")
    feed.flush()
    lines = states[-1]["log"]
    assert len(lines) == 400
    assert lines[0]["text"] == "line 600" and lines[-1]["text"] == "line 999"


def test_large_counts_are_grouped(tmp_path):
    states = []
    feed = live.Feed(make_job(tmp_path, states))
    V, F = grid_mesh(40)
    feed.part("skin", "skin", V, F, max_faces=10_000)
    assert states[-1]["log"][-1]["text"] == "skin: 3 200 faces"


def test_extract_chunks_cover_the_surface_and_leave_the_result_unchanged():
    torch = pytest.importorskip("torch")  # noqa: F841
    pytest.importorskip("skimage")
    from anatomy.plan import field as F, grid

    sphere = F.Sphere([0.3, 0.1, -0.2], 20.0)
    box = ([-30, -30, -30], [30, 30, 30])
    plain = grid.extract(sphere, *box, 1.0, block=4)
    got = []
    fed = grid.extract(sphere, *box, 1.0, block=4, chunks=lambda V, f: got.append((V.copy(), f.copy())))
    assert np.array_equal(plain[0], fed[0]) and np.array_equal(plain[1], fed[1])
    assert len(got) > 1
    for V, f in got:
        assert len(f) and f.min() >= 0 and f.max() < len(V)
        r = np.linalg.norm(V - np.array([0.3, 0.1, -0.2]), axis=1)
        assert np.all(np.abs(r - 20.0) < 1.0)  # world mm, on the surface
    assert sum(len(f) for _, f in got) >= len(plain[1])  # every triangle sent once, before welding drops duplicates


def test_the_files_route_serves_live_parts_and_nothing_outside(tmp_path):
    from starlette.testclient import TestClient

    from anatomy import app as app_module

    client = TestClient(app_module.create_app(ops={}, data=tmp_path))
    (tmp_path / "j" / "live").mkdir(parents=True)
    (tmp_path / "j" / "live" / "00000.part").write_bytes(b"abcd")
    (tmp_path / "secret.txt").write_text("no")
    got = client.get("/files/j/live/00000.part")
    assert got.status_code == 200 and got.content == b"abcd"
    assert client.get("/files/j/live/00001.part").status_code == 404
    assert client.get("/files/j/..%2F/secret.txt").status_code in (400, 404)
    assert client.get("/files/j/.hidden/00000.part").status_code == 400


def test_weld_merges_block_borders_and_drops_degenerate_triangles():
    # two triangles from different "blocks" sharing an edge with duplicated vertices, plus one collapsed triangle
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0.0000001], [0, 1, 0], [1, 1, 0], [5, 5, 5], [5, 5, 5], [5, 5, 5]], float)
    F = np.array([[0, 1, 2], [3, 5, 4], [6, 7, 8]])
    Vw, Fw = live.weld(V, F)
    assert len(Vw) == 4 and len(Fw) == 2
    assert Fw.max() < len(Vw)


def _sphere_sdf(p):
    return np.linalg.norm(p, axis=1) - 10.0


def test_outward_turns_inward_faces_and_keeps_outward_ones():
    # one triangle on a sphere of radius 10 mm, wound outward (+Z normal at (0, 0, 10)), then reversed
    V = np.array([[0.0, 0.0, 10.0], [1.0, 0.0, 10.0], [0.0, 1.0, 10.0]])
    out = np.array([[0, 1, 2]])
    assert live.outward(_sphere_sdf, V, out).tolist() == [[0, 1, 2]]
    assert live.outward(_sphere_sdf, V, out[:, [0, 2, 1]]).tolist() == [[0, 1, 2]]


def test_snapped_chunks_share_their_border_vertices(tmp_path):
    states = []
    feed = live.Feed(make_job(tmp_path, states))
    V, F = grid_mesh(8)
    left, right = F[: len(F) // 2], F[len(F) // 2:]
    Vj = V + np.array([0.013, -0.007, 0.0])  # a jitter far below the cell
    feed.part("fat", "fat:chunk:0", Vj, left, max_faces=32)
    feed.part("fat", "fat:chunk:1", Vj, right, max_faces=32)
    a = live.decode((feed.folder / "00000.part").read_bytes())[1]
    b = live.decode((feed.folder / "00001.part").read_bytes())[1]
    shared = {tuple(v) for v in a.tolist()} & {tuple(v) for v in b.tolist()}
    assert shared, "chunks of one layer meet on identical vertices"
