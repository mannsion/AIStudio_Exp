import json
import sys
import threading
import time

import pytest
from starlette.testclient import TestClient

from anatomy import app as app_module, ops as ops_package
from anatomy.job import Job

started = threading.Event()


def echo(job: Job) -> dict:
    text = job.input("in.txt").read_text()
    job.progress("read", 1, 2)
    job.output("out.txt").write_text(text.upper())
    job.output("out.json").write_text(json.dumps({"n": len(text)}))
    job.progress("wrote", 2, 2)
    return {"length": len(text), "scale": job.params.get("scale")}


def spin(job: Job) -> dict:
    job.output("partial.bin").write_bytes(b"x")
    started.set()
    for i in range(1000):
        job.progress("spin", i, 1000)
        time.sleep(0.01)
    return {}


def broken(job: Job) -> dict:
    job.output("half.txt").write_text("x")
    raise ValueError("The mesh has no triangles.")


@pytest.fixture
def client(tmp_path):
    started.clear()
    app = app_module.create_app(ops={"echo": echo, "spin": spin, "broken": broken}, data=tmp_path)
    with TestClient(app) as c:
        yield c


def events(client, job_id):
    with client.stream("GET", f"/jobs/{job_id}/events") as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        return [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]


def wait_state(client, job_id, state, seconds=10):
    end = time.time() + seconds
    while time.time() < end:
        s = client.get(f"/jobs/{job_id}").json()
        if s["state"] == state:
            return s
        time.sleep(0.02)
    raise AssertionError(f"{job_id} never reached {state}: {s}")


def test_health_lists_ops_and_versions(client):
    body = client.get("/health").json()
    assert body["ok"] is True
    assert body["ops"] == ["broken", "echo", "spin"]
    assert body["versions"]["python"]


def test_upload_run_stream_download_cleanup(client, tmp_path):
    put = client.put("/files/j1/in.txt", content=b"hello bones")
    assert put.json() == {"name": "in.txt", "size": 11}
    first = client.post("/jobs", json={"id": "j1", "op": "echo", "params": {"scale": 2}, "inputs": ["in.txt"]})
    assert first.status_code == 200 and first.json()["state"] in ("queued", "running", "succeeded")

    seen = events(client, "j1")
    assert seen[-1]["state"] == "succeeded"
    done = client.get("/jobs/j1").json()
    assert done["result"] == {"length": 11, "scale": 2}
    assert done["outputs"] == [{"name": "out.txt", "mime": "text/plain", "size": 11},
                               {"name": "out.json", "mime": "application/json", "size": len('{"n": 11}')}]
    assert done["startedAt"] <= done["endedAt"] and done["error"] is None
    assert done["progress"] == {"stage": "done", "value": 1, "max": 1}

    got = client.get("/files/j1/out.txt")
    assert got.content == b"HELLO BONES" and got.headers["content-type"].startswith("text/plain")
    assert client.get("/files/j1/nope.txt").status_code == 404

    # idempotent by id: the same job comes back, nothing runs again
    again = client.post("/jobs", json={"id": "j1", "op": "spin", "params": {}, "inputs": []}).json()
    assert again["op"] == "echo" and again["state"] == "succeeded"
    # a finished job's events are its last status
    assert [s["state"] for s in events(client, "j1")] == ["succeeded"]

    assert client.delete("/files/j1").json() == {"deleted": 3}
    assert not (tmp_path / "j1").exists()
    assert client.get("/jobs/j1").status_code == 404
    assert client.get("/files/j1/out.txt").status_code == 404
    assert client.delete("/files/j1").json() == {"deleted": 0}


def watcher(job: Job) -> dict:
    for i in range(3):
        job.watch({"step": i}, force=True)
    return {}


def test_a_jobs_watch_state_is_on_its_status(tmp_path):
    app = app_module.create_app(ops={"watcher": watcher}, data=tmp_path)
    with TestClient(app) as c:
        c.post("/jobs", json={"id": "w", "op": "watcher", "params": {}, "inputs": []})
        assert wait_state(c, "w", "succeeded")["watch"] == {"step": 2}


def unfinished(job: Job) -> dict:
    import numpy as np

    job.progress("measuring", float("nan"), 1)
    job.watch({"numbers": [{"id": "a", "value": float("nan")}], "size": np.float32(2.5)}, force=True)
    return {"alignment": {"front": {"before": float("nan"), "after": float("inf"), "shift": np.array([1.0, np.nan])}}, "count": np.int64(3)}


def test_numbers_that_are_not_finite_never_make_a_status_unreadable(tmp_path):
    app = app_module.create_app(ops={"unfinished": unfinished}, data=tmp_path)
    with TestClient(app) as c:
        c.post("/jobs", json={"id": "n", "op": "unfinished", "params": {}, "inputs": []})
        status = wait_state(c, "n", "succeeded")
        assert status["result"] == {"alignment": {"front": {"before": None, "after": None, "shift": [1.0, None]}}, "count": 3}
        assert status["watch"] == {"numbers": [{"id": "a", "value": None}], "size": 2.5}
        assert all(json.loads(json.dumps(event, allow_nan=False)) == event for event in events(c, "n"))


def test_watch_is_throttled_unless_forced(tmp_path):
    shown = []
    job = Job(id="t", op="x", params={}, inputs=[], folder=tmp_path, publish=shown.append)
    for i in range(50):
        job.watch({"i": i})
    job.watch({"i": "last"}, force=True)
    assert shown[0] == {"i": 0} and shown[-1] == {"i": "last"} and len(shown) < 10


def test_progress_events_in_order(client):
    client.put("/files/p/in.txt", content=b"abc")
    client.post("/jobs", json={"id": "p", "op": "echo", "params": {}, "inputs": ["in.txt"]})
    seen = events(client, "p")
    states = [s["state"] for s in seen]
    assert states[-1] == "succeeded" and states.count("succeeded") == 1
    assert states == sorted(states, key=["queued", "running", "succeeded"].index)


def test_cancel_running_and_queued_one_at_a_time(client, tmp_path):
    client.post("/jobs", json={"id": "long", "op": "spin", "params": {}, "inputs": []})
    client.put("/files/next/in.txt", content=b"x")
    client.post("/jobs", json={"id": "next", "op": "echo", "params": {}, "inputs": ["in.txt"]})
    assert started.wait(10)
    assert client.get("/jobs/long").json()["state"] == "running"
    assert client.get("/jobs/next").json()["state"] == "queued"  # one job at a time

    queued = client.post("/jobs/next/cancel").json()
    assert queued["state"] == "cancelled"
    client.post("/jobs/long/cancel")
    seen = events(client, "long")
    assert seen[-1]["state"] == "cancelled"
    assert "outputs" not in seen[-1]
    assert not (tmp_path / "long" / "partial.bin").exists()  # partial outputs removed
    # cancelling an ended job changes nothing
    assert client.post("/jobs/long/cancel").json()["state"] == "cancelled"
    assert client.post("/jobs/missing/cancel").status_code == 404


def test_delete_cancels_a_running_job(client, tmp_path):
    client.post("/jobs", json={"id": "gone", "op": "spin", "params": {}, "inputs": []})
    assert started.wait(10)
    assert client.delete("/files/gone").json()["deleted"] >= 0
    assert client.get("/jobs/gone").status_code == 404
    assert not (tmp_path / "gone").exists()


def test_failures_are_recorded(client, tmp_path):
    client.post("/jobs", json={"id": "f", "op": "broken", "params": {}, "inputs": []})
    s = wait_state(client, "f", "failed")
    assert s["error"] == {"message": "The mesh has no triangles."}
    assert not (tmp_path / "f" / "half.txt").exists()

    client.post("/jobs", json={"id": "m", "op": "echo", "params": {}, "inputs": ["in.txt"]})
    s = wait_state(client, "m", "failed")
    assert "in.txt" in s["error"]["message"]


@pytest.mark.parametrize("method, url, body", [
    ("put", "/files/ok/.hidden", None),
    ("put", "/files/ok/a..b", None),
    ("put", "/files/a..b/x.txt", None),
    ("put", "/files/ok/a%20b", None),
    ("get", "/files/ok/.hidden", None),
    ("delete", "/files/.x", None),
    ("post", "/jobs", {"id": "../x", "op": "echo", "params": {}, "inputs": []}),
    ("post", "/jobs", {"id": "ok", "op": "echo", "params": {}, "inputs": ["../in.txt"]}),
    ("post", "/jobs", {"id": "ok", "op": "nope", "params": {}, "inputs": []}),
    ("post", "/jobs", {"id": "ok", "op": "echo", "params": [], "inputs": []}),
    ("post", "/jobs", {"op": "echo"}),
    ("get", "/jobs/..x", None),
])
def test_bad_names_and_requests_refused(client, method, url, body):
    r = client.request(method.upper(), url, content=b"x" if method == "put" else None,
                       json=body if body is not None else None)
    assert r.status_code == 400
    assert r.json()["error"]


def test_bad_json_and_unknown_job(client):
    assert client.post("/jobs", content=b"not json").status_code == 400
    assert client.get("/jobs/unknown").status_code == 404
    assert client.get("/jobs/unknown/events").status_code == 404


def test_mime_by_extension():
    assert app_module.mime_for("a.png") == "image/png"
    assert app_module.mime_for("a.GLB") == "model/gltf-binary"
    assert app_module.mime_for("tri.u32") == "application/octet-stream"
    assert app_module.mime_for("noext") == "application/octet-stream"


def test_ops_are_discovered_from_the_package(tmp_path, monkeypatch):
    (tmp_path / "zz_tiny_op.py").write_text("OP = 'zz-tiny'\n\ndef run(job):\n    return {'ok': True}\n")
    (tmp_path / "zz_not_an_op.py").write_text("X = 1\n")
    (tmp_path / "zz_broken_op.py").write_text("import not_a_real_module\nOP = 'zz-broken'\n\ndef run(job):\n    return {}\n")
    monkeypatch.setattr(ops_package, "__path__", [*ops_package.__path__, str(tmp_path)])
    try:
        found = ops_package.discover()
        assert found["zz-tiny"](None) == {"ok": True}
        assert "zz-broken" not in found
        assert all(callable(run) for run in found.values())
    finally:
        for name in ("zz_tiny_op", "zz_not_an_op", "zz_broken_op"):
            sys.modules.pop(f"anatomy.ops.{name}", None)


@pytest.fixture
def engine_client(tmp_path):
    app = app_module.create_app(data=tmp_path, engine="engine_ops:ops")
    with TestClient(app) as c:
        yield c


def test_the_engine_process_runs_ops_and_keeps_its_memory_between_jobs(engine_client):
    c = engine_client
    c.post("/jobs", json={"id": "m1", "op": "remember", "params": {"value": 1}, "inputs": []})
    assert wait_state(c, "m1", "succeeded", 60)["result"] == {"seen": [1]}
    c.post("/jobs", json={"id": "m2", "op": "remember", "params": {"value": 2}, "inputs": []})
    assert wait_state(c, "m2", "succeeded", 60)["result"] == {"seen": [1, 2]}
    assert c.get("/health").json()["ops"] == ["echo", "remember", "stuck"]


def test_a_cancelled_op_that_never_checks_is_killed_and_the_next_job_runs_on_a_fresh_engine(engine_client, tmp_path):
    c = engine_client
    c.post("/jobs", json={"id": "r1", "op": "remember", "params": {"value": 1}, "inputs": []})
    wait_state(c, "r1", "succeeded", 60)
    c.post("/jobs", json={"id": "s1", "op": "stuck", "params": {}, "inputs": []})
    wait_state(c, "s1", "running", 60)
    end = time.time() + 30
    while c.get("/jobs/s1").json()["progress"]["stage"] != "stuck" and time.time() < end:
        time.sleep(0.05)
    asked = time.time()
    c.post("/jobs/s1/cancel")
    done = wait_state(c, "s1", "cancelled", 10)
    assert time.time() - asked < app_module.GRACE_S + 3, "killed within the grace"
    assert done["error"] is None
    c.post("/jobs", json={"id": "e1", "op": "echo", "params": {"text": "after"}, "inputs": []})
    after = wait_state(c, "e1", "succeeded", 60)
    assert after["result"] == {"text": "after", "seen": []}, "a fresh engine: the killed one's memory is gone"
    assert (tmp_path / "e1" / "out.txt").read_text() == "after"
