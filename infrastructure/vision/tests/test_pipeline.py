import copy

import numpy as np
import pytest

from vision import pipeline
from vision.device import Model

SIZE = 128


def spec():
    return {"id": "t", "label": "Test", "analyzers": [
        {"id": "objects", "kind": "yolo-seg", "weights": "vision/seg.pt", "imgsz": SIZE, "conf": 0.25},
        {"id": "people", "kind": "yolo-pose", "weights": "vision/pose.pt", "imgsz": SIZE, "conf": 0.25},
        {"id": "wholebody", "kind": "dwpose", "weights": "vision/dw.onnx", "on": "people", "conf": 0.3}]}


@pytest.fixture
def models(tmp_path):
    d = tmp_path / "models" / "vision"
    d.mkdir(parents=True)
    for n in ("seg.pt", "pose.pt", "dw.onnx"):
        (d / n).write_bytes(b"x")
    return tmp_path / "models"


def fake_seg():
    out = np.zeros((1, 300, 38), np.float32)
    out[0, 0, :6] = [12.8, 12.8, 115.2, 115.2, 0.9, 0]
    out[0, 0, 6] = 1.0
    protos = np.full((1, 32, 32, 32), 0, np.float32)
    protos[0, 0] = 10.0
    return Model(lambda x: [out, protos], [1, 3, SIZE, SIZE])


def fake_pose():
    out = np.zeros((1, 300, 57), np.float32)
    out[0, 0, :6] = [12.8, 12.8, 115.2, 115.2, 0.8, 0]
    out[0, 0, 6:] = np.tile([64, 64, 0.9], 17)

    return Model(lambda x: [out], [1, 3, SIZE, SIZE])


def fake_dw():
    def run(b):
        x = np.zeros((b.shape[0], 133, 576), np.float32)
        y = np.zeros((b.shape[0], 133, 768), np.float32)
        x[:, :, 288], y[:, :, 384] = 0.9, 0.9
        return [x, y]
    return Model(run, [None, 3, 384, 288])


def engine(models, tmp_path, converter=None):
    by_name = {"seg.pt": fake_seg, "pose.pt": fake_pose, "dw.onnx": fake_dw}
    cpu = {"model": "t", "logical": 2, "physical": 1, "threads": 1, "capable": True,
           "flags": {"avx2": True, "fma": True, "avx512": False, "vnni": False, "bf16": False}}
    dev = {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}
    return pipeline.Engine(models, tmp_path / "cache", cpu, dev, loader=lambda p: by_name[p.name](),
                           converter=converter or (lambda p, s, c: (p, {0: "person"})))


@pytest.mark.parametrize("change, text", [
    (lambda s: s.update(analyzers=[]), "at least one"),
    (lambda s: s["analyzers"][1].update(id="objects"), "used twice"),
    (lambda s: s["analyzers"][0].update(kind="nope"), "unknown kind"),
    (lambda s: s["analyzers"][0].update(weights="../x.pt"), "inside the model folder"),
    (lambda s: s["analyzers"][0].update(weights="vision/missing.pt"), "not found"),
    (lambda s: s["analyzers"][0].update(imgsz=100), "multiple of 32"),
    (lambda s: s["analyzers"][2].update(on="objects"), "yolo-pose"),
    (lambda s: s["analyzers"][2].update(on="later"), "yolo-pose"),
    (lambda s: s["analyzers"][0].update(conf=2), "conf"),
])
def test_validation_errors(models, change, text):
    s = spec()
    change(s)
    with pytest.raises(pipeline.PipelineError, match=text):
        pipeline.validate(s, models)


def test_analyze_end_to_end_with_fakes(models, tmp_path):
    e = engine(models, tmp_path)
    assert e.status()["state"] == "idle"
    e.submit(spec(), wait=True)
    st = e.status()
    assert st["state"] == "ready" and [m["analyzer"] for m in st["models"]] == ["objects", "people", "wholebody"]
    assert st["progress"] == {"done": 3, "total": 3}
    first_hash = st["pipeline"]["hash"]
    e.submit(spec(), wait=True)  # same pipeline: nothing changes
    assert e.status()["pipeline"]["hash"] == first_hash and e.ready
    r = e.analyze(np.zeros((100, 100, 3), np.uint8))
    assert r["image"] == {"width": 100, "height": 100} and r["device"] == "cpu"
    assert r["summary"] == {"people": 1, "objects": {"person": 1}}
    obj, person = r["objects"][0], r["people"][0]
    assert obj["id"] == 1 and obj["polygon"] and person["id"] == 1 and person["object"] == 1
    assert len(person["body"]) == 17 and person["face"] is not None and len(person["hands"]) == 2
    assert set(r["timings"]["byAnalyzer"]) == {"objects", "people", "wholebody"} and r["faces"] == []
    only = e.analyze(np.zeros((100, 100, 3), np.uint8), ["wholebody"], polygons=False)  # brings its pose analyzer
    assert only["objects"] == [] and only["people"][0]["face"] is not None
    with pytest.raises(pipeline.UnknownAnalyzer):
        e.analyze(np.zeros((100, 100, 3), np.uint8), ["nope"])


def test_failure_has_a_sentence(models, tmp_path):
    def boom(p, s, c):
        raise RuntimeError("Out of disk space in the cache.")
    e = engine(models, tmp_path, converter=boom)
    e.submit(spec(), wait=True)
    st = e.status()
    assert st["state"] == "failed" and st["error"] == "Out of disk space in the cache." and not st["ok"]
    with pytest.raises(pipeline.PipelineError):
        e.analyze(np.zeros((10, 10, 3), np.uint8))


def test_pipeline_is_remembered(models, tmp_path):
    engine(models, tmp_path).submit(spec(), wait=True)
    e2 = engine(models, tmp_path)
    e2.resume()
    assert e2.spec["id"] == "t"


def test_person_object_matching():
    people = [{"box": (0, 0, 10, 10)}, {"box": (50, 50, 60, 60)}]
    objs = [{"id": 1, "label": "dog", "box": (0, 0, 10, 10)}, {"id": 2, "label": "person", "box": (1, 1, 10, 10)},
            {"id": 3, "label": "person", "box": (80, 80, 90, 90)}]
    assert pipeline.match_people(people, objs) == [2, None]
    assert pipeline.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_face_id_analyzer_validates_loads_and_is_only_run_when_asked(models, tmp_path):
    # the face-id test file's fixtures, by path: tests is not a package
    import importlib.util
    from pathlib import Path
    spec_ = importlib.util.spec_from_file_location("face_id_fixtures", Path(__file__).with_name("test_face_id.py"))
    fixtures = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(fixtures)
    KPS, scrfd_outputs = fixtures.KPS, fixtures.scrfd_outputs
    for n in ("det.onnx", "rec.onnx"):
        (models / "vision" / n).write_bytes(b"x")
    s = spec()
    s["analyzers"].append({"id": "faces", "kind": "face-id", "detector": "vision/det.onnx", "recognizer": "vision/rec.onnx", "conf": 0.5})
    for change, text in ((lambda a: a.update(detector="vision/missing.onnx"), "not found"),
                         (lambda a: a.update(recognizer="../rec.onnx"), "inside the model folder"),
                         (lambda a: a.update(recognizer=None), "model file")):
        bad = copy.deepcopy(s)
        change(bad["analyzers"][3])
        with pytest.raises(pipeline.PipelineError, match=text):
            pipeline.validate(bad, models)
    by_name = {"seg.pt": fake_seg, "pose.pt": fake_pose, "dw.onnx": fake_dw,
               "det.onnx": lambda: Model(lambda x: scrfd_outputs([(16, 20, 20, 0.8, 4.0, KPS)]), [1, 3, None, None]),
               "rec.onnx": lambda: Model(lambda x: [np.ones((1, 512), np.float32)], [1, 3, 112, 112])}
    cpu = {"model": "t", "logical": 2, "physical": 1, "threads": 1, "capable": True,
           "flags": {"avx2": True, "fma": True, "avx512": False, "vnni": False, "bf16": False}}
    dev = {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}
    e = pipeline.Engine(models, tmp_path / "cache", cpu, dev, loader=lambda p: by_name[p.name](), converter=lambda p, sz, c: (p, {0: "person"}))
    e.submit(s, wait=True)
    assert e.status()["state"] == "ready" and [m["weights"] for m in e.status()["models"]][-2:] == ["vision/det.onnx", "vision/rec.onnx"]
    picture = np.full((640, 640, 3), 90, np.uint8)
    r = e.analyze(picture)
    assert len(r["faces"]) == 1 and len(r["faces"][0]["embedding"]) == 512 and "faces" in r["timings"]["byAnalyzer"]
    assert e.analyze(picture, ["objects"])["faces"] == []
    assert len(e.analyze(picture, ["faces"])["faces"]) == 1


def test_closeup_portrait_promotes_person_seg_and_face_boxes_when_pose_misses(models, tmp_path):
    empty_pose = lambda: Model(lambda x: [np.zeros((1, 300, 57), np.float32)], [1, 3, SIZE, SIZE])  # noqa: E731
    by_name = {"seg.pt": fake_seg, "pose.pt": empty_pose, "dw.onnx": fake_dw}
    cpu = {"model": "t", "logical": 2, "physical": 1, "threads": 1, "capable": True,
           "flags": {"avx2": True, "fma": True, "avx512": False, "vnni": False, "bf16": False}}
    dev = {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}
    e = pipeline.Engine(models, tmp_path / "cache", cpu, dev, loader=lambda p: by_name[p.name](),
                        converter=lambda p, s, c: (p, {0: "person"}))
    e.submit(spec(), wait=True)
    r = e.analyze(np.zeros((100, 100, 3), np.uint8))
    assert r["summary"]["people"] == 1
    assert len(r["people"]) == 1 and len(r["people"][0]["body"]) == 17 and r["people"][0]["face"] is not None
    # Face-only fallback when neither yolo-pose nor yolo-seg finds a person box
    promoted = pipeline.promote_closeup_people(
        [], [], [{"score": 0.91, "box": {"x": 200, "y": 120, "width": 160, "height": 200}}], 640, 640
    )
    assert len(promoted) == 1 and promoted[0]["_need_body"] is True
    x1, y1, x2, y2 = promoted[0]["box"]
    assert 0 <= x1 < 200 and 0 <= y1 < 120 and x2 > 360 and y2 > 320
