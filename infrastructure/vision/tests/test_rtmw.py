import os
from pathlib import Path

import numpy as np
import pytest

from vision import pipeline, rtmw
from vision.device import Model


def simcc(n=1, x_bin=288, y_bin=384, value=0.9):
    x = np.zeros((n, 133, 576), np.float32)
    y = np.zeros((n, 133, 768), np.float32)
    x[:, :, x_bin], y[:, :, y_bin] = value, value
    return x, y


def test_decode_scores_are_the_mean_of_both_peaks():
    x, y = simcc()
    x[0, 0, 200], y[0, 0, 300] = 1.0, 0.6
    x[0, 0, 288], y[0, 0, 384] = 0, 0
    pts, score, spread = rtmw.decode_simcc(x, y)
    assert tuple(pts[0, 0]) == (100.0, 150.0) and np.isclose(score[0, 0], 0.8)
    assert spread[0, 0] == 0.0  # one bin on each axis: no spread


def test_spread_is_the_peaks_second_moment():
    x = np.zeros((1, 1, 576), np.float32)
    x[0, 0, 99], x[0, 0, 100], x[0, 0, 101] = 1.0, 2.0, 1.0
    assert np.isclose(rtmw.peak_spread(x, np.array([[100]]))[0, 0], np.sqrt(0.5))
    x[0, 0, 300] = 5.0  # outside the window: not counted
    assert np.isclose(rtmw.peak_spread(x, np.array([[100]]))[0, 0], np.sqrt(0.5))
    edge = np.zeros((1, 1, 576), np.float32)
    edge[0, 0, 0], edge[0, 0, 1] = 1.0, 1.0  # the window is cut at the vector's ends
    assert np.isclose(rtmw.peak_spread(edge, np.array([[0]]))[0, 0], 0.5)
    assert np.isnan(rtmw.peak_spread(np.zeros((1, 1, 576), np.float32), np.array([[0]]))[0, 0])


def test_run_rtmw_maps_back_with_spread_in_picture_pixels():
    def run(batch):
        assert batch.shape == (batch.shape[0], 3, 384, 288) and batch.dtype == np.float32
        x, y = simcc(batch.shape[0])
        x[:, :, 287] = x[:, :, 289] = 0.45  # a spread of sqrt(0.5) bins on x, none on y
        return [x, y]

    model = Model(run, [None, 3, 384, 288])
    out = rtmw.run_rtmw(model, np.zeros((400, 400, 3), np.uint8), [(100, 100, 50, 100)], 0.3, body=True)
    assert len(out) == 1
    read = out[0]
    assert read["face"]["eyes"]["left"] == [125.0, 150.0]
    assert len(read["body"]) == 17 and read["body"][0]["name"] == "nose" and read["body"][0]["x"] == 125.0
    assert np.isclose(read["score"], 0.9)
    scale = 288 / 93.75  # the crop's scale (125 tall * 0.75 wide)
    expected = round(np.sqrt(0.5 / 2) / 2 / scale, 1)
    assert read["body"][5]["spread"] == expected and read["feet"][0]["spread"] == expected
    assert read["face"]["landmarks"][10]["spread"] == expected and read["hands"][1]["points"][3]["spread"] == expected
    assert "body" not in rtmw.run_rtmw(model, np.zeros((400, 400, 3), np.uint8), [(0, 0, 10, 10)], 0.3)[0]
    assert rtmw.run_rtmw(model, np.zeros((10, 10, 3), np.uint8), [], 0.3) == []


@pytest.mark.parametrize("text, box", [(None, None), ("", None), ("10,20,30,40", (10, 20, 30, 40)),
                                       ("-5,0.5,30.25,40", (-5, 0.5, 30.25, 40))])
def test_box_parsing(text, box):
    assert pipeline.parse_box(text) == box


@pytest.mark.parametrize("text, words", [("1,2,3", "four numbers"), ("1,2,3,4,5", "four numbers"), ("a,b,c,d", "four numbers"),
                                         ("1,2,nan,4", "four numbers"), ("1,2,inf,4", "four numbers"),
                                         ("1,2,0,4", "above zero"), ("1,2,3,-4", "above zero")])
def test_bad_box_is_refused(text, words):
    with pytest.raises(pipeline.BadBox, match=words):
        pipeline.parse_box(text)


def test_box_is_cut_to_the_picture():
    assert pipeline.fit_box((-10, 50, 60, 100), 100, 120) == (0.0, 50.0, 50.0, 70.0)
    with pytest.raises(pipeline.BadBox, match="outside"):
        pipeline.fit_box((200, 0, 10, 10), 100, 100)


SIZE = 128


@pytest.fixture
def models(tmp_path):
    d = tmp_path / "models" / "vision"
    d.mkdir(parents=True)
    for n in ("pose.pt", "dw.onnx", "rtmw.onnx"):
        (d / n).write_bytes(b"x")
    return tmp_path / "models"


def spec(**rtmw_fields):
    return {"id": "t", "label": "Test", "analyzers": [
        {"id": "people", "kind": "yolo-pose", "weights": "vision/pose.pt", "imgsz": SIZE, "conf": 0.25},
        {"id": "wholebody", "kind": "dwpose", "weights": "vision/dw.onnx", "on": "people", "conf": 0.3},
        {"id": "rtmw", "kind": "rtmw", "weights": "vision/rtmw.onnx", "conf": 0.3, **rtmw_fields}]}


def fake_pose():
    out = np.zeros((1, 300, 57), np.float32)
    out[0, 0, :6] = [12.8, 12.8, 115.2, 115.2, 0.8, 0]
    out[0, 0, 6:] = np.tile([64, 64, 0.9], 17)
    return Model(lambda x: [out], [1, 3, SIZE, SIZE])


def fake_reader(calls):
    def run(b):
        calls.append(b.shape[0])
        return list(simcc(b.shape[0]))
    return Model(run, [None, 3, 384, 288])


def make_engine(models, tmp_path):
    calls = {"dw.onnx": [], "rtmw.onnx": []}
    by_name = {"pose.pt": fake_pose, "dw.onnx": lambda: fake_reader(calls["dw.onnx"]), "rtmw.onnx": lambda: fake_reader(calls["rtmw.onnx"])}
    cpu = {"model": "t", "logical": 2, "physical": 1, "threads": 1, "capable": True,
           "flags": {"avx2": True, "fma": True, "avx512": False, "vnni": False, "bf16": False}}
    dev = {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}
    e = pipeline.Engine(models, tmp_path / "cache", cpu, dev, loader=lambda p: by_name[p.name](),
                        converter=lambda p, s, c: (p, {0: "person"}))
    return e, calls


@pytest.mark.parametrize("change, text", [
    (lambda a: a.update(kind="rtmw", weights="vision/pose.pt"), r"\.onnx"),
    (lambda a: a.update(on="later"), "yolo-pose"),
    (lambda a: a.update(explicit="yes"), "explicit"),
])
def test_rtmw_validation(models, change, text):
    s = spec()
    change(s["analyzers"][2])
    with pytest.raises(pipeline.PipelineError, match=text):
        pipeline.validate(s, models)


def test_rtmw_entry_is_kept_clean(models):
    clean = pipeline.validate(spec(on="people", explicit=True), models)["analyzers"][2]
    assert clean == {"id": "rtmw", "kind": "rtmw", "weights": "vision/rtmw.onnx", "conf": 0.3, "on": "people", "explicit": True}
    assert "explicit" not in pipeline.validate(spec(explicit=False), models)["analyzers"][2]


def test_explicit_rtmw_runs_only_when_named(models, tmp_path):
    e, calls = make_engine(models, tmp_path)
    e.submit(spec(on="people", explicit=True), wait=True)
    assert e.ready
    picture = np.zeros((100, 100, 3), np.uint8)
    calls["rtmw.onnx"].clear()
    r = e.analyze(picture)
    assert "rtmw" not in r["timings"]["byAnalyzer"] and calls["rtmw.onnx"] == []
    r = e.analyze(picture, ["rtmw"])  # brings its person detector along
    assert set(r["timings"]["byAnalyzer"]) == {"people", "rtmw"}
    person = r["people"][0]
    assert "analyzer" not in person and person["face"] is not None and "spread" in person["feet"][0]


def test_box_stands_in_for_the_person_detector(models, tmp_path):
    e, calls = make_engine(models, tmp_path)
    e.submit(spec(on="people", explicit=True), wait=True)
    picture = np.zeros((100, 100, 3), np.uint8)
    r = e.analyze(picture, ["rtmw", "wholebody"], box=(10, 20, 50, 60))
    assert set(r["timings"]["byAnalyzer"]) == {"rtmw", "wholebody"}  # no yolo-pose
    assert [p["analyzer"] for p in r["people"]] == ["wholebody", "rtmw"]
    for p in r["people"]:
        assert p["box"] == {"x": 10.0, "y": 20.0, "width": 50.0, "height": 60.0} and len(p["body"]) == 17
        assert p["body"][0]["x"] == 35.0 and p["body"][0]["y"] == 50.0  # the box's centre
    assert "spread" in r["people"][1]["body"][0] and "spread" not in r["people"][0]["body"][0]
    with pytest.raises(pipeline.BadBox, match="pose analyzer"):
        e.analyze(picture, ["people"], box=(10, 20, 50, 60))
    with pytest.raises(pipeline.BadBox, match="outside"):
        e.analyze(picture, ["rtmw"], box=(500, 500, 10, 10))


def test_rtmw_without_on_reads_the_whole_picture(models, tmp_path):
    e, _ = make_engine(models, tmp_path)
    e.submit(spec(), wait=True)
    r = e.analyze(np.zeros((100, 80, 3), np.uint8), ["rtmw"])
    assert [p["analyzer"] for p in r["people"]] == ["rtmw"]
    assert r["people"][0]["box"] == {"x": 0.0, "y": 0.0, "width": 80.0, "height": 100.0}


WEIGHTS = Path(os.environ.get("VISION_MODELS", "/models")) / "vision" / "rtmw-x-384.onnx"


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="the RTMW-x weights are not downloaded")
def test_real_rtmw_x_layout():
    from vision import device as dev
    model = dev.load_model(WEIGHTS, {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}, 1)
    assert model.input_shape[1:] == [3, 384, 288]
    outs = model.run(np.zeros((1, 3, 384, 288), np.float32))
    assert outs[0].shape == (1, 133, 576) and outs[1].shape == (1, 133, 768)
