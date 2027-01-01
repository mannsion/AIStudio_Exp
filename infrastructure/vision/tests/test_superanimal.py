import os
from pathlib import Path

import numpy as np
import pytest

from vision import convert, pipeline, superanimal as sa
from vision.device import Model


def test_names_and_flip_pairs():
    assert len(sa.NAMES) == 39 and sa.NAMES[0] == "nose" and sa.NAMES[-1] == "body_middle_left"
    flipped = [sa.NAMES[i] for i in sa.FLIP_INDEX]
    assert flipped[sa.NAMES.index("front_left_paw")] == "front_right_paw"
    assert flipped[sa.NAMES.index("mouth_end_right")] == "mouth_end_left"
    assert flipped[sa.NAMES.index("tail_end")] == "tail_end"
    assert sorted(sa.FLIP_INDEX.tolist()) == list(range(39)) and (sa.FLIP_INDEX[sa.FLIP_INDEX] == np.arange(39)).all()


def test_crop_is_square_about_the_box_centre():
    m = sa.crop_matrix((100, 50, 50, 100))  # tall: the side is its height
    assert np.isclose(m[0, 0], 256 / 100)
    centre = m[:, :2] @ [125, 100] + m[:, 2]
    assert np.allclose(centre, [128, 128])
    assert np.allclose(sa.invert_points(m, np.array([[128.0, 128.0]])), [[125, 100]])
    crop = sa.make_crop(np.full((300, 300, 3), 255, np.uint8), m)
    assert crop.shape == (3, 256, 256) and np.isclose(crop[0, 128, 128], (255 - 123.675) / 58.395)


def simcc(n=1, x_bin=256, y_bin=256, value=1.0):
    x = np.zeros((n, 39, 512), np.float32)
    y = np.zeros((n, 39, 512), np.float32)
    x[:, :, x_bin], y[:, :, y_bin] = value, value
    return x, y


def test_decode_softmaxes_and_takes_the_lower_peak():
    x, y = simcc()
    y[0, 0, 256] = 0.0  # point 0 has no y response: a flat softmax
    pts, score, spread = sa.decode_simcc(x, y)
    assert tuple(pts[0, 1]) == (128.0, 128.0)
    assert score[0, 1] == pytest.approx(1.0) and spread[0, 1] == pytest.approx(0.0, abs=1e-3)
    assert score[0, 0] == pytest.approx(1 / 512)  # the flat axis decides
    assert spread[0, 0] > 50  # a flat axis spreads over the whole crop


def test_decode_spread_of_two_bins():
    x = np.zeros((1, 1, 512), np.float32)
    x[0, 0, 100] = x[0, 0, 102] = 1.0
    y = np.zeros((1, 1, 512), np.float32)
    y[0, 0, 200] = 1.0
    _, score, spread = sa.decode_simcc(x, y)
    assert score[0, 0] == pytest.approx(0.5, abs=1e-6)
    assert spread[0, 0] == pytest.approx(np.sqrt(1.0 / 2) / 2, abs=1e-6)  # x: std 1 bin; y: none; split 2


def test_run_superanimal_maps_back_to_the_picture():
    def run(batch):
        assert batch.shape[1:] == (3, 256, 256) and batch.dtype == np.float32
        return list(simcc(batch.shape[0]))
    model = Model(run, [None, 3, 256, 256])
    out = sa.run_superanimal(model, np.zeros((400, 400, 3), np.uint8), [(100, 100, 50, 100), (0, 0, 40, 40)])
    assert len(out) == 2 and len(out[0]["keypoints"]) == 39
    nose = out[0]["keypoints"][0]
    assert nose["name"] == "nose" and (nose["x"], nose["y"]) == (125.0, 150.0) and nose["spread"] == 0.0
    assert out[0]["score"] == pytest.approx(1.0)
    raw = sa.run_superanimal(model, np.zeros((400, 400, 3), np.uint8), [(0, 0, 40, 40)], raw=True)
    assert raw[0][0].shape == (39, 2)
    assert sa.run_superanimal(model, np.zeros((10, 10, 3), np.uint8), []) == []


def test_detector_input_and_decode():
    blob = sa.detector_input(np.zeros((100, 200, 3), np.uint8))
    assert blob.shape == (1, 3, 320, 320) and np.isclose(blob[0, 0, 0, 0], (-123.675 / 58.395 - 0.5) / 0.5)
    boxes = np.array([[32, 32, 160, 160], [36, 36, 164, 164], [200, 200, 300, 300], [0, 0, 10, 10]], np.float32)
    scores = np.array([0.9, 0.8, 0.7, 0.3], np.float32)
    det = Model(lambda x: [boxes, scores], [1, 3, 320, 320])
    found = sa.detect_animals(det, np.zeros((640, 320, 3), np.uint8))  # x scale 1, y scale 2
    assert [round(s, 2) for _, s in found] == [0.9, 0.7]  # the overlapping 0.8 and the 0.3 go
    assert found[0][0] == pytest.approx((32, 64, 128, 256))


def test_flip_augmentation_swaps_sides_back():
    def run(batch):
        x, y = simcc(batch.shape[0])
        x[:, sa.NAMES.index("front_left_paw"), :] = 0
        x[:, sa.NAMES.index("front_left_paw"), 100] = 1.0  # left paw at crop x 50
        return [x, y]
    model = Model(run, [None, 3, 256, 256])
    rgb = np.zeros((256, 256, 3), np.uint8)
    reads = sa.read_augmented(model, rgb, [(0.0, 0.0, 256.0, 256.0)], ["flip"])
    points = {k["name"]: k for k in reads[0][0]["keypoints"]}
    assert reads[0][0]["id"] == "flip" and len(points) == 39
    assert points["front_right_paw"]["x"] == pytest.approx(255 - 50, abs=1)  # read on the mirror, named back
    assert points["front_left_paw"]["x"] == pytest.approx(255 - 128, abs=1)


def test_dlc_cache_key_and_onnx_pass_through(tmp_path):
    key = convert.dlc_cache_key("superanimal_quadruped_rtmpose_s", "pose", "ab6e39059a3d0b35ca74", "2.8.0+cpu")
    assert key == f"superanimal_quadruped_rtmpose_s-pose-ab6e39059a3d-t2.8.0+cpu-d{convert.DLC_VERSION}-o{convert.OPSET}"
    onnx = tmp_path / "x.onnx"
    assert convert.ensure_dlc_onnx(onnx, "pose", tmp_path) == onnx
    assert convert.dlc_state({"metadata": {}, "epoch": 1, "model": {"a": 1}}) == {"a": 1}
    with pytest.raises(ValueError):
        convert.dlc_state([1])


@pytest.fixture
def models(tmp_path):
    d = tmp_path / "models" / "vision"
    d.mkdir(parents=True)
    for n in ("pose.pt", "sa.pt", "det.pt"):
        (d / n).write_bytes(b"x")
    return tmp_path / "models"


def spec(**fields):
    return {"id": "t", "label": "Test", "analyzers": [
        {"id": "people", "kind": "yolo-pose", "weights": "vision/pose.pt", "imgsz": 128, "conf": 0.25},
        {"id": "animal", "kind": "superanimal", "weights": "vision/sa.pt", "conf": 0.3, **fields}]}


def test_validation(models):
    clean = pipeline.validate(spec(detector="vision/det.pt", explicit=True), models)["analyzers"][1]
    assert clean == {"id": "animal", "kind": "superanimal", "weights": "vision/sa.pt", "conf": 0.3,
                     "detector": "vision/det.pt", "explicit": True}
    with pytest.raises(pipeline.PipelineError, match="detector"):
        pipeline.validate(spec(detector="vision/missing.pt"), models)
    with pytest.raises(pipeline.PipelineError, match="explicit"):
        pipeline.validate(spec(explicit=1), models)


def make_engine(models, tmp_path, converted):
    pose = np.zeros((1, 300, 57), np.float32)
    boxes = np.array([[0, 0, 160, 160]], np.float32)  # half of a 320 picture's input
    by_name = {"pose.pt": lambda: Model(lambda x: [pose], [1, 3, 128, 128]),
               "sa.onnx": lambda: Model(lambda b: list(simcc(b.shape[0])), [None, 3, 256, 256]),
               "det.onnx": lambda: Model(lambda x: [boxes, np.array([0.9], np.float32)], [1, 3, 320, 320])}
    cpu = {"model": "t", "logical": 2, "physical": 1, "threads": 1, "capable": True,
           "flags": {"avx2": True, "fma": True, "avx512": False, "vnni": False, "bf16": False}}
    dev = {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}

    def dlc(path, role, cache):
        converted.append((path.name, role))
        return path.with_suffix(".onnx")
    return pipeline.Engine(models, tmp_path / "cache", cpu, dev, loader=lambda p: by_name[p.name](),
                           converter=lambda p, s, c: (p, {0: "person"}), dlc_converter=dlc)


def test_superanimal_reads_the_box_the_detector_or_the_picture(models, tmp_path):
    converted = []
    e = make_engine(models, tmp_path, converted)
    e.submit(spec(detector="vision/det.pt", explicit=True), wait=True)
    assert e.ready and converted == [("sa.pt", "pose"), ("det.pt", "detector")]
    assert [m["weights"] for m in e.status()["models"]][1:] == ["vision/sa.pt", "vision/det.pt"]
    picture = np.zeros((200, 200, 3), np.uint8)
    r = e.analyze(picture)
    assert "animals" not in r
    r = e.analyze(picture, ["animal"])  # the detector's one animal: (0, 0, 100, 100) on this picture
    assert [a["box"] for a in r["animals"]] == [{"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0}]
    a = r["animals"][0]
    assert a["id"] == 1 and a["analyzer"] == "animal" and len(a["keypoints"]) == 39 and "spread" in a["keypoints"][0]
    assert (a["keypoints"][0]["x"], a["keypoints"][0]["y"]) == (50.0, 50.0)
    r = e.analyze(picture, ["animal"], box=(20, 40, 60, 60), tta=["flip", "scale0.8"])
    assert r["animals"][0]["box"] == {"x": 20.0, "y": 40.0, "width": 60.0, "height": 60.0}
    assert [g["id"] for g in r["animals"][0]["augmentations"]] == ["flip", "scale0.8"]
    assert set(r["timings"]["byAnalyzer"]) == {"animal"} and r["people"] == []


def test_superanimal_without_a_detector_reads_the_whole_picture(models, tmp_path):
    e = make_engine(models, tmp_path, [])
    e.submit(spec(), wait=True)
    r = e.analyze(np.zeros((100, 80, 3), np.uint8), ["animal"])
    assert [a["box"] for a in r["animals"]] == [{"x": 0.0, "y": 0.0, "width": 80.0, "height": 100.0}]


MODELS = Path(os.environ.get("VISION_MODELS", "/models")) / "vision"


@pytest.mark.skipif(not (MODELS / "superanimal_quadruped_rtmpose_s.pt").is_file(), reason="the SuperAnimal weights are not downloaded")
def test_real_superanimal_conversion(tmp_path):
    from vision import device as dev
    device = {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}
    pose = dev.load_model(convert.ensure_dlc_onnx(MODELS / "superanimal_quadruped_rtmpose_s.pt", "pose", tmp_path), device, 1)
    outs = pose.run(np.zeros((2, 3, 256, 256), np.float32))
    assert outs[0].shape == (2, 39, 512) and outs[1].shape == (2, 39, 512)
    if (MODELS / "superanimal_quadruped_ssdlite.pt").is_file():
        det = dev.load_model(convert.ensure_dlc_onnx(MODELS / "superanimal_quadruped_ssdlite.pt", "detector", tmp_path), device, 1)
        boxes, scores = det.run(sa.detector_input(np.zeros((240, 320, 3), np.uint8)))[:2]
        assert boxes.shape[1] == 4 and scores.shape == (boxes.shape[0],)
