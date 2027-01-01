import os
from pathlib import Path

import numpy as np
import pytest

from vision import dino, pipeline
from vision.device import Model


def test_input_is_224_with_imagenet_normalisation():
    blob = dino.dino_input(np.full((480, 320, 3), 255, np.uint8))
    assert blob.shape == (1, 3, 224, 224) and blob.dtype == np.float32
    assert np.allclose(blob[0, :, 0, 0], (1 - dino.MEAN) / dino.STD)
    small = dino.dino_input(np.zeros((10, 20, 3), np.uint8))  # enlarged, not padded
    assert np.allclose(small[0, :, 100, 100], -dino.MEAN / dino.STD)


def test_box_crops_before_resizing():
    rgb = np.zeros((100, 100, 3), np.uint8)
    rgb[20:40, 50:90] = 255
    blob = dino.dino_input(rgb, (50, 20, 40, 20))
    assert np.allclose(blob, (1 - dino.MEAN[:, None, None]) / dino.STD[:, None, None])  # only the white box
    assert dino.crop(rgb, (99.5, 99.5, 0.2, 0.2)).shape == (1, 1, 3)  # at least one pixel
    assert dino.crop(rgb, None) is rgb


def tokens(value=None):
    t = np.zeros((1, 201, 384), np.float32)
    t[0, 0] = 0.123456  # CLS
    t[0, 1:5] = 9.0  # registers: left out
    for i in range(196):
        t[0, 5 + i, 0] = i
    return t


def test_features_drop_the_registers_and_round():
    f = dino.features(tokens()[0])
    assert f["grid"] == [14, 14] and len(f["cls"]) == 384 and f["cls"][0] == 0.1235
    assert len(f["patches"]) == 196 and all(len(p) == 384 for p in f["patches"])
    assert [p[0] for p in f["patches"][:3]] == [0.0, 1.0, 2.0] and f["patches"][195][0] == 195.0
    assert 9.0 not in f["patches"][0]
    with pytest.raises(ValueError, match="shape"):
        dino.features(np.zeros((197, 384)))


def test_run_dino_reads_the_token_output():
    seen = []

    def run(x):
        seen.append(x.shape)
        return [tokens(), np.zeros((1, 384), np.float32)]  # last_hidden_state, pooler_output
    f = dino.run_dino(Model(run, [None, 3, None, None]), np.zeros((50, 60, 3), np.uint8), (10, 10, 20, 20))
    assert seen == [(1, 3, 224, 224)] and f["cls"][0] == 0.1235
    with pytest.raises(ValueError, match="token"):
        dino.tokens_of([np.zeros((1, 384))])


@pytest.fixture
def models(tmp_path):
    d = tmp_path / "models" / "vision"
    d.mkdir(parents=True)
    for n in ("pose.pt", "dino.onnx"):
        (d / n).write_bytes(b"x")
    return tmp_path / "models"


def spec(**fields):
    return {"id": "t", "label": "Test", "analyzers": [
        {"id": "people", "kind": "yolo-pose", "weights": "vision/pose.pt", "imgsz": 128, "conf": 0.25},
        {"id": "dino", "kind": "dino", "weights": "vision/dino.onnx", **fields}]}


def test_validation(models):
    assert pipeline.validate(spec(explicit=True, conf=0.4), models)["analyzers"][1] == {
        "id": "dino", "kind": "dino", "weights": "vision/dino.onnx", "explicit": True}
    s = spec()
    s["analyzers"].append({"id": "dino2", "kind": "dino", "weights": "vision/dino.onnx"})
    with pytest.raises(pipeline.PipelineError, match="at most one"):
        pipeline.validate(s, models)
    s = spec()
    s["analyzers"][1]["weights"] = "vision/pose.pt"
    with pytest.raises(pipeline.PipelineError, match=r"\.onnx"):
        pipeline.validate(s, models)
    with pytest.raises(pipeline.PipelineError, match="explicit"):
        pipeline.validate(spec(explicit="yes"), models)


def make_engine(models, tmp_path, shapes):
    pose = np.zeros((1, 300, 57), np.float32)

    def run_dino(x):
        shapes.append(x.shape)
        return [tokens()]
    by_name = {"pose.pt": lambda: Model(lambda x: [pose], [1, 3, 128, 128]), "dino.onnx": lambda: Model(run_dino, [None, 3, None, None])}
    cpu = {"model": "t", "logical": 2, "physical": 1, "threads": 1, "capable": True,
           "flags": {"avx2": True, "fma": True, "avx512": False, "vnni": False, "bf16": False}}
    dev = {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}
    return pipeline.Engine(models, tmp_path / "cache", cpu, dev, loader=lambda p: by_name[p.name](),
                           converter=lambda p, s, c: (p, {0: "person"}))


def test_explicit_dino_runs_only_when_named_and_reads_the_box(models, tmp_path):
    shapes = []
    e = make_engine(models, tmp_path, shapes)
    e.submit(spec(explicit=True), wait=True)
    assert e.ready and shapes == [(1, 3, 224, 224)]  # warmed at its working size
    picture = np.zeros((100, 100, 3), np.uint8)
    r = e.analyze(picture)
    assert "features" not in r and "dino" not in r["timings"]["byAnalyzer"]
    r = e.analyze(picture, ["dino"], box=(10, 10, 30, 30))  # a box is enough for dino alone
    assert set(r["timings"]["byAnalyzer"]) == {"dino"} and r["features"]["grid"] == [14, 14]
    assert r["people"] == []


WEIGHTS = Path(os.environ.get("VISION_MODELS", "/models")) / "vision" / "dinov3-vits16" / "model.onnx"


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="the DINOv3 weights are not downloaded")
def test_real_dinov3_layout():
    from vision import device as dev
    model = dev.load_model(WEIGHTS, {"kind": "cpu", "name": "t", "providers": ["CPUExecutionProvider"]}, 1)
    f = dino.run_dino(model, np.full((300, 200, 3), 128, np.uint8))
    assert f["grid"] == [14, 14] and len(f["patches"]) == 196 and len(f["cls"]) == 384
