import importlib.util
import json
import sys
from pathlib import Path

import pytest

PACK = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("aistudio_control", PACK / "__init__.py", submodule_search_locations=[str(PACK)])
_package = importlib.util.module_from_spec(_spec)
sys.modules["aistudio_control"] = _package
_spec.loader.exec_module(_package)

from aistudio_control.processing.pose import frames_from_json  # noqa: E402


def triplets(points):
    return [value for x, y, score in points for value in (x, y, score)]


COCO_18 = triplets([(10.0 * i, 20.0 * i, 0.9) for i in range(18)])


def test_registers_the_node():
    assert "AIStudioPoseFromJSON" in _package.NODE_CLASS_MAPPINGS
    node = _package.NODE_CLASS_MAPPINGS["AIStudioPoseFromJSON"]
    assert node.RETURN_TYPES == ("POSE_KEYPOINT",)
    assert set(node.INPUT_TYPES()["required"]) == {"pose_json", "width", "height"}


def test_scales_from_the_json_canvas_and_fills_missing_parts():
    text = json.dumps({"canvas_width": 100, "canvas_height": 200, "people": [{"pose_keypoints_2d": COCO_18}]})
    (frame,) = frames_from_json(text, 200, 800)
    assert (frame["canvas_width"], frame["canvas_height"]) == (200, 800)
    person = frame["people"][0]
    assert person["pose_keypoints_2d"][3:6] == [20.0, 80.0, 0.9]
    assert len(person["foot_keypoints_2d"]) == 18
    assert len(person["face_keypoints_2d"]) == 70 * 3
    assert len(person["hand_left_keypoints_2d"]) == 21 * 3
    assert set(person["face_keypoints_2d"]) == {0.0}


def test_node_returns_the_frame_list_sdpose_expects():
    text = json.dumps({"canvas_width": 64, "canvas_height": 64, "people": []})
    (frames,) = _package.NODE_CLASS_MAPPINGS["AIStudioPoseFromJSON"]().convert(text, 128, 64)
    assert frames == [{"canvas_width": 128, "canvas_height": 64, "people": []}]


def test_without_a_canvas_small_coordinates_are_fractions():
    half = triplets([(0.5, 0.25, 1.0)] * 18)
    (frame,) = frames_from_json(json.dumps({"people": [{"pose_keypoints_2d": half}]}), 400, 800)
    assert frame["people"][0]["pose_keypoints_2d"][:3] == [200.0, 200.0, 1.0]


def test_without_a_canvas_large_coordinates_are_pixels():
    (frame,) = frames_from_json(json.dumps({"people": [{"pose_keypoints_2d": COCO_18}]}), 400, 800)
    assert frame["people"][0]["pose_keypoints_2d"][3:6] == [10.0, 20.0, 0.9]


def test_body_25_maps_to_coco_18_and_feet():
    body_25 = triplets([(float(i), float(i), 1.0) for i in range(25)])
    (frame,) = frames_from_json(json.dumps({"canvas_width": 1, "canvas_height": 1, "people": [{"pose_keypoints_2d": body_25}]}), 1, 1)
    person = frame["people"][0]
    assert len(person["pose_keypoints_2d"]) == 54
    assert person["pose_keypoints_2d"][24:27] == [9.0, 9.0, 1.0]  # right hip skips MidHip
    assert person["pose_keypoints_2d"][51:54] == [18.0, 18.0, 1.0]
    assert person["foot_keypoints_2d"][:3] == [19.0, 19.0, 1.0]


def test_accepts_frame_lists_and_bare_people():
    person = {"pose_keypoints_2d": COCO_18}
    frames = frames_from_json(json.dumps([{"canvas_width": 10, "canvas_height": 10, "people": [person]}] * 2), 10, 10)
    assert len(frames) == 2
    assert len(frames_from_json(json.dumps([person]), 10, 10)[0]["people"]) == 1


@pytest.mark.parametrize(
    "text",
    ["not json", "3", json.dumps({"people": {}}), json.dumps({"people": [1]}), json.dumps({"people": [{"pose_keypoints_2d": [1, 2, 3, 4]}]})],
)
def test_rejects_malformed_input(text):
    with pytest.raises(ValueError):
        frames_from_json(text, 64, 64)


def test_rejects_a_zero_canvas():
    with pytest.raises(ValueError):
        frames_from_json(json.dumps({"canvas_width": 0, "canvas_height": 5, "people": []}), 64, 64)
