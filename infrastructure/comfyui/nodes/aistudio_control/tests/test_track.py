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

from aistudio_control.processing.track import frames_from_track  # noqa: E402


def body(x, y, score=1.0, hidden=()):
    return [value for i in range(18) for value in ((0.0, 0.0, 0.0) if i in hidden else (x, y, score))]


def pose(x, y, hidden=(), people=1):
    return {"canvas_width": 100, "canvas_height": 100, "people": [{"pose_keypoints_2d": body(x, y, hidden=hidden)}] * people}


def track(keys, frames=None, width=100, height=100):
    data = {"width": width, "height": height, "keys": [{"frame": frame, "pose": value} for frame, value in keys]}
    if frames is not None:
        data["frames"] = frames
    return json.dumps(data)


def head(frame, person=0):
    return frame["people"][person]["pose_keypoints_2d"][:3]


def test_registers_the_node():
    node = _package.NODE_CLASS_MAPPINGS["AIStudioPoseTrackFromJSON"]
    assert node.RETURN_TYPES == ("POSE_KEYPOINT",)
    assert set(node.INPUT_TYPES()["required"]) == {"pose_track_json", "width", "height"}


def test_one_pose_per_frame_interpolated_between_keys_and_held_outside():
    frames = frames_from_track(track([(2, pose(20, 40)), (6, pose(60, 80))], frames=10), 200, 200)
    assert len(frames) == 10
    assert all((f["canvas_width"], f["canvas_height"]) == (200, 200) for f in frames)
    assert head(frames[0]) == [40.0, 80.0, 1.0] and head(frames[1]) == [40.0, 80.0, 1.0]  # held before the first key
    assert head(frames[2]) == [40.0, 80.0, 1.0]  # a key is drawn exactly
    assert head(frames[4]) == [80.0, 120.0, 1.0]  # halfway, scaled from the 100 canvas to 200
    assert head(frames[6]) == [120.0, 160.0, 1.0]
    assert head(frames[9]) == [120.0, 160.0, 1.0]  # held after the last key


def test_a_joint_hidden_at_either_key_stays_hidden_between_them():
    frames = frames_from_track(track([(0, pose(10, 10, hidden=(3,))), (4, pose(50, 50, hidden=(5,)))]), 100, 100)
    assert len(frames) == 5  # no frames given: through the last key
    for frame in frames[1:4]:
        joints = frame["people"][0]["pose_keypoints_2d"]
        assert joints[9:12] == [0.0, 0.0, 0.0] and joints[15:18] == [0.0, 0.0, 0.0]
        assert joints[0:3] != [0.0, 0.0, 0.0]
    assert frames[0]["people"][0]["pose_keypoints_2d"][15:18] == [10.0, 10.0, 1.0]  # the key itself is exact
    assert frames[0]["people"][0]["pose_keypoints_2d"][9:12] == [0.0, 0.0, 0.0]
    assert frames[4]["people"][0]["pose_keypoints_2d"][9:12] == [50.0, 50.0, 1.0]


def test_a_person_missing_at_a_key_is_not_drawn_between():
    frames = frames_from_track(track([(0, pose(10, 10, people=2)), (4, pose(50, 50, people=1))]), 100, 100)
    assert [len(f["people"]) for f in frames] == [2, 1, 1, 1, 1]
    assert head(frames[2]) == [30.0, 30.0, 1.0]


def test_a_single_key_holds_for_every_frame_and_keys_may_come_unsorted():
    frames = frames_from_track(track([(0, pose(10, 10))], frames=3), 100, 100)
    assert [head(f) for f in frames] == [[10.0, 10.0, 1.0]] * 3
    frames = frames_from_track(track([(4, pose(50, 50)), (0, pose(10, 10))]), 100, 100)
    assert head(frames[2]) == [30.0, 30.0, 1.0]


def test_node_returns_the_frame_list_sdpose_expects():
    (frames,) = _package.NODE_CLASS_MAPPINGS["AIStudioPoseTrackFromJSON"]().convert(track([(0, pose(10, 10))], frames=2), 100, 50)
    assert len(frames) == 2 and (frames[0]["canvas_width"], frames[0]["canvas_height"]) == (100, 50)
    assert len(frames[0]["people"][0]["face_keypoints_2d"]) == 70 * 3  # SDPoseDrawKeypoints reshapes every part


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        json.dumps({"keys": []}),
        json.dumps({"keys": [{"pose": {"people": []}}]}),
        json.dumps({"keys": [{"frame": -1, "pose": {"people": []}}]}),
        json.dumps({"frames": 10**7, "keys": [{"frame": 0, "pose": {"people": []}}]}),
    ],
)
def test_rejects_bad_tracks(text):
    with pytest.raises(ValueError):
        frames_from_track(text, 64, 64)
