import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

PACK = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("aistudio_control", PACK / "__init__.py", submodule_search_locations=[str(PACK)])
_package = importlib.util.module_from_spec(_spec)
sys.modules["aistudio_control"] = _package
_spec.loader.exec_module(_package)

from aistudio_control.processing.layout import layout_frames  # noqa: E402


def box(x, y, w, h):
    return {"x": x, "y": y, "w": w, "h": h}


def track(entities, frames=4, width=100, height=100):
    return json.dumps({"width": width, "height": height, "frames": frames, "entities": entities})


def test_registers_the_node():
    node = _package.NODE_CLASS_MAPPINGS["AIStudioLayoutTrackFrames"]
    assert node.RETURN_TYPES == ("IMAGE",)
    assert set(node.INPUT_TYPES()["required"]) == {"track_json"}


def test_frames_are_white_with_each_box_filled_in_its_colour():
    text = track([{"name": "Rei", "color": [255, 0, 0], "keys": [{"frame": 0, "box": box(250, 250, 500, 500)}]}], frames=3)
    frames = layout_frames(text)
    assert frames.shape == (3, 100, 100, 3) and frames.dtype == np.float32
    assert np.allclose(frames[0, 50, 50], [1.0, 0.0, 0.0])  # the box's centre, in its colour
    assert np.allclose(frames[0, 0, 0], [1.0, 1.0, 1.0]) and np.allclose(frames[0, 99, 99], [1.0, 1.0, 1.0])
    assert np.allclose(frames[0, 25, 25], [1.0, 0.0, 0.0]) and np.allclose(frames[0, 24, 24], [1.0, 1.0, 1.0])  # top-left corner included
    assert np.allclose(frames[0, 75, 75], [1.0, 1.0, 1.0])  # the box ends before 75
    assert np.allclose(frames[2], frames[0])  # the box holds on every frame


def test_a_box_moves_linearly_between_its_keys_and_holds_outside_them():
    # 10 px wide on a 100 px frame: x 0 at frame 0, x 500 (50 px) at frame 4, held through frame 5
    entity = {"name": "A", "color": [0, 0, 255], "keys": [{"frame": 0, "box": box(0, 0, 100, 1000)}, {"frame": 4, "box": box(500, 0, 100, 1000)}]}
    frames = layout_frames(track([entity], frames=6))
    assert np.allclose(frames[0, 50, 5], [0.0, 0.0, 1.0]) and np.allclose(frames[0, 50, 30], [1.0, 1.0, 1.0])
    assert np.allclose(frames[2, 50, 30], [0.0, 0.0, 1.0]) and np.allclose(frames[2, 50, 5], [1.0, 1.0, 1.0])  # halfway: x 25 to 35
    assert np.allclose(frames[4, 50, 55], [0.0, 0.0, 1.0]) and np.allclose(frames[4, 50, 5], [1.0, 1.0, 1.0])
    assert np.allclose(frames[5, 50, 55], [0.0, 0.0, 1.0])  # held after the last key


def test_a_later_entity_covers_an_earlier_one_where_they_overlap():
    entities = [
        {"name": "A", "color": [255, 0, 0], "keys": [{"frame": 0, "box": box(0, 0, 500, 1000)}]},
        {"name": "B", "color": [0, 255, 0], "keys": [{"frame": 0, "box": box(250, 0, 500, 1000)}]},
    ]
    frames = layout_frames(track(entities, frames=1))
    assert np.allclose(frames[0, 50, 10], [1.0, 0.0, 0.0]) and np.allclose(frames[0, 50, 60], [0.0, 1.0, 0.0])
    assert np.allclose(frames[0, 50, 40], [0.0, 1.0, 0.0])  # the overlap belongs to B


def test_rejects_a_track_it_cannot_draw():
    with pytest.raises(ValueError):
        layout_frames("not json")
    with pytest.raises(ValueError):
        layout_frames(track([{"name": "A", "color": [0, 0, 300], "keys": [{"frame": 0, "box": box(0, 0, 1, 1)}]}]))
    with pytest.raises(ValueError):
        layout_frames(track([{"name": "A", "color": [0, 0, 0], "keys": []}]))
    with pytest.raises(ValueError):
        layout_frames(json.dumps({"width": 100, "height": 100, "frames": 0, "entities": []}))


def test_lists_a_saved_latent_under_the_output_folder(tmp_path, monkeypatch):
    output = tmp_path / "output"
    saved = output / "relay_kit" / "aistudio-latent" / "stage_00000.safetensors"
    saved.parent.mkdir(parents=True)
    saved.write_bytes(b"latent")
    stub = types.ModuleType("folder_paths")
    stub.get_output_directory = lambda: str(output)
    monkeypatch.setitem(sys.modules, "folder_paths", stub)
    node = _package.NODE_CLASS_MAPPINGS["AIStudioLatentOutput"]()
    assert node.list_file(str(saved)) == {"ui": {"latents": [{"filename": "stage_00000.safetensors", "subfolder": "relay_kit/aistudio-latent", "type": "output"}]}}
    with pytest.raises(ValueError):
        node.list_file(str(tmp_path / "elsewhere.safetensors"))
    with pytest.raises(ValueError):
        node.list_file(str(output / "relay_kit" / "aistudio-latent" / "missing.safetensors"))
