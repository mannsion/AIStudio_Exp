"""Verify that retargeting appends animation without replacing the selected character."""
import copy
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import retarget


def test_clip_keeps_character_geometry_and_skin():
    document = {
        'asset': {'version': '2.0'},
        'nodes': [{'name': 'mixamorig:Hips', 'mesh': 0, 'skin': 0}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'material': 0}]}],
        'materials': [{'name': 'skin'}], 'skins': [{'joints': [0]}],
        'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 12}],
        'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 1, 'type': 'VEC3'}],
    }
    original = copy.deepcopy(document)
    source = np.array([1, 2, 3], dtype='<f4').tobytes()
    solved = {'q': np.array([[[0, 0, 0, 1]], [[0, 0, 0, 1]]]), 'hips': np.array([[0, 0, 0], [0, 1, 0]]), 'nodes': [0], 'bones': ['Hips']}
    with tempfile.TemporaryDirectory() as directory:
        glb, curves = Path(directory) / 'clip.glb', Path(directory) / 'curves.json'
        retarget.write_clip(document, source, SimpleNamespace(bone={'Hips': 0}), solved, 30, str(glb), str(curves))
        result, blob = retarget.read_glb(str(glb))
        for field in ('meshes', 'materials', 'skins', 'nodes'):
            assert result[field] == original[field]
        assert blob[:len(source)] == source
        assert {channel['target']['path'] for channel in result['animations'][0]['channels']} == {'rotation', 'translation'}
        assert json.loads(curves.read_text())['frames'] == 2
