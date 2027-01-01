"""Reclip reuses SOMA data and emits the ordinary motion artifacts."""
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import run


class ReclipTests(unittest.TestCase):
    def test_replay_writes_curves_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, 'in')
            output = os.path.join(folder, 'out')
            os.mkdir(source)
            os.mkdir(output)
            rotations = np.tile(np.eye(3), (3, 77, 1, 1))
            np.savez_compressed(os.path.join(source, 'soma.npz'), global_rot_mats=rotations,
                                root_positions=np.zeros((3, 3)), posed_joints=np.zeros((3, 77, 3)),
                                foot_contacts=np.zeros((3, 4)))
            with open(os.path.join(source, 'soma.npz'), 'rb') as handle:
                original = handle.read()
            gltf = SimpleNamespace(nodes=[SimpleNamespace(name='mixamorig:Hips')])
            bones = {'Hips': 0}
            quats = {0: np.tile([0., 0., 0., 1.], (3, 1))}
            cue = {'side': 'right', 'start': .1, 'end': .2, 'cycles': 2, 'amplitudeDegrees': 15, 'mode': 'additive'}
            slide = {'armFrames': 0, 'armDepth': 0, 'wristWave': cue}
            def write_clip(_gltf, _bones, _quats, _translation, path):
                with open(path, 'wb') as handle:
                    handle.write(b'synthetic')
            with patch.object(run, 'IN', source), patch.object(run, 'OUT', output), \
                 patch('pygltflib.GLTF2.load', return_value=gltf), \
                 patch.object(run, 'retarget', return_value=(bones, quats, np.zeros((3, 3)), 1., slide)) as retarget, \
                 patch.object(run, 'write_clip', side_effect=write_clip), patch.object(run, 'result') as result:
                run.reclip({'footLock': False, 'wristWave': cue})
            self.assertEqual(retarget.call_args.args[-1], cue)
            self.assertEqual(result.call_args.args[0]['metrics']['wristWave'], cue)
            with open(os.path.join(output, 'curves.json')) as handle:
                curves = json.load(handle)
            self.assertEqual(curves['frames'], 3)
            self.assertEqual(curves['bones'], ['mixamorig:Hips'])
            with open(os.path.join(output, 'soma.npz'), 'rb') as handle:
                self.assertEqual(handle.read(), original)
            self.assertEqual(result.call_args.args[0]['files'],
                             {'clip': 'clip.glb', 'curves': 'curves.json', 'soma': 'soma.npz'})


if __name__ == '__main__':
    unittest.main()
