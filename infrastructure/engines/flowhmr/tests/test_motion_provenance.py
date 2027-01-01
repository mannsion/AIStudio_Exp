"""Keep the inferred motion and source timing independently of retarget output."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

engines = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(engines / 'common'))
sys.path.insert(0, str(engines / 'flowhmr'))
spec = importlib.util.spec_from_file_location('flowhmr_engine', engines / 'flowhmr' / 'run.py')
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


class MotionProvenanceTests(unittest.TestCase):
    def test_retains_both_motion_variants_and_video_timing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            video = path / 'video.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=size=32x32:rate=24:duration=0.2', '-c:v', 'mpeg4', str(video)], check=True)
            original = path / 'video_seed3_origin.npz'
            processed = path / 'video_seed3.npz'
            np.savez(original, poses=np.zeros((5, 156)), mocap_framerate=30.)
            np.savez(processed, poses=np.ones((5, 156)), mocap_framerate=30.)
            files, metadata = engine.retain_motion(str(processed), str(original), str(video), str(path / 'out'), {'seed': 3, 'footLock': True})
            self.assertEqual((path / 'out' / files['motion']).read_bytes(), processed.read_bytes())
            self.assertEqual((path / 'out' / files['originalMotion']).read_bytes(), original.read_bytes())
            self.assertEqual(metadata['sourceVideoSha256'], hashlib.sha256(video.read_bytes()).hexdigest())
            self.assertEqual(metadata['sourceVideoFps'], {'numerator': 24, 'denominator': 1})
            self.assertEqual(metadata['motionFps'], 30.)
            self.assertEqual(metadata['frames'], 5)
            self.assertEqual(metadata['motionKind'], 'postprocessed')
            self.assertEqual(json.loads((path / 'out' / files['motionProvenance']).read_text())['settings']['seed'], 3)


if __name__ == '__main__':
    unittest.main()
