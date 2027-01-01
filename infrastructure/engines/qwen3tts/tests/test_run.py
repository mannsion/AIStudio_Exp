"""Offline unit tests for Qwen3-TTS engine pure helpers (no GPU or weights required)."""
import math
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'common'))

import run as qrun


class Qwen3TtsRunnerTests(unittest.TestCase):
    def test_validate_generate_args_enforces_variant_capabilities(self):
        self.assertEqual(qrun.validate_generate_args({'mode': 'design', 'variant': '1.7b', 'text': 'Hi', 'instruct': 'Warm baritone'}), ('design', '1.7b'))
        self.assertEqual(qrun.validate_generate_args({'mode': 'custom', 'variant': '0.6b', 'text': 'Hi', 'speaker': 'Ryan'}), ('custom', '0.6b'))
        with self.assertRaisesRegex(ValueError, '1.7B'):
            qrun.validate_generate_args({'mode': 'design', 'variant': '0.6b', 'text': 'Hi', 'instruct': 'Warm'})
        with self.assertRaisesRegex(ValueError, '1.7B'):
            qrun.validate_generate_args({'mode': 'custom', 'variant': '0.6b', 'text': 'Hi', 'speaker': 'Ryan', 'instruct': 'Angry'})
        with self.assertRaisesRegex(ValueError, 'refText'):
            qrun.validate_generate_args({'mode': 'clone', 'variant': '1.7b', 'text': 'Hi', 'refAudio': 'ref.wav'})
        self.assertEqual(qrun.validate_generate_args({'mode': 'clone', 'variant': '1.7b', 'text': 'Hi', 'refAudio': 'ref.wav', 'xVectorOnly': True}), ('clone', '1.7b'))

    def test_resolve_model_dir_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'tts' / 'qwen3-tts' / 'Qwen3-TTS-12Hz-1.7B-VoiceDesign'
            target.mkdir(parents=True)
            resolved = qrun.resolve_model_dir('', '1.7b', 'design', models_root=tmp)
            self.assertEqual(Path(resolved), target)
            with self.assertRaises(ValueError):
                qrun.resolve_model_dir('../escape', '1.7b', 'design', models_root=tmp)

    def test_measure_audio_and_trim_silence(self):
        sr = 24000
        lead = np.zeros(int(0.25 * sr), dtype=np.float32)
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        tone = 0.5 * np.sin(2.0 * math.pi * 440.0 * t)
        trail = np.zeros(int(0.30 * sr), dtype=np.float32)
        sig = np.concatenate([lead, tone, trail])
        m = qrun.measure_audio(sig, sr)
        self.assertAlmostEqual(m['seconds'], 1.55, places=2)
        self.assertEqual(len(m['peaks']), qrun.PEAK_BINS)
        self.assertAlmostEqual(m['leadingSilenceMs'], 250, delta=5)
        self.assertAlmostEqual(m['trailingSilenceMs'], 300, delta=5)
        self.assertEqual(m['clippedSamples'], 0)

        trimmed = qrun.trim_audio_silence(sig, sr, pad_ms=20)
        self.assertLess(len(trimmed), len(sig))
        self.assertGreater(len(trimmed), len(tone))

    def test_assemble_timeline_computes_exact_cues(self):
        sr = 24000
        a = np.full(sr, 0.2, dtype=np.float32)
        b = np.full(sr // 2, 0.3, dtype=np.float32)
        out, cues = qrun.assemble_timeline([
            {'lineId': '1', 'speaker': 'Ryan', 'text': 'Hello', 'samples': a, 'pauseAfterMs': 500, 'prevPauseMs': 0},
            {'lineId': '2', 'speaker': 'Vivian', 'text': 'Hi there', 'samples': b, 'pauseAfterMs': 0, 'prevPauseMs': 500},
        ], sample_rate=sr)
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0]['startSec'], 0.0)
        self.assertEqual(cues[0]['endSec'], 1.0)
        self.assertEqual(cues[1]['startSec'], 1.5)
        self.assertEqual(cues[1]['endSec'], 2.0)
        self.assertAlmostEqual(len(out) / sr, 2.0, places=3)


if __name__ == '__main__':
    unittest.main()
