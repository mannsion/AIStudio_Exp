"""Reject facial compositions that do not carry their jaw correctives."""
import sys
import unittest

import numpy as np

sys.path.insert(0, '/engine/tools')
from anatomy.face.speech_validation import check_composition
from anatomy.face.eye_gaze import gaze_weights


class SpeechCompositionTests(unittest.TestCase):
    def test_requires_correct_complete_rigid_gaze(self):
        controls = {'eyeLookInLeft': .63, 'eyeLookUpLeft': .88}
        corrections = gaze_weights(controls)
        names = ['jawOpen', *controls, *corrections]
        frames = np.asarray([[.3, *controls.values(), *corrections.values()]], dtype=float)
        check_composition(names, frames, set(names))
        damaged = frames.copy()
        damaged[0, names.index('__eyeCross_eyeLookInLeft_eyeLookUpLeft_050_075')] += .1
        with self.assertRaisesRegex(ValueError, 'incorrect __eyeCross_'):
            check_composition(names, damaged, set(names))
        missing = names[:-1]
        with self.assertRaisesRegex(ValueError, 'complete rigid-gaze'):
            check_composition(missing, frames[:, :-1], set(names))
        opposing_names = [*names, 'eyeLookOutLeft']
        with self.assertRaisesRegex(ValueError, 'opposing eye gaze'):
            check_composition(opposing_names, np.column_stack([frames, [.2]]), set(opposing_names))

    def test_requires_correct_dental_and_tongue_cross_terms(self):
        names = ['jawOpen', 'tongueTipDown']
        names += [f'__dentalJaw_{round(center * 100):02d}' for center in (.25, .5, .75)]
        names += [f'__tongueJaw_tongueTipDown_{round(center * 100):03d}' for center in (.25, .5, .75, 1.)]
        jaw = np.array([0., .3, .5, 1.])
        tongue = np.array([.1, .2, .4, .3])
        dental = [np.maximum(0., 1. - np.abs(jaw - center) / .25) for center in (.25, .5, .75)]
        cross = [tongue * np.maximum(0., 1. - np.abs(jaw - center) / .25) for center in (.25, .5, .75, 1.)]
        frames = np.column_stack([jaw, tongue, *dental, *cross])
        check_composition(names, frames, set(names))
        invalid = frames.copy()
        invalid[1, 3] += .1
        with self.assertRaisesRegex(ValueError, 'dentalJaw'):
            check_composition(names, invalid, set(names))
        invalid = frames.copy()
        invalid[2, 6] += .1
        with self.assertRaisesRegex(ValueError, 'tongueJaw'):
            check_composition(names, invalid, set(names))


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]])
