"""The 15 standard visemes and `blink` as weighted sums of the 52 ARKit shapes: the same table the face engine has (infrastructure/engines/face/visemes.py), which the Blender image does not carry."""
VISEMES = {
    'viseme_sil': {},
    'viseme_PP': {'mouthClose': 0.1, 'mouthPressLeft': 0.8, 'mouthPressRight': 0.8, 'mouthRollLower': 0.3, 'mouthRollUpper': 0.3, 'jawOpen': 0.1},
    'viseme_FF': {'mouthRollLower': 0.7, 'mouthUpperUpLeft': 0.4, 'mouthUpperUpRight': 0.4, 'mouthShrugLower': 0.2, 'jawOpen': 0.12},
    'viseme_TH': {'jawOpen': 0.22, 'tongueOut': 0.55, 'mouthLowerDownLeft': 0.15, 'mouthLowerDownRight': 0.15},
    'viseme_DD': {'jawOpen': 0.28, 'mouthUpperUpLeft': 0.2, 'mouthUpperUpRight': 0.2, 'mouthLowerDownLeft': 0.2, 'mouthLowerDownRight': 0.2, 'tongueOut': 0.1},
    'viseme_kk': {'jawOpen': 0.3, 'mouthStretchLeft': 0.2, 'mouthStretchRight': 0.2, 'mouthUpperUpLeft': 0.1, 'mouthUpperUpRight': 0.1},
    'viseme_CH': {'jawOpen': 0.2, 'mouthFunnel': 0.55, 'mouthPucker': 0.2, 'mouthShrugUpper': 0.2},
    'viseme_SS': {'jawOpen': 0.1, 'mouthSmileLeft': 0.35, 'mouthSmileRight': 0.35, 'mouthStretchLeft': 0.25, 'mouthStretchRight': 0.25, 'mouthUpperUpLeft': 0.15, 'mouthUpperUpRight': 0.15},
    'viseme_nn': {'jawOpen': 0.2, 'mouthSmileLeft': 0.15, 'mouthSmileRight': 0.15, 'mouthStretchLeft': 0.1, 'mouthStretchRight': 0.1, 'tongueOut': 0.1},
    'viseme_RR': {'jawOpen': 0.22, 'mouthFunnel': 0.45, 'mouthPucker': 0.3, 'mouthSmileLeft': 0.1, 'mouthSmileRight': 0.1},
    'viseme_aa': {'jawOpen': 0.85, 'mouthLowerDownLeft': 0.3, 'mouthLowerDownRight': 0.3, 'mouthUpperUpLeft': 0.15, 'mouthUpperUpRight': 0.15},
    'viseme_E': {'jawOpen': 0.35, 'mouthSmileLeft': 0.45, 'mouthSmileRight': 0.45, 'mouthStretchLeft': 0.35, 'mouthStretchRight': 0.35, 'mouthLowerDownLeft': 0.15, 'mouthLowerDownRight': 0.15},
    'viseme_I': {'jawOpen': 0.22, 'mouthSmileLeft': 0.55, 'mouthSmileRight': 0.55, 'mouthStretchLeft': 0.4, 'mouthStretchRight': 0.4},
    'viseme_O': {'jawOpen': 0.45, 'mouthFunnel': 0.75, 'mouthPucker': 0.3},
    'viseme_U': {'jawOpen': 0.2, 'mouthPucker': 0.8, 'mouthFunnel': 0.45},
}
EXTRAS = {'blink': {'eyeBlinkLeft': 1.0, 'eyeBlinkRight': 1.0}}
ALL = {**VISEMES, **EXTRAS}
NAMES = list(ALL)
