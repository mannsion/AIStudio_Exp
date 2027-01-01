"""Explicit bounded wrist waves for retained human motion."""
import math

import numpy as np

from soma import _quat_product, hand_surface_frame


def apply_wrist_wave(bones, rest_world, tracks, rest_local, frames, fps, cue):
    """Apply a zero-endpoint wave about the animated hand's anatomical normal."""
    required = {'side', 'start', 'end', 'cycles', 'amplitudeDegrees', 'mode'}
    if not isinstance(cue, dict) or set(cue) != required:
        raise ValueError('wristWave requires side, start, end, cycles, amplitudeDegrees and explicit mode')
    side = str(cue['side']).capitalize()
    mode = cue['mode']
    start, end, amplitude = (float(cue[key]) for key in ('start', 'end', 'amplitudeDegrees'))
    cycles = cue['cycles']
    if side not in ('Left', 'Right') or mode not in ('additive', 'override'):
        raise ValueError('wristWave needs a left/right side and additive or override mode')
    if not isinstance(cycles, int) or isinstance(cycles, bool) or not 1 <= cycles <= 4:
        raise ValueError('wristWave cycles must be an integer between 1 and 4')
    if (frames < 2 or fps <= 0 or not all(math.isfinite(value) for value in (start, end, amplitude))
            or start < 0 or end <= start or end > (frames - 1) / fps + 1e-7
            or (end - start) * fps < 8 * cycles or not 0 < amplitude <= 25):
        raise ValueError('wristWave interval, sampling or amplitude is outside the supported bounds')
    needed = [side + 'Hand', side + 'HandIndex1', side + 'HandPinky1']
    if any(name not in bones for name in needed):
        raise ValueError(f'wristWave requires the {side} wrist and palm landmarks')
    point = lambda name: np.asarray(rest_world(bones[name])[:3, 3], dtype=np.float64)
    palm, _ = hand_surface_frame(side, point(needed[0]), point(needed[1]), point(needed[2]))
    index = bones[needed[0]]
    rotation = np.asarray(rest_world(index)[:3, :3], dtype=np.float64)
    rotation = rotation / np.maximum(np.linalg.norm(rotation, axis=0, keepdims=True), 1e-12)
    axis = rotation.T @ palm
    axis /= np.linalg.norm(axis)
    source = np.asarray(tracks.get(index, np.broadcast_to(rest_local(index), (frames, 4))), dtype=np.float64).copy()
    if source.shape != (frames, 4) or not np.isfinite(source).all() or np.any(np.linalg.norm(source, axis=1) < 1e-12):
        raise ValueError('wristWave source wrist track is invalid')
    source /= np.linalg.norm(source, axis=1, keepdims=True)
    times = np.arange(frames, dtype=np.float64) / fps
    phase = np.clip((times - start) / (end - start), 0, 1)
    envelope = np.sin(np.pi * phase) ** 2
    active = (times > start) & (times < end)
    envelope[~active] = 0
    angle = math.radians(amplitude) * envelope * np.sin(2 * np.pi * cycles * phase)
    baseline = source.copy()
    if mode == 'override':
        neutral = np.asarray(rest_local(index), dtype=np.float64).copy()
        if neutral.shape != (4,) or not np.isfinite(neutral).all() or np.linalg.norm(neutral) < 1e-12:
            raise ValueError('wristWave neutral wrist rotation is invalid')
        neutral /= np.linalg.norm(neutral)
        signed = np.where((source @ neutral)[:, None] < 0, -neutral, neutral)
        blend = source * (1 - envelope[:, None]) + signed * envelope[:, None]
        baseline = blend / np.maximum(np.linalg.norm(blend, axis=1, keepdims=True), 1e-12)
    delta = np.column_stack((np.sin(angle / 2)[:, None] * axis[None, :], np.cos(angle / 2)))
    output = _quat_product(baseline, delta)
    output /= np.linalg.norm(output, axis=1, keepdims=True)
    output[~active] = source[~active]
    for i in range(1, frames):
        if np.dot(output[i - 1], output[i]) < 0:
            output[i] *= -1
    tracks[index] = output
    return {'side': side, 'start': start, 'end': end, 'cycles': cycles,
            'amplitudeDegrees': amplitude, 'mode': mode, 'axisHandLocal': axis.tolist()}
