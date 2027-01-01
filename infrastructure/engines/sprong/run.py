"""Motion from words, Bit's fast look (research step 13): SprongMotion-14M's C runtime on the CPU through ctypes, the 22 joints it
makes retargeted onto the rig's Mixamo bones. Needs no card."""
import ctypes as C
import math
import os

import numpy as np

from engine_job import IN, OUT, hf_dir, main, result, say

LIBRARY = '/opt/sprongmotion/build/libsprongmotion.so'
REPO = 'SegerEnd/SprongMotion-14M'
GGUF = 'SprongMotion-14M-v1.0-Q8_0.gguf'
LONGEST = 600.0  # seconds, the runtime's own limit is 10 minutes

_FLOATS, _CODES = C.POINTER(C.c_float), C.POINTER(C.c_int16)


# the structs of include/sprongmotion.h, field for field
class ModelInfo(C.Structure):
    _fields_ = [('id', C.c_char_p), ('fps', C.c_int), ('frames_per_token', C.c_int), ('max_seconds', C.c_float), ('code_layers', C.c_int),
                ('feature_size', C.c_int), ('text_vector_size', C.c_int), ('joint_count', C.c_int), ('joint_names', C.POINTER(C.c_char_p)),
                ('joint_parents', C.POINTER(C.c_int)), ('rest_offsets', _FLOATS), ('has_generator', C.c_bool), ('has_encoder', C.c_bool),
                ('follows_path', C.c_bool), ('internal', C.c_void_p)]


class PathPoint(C.Structure):
    _fields_ = [('time', C.c_float), ('x', C.c_float), ('z', C.c_float), ('heading', C.c_float)]


class Options(C.Structure):
    _fields_ = [('seconds', C.c_float), ('seed', C.c_int), ('steps', C.c_int), ('residual_layers', C.c_int), ('text_guidance', C.c_float),
                ('residual_guidance', C.c_float), ('temperature', C.c_float), ('top_k', C.c_int), ('foot_lock', C.c_bool),
                ('in_place', C.c_bool), ('loop', C.c_bool), ('path_warp', C.c_bool), ('path', C.POINTER(PathPoint)), ('path_count', C.c_int),
                ('previous', C.c_void_p), ('pinned_codes', _CODES), ('pinned_token_count', C.c_int), ('text', C.c_void_p),
                ('progress', C.c_void_p), ('user', C.c_void_p)]


class Block(C.Structure):
    _fields_ = [('prompt', C.c_char_p), ('text', C.c_void_p), ('seconds', C.c_float), ('seed', C.c_int), ('kept_codes', _CODES)]


class Text(C.Structure):
    _fields_ = [('vector', _FLOATS), ('vector_size', C.c_int), ('unknown_word_count', C.c_int), ('unknown_words', C.c_char_p),
                ('internal', C.c_void_p)]


class MotionData(C.Structure):
    _fields_ = [('frame_count', C.c_int), ('fps', C.c_int), ('seed', C.c_int), ('joints', _FLOATS), ('rotations', _FLOATS),
                ('offsets', _FLOATS), ('root', _FLOATS), ('speed', _FLOATS), ('contacts', C.POINTER(C.c_uint8)), ('features', _FLOATS),
                ('codes', _CODES), ('confidence', _FLOATS), ('token_count', C.c_int), ('path_error', C.c_float),
                ('block_start_frames', C.POINTER(C.c_int)), ('block_count', C.c_int), ('internal', C.c_void_p)]


SIGNATURES = {
    'sm_get_error': (C.c_char_p, []),
    'sm_set_thread_count': (None, [C.c_int]),
    'sm_load_model': (ModelInfo, [C.c_char_p]),
    'sm_is_model_valid': (C.c_bool, [ModelInfo]),
    'sm_unload_model': (None, [ModelInfo]),
    'sm_default_options': (Options, [ModelInfo]),
    'sm_generate_motion_ex': (MotionData, [ModelInfo, C.c_char_p, Options]),
    'sm_generate_timeline': (MotionData, [ModelInfo, C.POINTER(Block), C.c_int, Options]),
    'sm_is_motion_valid': (C.c_bool, [MotionData]),
    'sm_unload_motion': (None, [MotionData]),
    'sm_encode_text': (Text, [ModelInfo, C.c_char_p]),
    'sm_is_text_valid': (C.c_bool, [Text]),
    'sm_unload_text': (None, [Text]),
}


def quaternions_to_matrices(q):
    x, y, z, w = (q[..., i] for i in range(4))
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=-1).reshape(*q.shape[:-1], 3, 3)


def motion(a):
    prompt = str(a.get('prompt', '')).strip()
    if not prompt:
        return result({'ok': False, 'error': 'prompt is empty: say the motion in words, for example "a person walks forward and waves".'})
    rig = f"{IN}/{a.get('rig', 'rig.glb')}"
    if not os.path.exists(rig):
        return result({'ok': False, 'error': f"{os.path.basename(rig)} is missing: this tool needs the skinned Mixamo rig as an input."})
    seconds = min(max(float(a.get('seconds', 5)), 0.5), LONGEST)
    seed = int(a.get('seed', 42)) & 0x7FFFFFFF

    say('Loading SprongMotion', 0, 1)
    lib = C.CDLL(LIBRARY)
    for name, (restype, argtypes) in SIGNATURES.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
    lib.sm_set_thread_count(0)
    model = lib.sm_load_model(f'{hf_dir(REPO)}/{GGUF}'.encode())
    if not lib.sm_is_model_valid(model):
        raise RuntimeError('SprongMotion could not load its model: ' + lib.sm_get_error().decode())
    try:
        text = lib.sm_encode_text(model, prompt.encode())
        unknown = ''
        if lib.sm_is_text_valid(text):
            unknown = (text.unknown_words or b'').decode().replace('\n', ' ').strip()
            lib.sm_unload_text(text)
        options = lib.sm_default_options(model)
        options.seed = seed
        say('Making the motion', 0, 1)
        longest = float(model.max_seconds)
        if seconds <= longest:
            options.seconds = seconds
            made = lib.sm_generate_motion_ex(model, prompt.encode(), options)
        else:
            # past one clip: blocks of the same words back to back, each short enough to keep the seams inside the model's limit
            share = longest - 1.2
            count = math.ceil(seconds / share)
            blocks = (Block * count)()
            keep = prompt.encode()
            for index, block in enumerate(blocks):
                block.prompt, block.seconds, block.seed = keep, seconds / count, (seed + index) & 0x7FFFFFFF
            made = lib.sm_generate_timeline(model, blocks, count, options)
        if not lib.sm_is_motion_valid(made):
            raise RuntimeError('SprongMotion failed: ' + lib.sm_get_error().decode())
        try:
            frames, fps = int(made.frame_count), int(made.fps)
            joints = int(model.joint_count)
            rotations = np.ctypeslib.as_array(made.rotations, (frames * joints * 4,)).reshape(frames, joints, 4).astype(np.float64)
            positions = np.ctypeslib.as_array(made.joints, (frames * joints * 3,)).reshape(frames, joints, 3).astype(np.float64)
            offsets = np.ctypeslib.as_array(made.offsets, (joints * 3,)).reshape(joints, 3).astype(np.float64)
            parents = [int(model.joint_parents[i]) for i in range(joints)]
            names = [model.joint_names[i].decode() for i in range(joints)]
            ident = model.id.decode()
        finally:
            lib.sm_unload_motion(made)
    finally:
        lib.sm_unload_model(model)

    if joints != 22:
        raise RuntimeError(f'the model makes {joints} joints, this engine retargets the 22 of the SMPL order')

    say('Retargeting to the Mixamo rig', 0, 1)
    import retarget

    # the clip's own skeleton at rest (identity turns), then the world turn of every joint against it
    rest = np.zeros((joints, 3))
    local = quaternions_to_matrices(rotations)
    world = np.empty_like(local)
    for joint in range(joints):
        parent = parents[joint]
        if parent < 0:
            rest[joint] = offsets[joint]
            world[:, joint] = local[:, joint]
        else:
            rest[joint] = rest[parent] + offsets[joint]
            world[:, joint] = world[:, parent] @ local[:, joint]
    retarget.retarget_clip(rig, rest, world, positions[:, 0], fps, f'{OUT}/clip.glb', f'{OUT}/curves.json')
    result({'files': {'clip': 'clip.glb', 'curves': 'curves.json'},
            'metrics': {'frames': frames, 'fps': fps, 'seconds': frames / fps, 'seed': seed, 'model': ident, 'unknownWords': unknown or 'none',
                        'firstJoint': names[0]}})


if __name__ == '__main__':
    main({'motion': motion})
