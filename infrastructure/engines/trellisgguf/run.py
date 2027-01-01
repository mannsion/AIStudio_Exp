"""Shape (research step 3), Bit's fast look: TRELLIS.2-4B as f16 GGUF through trellis2.cpp, from the front view. The 512 fine path (the sparse structure, the
shape-SLAT flow at 512, the shape decoder); no texture, no 1024 cascade. The mesh comes out in a unit cube and is turned to the person's frame like the Espalier
shape. Never the output."""
import ctypes
import os
import time

from engine_job import HF_ROOT, IN, OUT, args, log, main, result, say

LIB = '/opt/trellis2/lib/libtrellis2.so'
ABI = 11
T2 = lambda repo, name: f"{HF_ROOT}/{repo.replace('/', '--')}/{name}"
FILES = {
    'dino': T2('LocalAI-io/dinov3-vitl16-pretrain-lvd1689m-GGUF', 'dino_f16.gguf'),
    'ss_flow': T2('LocalAI-io/TRELLIS.2-4B-GGUF', 'ss_flow_f16.gguf'),
    'ss_dec': T2('LocalAI-io/TRELLIS-image-large-GGUF', 'ss_dec_f16.gguf'),
    'slat': T2('LocalAI-io/TRELLIS.2-4B-GGUF', 'slat_flow_f16.gguf'),
    'shape_dec': T2('LocalAI-io/TRELLIS.2-4B-GGUF', 'shape_dec_f16.gguf'),
}
STAGES = {0: 'Preparing the picture', 1: 'Reading the picture (DINOv3)', 2: 'Building the structure', 3: 'Decoding the structure', 4: 'Building the shape at 512',
          5: 'Decoding the surface', 6: 'Extracting the mesh', 7: 'Upsampling', 8: 'Building the shape at 1024', 9: 'Decoding the surface at 1024', 10: 'Texturing'}
PIPE = {'coarse': 1, '512': 2}
BACKGROUND_AUTO, BACKGROUND_KEEP = 0, 1
Progress = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int)


def bind():
    lib = ctypes.CDLL(LIB)
    lib.t2_abi_version.restype = ctypes.c_int
    if lib.t2_abi_version() != ABI:
        raise RuntimeError(f'libtrellis2 speaks ABI {lib.t2_abi_version()}; this runner is written for {ABI}.')
    lib.t2_pipeline_load.restype = ctypes.c_void_p
    lib.t2_pipeline_load.argtypes = [ctypes.c_char_p] * 10 + [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.t2_pipeline_backend.restype = ctypes.c_char_p
    lib.t2_pipeline_backend.argtypes = [ctypes.c_void_p]
    lib.t2_pipeline_caps.restype = ctypes.c_int
    lib.t2_pipeline_caps.argtypes = [ctypes.c_void_p]
    lib.t2_pipeline_free.argtypes = [ctypes.c_void_p]
    lib.t2_generate.restype = ctypes.c_void_p
    lib.t2_generate.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_float, ctypes.c_int,
                                Progress, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    for name in ('t2_mesh_n_verts', 't2_mesh_n_tris'):
        getattr(lib, name).restype = ctypes.c_int
        getattr(lib, name).argtypes = [ctypes.c_void_p]
    for name, kind in (('t2_mesh_verts', ctypes.c_float), ('t2_mesh_tris', ctypes.c_int)):
        getattr(lib, name).restype = ctypes.POINTER(kind)
        getattr(lib, name).argtypes = [ctypes.c_void_p]
    lib.t2_mesh_free.argtypes = [ctypes.c_void_p]
    return lib


def shape(a):
    lacking = [path.replace(HF_ROOT + '/', '') for path in FILES.values() if not os.path.exists(path)]
    if lacking:
        return result({'ok': False, 'error': 'Missing weights: ' + ', '.join(lacking) + '. Download them in the Weightroom.'})
    name = a.get('image', 'views/view00_azim000.png')
    picture = f'{IN}/{name}'
    if not os.path.exists(picture):
        return result({'ok': False, 'error': f'No {name} in the inputs: give the front view.'})
    quality = a.get('quality', '512')
    if quality not in PIPE:
        return result({'ok': False, 'error': "quality is '512' or 'coarse'."})
    import numpy as np
    import trimesh
    from PIL import Image
    seed = int(a.get('seed', 42))
    with Image.open(picture) as image:
        alpha = 'A' in image.getbands() and np.asarray(image.getchannel('A')).min() < 250
    data = open(picture, 'rb').read()
    lib = bind()
    error = ctypes.create_string_buffer(2048)
    say('Loading TRELLIS.2 (GGUF)', 0, 100)
    # dino, ss_flow, ss_dec, slat_flow, slat_hr_flow, shape_dec, shape_enc, tex_dec, tex_flow, tex_flow_hr: no 1024 cascade and no texture models
    slat = FILES['slat'] if quality == '512' else b''
    dec = FILES['shape_dec'] if quality == '512' else b''
    pipeline = lib.t2_pipeline_load(FILES['dino'].encode(), FILES['ss_flow'].encode(), FILES['ss_dec'].encode(), slat.encode() if slat else b'', b'', dec.encode() if dec else b'',
                                    b'', b'', b'', b'', 0, error, len(error))
    if not pipeline:
        raise RuntimeError(error.value.decode(errors='replace') or 'trellis2.cpp could not load the pipeline.')
    backend = lib.t2_pipeline_backend(pipeline).decode()
    log(f'backend: {backend}')
    seen = {'stage': -1}

    def progress(_, stage, step, total):
        seen['stage'] = stage
        say(STAGES.get(stage, 'Working'), step, total if total else 1)

    callback = Progress(progress)
    started = time.time()
    buffer = ctypes.create_string_buffer(data, len(data))
    mesh = lib.t2_generate(pipeline, buffer, len(data), PIPE[quality], BACKGROUND_KEEP if alpha else BACKGROUND_AUTO, seed, int(a.get('steps', 12)), float(a.get('guidance', 7.5)), 0,
                           callback, None, None, None, error, len(error))
    if not mesh:
        lib.t2_pipeline_free(pipeline)
        raise RuntimeError(error.value.decode(errors='replace') or 'trellis2.cpp made no mesh.')
    nv, nt = lib.t2_mesh_n_verts(mesh), lib.t2_mesh_n_tris(mesh)
    vertices = np.ctypeslib.as_array(lib.t2_mesh_verts(mesh), shape=(nv, 3)).copy()
    triangles = np.ctypeslib.as_array(lib.t2_mesh_tris(mesh), shape=(nt, 3)).copy()
    lib.t2_mesh_free(mesh)
    lib.t2_pipeline_free(pipeline)
    # TRELLIS's Z-up cube to glTF's Y-up as trellis2.cpp's own GLB export does (x, z, -y); then the half turn about the up axis every shape step ends with: (-x, z, y)
    turned = np.stack([-vertices[:, 0], vertices[:, 2], vertices[:, 1]], axis=1)
    out = trimesh.Trimesh(turned, triangles, process=False)
    out.export(f'{OUT}/mesh.glb')
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'model': 'trellis2-gguf', 'quality': quality, 'seed': seed, 'faces': int(nt), 'vertices': int(nv), 'backend': backend,
                                                         'seconds': round(time.time() - started, 1)}})


if __name__ == '__main__':
    main({'shape': shape})
