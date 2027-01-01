"""Rig (research step 11), Bit's fast look: SkinTokens as f16 GGUF through skin-tokens.cpp. It makes its own skeleton and the skin weights of the mesh on the CPU (the
research's CPU/Vulkan port; no card), the humanoid relabel gives the joints the Mixamo names it can find, and the skin is written onto the textured mesh and pruned to
4 influences, normalised, as the skintokens engine's 'free' mode does. Never the output: it is not Make-It-Animatable's 52 joints."""
import os
import shutil
import sys
import time

import numpy as np

from engine_job import HF_ROOT, IN, OUT, main, result, run, say

sys.path.insert(0, '/opt/skintokens')
CLI = '/opt/skintokens-cpp/bin/skintokens-cli'
BUNDLE = f'{HF_ROOT}/LocalAI-io--SkinTokens-GGUF/F16'
WORK = '/tmp/skingguf'


def dense_skin(path):
    """The generated skeleton and its per-vertex weights, out of the CLI's rigged GLB."""
    from pygltflib import GLTF2
    from skintokens import glb_io
    from skintokens.transfer import _read_accessor
    from skintokens.vendor.rig_package.info.asset import Asset
    g = GLTF2().load_binary(path)
    blob = g.binary_blob()
    joints, parents, names = glb_io.import_skeleton(path)
    for mesh in g.meshes:
        for primitive in mesh.primitives:
            attributes = primitive.attributes
            if attributes.JOINTS_0 is None or attributes.WEIGHTS_0 is None:
                continue
            positions = _read_accessor(g, blob, attributes.POSITION).astype(np.float32)
            faces = _read_accessor(g, blob, primitive.indices).astype(np.int64).reshape(-1, 3)
            indices = _read_accessor(g, blob, attributes.JOINTS_0).astype(np.int64)
            weights = _read_accessor(g, blob, attributes.WEIGHTS_0).astype(np.float64)
            dense = np.zeros((positions.shape[0], joints.shape[0]), dtype=np.float32)
            rows = np.arange(positions.shape[0])
            for k in range(indices.shape[1]):
                dense[rows, indices[:, k]] += weights[:, k]
            return Asset.from_data(vertices=positions, faces=faces, joints=joints.astype(np.float32), parents=parents.astype(np.int64), joint_names=list(names), skin=dense)
    raise RuntimeError('The rigged GLB skin-tokens.cpp wrote has no JOINTS_0/WEIGHTS_0 primitive.')


def measure(path):
    from pygltflib import GLTF2
    from skintokens.transfer import _read_accessor
    g = GLTF2().load_binary(path)
    blob = g.binary_blob()
    names = [g.nodes[j].name for j in g.skins[0].joints]
    most, error, uvs = 0, 0.0, True
    for mesh in g.meshes:
        for primitive in mesh.primitives:
            weights = _read_accessor(g, blob, primitive.attributes.WEIGHTS_0).astype(np.float64)
            most = max(most, int((weights > 1e-6).sum(axis=1).max()))
            error = max(error, float(np.abs(weights.sum(axis=1) - 1.0).max()))
            uvs = uvs and primitive.attributes.TEXCOORD_0 is not None
    return dict(joints=len(names), mixamoNamed=sum(n.startswith('mixamorig:') for n in names), skins=len(g.skins), maxInfluences=most, weightSumError=error, uvs=bool(uvs))


def rig(a):
    mesh_name = a.get('mesh', 'mesh.glb')
    mesh = f'{IN}/{mesh_name}'
    if not os.path.exists(mesh):
        return result({'ok': False, 'error': f'No {mesh_name} in the inputs: give the mesh GLB.'})
    lacking = [name for name in ('mesh-encoder.gguf', 'skin-vae.gguf', 'tokenrig.gguf') if not os.path.exists(f'{BUNDLE}/{name}')]
    if lacking:
        return result({'ok': False, 'error': f"Missing weights: LocalAI-io--SkinTokens-GGUF/F16/{', '.join(lacking)}. Download them in the Weightroom."})
    device = a.get('device', 'cpu')
    if device not in ('cpu', 'auto'):
        return result({'ok': False, 'error': "device is 'cpu' or 'auto': this build has no Vulkan backend."})
    os.makedirs(WORK, exist_ok=True)
    started = time.time()
    seed = int(a.get('seed', 42))
    raw = f'{WORK}/raw.glb'
    command = [CLI, 'rig', BUNDLE, mesh, raw, '--device', device, '--beams', str(int(a.get('beams', 10)))]
    if a.get('postprocess', False):
        command.append('--postprocess')
    if a.get('maxTokens'):
        command += ['--max-tokens', str(int(a['maxTokens']))]
    say('SkinTokens is making a skeleton and the skin', 0, 3)
    run(command, env={'SKINTOKENS_PROFILE': '1'})
    say('Reading the rig', 1, 3)
    rigged = dense_skin(raw)
    from skintokens import relabel, transfer, weight_repair
    relabel.relabel_asset(rigged, convention='mixamo', with_fingers=True)
    say('Writing the skin onto the textured mesh', 2, 3)
    middle = f'{WORK}/skinned.glb'
    transfer.transfer_rigging(rigged, mesh, middle)
    info = {}
    if a.get('cleanWeights', True):
        stats = weight_repair.repair_glb(middle, f'{OUT}/mesh.glb')
        info['strayInfluencesRemoved'] = int(stats.n_influences_removed)
    else:
        shutil.move(middle, f'{OUT}/mesh.glb')
    info.update(measure(f'{OUT}/mesh.glb'))
    if info['skins'] != 1:
        raise RuntimeError(f"The rigged file holds {info['skins']} skins; one armature is expected.")
    if info['maxInfluences'] > 4:
        raise RuntimeError(f"A vertex carries {info['maxInfluences']} influences; the limit is 4.")
    result({'files': {'mesh': 'mesh.glb'}, 'metrics': {'mode': 'free', 'model': 'skintokens-gguf', 'device': device, 'seed': seed, 'seconds': round(time.time() - started, 1), **info}})


if __name__ == '__main__':
    main({'rig': rig})
