"""Runs in the SkinTokens venv (torch 2.7). Three ways to a skinned GLB, all ending in the same pruned, normalised, texture-keeping file:
  skeleton   Make-It-Animatable's 52 joints are written into a GLB as its armature; SkinTokens skins that mesh against it (--use_skeleton).
  free       SkinTokens makes its own skeleton, then the humanoid relabel gives the Mixamo names (the A/B).
  animatable Make-It-Animatable's own blend weights, nothing from SkinTokens.
usage: skin_stage.py <job.json>   job: mode, mesh, mia (.npz), out, seed, beams, postprocess, cleanWeights, workdir"""
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, '/opt/skintokens')
HF = '/models/people/hf'


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


def load_bundle():
    import torch
    from skintokens import model_loader
    paths = {
        'tokenrig': f'{HF}/VAST-AI--SkinTokens/{model_loader.DEFAULT_TOKENRIG_CKPT}',
        'skin_vae': f'{HF}/VAST-AI--SkinTokens/{model_loader.DEFAULT_SKIN_VAE_CKPT}',
        'qwen_dir': f'{HF}/Qwen--Qwen3-0.6B',
    }
    for path in paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(f'Missing weights: {path}')
    model_loader.resolve_weights = lambda **kwargs: paths
    return model_loader.load_model(device='cuda', dtype=torch.bfloat16, download=False)


def armature_asset(job):
    """The mesh with the 52 Mixamo joints written into a GLB as its armature, read back as the skin-only input."""
    from skintokens import glb_io
    z = np.load(job['mia'])
    names = [str(n) for n in z['names']]
    head, parents = z['head'].astype(np.float32), z['parents'].astype(np.int64)
    asset = glb_io.load_asset(job['mesh'])
    count = len(names)
    asset.matrix_local = np.tile(np.eye(4, dtype=np.float32), (count, 1, 1))
    asset.matrix_local[:, :3, 3] = head
    asset.parents, asset.joint_names = parents, names
    asset.skin = np.zeros((asset.vertices.shape[0], count), dtype=np.float32)
    asset.skin[:, 0] = 1.0  # a placeholder: the model writes the real weights
    path = f"{job['workdir']}/armature.glb"
    glb_io.export_glb(asset, path)
    return glb_io.load_asset_with_skeleton(path), path


def name_the_joints(rigged, asset):
    """The skin-only decode returns the template's joints in the tokenizer's order, unnamed: each gets the name of the template joint at the same spot,
    and its parent must be the same joint too."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    reference, produced = np.asarray(asset.joints, dtype=np.float64), np.asarray(rigged.joints, dtype=np.float64)
    if reference.shape[0] != produced.shape[0]:
        raise RuntimeError(f'SkinTokens returned {produced.shape[0]} joints for the {reference.shape[0]} given.')
    rows, cols = linear_sum_assignment(cdist(produced, reference))
    names = [None] * produced.shape[0]
    for row, col in zip(rows, cols):
        names[row] = asset.joint_names[col]
    given = {asset.joint_names[k]: (asset.joint_names[p] if p >= 0 else None) for k, p in enumerate(asset.parents)}
    wrong = sum(1 for k, p in enumerate(rigged.parents) if given[names[k]] != (names[p] if p >= 0 else None))
    if wrong > 2:
        raise RuntimeError(f'The joints SkinTokens returned do not line up with the 52 given ({wrong} parents differ).')
    rigged.joint_names = names
    return wrong


def measure(path):
    """What the file really holds."""
    from pygltflib import GLTF2
    from skintokens.transfer import _read_accessor
    g = GLTF2().load_binary(path)
    blob = g.binary_blob()
    names = [g.nodes[j].name for j in g.skins[0].joints]
    most, error, uvs, extra = 0, 0.0, True, False
    for mesh in g.meshes:
        for prim in mesh.primitives:
            weights = _read_accessor(g, blob, prim.attributes.WEIGHTS_0).astype(np.float64)
            most = max(most, int((weights > 1e-6).sum(axis=1).max()))
            error = max(error, float(np.abs(weights.sum(axis=1) - 1.0).max()))
            uvs = uvs and prim.attributes.TEXCOORD_0 is not None
            extra = extra or getattr(prim.attributes, 'WEIGHTS_1', None) is not None
    return dict(joints=len(names), mixamoNamed=sum(n.startswith('mixamorig:') for n in names), skins=len(g.skins), maxInfluences=most + (4 if extra else 0),
                weightSumError=error, uvs=bool(uvs), materials=len(g.materials or []))


def main():
    job = json.load(open(sys.argv[1]))
    mode, mesh, out = job['mode'], job['mesh'], job['out']
    start = time.time()
    import torch
    seed = int(job.get('seed', 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    from skintokens import glb_io, transfer, weight_repair
    from skintokens.vendor.rig_package.info.asset import Asset
    info = {'mode': mode}

    if mode == 'authored':
        from authored_skin.glb import inspect, write
        from authored_skin.model import predict
        say('Validating the authored body and skeleton', 0, 3)
        source = inspect(mesh, glb_io.load_asset(mesh))
        say('Loading SkinTokens', 1, 3)
        bundle = load_bundle()
        generate = dict(top_k=5, top_p=.95, temperature=1.0, repetition_penalty=2.0, num_beams=int(job.get('beams', 10)))
        torch.cuda.reset_peak_memory_stats()
        say('Predicting body weights on the authored skeleton', 2, 3)
        dense, names, token_metrics = predict(bundle, source, generate)
        say('Writing body weights without replacing the rig', 3, 3)
        checkpoint = f'{out}.prediction.npz'
        np.savez_compressed(checkpoint, weights=dense, channelNames=np.asarray(names),
                            sourceMeshSha256=np.asarray(source.digest))
        try:
            info.update(write(source, dense, names, out))
        except Exception:
            print(f'Prediction retained for recovery: {checkpoint}', flush=True)
            raise
        os.remove(checkpoint)
        info.update(token_metrics)
        info['inferenceScope'] = 'body only; authored garments unchanged'
        info['vramGB'] = torch.cuda.max_memory_allocated() / 2**30
        info['seconds'] = time.time() - start
        with open(f'{out}.json', 'w') as handle:
            json.dump(info, handle)
        return

    if mode == 'animatable':
        from scipy.spatial import cKDTree
        say('Taking Make-It-Animatable weights', 0, 3)
        z = np.load(job['mia'])
        base = glb_io.load_asset(mesh)
        # the weights belong to the mesh as trimesh merged it: each vertex of the file takes its twin's
        distance, nearest = cKDTree(z['verts']).query(base.vertices)
        info['maxMatchDistance'] = float(distance.max())
        count = len(z['names'])
        dense = np.zeros((base.vertices.shape[0], count), dtype=np.float32)
        rows = np.arange(base.vertices.shape[0])
        for k in range(4):
            dense[rows, z['idx'][nearest][:, k]] += z['w'][nearest][:, k]
        rigged = Asset.from_data(vertices=base.vertices, faces=base.faces, joints=z['head'].astype(np.float32), parents=z['parents'].astype(np.int64),
                                 joint_names=[str(n) for n in z['names']], skin=dense)
    else:
        from skintokens import infer
        say('Loading SkinTokens', 0, 3)
        bundle = load_bundle()
        generate = dict(top_k=5, top_p=0.95, temperature=1.0, repetition_penalty=2.0, num_beams=int(job.get('beams', 10)))
        torch.cuda.reset_peak_memory_stats()
        if mode == 'skeleton':
            say('Writing the armature into the GLB', 1, 3)
            asset, info['armature'] = armature_asset(job)
            say('SkinTokens is skinning', 2, 3)
            rigged = infer.rig_asset(bundle, asset, generate_kwargs=generate, use_skeleton=True, use_postprocess=bool(job.get('postprocess', False)))
            info['parentMismatch'] = name_the_joints(rigged, asset)
        else:
            from skintokens import relabel
            say('SkinTokens is making a skeleton', 2, 3)
            asset = glb_io.load_asset(mesh)
            rigged = infer.rig_asset(bundle, asset, generate_kwargs=generate, use_skeleton=False, use_postprocess=bool(job.get('postprocess', False)))
            relabel.relabel_asset(rigged, convention='mixamo', with_fingers=True)
        info['vramGB'] = torch.cuda.max_memory_allocated() / 2**30

    say('Writing the skin onto the textured mesh', 3, 3)
    middle = f"{job['workdir']}/skinned.glb"
    # keeps the file's UVs, materials and textures; keeps the 4 strongest influences per vertex and normalises them to sum 1
    transfer.transfer_rigging(rigged, mesh, middle)
    if job.get('cleanWeights', True):
        stats = weight_repair.repair_glb(middle, out)
        info['strayInfluencesRemoved'] = int(stats.n_influences_removed)
    else:
        shutil.move(middle, out)
    info.update(measure(out))
    info['seconds'] = time.time() - start
    json.dump(info, open(f'{out}.json', 'w'))


if __name__ == '__main__':
    main()
