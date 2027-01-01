"""Runs in the Make-It-Animatable venv (torch 2.8, bpy 4.3). The v2 pipeline of app_v2.py without its Gradio page and without its Blender export:
prepare_input -> preprocess (coarse joints, hips frame) -> infer (blend weights + 52 joints) -> vis (weight clean-up, back to the input's own coordinates).
Writes the 52 joint heads, the parents, and the top-4 weights per vertex of the loaded mesh to an .npz.
usage: mia_stage.py <mesh.glb> <out.npz> <seed>"""
import json
import os
import sys
import time

import numpy as np


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


def main():
    mesh, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    sys.path.insert(0, '/opt/mia')
    os.chdir('/opt/mia')
    import torch
    say('Loading Make-It-Animatable', 0, 5)
    import app_v2 as app

    # the page's components are globals the step functions name in what they return: nothing here shows them
    app.change_Model3D = lambda *args, **kwargs: None
    for name in ('state', 'output_joints_coarse', 'output_normed_input', 'output_sample', 'output_joints', 'output_bw', 'output_rest_lbs', 'output_rest_vis', 'output_anim', 'output_anim_vis'):
        setattr(app, name, None)
    app.init_models()
    app.fix_random(seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    db = app.DB()
    say('Reading the mesh', 1, 5)
    app.prepare_input(mesh, False, 0.0, db, True)
    say('Placing the coarse joints', 2, 5)
    app.preprocess(db)
    say('Predicting joints and blend weights', 3, 5)
    app.infer(True, db)
    say('Cleaning the weights', 4, 5)
    app.vis(True, 'Head', False, True, db)  # bw_fix, bone to colour, keep fingers, back to input coordinates

    names = list(app.BONES_IDX_DICT.keys())
    parents = np.array(app.KINEMATIC_TREE.parent_indices, dtype=np.int64)
    head = np.asarray(db.joints, dtype=np.float32)
    tail = np.asarray(db.joints_tail, dtype=np.float32)
    verts = np.asarray(db.verts, dtype=np.float32)
    bw = np.asarray(db.bw, dtype=np.float32)
    assert head.shape == (len(names), 3), f'joints came back as {head.shape}'
    assert bw.shape == (verts.shape[0], len(names)), f'weights came back as {bw.shape}'
    order = np.argsort(-bw, axis=1, kind='stable')[:, :4]
    top = np.take_along_axis(bw, order, axis=1).clip(0, None)
    total = top.sum(axis=1, keepdims=True)
    top = np.where(total > 1e-12, top / np.maximum(total, 1e-12), np.eye(4, dtype=np.float32)[0])
    np.savez(out, names=np.array(names), parents=parents, head=head, tail=tail, verts=verts, idx=order.astype(np.uint8), w=top.astype(np.float32),
             seconds=np.float32(time.time() - start), vram=np.float32(torch.cuda.max_memory_allocated() / 2**30))
    say('Joints placed', 5, 5)


if __name__ == '__main__':
    main()
