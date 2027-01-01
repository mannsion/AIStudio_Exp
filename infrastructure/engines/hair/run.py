"""HairDeck: stylized hair cards and spring-bone chains from one character picture (hyz317/HairDeck, image model)."""
import os
import time

from engine_job import IN, OUT, copy, hf_dir, log, main, result, say


def link_weights():
    """HairDeck reads weights/{sam3,dinov3,birefnet_matting}: laid over the ungated copies in the model view."""
    root = '/tmp/hairdeck-weights'
    os.makedirs(root, exist_ok=True)
    for name, repo in (('sam3', 'jetjodh/sam3'), ('dinov3', 'camenduru/dinov3-vitl16-pretrain-lvd1689m'), ('birefnet_matting', 'ZhengPeng7/BiRefNet-matting')):
        link = f'{root}/{name}'
        if not os.path.lexists(link):
            os.symlink(hf_dir(repo), link)
    return root


def hair(a):
    import sys
    import torch
    started = time.time()
    seed = int(a.get('seed', 0))
    steps = int(a.get('steps', 50))
    cfg = float(a.get('cfg', 2.0))
    path = f"{IN}/{a.get('reference', 'reference.png')}"
    if not os.path.exists(path):
        result({'ok': False, 'error': f"No picture to read hair from: {os.path.basename(path)} is missing from the inputs. Give the step the hero picture as reference.png."})
        return
    hero = hf_dir('hyz317/HairDeck')
    os.environ['HAIRDECK_DATA'] = f'{hero}/data'
    os.environ['HAIRDECK_CKPT'] = f'{hero}/ckpt'
    os.environ['HAIRDECK_WEIGHTS'] = link_weights()
    sys.path.insert(0, '/opt/hairdeck')
    from hairdeck.infer.image import Pipeline

    say('Loading SAM 3, BiRefNet, DINOv3 and the hair models', 0, 100)
    pipeline = Pipeline(chains=True, colors=True)
    say('Reading the picture and drawing the hair cards', 30, 100)
    work = '/tmp/hairdeck-out'
    res = pipeline.run(path, seed=seed, steps=steps, cfg=cfg, n_samples=1, out_dir=work, chains=True, colors=True)
    if not res['ok']:
        result({'ok': False, 'error': f"{res['message'] or 'HairDeck made no hair'} (status {res['status']}). Use a picture with the head and hair clearly visible."})
        return
    sample = res['samples'][0]
    if not sample['chains_json']:
        raise RuntimeError('HairDeck made hair cards but no spring chains: ' + '; '.join(res['notes'] or [pipeline.chain_error or 'no reason given']))
    say('Writing the hair', 90, 100)
    copy(sample['glb_nohead'], f'{OUT}/hair.glb')
    copy(sample['glb'], f'{OUT}/hair_with_head.glb')
    copy(sample['chains_json'], f'{OUT}/chains.json')
    copy(sample['json'], f'{OUT}/cards.json')
    files = {'hair': 'hair.glb', 'chains': 'chains.json', 'headProxy': 'hair_with_head.glb', 'cards': 'cards.json'}
    # what export needs to put this hair on a person: the cards as one mesh, their chains and skinning, in the canonical head's frame (Blender's axes), with that head's size and anchor
    import json
    import numpy as np
    from hairdeck.vrm.prep import card_list, color_atlas, prep, prep_no_chains
    frame = np.load(f"{os.environ['HAIRDECK_DATA']}/head_frame_train.npz")
    width, anchor = float(frame['W']), frame['O'].astype(np.float64)
    fit = {'w': width, 's': 1.0, 't': [0.0, 0.0, 0.0], 'sx': 1, 'sz': -1, 'head_joint': anchor.tolist()}
    cards = json.load(open(sample['json']))
    chains = json.load(open(sample['chains_json']))
    usable = [dict(joints=np.asarray(c['joints'], np.float64), stiffness=c['stiffness'], n_joints=c['n_joints']) for c in chains]
    try:
        rig, _ = prep(0, 'person', card_list(cards), usable, fit)
    except ValueError as error:
        log(f'No chain binds a card ({error}): the cards ride the head rigidly')
        rig, _ = prep_no_chains(0, 'person', card_list(cards), fit)
    if cards and all('colors' in c for c in cards):
        rig['atlas'], rig['UV'] = color_atlas([c['colors'] for c in cards], rig['UV'], rig['vcard'])
    # the anchor in Blender's axes, as the cards now are
    rig['canon_anchor'] = np.array([anchor[0], -anchor[2], anchor[1]])
    rig['canon_width'] = np.array(width)
    np.savez(f'{OUT}/hair_rig.npz', **rig)
    files['hairRig'] = 'hair_rig.npz'
    if os.path.exists(f'{work}/prep.png'):
        copy(f'{work}/prep.png', f'{OUT}/prep.png')
        files['prep'] = 'prep.png'
        say(preview=f'{OUT}/prep.png')
    result({'files': files, 'metrics': {
        'cards': sample['n_cards'], 'chains': sample['n_chains'], 'coloured': bool(sample['colors']), 'seed': seed, 'steps': steps, 'cfg': cfg,
        'seconds': round(time.time() - started, 1), 'vramPeakGb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), 'status': res['status']}})


if __name__ == '__main__':
    main({'hair': hair})
