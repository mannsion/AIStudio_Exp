"""Voice (research step 13): one spoken line, mono wav, for Audio2Face-3D.
Breeze TTS 2 (default): voice design from a description, cloning from a reference wav plus its transcript, or direction (reference plus a description).
Chatterbox: the built-in voice or a cloned reference, with an emotion exaggeration control."""
import json
import math
import os
import random
import sys
import time

from engine_job import IN, OUT, hf_dir, main, result, run, say

BREEZE = 'BreezeBlue/Breeze-TTS-2'
CHATTERBOX = 'ResembleAI/chatterbox'
CB_PY = '/opt/chatterbox-venv/bin/python'
DEFAULT_VOICE = 'A clear, natural adult speaker with a calm, friendly delivery.'
PEAK = 0.95


def normalise(path, rate):
    import numpy as np
    import soundfile as sf
    audio, _ = sf.read(path, dtype='float32')
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak > 0:
        audio = audio * (PEAK / peak)
    sf.write(path, audio, rate, subtype='PCM_16')
    return len(audio) / rate


def breeze(a, text, voice, reference, seed):
    sys.path.insert(0, '/opt/breeze-tts')
    import numpy as np
    import torch
    from breeze_infer.runtime import load_runtime, set_all_seeds, update_generation_config_for_breeze
    from breeze_infer.templates import get_template, prepare_inputs, select_template_name
    from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig
    from pathlib import Path

    ref_text = str(a.get('referenceText') or '').strip()
    if reference and not ref_text:
        return {'ok': False, 'error': "Breeze clones from a reference wav and its exact transcript: pass 'referenceText' with the words spoken in the reference."}
    say('Loading Breeze TTS 2', 0, 100)
    tokenizer, model, audio_tokenizer = load_runtime(Path(hf_dir(BREEZE)), device='cuda:0', attn_implementation='eager')
    update_generation_config_for_breeze(model)
    runtime = FastBreezeStreamingRuntime(
        model, audio_tokenizer,
        FastStreamingConfig(max_new_tokens=1500, max_seq_len=2048, repetition_penalty=1.1),
        tokenizer=tokenizer)
    request = {'id': 'say', 'text': text, 'speaker': 'S0'}
    described = voice.strip() if voice else ''
    if reference:
        request.update(ref_audio_path=reference, ref_text=ref_text)
        if described:
            request['instruction'] = described  # reference plus a description is Voice Direction
    else:
        request['instruction'] = described or DEFAULT_VOICE  # Voice Design
    cfg = float(a.get('cfgScale', 4.0 if 'instruction' in request else 1.0))
    set_all_seeds(seed)
    inputs = prepare_inputs(tokenizer, audio_tokenizer, model, [request], get_template(select_template_name(request)),
                            guidance_scale=cfg, guidance_scale_ref=None, guidance_scale_ins=None)
    say('Speaking', 30, 100)
    started = time.time()
    chunks = [chunk.audio for chunk in runtime.iter_audio_chunks(inputs, request_id='say', seed=seed)]
    took = time.time() - started
    if not chunks:
        raise RuntimeError('Breeze made no audio for this text.')
    import soundfile as sf
    sf.write(f'{OUT}/line.wav', np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks]), runtime.sample_rate, subtype='PCM_16')
    mode = 'direction' if reference and described else 'clone' if reference else 'design'
    return {'rate': runtime.sample_rate, 'took': took, 'vram': torch.cuda.max_memory_allocated() / 2 ** 30, 'voice': f'breeze {mode}: {described or (DEFAULT_VOICE if not reference else "reference")}'}


def chatterbox(a, text, voice, reference, seed):
    if voice and voice.strip().lower() not in ('default', 'builtin', 'built-in') and not reference:
        return {'ok': False, 'error': "Chatterbox has one built-in voice ('default'); describe a voice with the Breeze model, or pass a 'reference' wav to clone."}
    settings = f'{OUT}/chatterbox.json'
    json.dump({'ckpt': hf_dir(CHATTERBOX), 'text': text, 'reference': reference, 'seed': seed, 'out': f'{OUT}/line.wav',
               'exaggeration': float(a.get('exaggeration', 0.5)), 'cfgWeight': float(a.get('cfgWeight', 0.5)),
               'temperature': float(a.get('temperature', 0.8))}, open(settings, 'w'))
    say('Loading Chatterbox', 0, 100)
    run([CB_PY, '/engine/chatterbox_say.py', settings], 'Speaking with Chatterbox')
    info = json.load(open(f'{OUT}/line.wav.json'))
    os.remove(f'{OUT}/line.wav.json')
    os.remove(settings)
    return {'rate': info['sampleRate'], 'took': info['generationSeconds'], 'vram': info['vramGb'], 'voice': 'chatterbox ' + ('clone' if reference else 'default')}


def say_line(a):
    text = str(a.get('text') or '').strip()
    if not text:
        return result({'ok': False, 'error': "Give the words to speak in 'text'."})
    model = str(a.get('model', 'breeze')).lower()
    if model not in ('breeze', 'chatterbox'):
        return result({'ok': False, 'error': "model is 'breeze' (default) or 'chatterbox'."})
    seed = int(a.get('seed', 42))
    voice = str(a.get('voice') or '')
    reference = f"{IN}/{a.get('reference', 'voice.wav')}" if (a.get('reference') or os.path.exists(f'{IN}/voice.wav')) else None
    if reference and not os.path.exists(reference):
        return result({'ok': False, 'error': f"Reference file '{a.get('reference')}' is not in the inputs."})
    outcome = (breeze if model == 'breeze' else chatterbox)(a, text, voice, reference, seed)
    if outcome.get('ok') is False:
        return result(outcome)
    seconds = normalise(f'{OUT}/line.wav', outcome['rate'])
    result({'files': {'audio': 'line.wav'}, 'metrics': {
        'seconds': round(seconds, 3), 'generationSeconds': round(outcome['took'], 2), 'sampleRate': outcome['rate'],
        'voice': outcome['voice'], 'model': model, 'vramPeakGb': round(outcome['vram'], 2), 'seed': seed}})


if __name__ == '__main__':
    main({'say': say_line})
