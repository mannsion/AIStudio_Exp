"""Chatterbox in its own venv: one line of speech to a wav. Called by run.py with a JSON file of settings; writes the measured numbers beside the wav."""
import json
import os
import random
import sys
import time

import numpy as np
import soundfile as sf
import torch

from chatterbox.tts import ChatterboxTTS


def main():
    a = json.load(open(sys.argv[1]))
    seed = int(a['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = ChatterboxTTS.from_local(a['ckpt'], 'cuda')
    started = time.time()
    wav = model.generate(
        a['text'],
        audio_prompt_path=a.get('reference'),
        exaggeration=float(a['exaggeration']),
        cfg_weight=float(a['cfgWeight']),
        temperature=float(a['temperature']),
    )
    took = time.time() - started
    audio = wav.squeeze(0).cpu().numpy().astype(np.float32)
    sf.write(a['out'], audio, model.sr, subtype='PCM_16')
    json.dump({'generationSeconds': took, 'sampleRate': int(model.sr), 'vramGb': torch.cuda.max_memory_allocated() / 2 ** 30}, open(a['out'] + '.json', 'w'))


if __name__ == '__main__':
    main()
