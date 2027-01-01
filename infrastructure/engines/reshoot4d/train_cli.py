"""The fork's training command with the one change this container needs, as the fourd engine makes it: TSOG packaging wants WebGPU, so the trained animated Gaussians
(scene.ftgs.ply) are kept as they are and only a copy is written where RS_PLY_OUT says. Usage: train_cli.py RESULT_DIR OUTPUT_DIR MODEL_DIR STEPS SAMPLES"""
import os
import shutil
import sys

sys.path.insert(0, '/opt/rs/repo')

import fdanyone.reconstruction.tsog as tsog  # noqa: E402


def export_ply(source, destination, *, fps, audio=None, log=None):
    shutil.copyfile(source, os.environ['RS_PLY_OUT'])
    return {'format': 'ftgs.ply', 'fps': str(fps)}


tsog.encoder_runtime = lambda probe=False: 'node'
tsog.export_tsog = export_ply

from fdanyone.reconstruction import train_result  # noqa: E402

if __name__ == '__main__':
    result_dir, output_dir, model_dir, steps, samples = sys.argv[1:6]
    train_result(result_dir, model_dir=model_dir, output_dir=output_dir, gpu_id=0, steps=int(steps), samples_per_keyframe=int(samples))
