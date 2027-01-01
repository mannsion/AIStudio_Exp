"""The fork's inference command with the one change this container needs: TSOG packaging wants WebGPU, so the trained animated
Gaussians (.ftgs.ply) are kept as they are and copied to FD_PLY_OUT."""
import os
import shutil
import sys

sys.path.insert(0, '/opt/fourd')

import fdanyone.reconstruction.tsog as tsog  # noqa: E402


def export_ply(source, destination, *, fps, audio=None, log=None):
    shutil.copyfile(source, os.environ['FD_PLY_OUT'])
    return {'format': 'ftgs.ply', 'fps': str(fps)}


tsog.encoder_runtime = lambda probe=False: 'node'
tsog.export_tsog = export_ply

from inference import main  # noqa: E402

if __name__ == '__main__':
    main()
