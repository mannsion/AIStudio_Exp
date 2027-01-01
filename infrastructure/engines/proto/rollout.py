"""Plays one clip through a ProtoMotions tracker in Newton, one environment, and saves the simulated body at every step.
Run as: rollout.py <checkpoint> <motion.pt> <out.npz>. It is upstream's inference_agent.py --full-eval with one hook added."""
import sys

checkpoint, motion, out = sys.argv[1:4]

from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402  (before torch, as upstream's shim does)

launcher = import_simulator_before_torch('newton')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from protomotions.agents.evaluators.mimic_evaluator import MimicEvaluator  # noqa: E402
from protomotions.launch import inference  # noqa: E402

frames = {'pos': [], 'rot': [], 'vel': []}
original = MimicEvaluator._on_episode_step


def hook(self, env_ids, trial_ids, extras, actions):
    original(self, env_ids, trial_ids, extras, actions)
    if env_ids.numel() == 0:
        return
    state = self.env.simulator.get_bodies_state(env_ids[:1])
    frames['pos'].append(state.rigid_body_pos[0].detach().float().cpu().numpy())
    frames['rot'].append(state.rigid_body_rot[0].detach().float().cpu().numpy())  # xyzw, world, z-up


MimicEvaluator._on_episode_step = hook
try:
    inference.run(['--checkpoint', checkpoint, '--simulator', 'newton', '--headless', '--num-envs', '1', '--motion-file', motion, '--full-eval'], launcher)
finally:
    if frames['pos']:
        np.savez(out, pos=np.stack(frames['pos']), rot=np.stack(frames['rot']), vram=torch.cuda.max_memory_allocated() / 2**20)
