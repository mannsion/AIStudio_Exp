"""S16 `motion`, proposer A (3d-implementation.md §11 S16): AnyTop (Gat et al. 2025, arXiv 2502.17327; MIT;
github.com/Anytop2025/Anytop @ e780d15, vendored at ANYTOP_HOME) proposes motion on our own skeleton. It has no text prompt: it
conditions on the skeleton (its graph, its rest pose and T5 `t5-base` embeddings of the joint names) and samples xyz joint
positions at 20 fps, up to 240 frames, on the CPU (a 9 MB transformer, 100 diffusion steps).

The conditioning is `sample.generate.create_condition` built from our `joints.json` (anatomy/skeletons.py) instead of a
preprocessed `cond.npy`: AnyTop normalises features by a skeleton's own motion statistics, and a new skeleton has no motions, so
the mean is our rest pose (still, feet in contact) and the std is pooled over the family's Truebones skeletons in AnyTop's
published `cond.npy` (the median of each pooled group `get_mean_std` makes: root and other joints' position, rotation and
velocity; foot contact). The T5 embeddings are computed once per set of names and kept in memory; the model and T5 load once.

Input `joints.json` (RigJoints). Params: `seed` (integer), `frames` (2–240, default 120), `samples` (1–4, default 1), `family`
('bipeds'). Writes `motion-<n>.f32` per sample (frames × joints × 3, float32, our metres and canonical frame, joints in the
result's order). Result: { fps: 20, frames, joints, samples, files, dropped (finger joints left out to fit AnyTop's 143), model:
{ id, sha256 } }. More joints than AnyTop takes, even without the finger chains, fails with a sentence.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from anatomy import skeletons
from anatomy.job import Job

OP = "anytop"

INPUT = "joints.json"
FPS = 20
FRAMES = 120  # sample.generate's default motion_length (6 s)
MAX_FRAMES = 240
MAX_SAMPLES = 4
TEMPORAL_WINDOW = 31  # the checkpoints' args.json
T5_DIM = 768
MODELS = os.environ.get("ANATOMY_MODELS", "/models")
CODE = os.environ.get("ANYTOP_HOME", "/opt/anytop")
T5 = "anytop/t5-base"
COND = "anytop/truebones-cond.npy"
EMBEDDINGS_KEPT = 16


@dataclass(frozen=True)
class Family:
    path: str  # under MODELS
    id: str
    sha256: str
    members: tuple[str, ...]  # its Truebones skeletons (param_utils)
    args: dict[str, Any]  # its checkpoint's args.json, the fields create_model_and_diffusion_general_skeleton reads


FAMILIES = {
    "bipeds": Family(
        path="anytop/bipeds-model000329999.pt",
        id="hf:Inbar2344/AnyTop@2358c7bc236516f60c50003e56940a3a823ea27d:"
           "checkpoints/bipeds_model_dataset_truebones_bs_16_latentdim_128/model000329999.pt",
        sha256="206bcbffea78d14e53ef3f0a6694eb44bffc26639c0cd3253c9b75d0d2004b9a",
        members=("Ostrich", "Flamingo", "Raptor", "Raptor2", "Raptor3", "Trex", "Chicken", "Tyranno"),
        args={"t5_name": "t5-base", "latent_dim": 128, "layers": 4, "cond_mask_prob": 0.1, "skip_t5": False, "value_emb": False,
              "noise_schedule": "cosine", "sigma_small": True, "lambda_fs": 0.0, "lambda_geo": 1.0},
    ),
}

_models: dict[str, Any] = {}
_t5: tuple[Any, Any] | None = None
_embeddings: "OrderedDict[str, np.ndarray]" = OrderedDict()
_pooled: dict[str, "Pooled"] = {}


@dataclass(frozen=True)
class Pooled:
    """A family's pooled feature statistics (the scalars get_mean_std leaves per group)."""
    root_position: float
    root_rotation: float
    root_velocity: float
    position: float
    rotation: float
    velocity: float
    foot: float  # the std of a foot joint's contact channel
    foot_mean: float
    root_velocity_mean: tuple[float, float, float]


@dataclass
class Options:
    seed: int
    frames: int
    samples: int
    family: Family

    @staticmethod
    def of(params: dict[str, Any]) -> "Options":
        seed = params.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, (int, float)) or int(seed) != seed:
            raise ValueError("seed must be an integer.")
        frames = params.get("frames", FRAMES)
        if isinstance(frames, bool) or not isinstance(frames, (int, float)) or int(frames) != frames or not 2 <= frames <= MAX_FRAMES:
            raise ValueError(f"frames must be a whole number from 2 to {MAX_FRAMES} (AnyTop makes at most {MAX_FRAMES / FPS:g} s).")
        samples = params.get("samples", 1)
        if isinstance(samples, bool) or not isinstance(samples, (int, float)) or int(samples) != samples or not 1 <= samples <= MAX_SAMPLES:
            raise ValueError(f"samples must be a whole number from 1 to {MAX_SAMPLES}.")
        family = params.get("family", "bipeds")
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {', '.join(FAMILIES)}.")
        return Options(seed=int(seed) % 2**32, frames=int(frames), samples=int(samples), family=FAMILIES[family])


# --- statistics ---

def pool(cond: dict[str, Any], members: tuple[str, ...]) -> Pooled:
    """The median over the family's skeletons in AnyTop's cond.npy of each pooled std group, and of foot contact's mean."""
    groups: dict[str, list[float]] = {k: [] for k in ("rp", "rr", "rv", "p", "r", "v", "f", "fm", "vx", "vy", "vz")}
    for name in members:
        entry = cond.get(name)
        if not isinstance(entry, dict) or "std" not in entry or "mean" not in entry:
            continue
        std, mean = np.asarray(entry["std"], np.float64), np.asarray(entry["mean"], np.float64)
        if std.ndim != 2 or std.shape[1] != skeletons.FEATURES or len(std) < 2 or mean.shape != std.shape:
            continue
        groups["rp"].append(std[0, 0])
        groups["rr"].append(std[0, 3])
        groups["rv"].append(std[0, 9])
        groups["p"].append(std[1, 0])
        groups["r"].append(std[1, 3])
        groups["v"].append(std[1, 9])
        for k, axis in (("vx", 9), ("vy", 10), ("vz", 11)):
            groups[k].append(mean[0, axis])
        feet = mean[:, 12] > 0
        if feet.any():
            groups["f"].append(float(std[feet, 12].mean()))
            groups["fm"].append(float(mean[feet, 12].mean()))
    if not groups["rp"]:
        raise ValueError("AnyTop's cond.npy holds none of the family's skeletons.")

    def median(key: str, default: float) -> float:
        return float(np.median(groups[key])) if groups[key] else default

    return Pooled(root_position=median("rp", 1.0), root_rotation=median("rr", 1.0), root_velocity=median("rv", 1.0),
                  position=median("p", 1.0), rotation=median("r", 1.0), velocity=median("v", 1.0),
                  foot=median("f", 1.0), foot_mean=median("fm", 0.0),
                  root_velocity_mean=(median("vx", 0.0), median("vy", 0.0), median("vz", 0.0)))


def normalisation(skeleton: skeletons.Skeleton, pooled: Pooled) -> tuple[np.ndarray, np.ndarray]:
    """(mean, std), each (J, 13), for our skeleton: the rest pose as the mean (still, the family's mean root velocity and foot
    contact), the family's pooled std per group (1 on the contact channel of a joint that is not a foot, as get_mean_std)."""
    mean = skeletons.rest_features(skeleton)
    mean[:, 9:12] = 0.0
    mean[0, 9:12] = pooled.root_velocity_mean
    mean[:, 12] = 0.0
    std = np.ones_like(mean)
    std[0, 0:3], std[0, 3:9], std[0, 9:12] = pooled.root_position, pooled.root_rotation, pooled.root_velocity
    std[1:, 0:3], std[1:, 3:9], std[1:, 9:12] = pooled.position, pooled.rotation, pooled.velocity
    for k in skeleton.feet:
        mean[k, 12], std[k, 12] = pooled.foot_mean, pooled.foot
    return mean, std


# --- models ---

def _path(relative: str) -> Path:
    path = Path(MODELS) / relative
    if not path.exists():
        raise ValueError(f"AnyTop's {relative} is not in the models folder ({MODELS}); install the anytop models stage.")
    return path


def _code() -> None:
    if not (Path(CODE) / "model" / "anytop.py").is_file():
        raise ValueError(f"AnyTop's code is not at {CODE} (ANYTOP_HOME).")
    if CODE not in sys.path:
        sys.path.insert(0, CODE)


def _model(family: Family) -> tuple[Any, Any]:
    if family.path in _models:
        return _models[family.path]
    import torch

    _code()
    from utils.model_util import create_model_and_diffusion_general_skeleton, load_model  # AnyTop's

    path = _path(family.path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != family.sha256:
        raise ValueError(f"AnyTop's checkpoint {family.path} has sha256 {digest}, not the pinned {family.sha256}.")
    model, diffusion = create_model_and_diffusion_general_skeleton(SimpleNamespace(**family.args))
    load_model(model, torch.load(path, map_location="cpu", weights_only=True))
    model.to("cpu")
    model.eval()
    _models[family.path] = (model, diffusion)
    return model, diffusion


def _pool(family: Family) -> Pooled:
    if family.path not in _pooled:
        cond = np.load(_path(COND), allow_pickle=True).item()  # a pickled dict, pinned by sha256 in the models stage
        _pooled[family.path] = pool(cond, family.members)
    return _pooled[family.path]


def embed(names: list[str]) -> np.ndarray:
    """(J, 768): T5Conditioner's forward — t5-base's last hidden state, averaged over each name's tokens."""
    global _t5
    key = hashlib.sha256(json.dumps(names).encode("utf-8")).hexdigest()
    if key in _embeddings:
        _embeddings.move_to_end(key)
        return _embeddings[key]
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    if _t5 is None:
        folder = _path(T5)
        _t5 = (T5Tokenizer.from_pretrained(str(folder), legacy=True), T5EncoderModel.from_pretrained(str(folder)).eval())
    tokenizer, encoder = _t5
    inputs = tokenizer(names, return_tensors="pt", padding=True)
    mask = inputs["attention_mask"]
    with torch.no_grad():
        hidden = encoder(**inputs).last_hidden_state
    counts = torch.where(mask.sum(dim=-1) == 0, 1, mask.sum(dim=-1)).unsqueeze(-1)
    vectors = ((hidden * mask.unsqueeze(-1)).sum(dim=-2) / counts).numpy().astype(np.float32)
    _embeddings[key] = vectors
    while len(_embeddings) > EMBEDDINGS_KEPT:
        _embeddings.popitem(last=False)
    return vectors


def _temporal_mask(window: int, frames: int) -> Any:
    """AnyTop's create_temporal_mask_for_window (the first row/column is the rest-pose token)."""
    import torch

    margin = window // 2
    mask = torch.zeros(frames + 1, frames + 1)
    mask[:, 0] = 1
    for i in range(frames + 1):
        mask[i, max(0, i - margin):min(frames + 1, i + margin + 2)] = 1
    return mask


def _condition(skeleton: skeletons.Skeleton, mean: np.ndarray, std: np.ndarray, names: np.ndarray, frames: int,
               samples: int) -> dict[str, Any]:
    """sample.generate.create_condition for `samples` copies of our skeleton, collated by AnyTop's truebones_batch_collate."""
    from data_loaders.tensors import truebones_batch_collate  # AnyTop's

    n = len(skeleton.ids)
    tpos = np.nan_to_num((skeletons.rest_features(skeleton) - mean) / (std + 1e-6))
    edge, dist = skeletons.relations(skeleton.parents)
    window = _temporal_mask(TEMPORAL_WINDOW, frames)
    parents = skeleton.parents.tolist()
    batch = [[np.zeros((frames, n, skeletons.FEATURES)), frames, parents, tpos, skeleton.offsets, window, dist, edge, "aistudio",
              names, 0, mean, std, skeletons.MAX_JOINTS] for _ in range(samples)]
    _, kwargs = truebones_batch_collate(batch)
    return kwargs


def run(job: Job) -> dict:
    options = Options.of(job.params)
    skeleton = skeletons.from_rig(json.loads(job.input(INPUT).read_text(encoding="utf-8")))
    job.progress("load", 0, 1)
    import torch

    model, diffusion = _model(options.family)
    mean, std = normalisation(skeleton, _pool(options.family))
    names = embed(skeleton.names)
    kwargs = _condition(skeleton, mean, std, names, options.frames, options.samples)
    job.progress("load", 1, 1)

    random.seed(options.seed)
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    shape = (options.samples, skeletons.MAX_JOINTS, skeletons.FEATURES, options.frames)
    steps = diffusion.num_timesteps
    final = None
    for step, out in enumerate(diffusion.p_sample_loop_progressive(model, shape, clip_denoised=False, model_kwargs=kwargs,
                                                                   device=torch.device("cpu"), progress=False)):
        final = out["sample"]
        job.progress("sample", step + 1, steps)
    assert final is not None

    n = len(skeleton.ids)
    rest_ours = skeletons.to_ours(skeleton, skeleton.rest)
    files = []
    for i in range(options.samples):
        features = final[i, :n].permute(2, 0, 1).cpu().numpy().astype(np.float64) * std[None] + mean[None]
        positions = skeletons.to_ours(skeleton, skeletons.recover_positions(features))
        for j in range(1, n):
            p = int(skeleton.parents[j])
            rest_vec = rest_ours[j] - rest_ours[p]
            l0 = float(np.linalg.norm(rest_vec))
            if l0 <= skeletons.TINY:
                positions[:, j] = positions[:, p] + rest_vec
                continue
            vec = positions[:, j] - positions[:, p]
            norm = np.linalg.norm(vec, axis=-1, keepdims=True)
            unit = np.where(norm > skeletons.TINY, vec / np.maximum(norm, skeletons.TINY), rest_vec / l0)
            positions[:, j] = positions[:, p] + unit * l0
        if not np.all(np.isfinite(positions)):
            raise ValueError(f"AnyTop's sample {i + 1} is not finite.")
        name = f"motion-{i + 1}.f32"
        job.output(name).write_bytes(np.ascontiguousarray(positions, dtype="<f4").tobytes())
        files.append(name)
    return {
        "fps": FPS,
        "frames": options.frames,
        "joints": skeleton.ids,
        "samples": options.samples,
        "files": files,
        "dropped": skeleton.dropped,
        "model": {"id": options.family.id, "sha256": options.family.sha256},
    }
