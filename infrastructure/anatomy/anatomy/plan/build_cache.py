"""The builds a worker keeps between stages: the bodies `plan_build` grew (`body.BodyBuild`, one per finished step) and the
meshes extracted from them, so the muscles stage resumes the skeleton stage's body and does not extract its bones again.

A step's key holds what that step and every step before it read: the content hash of the plan's files those steps read (the
skeleton none of `UNREAD["skeleton"]`: an edit of the skin's design never grows the bones again), the sex, nudity, seed, pose
and dtype, the dial values of the groups those steps read (plan.json `build_groups`: skeleton, muscles, soft) and, for the
soft step, the envelope's voxel. A dial whose group is in no list, or whose group is unknown, counts as a skeleton dial; the
groups in `INERT` (skin, flesh) change no geometry and are in no key. A cache entry is one body line (its skeleton key) with
the build after each of its steps; the two most recently used lines are kept in this process, the rest are dropped. The
meshes extracted for a step are also kept on disk (`ANATOMY_DATA`/cache/meshes/<step key>/, the DISK_KEYS most recently used
keys), so a worker started again extracts no bone it extracted before.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import OrderedDict
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .body import STEPS, BodyBuild
from .canonical import content_hash
from .resolve import Resolved
from .schema import Plan

CAPACITY = 2
INERT = ("skin", "flesh", "hair")  # dial groups that change no geometry
# the plan's kind folders a step does not read (each later step reads all the earlier ones did)
UNREAD = {"skeleton": ("muscles", "fascia", "volumes", "fat", "skin", "rig", "keypoints", "seams", "states"),
          "muscles": ("volumes", "fat", "skin", "rig", "keypoints", "seams", "states"), "soft": ()}
DISK_KEYS = 12  # step keys whose meshes stay on disk


@dataclass
class Entry:
    builds: dict[str, tuple[str, BodyBuild]] = field(default_factory=dict)  # step → (its key, the build after it)
    meshes: dict[tuple[str, str, float], tuple[Any, Any]] = field(default_factory=dict)  # (step key, part id, voxel) → (V, F)


_ENTRIES: "OrderedDict[str, Entry]" = OrderedDict()


def dial_step(plan: Plan, dial: str) -> str | None:
    """The step that first reads a dial: its group's entry in plan.json `build_groups`, `skeleton` for a group in no list or
    an unknown one, None for a group that changes no geometry."""
    group = plan.kind("dials").get(dial, {}).get("group")
    if group in INERT:
        return None
    for step, groups in (plan.species.get("build_groups") or {}).items():
        if step in STEPS and group in groups:
            return step
    return "skeleton"


def _plain(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return float(v.detach()) if v.numel() == 1 else v.detach().cpu().tolist()
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


STEP_PARTS = {"skeleton": ("bone",), "muscles": ("muscle",), "soft": ("volume", "fat", "skin")}  # what each step builds


def step_keys(plan: Plan, res: Resolved, *, seed: int, pose: Mapping[str, Any], dtype: torch.dtype,
              envelope_voxel: float | None, parts: Sequence[str]) -> dict[str, str]:
    """The cache key of each step (skeleton, muscles, soft), each holding the dial groups of itself and of the steps before."""
    steps = {name: dial_step(plan, name) for name in res.dials}
    base = {"sex": res.sex, "nsfw": bool(res.dials.get("nsfw", True)), "seed": int(seed), "pose": _plain(pose), "dtype": str(dtype)}
    keys: dict[str, str] = {}
    for i, name in enumerate(STEPS):
        read = STEPS[:i + 1]
        dials = {d: _plain(v) for d, v in sorted(res.dials.items()) if steps[d] in read}
        # a step's key holds only the parts it and the steps before it build (the skeleton job's bones are the muscles job's)
        built = sorted(q for q in parts if any(q in STEP_PARTS[r] for r in read))
        record = {**base, "plan": content_hash(plan, UNREAD.get(name, ())), "step": name, "dials": dials, "parts": built}
        if name == "soft":
            record["envelopeVoxel"] = envelope_voxel
        keys[name] = hashlib.sha256(json.dumps(record, sort_keys=True, default=str).encode()).hexdigest()
    return keys


def _build_file(key: str) -> Path:
    return Path(os.environ.get("ANATOMY_DATA", "/data")) / "cache" / "builds" / f"{key}.pt"


def resume(keys: Mapping[str, str], upto: str) -> tuple[BodyBuild | None, set[str]]:
    """The deepest cached build at or below step `upto` whose key matches, and the steps it covers (None and empty on a miss)."""
    entry = _ENTRIES.get(keys["skeleton"])
    if entry is not None:
        _ENTRIES.move_to_end(keys["skeleton"])
        for i in range(STEPS.index(upto), -1, -1):
            stored = entry.builds.get(STEPS[i])
            if stored is not None and stored[0] == keys[STEPS[i]]:
                return stored[1], set(STEPS[:i + 1])
    for i in range(STEPS.index(upto), -1, -1):
        step = STEPS[i]
        path = _build_file(keys[step])
        if path.is_file():
            try:
                loaded = torch.load(path, map_location="cpu", weights_only=False)
                if isinstance(loaded, BodyBuild):
                    entry = _ENTRIES.setdefault(keys["skeleton"], Entry())
                    entry.builds[step] = (keys[step], loaded)
                    _ENTRIES.move_to_end(keys["skeleton"])
                    return loaded, set(STEPS[:i + 1])
            except Exception:
                pass
    return None, set()


def _clear_gpu(build: BodyBuild) -> None:
    from . import field as F
    for node in (build.bone_layer, build.skin, build.creases, *build.layers.values()):
        if node is not None:
            F.clear_bounds(node)
    if build.envelope is not None:
        for node in (getattr(build.envelope, "node", None), getattr(build.envelope, "fascia", None)):
            if node is not None:
                F.clear_bounds(node)


def remember(keys: Mapping[str, str], step: str, build: BodyBuild) -> None:
    """Keeps the build after `step`; what was cached for other keys of this body line (a changed muscle dial) is dropped."""
    _clear_gpu(build)
    entry = _ENTRIES.setdefault(keys["skeleton"], Entry())
    entry.builds[step] = (keys[step], build)
    entry.builds = {s: v for s, v in entry.builds.items() if v[0] == keys[s]}
    live = set(keys.values())
    entry.meshes = {k: v for k, v in entry.meshes.items() if k[0] in live}
    _ENTRIES.move_to_end(keys["skeleton"])
    while len(_ENTRIES) > CAPACITY:
        _ENTRIES.popitem(last=False)
    if step in ("skeleton", "muscles"):
        path = _build_file(keys[step])
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.parent / f".{os.getpid()}.{step}.tmp.pt"
            torch.save(build, tmp)
            tmp.replace(path)
            files = sorted((p for p in path.parent.glob("*.pt") if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True)
            for old in files[DISK_KEYS:]:
                old.unlink(missing_ok=True)
        except Exception:
            pass


def _disk(key: str) -> Path:
    return Path(os.environ.get("ANATOMY_DATA", "/data")) / "cache" / "meshes" / key


def _file(key: str, part: str, voxel: float) -> Path:
    return _disk(key) / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', part)}@{float(voxel):g}.npz"


def mesh(keys: Mapping[str, str], step: str, part: str, voxel: float) -> tuple[Any, Any] | None:
    """The mesh of a part of `step` extracted at `voxel` mm, or None: from this process, else from the disk."""
    entry = _ENTRIES.get(keys["skeleton"])
    got = None if entry is None else entry.meshes.get((keys[step], part, float(voxel)))
    if got is not None:
        return got
    path = _file(keys[step], part, voxel)
    try:
        with np.load(path, allow_pickle=False) as data:
            got = (data["V"], data["F"])
    except (OSError, KeyError, ValueError):
        return None
    if entry is not None:
        entry.meshes[(keys[step], part, float(voxel))] = got
    return got


def keep_mesh(keys: Mapping[str, str], step: str, part: str, voxel: float, V: Any, F: Any) -> None:
    entry = _ENTRIES.get(keys["skeleton"])
    if entry is not None:
        entry.meshes[(keys[step], part, float(voxel))] = (V, F)
    folder = _disk(keys[step])
    try:
        fresh = not folder.exists()
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f".{os.getpid()}.tmp.npz"
        np.savez(tmp, V=np.asarray(V), F=np.asarray(F))
        tmp.replace(_file(keys[step], part, voxel))
        if fresh:
            _trim(folder.parent)
    except OSError:  # a full or read-only disk only costs the next worker the extraction
        pass


def _trim(root: Path) -> None:
    """Keeps the DISK_KEYS most recently used step keys' meshes on disk."""
    folders = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in folders[DISK_KEYS:]:
        shutil.rmtree(old, ignore_errors=True)


def clear() -> None:
    _ENTRIES.clear()
