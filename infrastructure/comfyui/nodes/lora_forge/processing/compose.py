"""Forge composition: new LoRA from chosen SVD components (B' = stacked s_k * scale * u_k, A' = stacked v_k^T)."""

import os
import re
from pathlib import Path

import torch

from .loading import FACTORS, KeyMap, file_sha256, module_path_of_key, resolve_lora_path
from .svd import svd_basis

NAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(text, fallback="forge"):
    name = NAME.sub("-", str(text or "")).strip("-.")
    return name or fallback


def unique_path(directory, name, suffix):
    path = Path(directory) / f"{name}{suffix}"
    index = 2
    while path.exists():
        path = Path(directory) / f"{name}-{index}{suffix}"
        index += 1
    return path


def build_tensors(spec, resolve=resolve_lora_path, key_map=None):
    """-> (tensors for a PEFT safetensors file, report {modules, rank, energy}). Equal components add; negative scales subtract."""
    key_map = key_map or KeyMap.static()
    factors = []
    for source in spec.get("sources", []):
        path = resolve(source["name"])
        wanted = source.get("sha256")
        if wanted and file_sha256(path) != wanted:
            raise ValueError(f"LoRA {source['name']} is not the file the draft was built from (sha256 differs).")
        factors.append(FACTORS.get(path, key_map))
    chosen = {}
    for item in spec.get("components", []):
        index, key, k, scale = int(item["source"]), item["module"], int(item["k"]), float(item["scale"])
        if not 0 <= index < len(factors):
            raise ValueError(f"Component names source {index}, which the spec does not list.")
        module = factors[index].modules.get(key)
        if module is None or not 0 <= k < module.rank:
            raise ValueError(f"Source {spec['sources'][index]['name']} has no component {k} in module {key}.")
        chosen.setdefault(key, []).append((module, k, scale))
    rank = spec.get("rank")
    tensors, ranks = {}, []
    kept = total = 0.0
    for key, items in chosen.items():
        b = torch.stack([m.u[:, k] * (m.s[k] * scale) for m, k, scale in items], dim=1)
        a = torch.stack([m.v[:, k] for m, k, _ in items], dim=0)
        if rank is not None and 0 < int(rank) < len(items):
            u, s, v = svd_basis(b, a)
            keep = int(rank)
            kept += float((s[:keep] ** 2).sum())
            total += float((s ** 2).sum())
            b, a = u[:, :keep] * s[:keep], v[:, :keep].T
        base = "diffusion_model." + module_path_of_key(key)
        tensors[f"{base}.lora_A.weight"] = a.contiguous().to(torch.bfloat16)
        tensors[f"{base}.lora_B.weight"] = b.contiguous().to(torch.bfloat16)
        tensors[f"{base}.alpha"] = torch.tensor(float(a.shape[0]), dtype=torch.float32)
        ranks.append(a.shape[0])
    if not tensors:
        raise ValueError("The draft chooses no components.")
    return tensors, {"modules": len(ranks), "rank": max(ranks), "energy": (kept / total) if total > 0 else None}


def write_composed(spec, directory, resolve=resolve_lora_path, key_map=None):
    """Write the LoRA as bf16 safetensors under `directory` and return its descriptor."""
    from safetensors.torch import save_file

    tensors, report = build_tensors(spec, resolve, key_map)
    metadata = {str(k): str(v) for k, v in (spec.get("metadata") or {}).items()}
    os.makedirs(directory, exist_ok=True)
    path = unique_path(directory, safe_name(spec.get("filename")), ".safetensors")
    save_file(tensors, str(path), metadata=metadata)
    return path, report
