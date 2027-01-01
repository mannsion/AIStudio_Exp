"""Model analysis: how far apart models are (compare), which parents a model is made of (decompose) and how much of each source a
merge candidate kept (contribution). Every number comes from a seeded sample of each tensor's elements; sources are files
(dequantized like a merge reads them) or merge recipes (streamed with the engine, never cached)."""

import hashlib
import json
import math
import threading
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field

import torch

from . import engine, sources
from .recipe import parse_recipe

KINDS = ("compare", "decompose", "contribution")
DEVICES = ("auto", "cuda", "cpu")
RESULTS_KEPT = 64
DEFAULT_STRIP = ["model.diffusion_model.", "diffusion_model."]
# a tensor with fewer elements than this is always read whole, whatever the sample share
MIN_SAMPLE = 1024
TINY = 1e-30


# ---- the spec ---------------------------------------------------------------------------------------------------------

@dataclass
class Spec:
    kind: str
    tag: str
    layout: str
    strip: list
    prefix: str
    component: str
    sources: dict
    members: list
    anchor: str
    base: str | None
    target: str | None
    parents: list
    sample: float
    seed: int
    device: str
    key: str
    raw: dict = field(repr=False, default_factory=dict)


def analysis_key(raw):
    """sha256 hex of the canonical spec without its tag."""
    body = {name: value for name, value in raw.items() if name != "tag"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _letters(value, what, known):
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{what} must be a list of source letters.")
    for item in value:
        if item not in known:
            raise ValueError(f"{what} names {item!r}, which is not one of the sources.")
    return list(dict.fromkeys(value))


def _letter(value, what, known, required=False):
    if value is None:
        if required:
            raise ValueError(f"The analysis needs {what}.")
        return None
    if not isinstance(value, str) or value not in known:
        raise ValueError(f"{what} {value!r} is not one of the sources.")
    return value


def parse_spec(text):
    """The analysis spec JSON text (or parsed object) -> Spec. Bad input raises a readable ValueError."""
    if isinstance(text, dict):
        raw = text
    else:
        try:
            raw = json.loads(text)
        except (TypeError, ValueError) as error:
            raise ValueError(f"The analysis spec is not valid JSON: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("The analysis spec must be a JSON object.")
    if raw.get("v") != 1:
        raise ValueError(f"Unsupported analysis spec version {raw.get('v')!r}.")
    kind = raw.get("kind")
    if kind not in KINDS:
        raise ValueError(f"Unknown analysis kind {kind!r} ({', '.join(KINDS)}).")
    layout = raw.get("layout", "split")
    if layout not in ("split", "checkpoint"):
        raise ValueError(f"Unknown layout {layout!r} (split or checkpoint).")
    device = raw.get("device", "auto")
    if device not in DEVICES:
        raise ValueError(f"Unknown device {device!r} ({', '.join(DEVICES)}).")
    seed = raw.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("The seed must be an integer.")
    sample = raw.get("sample", 0.25)
    if not isinstance(sample, (int, float)) or isinstance(sample, bool) or not 0 < sample <= 1:
        raise ValueError("sample must be a number above 0 and at most 1.")
    strip = raw.get("strip", DEFAULT_STRIP)
    if not isinstance(strip, list) or not all(isinstance(item, str) for item in strip):
        raise ValueError("strip must be a list of key prefixes.")
    prefix = raw.get("prefix", "")
    if not isinstance(prefix, str):
        raise ValueError("prefix must be a string.")
    component = raw.get("component", "model")
    if component not in ("model", "text_encoder", "vae"):
        raise ValueError(f"Unknown component {component!r} (model, text_encoder or vae).")
    given = raw.get("sources")
    if not isinstance(given, dict) or not given:
        raise ValueError("The analysis needs sources.")
    for letter, ref in given.items():
        if not isinstance(ref, dict):
            raise ValueError(f"Source {letter} must be an object.")
        if isinstance(ref.get("recipe"), dict):
            continue
        if not isinstance(ref.get("folder"), str) or not isinstance(ref.get("file"), str) or not ref["file"]:
            raise ValueError(f"Source {letter} needs a folder and a file, or a recipe.")
    known = set(given)
    base = _letter(raw.get("base"), "The base", known)
    target = _letter(raw.get("target"), "The target", known)
    parents = _letters(raw.get("parents") or [], "parents", known)
    members = _letters(raw.get("members") or [], "members", known)
    if kind == "compare":
        if not members:
            raise ValueError("A comparison needs members.")
        anchor = _letter(raw.get("anchor") or members[0], "The anchor", known)
        if anchor not in members:
            members.insert(0, anchor)
    elif kind == "decompose":
        if target is None or not parents or base is None:
            raise ValueError("A decomposition needs a target, parents and a base.")
        anchor = target
    else:
        if target is None or not members:
            raise ValueError("A contribution analysis needs a target and members.")
        anchor = target
    return Spec(
        kind=kind, tag=str(raw.get("tag") or ""), layout=layout, strip=strip, prefix=prefix, component=component, sources=given,
        members=members, anchor=anchor, base=base, target=target, parents=parents, sample=float(sample), seed=seed, device=device,
        key=analysis_key(raw), raw=raw,
    )


# ---- the sources as readers -------------------------------------------------------------------------------------------

class FileReader:
    """A safetensors source: logical keys, shapes and float32 reads (dequantized like a merge)."""

    def __init__(self, handle):
        self.handle = handle

    def keys(self):
        return list(self.handle._index)

    def shape(self, key):
        return tuple(self.handle.shape(key)) if key in self.handle else None

    def read(self, key, device):
        """float32 on `device`, or None when the tensor is missing or not a float tensor."""
        if key not in self.handle or not self.handle.is_float(key):
            return None
        return self.handle.read(key, device)

    def close(self):
        self.handle.close()


class RecipeReader:
    """A merge recipe streamed through the engine. Tensors come in the recipe's own key order; ones read ahead of a request
    wait in a small buffer until asked for."""

    def __init__(self, recipe, component, device):
        self.layout = dict(engine.component_layout(recipe, component))
        self.buffer = {}
        self.iterator = engine.stream_component(recipe, component, device=device, free=False)

    def keys(self):
        return list(self.layout)

    def shape(self, key):
        shape = self.layout.get(key)
        return tuple(shape) if shape is not None else None

    def read(self, key, device):
        if key not in self.layout:
            return None
        tensor = self.buffer.pop(key, None)
        if tensor is None:
            for name, value in self.iterator:
                if name == key:
                    tensor = value
                    break
                self.buffer[name] = value
        if tensor is None or not tensor.is_floating_point():
            return None
        return tensor.to(device=device, dtype=torch.float32)

    def close(self):
        self.buffer.clear()
        self.iterator.close()


def open_readers(spec, device):
    readers = {}
    try:
        for letter, ref in spec.sources.items():
            if isinstance(ref.get("recipe"), dict):
                readers[letter] = RecipeReader(parse_recipe(ref["recipe"]), spec.component, device)
            else:
                handle = sources.SourceFile(sources.resolve(ref["folder"], ref["file"]), label=letter)
                handle.logical_keys(spec.prefix, spec.strip)
                readers[letter] = FileReader(handle)
    except Exception:
        for reader in readers.values():
            reader.close()
        raise
    return readers


# ---- the numbers ------------------------------------------------------------------------------------------------------

def _ratio(top, bottom):
    value = top / bottom if bottom > TINY else 0.0
    return value if math.isfinite(value) else 0.0


def sample_index(spec, key, count, device):
    """The fixed seeded element indices of a tensor (None: all of them)."""
    wanted = max(min(count, MIN_SAMPLE), math.ceil(spec.sample * count))
    if wanted >= count:
        return None
    generator = torch.Generator(device="cpu")
    generator.manual_seed(spec.seed + zlib.crc32(key.encode("utf-8")))
    return torch.randint(0, count, (wanted,), generator=generator).to(device)


def _taken(tensor, index):
    flat = tensor.reshape(-1)
    return flat if index is None else flat[index]


def _fetch(readers, letters, key, shape, device, index):
    """{letter: sampled float32 vector} of the sources that hold the key at this shape; the others are left out."""
    found = {}
    for letter in letters:
        reader = readers[letter]
        if reader.shape(key) != shape:
            continue
        tensor = reader.read(key, device)
        if tensor is not None:
            found[letter] = _taken(tensor, index)
            del tensor
    return found


def _norm(vector):
    return float(torch.linalg.vector_norm(vector.double()))


def _pair_names(letters):
    return [f"{first}|{second}" for position, first in enumerate(letters) for second in letters[position + 1:]]


class Pairs:
    """Whole-model sums per pair: dot product and squared norms, accumulated over the keys."""

    def __init__(self, letters):
        self.names = _pair_names(letters)
        self.full = {name: [0.0, 0.0, 0.0, 0.0] for name in self.names}  # dot, |a|², |b|², |a-b|²
        self.task = {name: [0.0, 0.0, 0.0] for name in self.names}  # dot, |a-base|², |b-base|²

    def add(self, vectors, base):
        for name in self.names:
            first, second = name.split("|")
            if first not in vectors or second not in vectors:
                continue
            a, b = vectors[first].double(), vectors[second].double()
            row = self.full[name]
            row[0] += float((a * b).sum())
            row[1] += float((a * a).sum())
            row[2] += float((b * b).sum())
            row[3] += float(((a - b) ** 2).sum())
            if base is not None:
                ta, tb = a - base.double(), b - base.double()
                task = self.task[name]
                task[0] += float((ta * tb).sum())
                task[1] += float((ta * ta).sum())
                task[2] += float((tb * tb).sum())

    def result(self, with_base):
        out = {}
        for name in self.names:
            dot, aa, bb, diff = self.full[name]
            entry = {"cos": _ratio(dot, math.sqrt(aa * bb)), "rel": _ratio(math.sqrt(diff), math.sqrt(aa))}
            if with_base:
                tdot, taa, tbb = self.task[name]
                entry["tcos"] = _ratio(tdot, math.sqrt(taa * tbb))
            out[name] = entry
        return out


def compare_key(spec, key, shape, vectors, base, scale):
    """One tensor's MergeKeyStats from the sampled member vectors (and the base's)."""
    anchor = vectors[spec.anchor]
    anchor_norm = _norm(anchor)
    stats = {"key": key, "numel": 0, "shape": list(shape), "norms": {}, "rel": {}, "cos": {}}
    for letter, vector in vectors.items():
        norm = _norm(vector)
        stats["norms"][letter] = norm * scale
        if letter != spec.anchor:
            stats["rel"][letter] = _ratio(_norm(vector - anchor), anchor_norm)
            stats["cos"][letter] = _ratio(float(torch.dot(vector.double(), anchor.double())), norm * anchor_norm)
    if base is not None:
        base_norm = _norm(base)
        tasks = {letter: vector - base for letter, vector in vectors.items()}
        stats["tnorm"] = {letter: _ratio(_norm(task), base_norm) for letter, task in tasks.items()}
        stats["tcos"] = {}
        letters = list(tasks)
        for name in _pair_names(letters):
            first, second = name.split("|")
            norms = _norm(tasks[first]) * _norm(tasks[second])
            stats["tcos"][name] = _ratio(float(torch.dot(tasks[first].double(), tasks[second].double())), norms)
        if len(tasks) >= 2:
            signs = torch.stack([torch.sign(task) for task in tasks.values()])
            disagree = ((signs > 0).any(dim=0)) & ((signs < 0).any(dim=0))
            stats["conflict"] = float(disagree.double().mean())
    return stats


def decompose_key(key, parents, target, base, vectors):
    """Least squares `target − base ≈ Σ cᵢ (Pᵢ − base)` on one tensor's sampled elements."""
    y = target - base
    energy = float((y.double() ** 2).sum())
    names = list(parents)
    if energy <= TINY:
        return {name: 0.0 for name in names}, 1.0, 0.0
    x = torch.stack([vectors[name] - base for name in names], dim=1)
    # the normal equations in float64 (a k × k system), solved on the CPU with the rank-deficiency-safe driver
    xd = x.double()
    gram = (xd.T @ xd).cpu()
    moment = (xd.T @ y.double()).cpu().unsqueeze(1)
    coef = torch.linalg.lstsq(gram, moment, driver="gelsy").solution.squeeze(1)
    residual = y - x @ coef.to(device=x.device, dtype=x.dtype)
    left = float((residual.double() ** 2).sum())
    r2 = min(1.0, max(0.0, 1.0 - left / energy))
    return {name: float(coef[position]) for position, name in enumerate(names)}, r2, math.sqrt(left / energy)


def run(spec, *, progress=None, device=None):
    """Runs the analysis and returns the result dict (the TS result type plus `key` and `tag`)."""
    started = time.time()
    device = torch.device(device) if device is not None else engine.pick_device(spec.device)
    readers = open_readers(spec, device)
    try:
        layout_reader = readers[spec.anchor]
        keys = layout_reader.keys()
        letters = {
            "compare": spec.members,
            "decompose": spec.parents + ([spec.base] if spec.base not in spec.parents else []),
            "contribution": spec.members,
        }[spec.kind]
        if spec.kind != "compare":
            letters = letters + [spec.anchor]
        letters = list(dict.fromkeys(letters))
        rows = []
        pairs = Pairs(spec.members) if spec.kind == "compare" else None
        total_numel = weight_sum = r2_sum = 0
        coef_sum = {name: 0.0 for name in spec.parents}
        for done, key in enumerate(keys, 1):
            engine._check_interrupt()
            shape = layout_reader.shape(key)
            count = math.prod(shape) if shape else 0
            tensor = layout_reader.read(key, device) if count else None
            if tensor is not None:
                index = sample_index(spec, key, count, device)
                anchor = _taken(tensor, index)
                del tensor
                needed = [letter for letter in letters if letter != spec.anchor]
                if spec.base and spec.base not in needed and spec.base != spec.anchor:
                    needed.append(spec.base)
                vectors = _fetch(readers, needed, key, shape, device, index)
                vectors[spec.anchor] = anchor
                scale = math.sqrt(count / max(anchor.numel(), 1))
                if spec.kind == "compare":
                    base = vectors.get(spec.base) if spec.base else None
                    members = {letter: vectors[letter] for letter in spec.members if letter in vectors}
                    stats = compare_key(spec, key, shape, members, base, scale)
                    stats["numel"] = count
                    rows.append(stats)
                    pairs.add(members, base)
                elif spec.kind == "decompose":
                    if spec.base in vectors and all(name in vectors for name in spec.parents):
                        coef, r2, residual = decompose_key(key, spec.parents, vectors[spec.anchor], vectors[spec.base], vectors)
                        rows.append({"key": key, "numel": count, "coef": coef, "r2": r2, "residual": residual})
                        if float(((vectors[spec.anchor] - vectors[spec.base]).double() ** 2).sum()) > TINY:
                            total_numel += count
                            r2_sum += r2 * count
                            for name in spec.parents:
                                coef_sum[name] += coef[name] * count
                else:
                    candidate = vectors[spec.anchor]
                    candidate_norm = _norm(candidate)
                    row = {"key": key, "numel": count, "rel": {}, "cos": {}}
                    for letter in spec.members:
                        if letter in vectors and letter != spec.anchor:
                            vector = vectors[letter]
                            # relative to the source: how far the candidate moved from it
                            row["rel"][letter] = _ratio(_norm(candidate - vector), _norm(vector))
                            row["cos"][letter] = _ratio(float(torch.dot(candidate.double(), vector.double())), candidate_norm * _norm(vector))
                    rows.append(row)
                del vectors
            if progress:
                progress(done, len(keys))
    finally:
        for reader in readers.values():
            reader.close()
    seconds = round(time.time() - started, 2)
    head = {"key": spec.key, "tag": spec.tag, "sample": spec.sample, "seconds": seconds}
    if spec.kind == "compare":
        return {"kind": "compare", "anchor": spec.anchor, "base": spec.base, "members": spec.members, **head, "keys": rows, "pairs": pairs.result(spec.base is not None)}
    if spec.kind == "decompose":
        overall = {
            "coef": {name: (coef_sum[name] / total_numel if total_numel else 0.0) for name in spec.parents},
            "r2": r2_sum / total_numel if total_numel else 1.0,
        }
        return {"kind": "decompose", "target": spec.target, "parents": spec.parents, "base": spec.base, **head, "keys": rows, "overall": overall}
    return {"kind": "contribution", "candidate": spec.target, "members": spec.members, **head, "keys": rows}


# ---- the results ring -------------------------------------------------------------------------------------------------

class Results:
    """The last RESULTS_KEPT analysis results by key."""

    def __init__(self):
        self.lock = threading.RLock()
        self.items = OrderedDict()

    def put(self, key, result):
        with self.lock:
            self.items.pop(key, None)
            self.items[key] = result
            while len(self.items) > RESULTS_KEPT:
                self.items.popitem(last=False)

    def get(self, key):
        with self.lock:
            return self.items.get(key)


RESULTS = Results()
