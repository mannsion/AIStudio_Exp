"""The merge recipe: the JSON the app sends (`recipe` input of the merge nodes), parsed and checked into plain dataclasses.

Only the node computes cache keys: the key is the sha256 of the recipe without `tag` and `label`, so renaming a candidate
never re-merges it and the same weights always land on the same cache entry."""

import hashlib
import json
import re
from dataclasses import dataclass, field

from .methods import METHODS, validate_params

COMPONENTS = ("model", "text_encoder", "vae")
DTYPES = ("bf16", "fp16", "fp32")
DEVICES = ("auto", "cuda", "cpu")
LORA_METHODS = ("concat", "sum", "task_arithmetic", "ties", "dare", "della", "breadcrumbs")
MODES = ("engine", "keep", "merge", "graph")


class Rules:
    """Ordered `[regex, alpha]` rules: `re.match` against the component key, first match wins, no match takes `default`."""

    def __init__(self, rules=(), default=1.0):
        self.rules = []
        for item in rules or ():
            if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[0], str) or not _number(item[1]):
                raise ValueError(f"A weight rule must be [regex, number], got {item!r}.")
            try:
                self.rules.append((re.compile(item[0]), float(item[1])))
            except re.error as error:
                raise ValueError(f"Bad weight rule pattern {item[0]!r}: {error}") from error
        if not _number(default):
            raise ValueError(f"The default weight must be a number, got {default!r}.")
        self.default = float(default)
        self._memo = {}

    def alpha_for(self, key):
        found = self._memo.get(key)
        if found is None:
            found = self.default
            for pattern, alpha in self.rules:
                if pattern.match(key):
                    found = alpha
                    break
            self._memo[key] = found
        return found


@dataclass(frozen=True)
class SourceRef:
    id: str
    folder: str
    file: str
    sha256: str | None


@dataclass(frozen=True)
class OpInput:
    """One input of an operation: a source letter or an operation id, its weight and an optional per-key weight map."""
    ref: str
    weight: float
    weights: Rules | None = None

    def weight_for(self, key):
        return self.weight * (self.weights.alpha_for(key) if self.weights is not None else 1.0)


@dataclass
class OpNode:
    """One merge operation of a recipe graph (a `merge` component is a graph of one)."""
    id: str
    method: str
    base: str | None
    inputs: tuple
    params: dict
    rules: Rules
    # the ref whose tensor leads (and is passed through when another input is missing)
    anchor: str

    @property
    def refs(self):
        return [item.ref for item in self.inputs] + ([self.base] if self.base is not None else [])


@dataclass
class ComponentSpec:
    name: str
    mode: str = "engine"
    # keep: the source whose component is used unchanged
    source: str | None = None
    method: str | None = None
    base: str | None = None
    inputs: tuple = ()
    params: dict = field(default_factory=dict)
    rules: Rules = field(default_factory=Rules)
    strip: tuple = ()
    prefix: str = ""
    # the layout source: its keys, order and shapes lead the component (also where unmatched keys fall back to)
    anchor: str | None = None
    # merge mode: every operation by id, the id whose result is the component, and the ids in evaluation order (inputs first)
    nodes: dict = field(default_factory=dict)
    output: str | None = None
    order: tuple = ()

    @property
    def source_ids(self):
        if self.mode == "keep":
            return [self.source]
        if self.mode != "merge":
            return []
        found = []
        for node_id in self.order:
            for ref in self.nodes[node_id].refs:
                if ref not in self.nodes and ref not in found:
                    found.append(ref)
        return found


@dataclass
class LoraSpec:
    folder: str
    file: str
    sha256: str | None
    strength: float
    clip_strength: float
    rules: Rules


@dataclass
class LoraMergeSpec:
    method: str
    params: dict
    rank: int | None
    rules: Rules


@dataclass
class Recipe:
    kind: str
    tag: str
    label: str
    arch: str
    layout: str
    dtype: str
    device: str
    seed: int
    clamp: bool
    preview: dict | None
    clip_type: str | None
    sources: dict
    components: dict
    loras: list
    lora_merge: LoraMergeSpec | None
    key: str
    raw: dict

    def component(self, name):
        return self.components[name]

    def engine_inputs(self):
        """The lazy inputs of the node this recipe needs from the workflow (`model`, `clip`, `vae`)."""
        if self.kind == "lora":
            return ["model", "clip"]
        wanted = {"model": "model", "text_encoder": "clip", "vae": "vae"}
        return [wanted[name] for name in COMPONENTS if self.components[name].mode == "engine"]


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _text(value, what):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string.")
    return value


def recipe_key(raw):
    cleaned = {name: value for name, value in raw.items() if name not in ("tag", "label")}
    return hashlib.sha256(json.dumps(cleaned, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _file_name(value, what):
    name = _text(value, what)
    if name.startswith(("/", "\\")) or ".." in name.replace("\\", "/").split("/"):
        raise ValueError(f"{what} must be a model file name inside its folder, got {name!r}.")
    return name


def _sources(raw):
    found = {}
    for letter, ref in (raw.get("sources") or {}).items():
        if not isinstance(ref, dict):
            raise ValueError(f"Source {letter} must be an object with folder and file.")
        sha = ref.get("sha256")
        found[letter] = SourceRef(letter, _text(ref.get("folder"), f"Source {letter} folder"), _file_name(ref.get("file"), f"Source {letter} file"), sha if isinstance(sha, str) and sha else None)
    return found


def _component(name, raw, sources, layout):
    if raw is None:
        raw = {"mode": "engine"}
    if not isinstance(raw, dict):
        raise ValueError(f"Component {name} must be an object.")
    mode = raw.get("mode")
    if mode not in MODES:
        raise ValueError(f"Component {name} has unknown mode {mode!r} (engine, keep, merge or graph).")
    if mode == "engine":
        if layout == "checkpoint":
            raise ValueError(f"Component {name}: a checkpoint-layout recipe has no engine pass-through.")
        return ComponentSpec(name)
    prefix = raw.get("prefix") or ""
    if not isinstance(prefix, str):
        raise ValueError(f"Component {name} prefix must be a string.")
    if layout == "checkpoint" and not prefix:
        raise ValueError(f"Component {name}: a checkpoint-layout recipe needs the component's key prefix.")
    if layout == "split":
        prefix = ""
    if mode == "keep":
        source = raw.get("source")
        if source not in sources:
            raise ValueError(f"Component {name} keeps unknown source {source!r}.")
        strip = (prefix,) if prefix else tuple(raw.get("strip") or ())
        return ComponentSpec(name, "keep", source=source, prefix=prefix, strip=strip, anchor=source)
    strip = tuple(raw.get("strip") or ())
    if not all(isinstance(item, str) for item in strip):
        raise ValueError(f"Component {name} strip must be a list of prefixes.")
    if layout == "checkpoint":
        strip = (prefix,)
    if mode == "graph":
        nodes = _graph_nodes(name, raw.get("nodes"), sources)
        output = raw.get("output")
        if output not in nodes:
            raise ValueError(f"Component {name}: the output {output!r} is not one of its operations ({', '.join(nodes)}).")
    else:
        nodes = {"n1": _op_node(f"Component {name}", "n1", raw, sources)}
        output = "n1"
    order = _evaluation_order(name, nodes, output)
    top = nodes[output]
    # the layout source: follow the anchors from the output down to a source letter
    anchor = top.anchor
    while anchor in nodes:
        anchor = nodes[anchor].anchor
    return ComponentSpec(
        name, "merge", method=top.method, base=top.base, inputs=tuple((item.ref, item.weight) for item in top.inputs), params=top.params,
        rules=top.rules, strip=strip, prefix=prefix, anchor=anchor, nodes=nodes, output=output, order=order,
    )


def _op_node(where, node_id, raw, refs):
    """One operation from its JSON; `refs` holds the ids an input or base may point at."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be an object.")
    method = raw.get("method")
    if method not in METHODS:
        raise ValueError(f"{where} has unknown merge method {method!r}.")
    spec = METHODS[method]
    inputs = []
    for item in raw.get("inputs") or ():
        if not isinstance(item, (list, tuple)) or len(item) not in (2, 3) or item[0] not in refs or not _number(item[1]):
            raise ValueError(f"{where} inputs must be [source, weight] or [source, weight, weight map] of known sources or operations, got {item!r}.")
        weights = None
        if len(item) == 3 and item[2] is not None:
            if not isinstance(item[2], dict):
                raise ValueError(f"{where}: the weight map of input {item[0]} must be an object with default and rules, got {item[2]!r}.")
            try:
                weights = Rules(item[2].get("rules"), item[2].get("default", 1.0))
            except ValueError as error:
                raise ValueError(f"{where}, input {item[0]}: {error}") from error
        inputs.append(OpInput(item[0], float(item[1]), weights))
    low, high = spec.inputs
    if not low <= len(inputs) <= high:
        raise ValueError(f"{spec.label} takes {low}..{high} inputs; {where} has {len(inputs)}.")
    base = raw.get("base")
    if spec.needs_base:
        if base not in refs:
            raise ValueError(f"{spec.label} needs a base source; {where} has {base!r}.")
    else:
        base = None
    # difference methods lead with their first input (A + alpha f(A, B, base)); consensus methods lead with the base
    anchor = base if spec.needs_base and spec.group != "difference" else inputs[0].ref
    try:
        rules = Rules(raw.get("rules"), raw.get("default", 1.0))
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
    return OpNode(node_id, method, base, tuple(inputs), validate_params(method, raw.get("params") or {}), rules, anchor)


def _graph_nodes(name, raw, sources):
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Component {name}: a graph needs a list of operations.")
    ids = []
    for item in raw:
        node_id = item.get("id") if isinstance(item, dict) else None
        if not isinstance(node_id, str) or not node_id:
            raise ValueError(f"Component {name}: every operation needs an id, got {item!r}.")
        if node_id in sources:
            raise ValueError(f"Component {name}: operation id {node_id} is also a source letter.")
        if node_id in ids:
            raise ValueError(f"Component {name}: operation id {node_id} is used twice.")
        ids.append(node_id)
    refs = set(sources) | set(ids)
    nodes = {}
    for item in raw:
        try:
            nodes[item["id"]] = _op_node(f"operation {item['id']} of component {name}", item["id"], item, refs)
        except ValueError as error:
            text = str(error)
            if "known sources" in text:
                text += f" (sources: {', '.join(sources) or 'none'}; operations: {', '.join(ids)})"
            raise ValueError(text) from error
    return nodes


def _evaluation_order(name, nodes, output):
    """The ids reachable from the output, every operation after the ones it reads; any cycle in the graph is refused."""
    state = {}
    order = []

    def visit(node_id, trail):
        if state.get(node_id) == "done":
            return
        if state.get(node_id) == "open":
            loop = trail[trail.index(node_id):] + [node_id]
            raise ValueError(f"Component {name}: the operations form a cycle ({' -> '.join(loop)}).")
        state[node_id] = "open"
        for ref in nodes[node_id].refs:
            if ref in nodes:
                visit(ref, trail + [node_id])
        state[node_id] = "done"
        order.append(node_id)

    for node_id in nodes:
        visit(node_id, [])
    reachable = set()

    def mark(node_id):
        if node_id not in reachable:
            reachable.add(node_id)
            for ref in nodes[node_id].refs:
                if ref in nodes:
                    mark(ref)

    mark(output)
    return tuple(node_id for node_id in order if node_id in reachable)


def _loras(raw):
    found = []
    for item in raw.get("loras") or ():
        if not isinstance(item, dict):
            raise ValueError("A LoRA entry must be an object.")
        strength, clip_strength = item.get("strength", 1.0), item.get("clip_strength", item.get("strength", 1.0))
        if not _number(strength) or not _number(clip_strength):
            raise ValueError("LoRA strengths must be numbers.")
        sha = item.get("sha256")
        found.append(LoraSpec(
            _text(item.get("folder", "loras"), "LoRA folder"), _file_name(item.get("file"), "LoRA file"), sha if isinstance(sha, str) and sha else None,
            float(strength), float(clip_strength), Rules(item.get("rules"), item.get("default", 1.0)),
        ))
    return found


def _lora_merge(raw):
    if not isinstance(raw, dict):
        raise ValueError("A LoRA merge recipe needs 'lora_merge'.")
    method = raw.get("method")
    if method not in LORA_METHODS:
        raise ValueError(f"Unknown LoRA merge method {method!r}.")
    params = raw.get("params") or {}
    if method == "concat":
        if params:
            raise ValueError("Concat takes no parameters.")
    else:
        params = validate_params("task_arithmetic" if method == "sum" else method, params)
    rank = raw.get("rank")
    if rank is not None and (not isinstance(rank, int) or isinstance(rank, bool) or rank < 1):
        raise ValueError("The LoRA rank must be a positive integer or null.")
    return LoraMergeSpec(method, params, rank, Rules(raw.get("rules"), raw.get("default", 1.0)))


def _preview(raw):
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("format") != "int8_tensorwise":
        raise ValueError("Preview must be null or {format: 'int8_tensorwise', ...}.")
    layers = raw.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("Preview needs a list of layer patterns.")
    for pattern in layers:
        try:
            re.compile(pattern)
        except (re.error, TypeError) as error:
            raise ValueError(f"Bad preview layer pattern {pattern!r}: {error}") from error
    group = raw.get("groupsize", 256)
    if not isinstance(group, int) or group < 4:
        raise ValueError("Preview groupsize must be an integer of at least 4.")
    return {"format": "int8_tensorwise", "convrot": bool(raw.get("convrot", True)), "groupsize": group, "layers": list(layers)}


def parse_recipe(text):
    """The recipe JSON text (or an already parsed object) -> Recipe. Bad input raises a readable ValueError."""
    if isinstance(text, dict):
        raw = text
    else:
        try:
            raw = json.loads(text)
        except (TypeError, ValueError) as error:
            raise ValueError(f"The merge recipe is not valid JSON: {error}") from error
    if not isinstance(raw, dict):
        raise ValueError("The merge recipe must be a JSON object.")
    if raw.get("v") != 1:
        raise ValueError(f"Unsupported merge recipe version {raw.get('v')!r}.")
    kind = raw.get("kind")
    if kind not in ("model", "lora"):
        raise ValueError(f"Unknown merge kind {kind!r} (model or lora).")
    layout = raw.get("layout", "split")
    if layout not in ("split", "checkpoint"):
        raise ValueError(f"Unknown layout {layout!r} (split or checkpoint).")
    dtype, device = raw.get("dtype", "bf16"), raw.get("device", "auto")
    if dtype not in DTYPES:
        raise ValueError(f"Unknown dtype {dtype!r} ({', '.join(DTYPES)}).")
    if device not in DEVICES:
        raise ValueError(f"Unknown device {device!r} ({', '.join(DEVICES)}).")
    seed = raw.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("The seed must be an integer.")
    sources = _sources(raw)
    components_raw = raw.get("components") or {}
    components = {name: _component(name, components_raw.get(name), sources, "split" if kind == "lora" else layout) for name in COMPONENTS}
    if kind == "model":
        if layout == "checkpoint" and any(components[name].mode == "engine" for name in COMPONENTS):
            raise ValueError("A checkpoint-layout recipe merges or keeps all three components.")
        if not any(components[name].mode != "engine" for name in COMPONENTS) and not raw.get("loras"):
            raise ValueError("The recipe merges nothing: every component passes through to the engine.")
    loras = _loras(raw)
    lora_merge = None
    if kind == "lora":
        if not loras:
            raise ValueError("A LoRA merge needs at least one LoRA.")
        lora_merge = _lora_merge(raw.get("lora_merge"))
    clip_type = raw.get("clip_type")
    if clip_type is not None and not isinstance(clip_type, str):
        raise ValueError("clip_type must be a string or null.")
    if kind == "model" and layout == "split" and components["text_encoder"].mode == "merge" and not clip_type:
        raise ValueError("Merging a text encoder needs clip_type (the ComfyUI CLIP type).")
    return Recipe(
        kind=kind, tag=str(raw.get("tag") or ""), label=str(raw.get("label") or ""), arch=str(raw.get("arch") or ""), layout=layout,
        dtype=dtype, device=device, seed=seed, clamp=bool(raw.get("clamp", False)), preview=_preview(raw.get("preview")),
        clip_type=clip_type, sources=sources, components=components, loras=loras, lora_merge=lora_merge, key=recipe_key(raw), raw=raw,
    )
