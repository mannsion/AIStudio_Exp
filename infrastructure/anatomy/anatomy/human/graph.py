"""A Salsa-style, content-addressed stage graph (docs/peak-human.md section 7.1).

A `Stage` names the dials it reads (exact names, or prefixes ending in "."), the stages it needs and the function that makes its
`Output` (arrays, numbers, gates, diagnostics). A stage's key is the hash of the dials it reads, the seed, its own id and its deps'
output hashes; an output's hash is taken over its arrays quantized to `Output.quantum` (default 0.01, 10 micrometres for
millimetres), its numbers and its gates' verdicts, so an edit that does not move the output cuts off everything downstream. Outputs
are kept in memory by key (LRU bounded by bytes) and on disk under `<folder>/<stage>/<key>/` (`arrays.npz` and `record.json`).
`Graph.run` runs what is stale, in order, and reports each stage to `on_stage(stage_id, state, seconds, cached)`.
Deterministic; no GPU code here.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from anatomy.human.gates import Diagnostic, Gate, GateError

QUANTUM = 0.01
MEMORY_BYTES = 2 << 30
STATES = ("running", "done", "blocked", "failed")


@dataclass
class Output:
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    numbers: dict[str, float] = field(default_factory=dict)
    gates: list[Gate] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)
    quantum: float = QUANTUM

    @property
    def nbytes(self) -> int:
        return sum(int(np.asarray(a).nbytes) for a in self.arrays.values())

    def hash(self) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(repr(self.quantum).encode())
        for name in sorted(self.arrays):
            a = np.asarray(self.arrays[name])
            h.update(f"|a:{name}:{a.dtype.kind}:{a.shape}|".encode())
            if a.dtype.kind == "f":
                q = np.rint(np.clip(np.nan_to_num(a.astype(np.float64)) / self.quantum, -1e15, 1e15)).astype("<i8")
                h.update(q.tobytes())
            else:
                h.update(np.ascontiguousarray(a).tobytes())
        for name in sorted(self.numbers):
            h.update(f"|n:{name}:{float(self.numbers[name]):.6f}|".encode())
        for g in self.gates:
            h.update(f"|g:{g.id}:{int(g.passed)}|".encode())
        return h.hexdigest()


@dataclass
class Context:
    """What a stage's function sees. `dials` holds only what the stage reads; `deps` the outputs of its deps. `show`, `log`, `step`
    and `check` are the run's hooks (no-ops by default); `check()` raises when the run is cancelled."""
    dials: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    deps: dict[str, Output] = field(default_factory=dict)
    stage: str = ""
    show: Callable[..., None] = lambda layer, name, V_mm, F, replaces=None: None
    log: Callable[[str], None] = lambda text: None
    step: Callable[[str, float, float], None] = lambda name, done, total: None
    check: Callable[[], None] = lambda: None

    def dial(self, name: str, default: Any = None) -> Any:
        return self.dials.get(name, default)


@dataclass
class Stage:
    id: str
    label: str
    deps: tuple[str, ...]
    reads: tuple[str, ...]
    run: Callable[[Context], Output]
    code: str = ""  # a hash of the code it runs: changed code is a changed stage, never a stale cache


@dataclass
class StageRecord:
    stage: str
    label: str
    state: str
    seconds: float
    cached: bool
    key: str
    hash: str
    numbers: dict[str, float] = field(default_factory=dict)
    gates: list[Gate] = field(default_factory=list)
    diagnostics: list[Diagnostic] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {"stage": self.stage, "label": self.label, "state": self.state, "seconds": round(self.seconds, 4), "cached": self.cached,
                "key": self.key, "hash": self.hash, "numbers": {k: float(v) for k, v in self.numbers.items()},
                "gates": [g.to_json() for g in self.gates], "diagnostics": [d.to_json() for d in self.diagnostics]}


def reads_dial(reads: tuple[str, ...], name: str) -> bool:
    return any(name == r or (r.endswith(".") and name.startswith(r)) for r in reads)


def _json(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str)


class Graph:
    def __init__(self, stages: list[Stage], folder: Path | None = None, memory_bytes: int = MEMORY_BYTES):
        seen: set[str] = set()
        for s in stages:
            if s.id in seen:
                raise ValueError(f"Stage {s.id!r} is declared twice.")
            for d in s.deps:
                if d not in seen:
                    raise ValueError(f"Stage {s.id!r} needs {d!r}, which is not declared before it.")
            seen.add(s.id)
        self.stages = list(stages)
        self.by_id = {s.id: s for s in stages}
        self.folder = Path(folder) if folder is not None else None
        self.memory_bytes = memory_bytes
        self._memory: "OrderedDict[tuple[str, str], Output]" = OrderedDict()
        self._bytes = 0
        self.outputs: dict[str, Output] = {}  # the outputs of the latest run, by stage
        self.records: dict[str, StageRecord] = {}

    def needed(self, up_to: str | None) -> list[Stage]:
        if up_to is None:
            return list(self.stages)
        if up_to not in self.by_id:
            raise ValueError(f"There is no stage {up_to!r}; stages are {', '.join(self.by_id)}.")
        keep: set[str] = set()
        stack = [up_to]
        while stack:
            sid = stack.pop()
            if sid not in keep:
                keep.add(sid)
                stack.extend(self.by_id[sid].deps)
        return [s for s in self.stages if s.id in keep]

    def key(self, stage: Stage, dials: dict[str, Any], seed: int, dep_hashes: dict[str, str]) -> str:
        read = {k: v for k, v in dials.items() if reads_dial(stage.reads, k)}
        h = hashlib.blake2b(digest_size=16)
        h.update(_json([stage.id, stage.code, read, int(seed), {d: dep_hashes[d] for d in stage.deps}]).encode())
        return h.hexdigest()

    def run(self, dials: dict[str, Any], seed: int, up_to: str | None = None, context: Context | None = None,
            on_stage: Callable[[str, str, float, bool], None] | None = None, check: Callable[[], None] | None = None,
            stop_on_gate: bool = True) -> dict[str, StageRecord]:
        """Runs what is stale up to `up_to` (default all) in order and returns a record per stage that was reached. A failed gate
        stops the run after its stage (unless `stop_on_gate` is false). `check` (default: the context's) is called between stages."""
        base = context or Context()
        check = check or base.check
        report = on_stage or (lambda *_: None)
        self.outputs = {}
        self.records = {}
        hashes: dict[str, str] = {}
        for stage in self.needed(up_to):
            check()
            key = self.key(stage, dials, seed, hashes)
            out = self._get(stage.id, key)
            cached = out is not None
            started = time.monotonic()
            if out is None:
                report(stage.id, "running", 0.0, False)
                ctx = dataclasses.replace(base, dials={k: v for k, v in dials.items() if reads_dial(stage.reads, k)}, seed=int(seed),
                                          deps={d: self.outputs[d] for d in stage.deps}, stage=stage.id, check=check)
                try:
                    out = stage.run(ctx)
                except GateError as e:
                    out = Output(gates=[e.gate])
                    rec = StageRecord(stage.id, stage.label, "blocked", time.monotonic() - started, False, key, out.hash(), {}, [e.gate], [])
                    self.records[stage.id] = rec
                    self.outputs[stage.id] = out
                    report(stage.id, "blocked", rec.seconds, False)
                    break
                except BaseException:
                    report(stage.id, "failed", time.monotonic() - started, False)
                    raise
                self._put(stage.id, key, out)
            seconds = 0.0 if cached else time.monotonic() - started
            h = out.hash()
            hashes[stage.id] = h
            self.outputs[stage.id] = out
            blocked = any(not g.passed for g in out.gates)
            rec = StageRecord(stage.id, stage.label, "blocked" if blocked else "done", seconds, cached, key, h, dict(out.numbers),
                              list(out.gates), list(out.diagnostics))
            self.records[stage.id] = rec
            report(stage.id, rec.state, seconds, cached)
            if blocked and stop_on_gate:
                break
        return dict(self.records)

    def _get(self, stage: str, key: str) -> Output | None:
        hit = self._memory.get((stage, key))
        if hit is not None:
            self._memory.move_to_end((stage, key))
            return hit
        out = self._load(stage, key)
        if out is not None:
            self._remember(stage, key, out)
        return out

    def _put(self, stage: str, key: str, out: Output) -> None:
        self._remember(stage, key, out)
        self._save(stage, key, out)

    def _remember(self, stage: str, key: str, out: Output) -> None:
        old = self._memory.pop((stage, key), None)
        if old is not None:
            self._bytes -= old.nbytes
        self._memory[(stage, key)] = out
        self._bytes += out.nbytes
        while self._bytes > self.memory_bytes and len(self._memory) > 1:
            _, evicted = self._memory.popitem(last=False)
            self._bytes -= evicted.nbytes

    def _dir(self, stage: str, key: str) -> Path | None:
        return None if self.folder is None else self.folder / stage / key

    def _save(self, stage: str, key: str, out: Output) -> None:
        d = self._dir(stage, key)
        if d is None or any(not g.passed for g in out.gates):
            return
        try:
            tmp = d.parent / f".{key}.{os.getpid()}.tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir(parents=True)
            np.savez(tmp / "arrays.npz", **{k: np.asarray(v) for k, v in out.arrays.items()})
            record = {"numbers": {k: float(v) for k, v in out.numbers.items()}, "gates": [g.to_json() for g in out.gates],
                      "diagnostics": [x.to_json() for x in out.diagnostics], "quantum": out.quantum}
            (tmp / "record.json").write_text(json.dumps(record), encoding="utf-8")
            shutil.rmtree(d, ignore_errors=True)
            tmp.replace(d)
        except OSError:
            pass

    def _load(self, stage: str, key: str) -> Output | None:
        d = self._dir(stage, key)
        if d is None or not (d / "record.json").is_file():
            return None
        try:
            record = json.loads((d / "record.json").read_text(encoding="utf-8"))
            with np.load(d / "arrays.npz", allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
            return Output(arrays, {k: float(v) for k, v in record["numbers"].items()}, [Gate(**g) for g in record["gates"]],
                          [Diagnostic(**x) for x in record["diagnostics"]], float(record.get("quantum", QUANTUM)))
        except (OSError, ValueError, KeyError, TypeError):
            return None
