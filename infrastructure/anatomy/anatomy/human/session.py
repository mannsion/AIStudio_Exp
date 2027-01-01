"""The worker keeps one body per human across jobs, so an edit does not start over: a `Graph` and the last run's results by `humanId`.

At most `HELD` humans stay in memory (least recently used leaves first); their stage outputs also live on disk under
`<data root>/human/<humanId>/`, so a human that left memory reloads without rebuilding.
"""
from __future__ import annotations

import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from anatomy.human.graph import Graph, Stage, StageRecord

HELD = 2
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class Session:
    def __init__(self, human_id: str, graph: Graph):
        self.human_id = human_id
        self.graph = graph
        self.revision = 0
        self.dials: dict[str, Any] = {}
        self.seed = 0
        self.records: dict[str, StageRecord] = {}

    @property
    def outputs(self):
        return self.graph.outputs

    def mesh(self, layer: str) -> tuple[np.ndarray, np.ndarray] | None:
        """The last run's mesh of a layer: a stage output's `<layer>.vertices` and `<layer>.faces` arrays (the latest stage wins)."""
        found = None
        for out in self.graph.outputs.values():
            v, f = out.arrays.get(f"{layer}.vertices"), out.arrays.get(f"{layer}.faces")
            if v is not None and f is not None:
                found = (np.asarray(v, np.float64).reshape(-1, 3), np.asarray(f, np.int64).reshape(-1, 3))
        return found


class HumanStore:
    def __init__(self, held: int = HELD):
        self.held = held
        self._sessions: "OrderedDict[str, Session]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, human_id: str, data_root: Path, stages: list[Stage] | None = None) -> Session:
        """The session of a human; made (with `stages`, required then) when it is not held. Stages given for a held session that
        differ in ids replace its graph."""
        if not isinstance(human_id, str) or not _ID.match(human_id) or ".." in human_id:
            raise ValueError(f"{human_id!r} is not a human id (letters, digits, '.', '_' and '-').")
        with self._lock:
            s = self._sessions.get(human_id)
            if s is not None and stages is not None and [x.id for x in stages] != [x.id for x in s.graph.stages]:
                s = None
            if s is None:
                if stages is None:
                    raise ValueError(f"No build of {human_id!r} is held; run human_build first.")
                s = Session(human_id, Graph(stages, Path(data_root) / "human" / human_id))
            self._sessions[human_id] = s
            self._sessions.move_to_end(human_id)
            while len(self._sessions) > self.held:
                self._sessions.popitem(last=False)
            return s

    def peek(self, human_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(human_id)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


STORE = HumanStore()


def store(human_id: str, data_root: Path, stages: list[Stage] | None = None) -> Session:
    return STORE.get(human_id, data_root, stages)
