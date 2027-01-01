"""The RAM cache of merged candidates: least recently used entries, a byte budget and a reserve the host must keep free.
A candidate that does not fit is returned to its caller without being kept (the next use merges it again from its recipe)."""

import gc
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

BUDGET_ENV = "AISTUDIO_MERGE_CACHE_MB"
RESERVE_ENV = "AISTUDIO_MERGE_RESERVE_MB"
DEFAULT_BUDGET_MB = 65536
DEFAULT_RESERVE_MB = 16384
REPORTS_KEPT = 256


def _megabytes(name, default):
    try:
        return max(0, int(float(os.environ.get(name, default)))) * 1024 * 1024
    except ValueError:
        return default * 1024 * 1024


def host_available():
    """Bytes of RAM the host can still give (ComfyUI's own figure when it is importable, which honours container limits)."""
    try:
        import comfy.system_memory

        return int(comfy.system_memory.virtual_memory_available())
    except Exception:
        import psutil

        return int(psutil.virtual_memory().available)


@dataclass
class Entry:
    key: str
    tag: str
    label: str
    kind: str
    arch: str
    bytes: int
    # the merged ComfyUI objects (None where the workflow's own loader supplies the component)
    model: object = None
    clip: object = None
    vae: object = None
    # kind lora: the merged LoRA patches
    lora: object = None
    preview: str = "full"
    components: list = field(default_factory=list)
    created: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    hits: int = 0


class MergeCache:
    def __init__(self):
        self.lock = threading.RLock()
        self.entries = OrderedDict()
        self.reports = OrderedDict()

    @property
    def budget(self):
        return _megabytes(BUDGET_ENV, DEFAULT_BUDGET_MB)

    @property
    def reserve(self):
        return _megabytes(RESERVE_ENV, DEFAULT_RESERVE_MB)

    def used(self):
        return sum(entry.bytes for entry in self.entries.values())

    def get(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
                entry.last_used = time.time()
                entry.hits += 1
            return entry

    def put(self, entry):
        """Keeps the entry when it fits (evicting the least recently used until it does); returns whether it was kept."""
        with self.lock:
            self.entries.pop(entry.key, None)
            available = host_available()
            freed = 0
            budget, reserve = self.budget, self.reserve
            # an entry that would not fit even with every other one gone evicts nothing
            if entry.bytes > budget or available + self.used() - entry.bytes < reserve:
                return False
            while self.entries and (self.used() + entry.bytes > budget or available + freed - entry.bytes < reserve):
                _, old = self.entries.popitem(last=False)
                freed += old.bytes
            if self.used() + entry.bytes > budget or available + freed - entry.bytes < reserve:
                gc.collect()
                return False
            self.entries[entry.key] = entry
        if freed:
            gc.collect()
        return True

    def drop(self, keys=None, tags=None, everything=False):
        """Removes entries by key, by tag or all; returns (count, bytes freed)."""
        count = freed = 0
        with self.lock:
            for key, entry in list(self.entries.items()):
                if everything or (keys and key in keys) or (tags and entry.tag in tags):
                    del self.entries[key]
                    count += 1
                    freed += entry.bytes
        if count:
            gc.collect()
        return count, freed

    def stats(self):
        with self.lock:
            return {
                "budget": self.budget,
                "reserve": self.reserve,
                "used": self.used(),
                "available": host_available(),
                "entries": [
                    {
                        "key": entry.key, "tag": entry.tag, "label": entry.label, "kind": entry.kind, "arch": entry.arch, "bytes": entry.bytes,
                        "created": entry.created, "last_used": entry.last_used, "hits": entry.hits, "preview": entry.preview, "components": list(entry.components),
                    }
                    for entry in self.entries.values()
                ],
            }

    def add_report(self, key, report):
        with self.lock:
            self.reports.pop(key, None)
            self.reports[key] = report
            while len(self.reports) > REPORTS_KEPT:
                self.reports.popitem(last=False)

    def report(self, key):
        with self.lock:
            return self.reports.get(key)


CACHE = MergeCache()
