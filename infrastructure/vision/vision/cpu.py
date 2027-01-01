"""What the CPU can do and how many threads the container may use. The parsers take file text so tests feed fixtures."""
import math
import os
from pathlib import Path

SYS_CPU = "/sys/devices/system/cpu"


def parse_cpuinfo(text: str) -> dict:
    """Model name, flag set and, per logical CPU, its (package, core) pair from /proc/cpuinfo text."""
    model, flags, procs = "", set(), {}
    cur = {}

    def flush():
        if "processor" in cur and "physical id" in cur and "core id" in cur:
            procs[cur["processor"]] = (cur["physical id"], cur["core id"])
        cur.clear()

    for line in text.splitlines():
        key, _, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if key == "processor":
            flush()
            cur["processor"] = int(val) if val.isdigit() else -1
        elif key in ("physical id", "core id") and val.isdigit():
            cur[key] = int(val)
        elif key in ("model name", "Model") and not model:
            model = val
        elif key in ("flags", "Features") and not flags:
            flags = set(val.split())
    flush()
    return {"model": model, "flags": flags, "procs": procs}


def cpu_flags(flags: set) -> dict:
    """The five flags the app shows. AVX-512 means the foundation, byte/word and vector-length parts together."""
    return {
        "avx2": "avx2" in flags,
        "fma": "fma" in flags,
        "avx512": {"avx512f", "avx512bw", "avx512vl"} <= flags,
        "vnni": "avx512_vnni" in flags,
        "bf16": "avx512_bf16" in flags,
    }


def parse_cpu_list(text: str) -> set:
    """'0-3,8' -> {0,1,2,3,8} (the kernel's cpu list format)."""
    out = set()
    for part in text.strip().split(","):
        if "-" in part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b) + 1))
        elif part.strip().isdigit():
            out.add(int(part))
    return out


def parse_cpu_max(text: str):
    """cgroup v2 `cpu.max` ('200000 100000' or 'max 100000') -> CPUs the group may use, or None for no limit."""
    parts = text.split()
    if len(parts) < 2 or parts[0] == "max":
        return None
    try:
        quota, period = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    return quota / period if quota > 0 and period > 0 else None


def parse_cfs(quota_text: str, period_text: str):
    """cgroup v1 `cpu.cfs_quota_us` and `cpu.cfs_period_us` -> CPUs, or None (-1 means no limit)."""
    try:
        quota, period = float(quota_text), float(period_text)
    except ValueError:
        return None
    return quota / period if quota > 0 and period > 0 else None


def physical_cores(cpus, topology, procs) -> int:
    """Distinct physical cores among the logical CPUs. `topology(cpu)` gives (package, core) from sysfs or None;
    `procs` is the cpuinfo fallback; when neither knows a CPU, half the logical count."""
    pairs = set()
    for cpu in cpus:
        pair = topology(cpu) or procs.get(cpu)
        if pair is None:
            return max(1, len(cpus) // 2)
        pairs.add(pair)
    return max(1, len(pairs))


def read_text(path: str):
    try:
        return Path(path).read_text()
    except OSError:
        return None


def read_topology(cpu: int, root: str = SYS_CPU):
    core = read_text(f"{root}/cpu{cpu}/topology/core_id")
    pkg = read_text(f"{root}/cpu{cpu}/topology/physical_package_id")
    try:
        return int(pkg), int(core)
    except (TypeError, ValueError):
        return None


def pick_threads(physical: int, quota, override) -> int:
    """VISION_THREADS wins; else the physical cores, held down to the container's CPU quota."""
    if override and str(override).strip().isdigit() and int(override) > 0:
        return int(override)
    limit = physical if quota is None else min(physical, max(1, math.floor(quota + 0.01)))
    return max(1, limit)


def detect(env=None, cpuinfo_text=None, quota=None) -> dict:
    """The `VisionCpu` of this machine (see contracts/api.ts)."""
    env = os.environ if env is None else env
    info = parse_cpuinfo(cpuinfo_text if cpuinfo_text is not None else (read_text("/proc/cpuinfo") or ""))
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = list(range(os.cpu_count() or 1))
    physical = physical_cores(cpus, read_topology, info["procs"])
    if quota is None:
        v2 = read_text("/sys/fs/cgroup/cpu.max")
        if v2 is not None:
            quota = parse_cpu_max(v2)
        else:
            q = read_text("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
            p = read_text("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
            quota = parse_cfs(q, p) if q and p else None
    flags = cpu_flags(info["flags"])
    return {
        "model": info["model"] or "Unknown CPU",
        "logical": len(cpus),
        "physical": physical,
        "threads": pick_threads(physical, quota, env.get("VISION_THREADS")),
        "flags": flags,
        "capable": flags["avx2"] and flags["fma"],
    }
