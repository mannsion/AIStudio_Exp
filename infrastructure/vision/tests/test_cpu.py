from vision import cpu

INFO = """processor\t: 0
model name\t: AMD Ryzen 9 9950X3D 16-Core Processor
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu avx avx2 fma avx512f avx512bw avx512vl avx512_vnni avx512_bf16

processor\t: 1
physical id\t: 0
core id\t\t: 0

processor\t: 2
physical id\t: 0
core id\t\t: 1
"""


def test_parse_cpuinfo_and_flags():
    info = cpu.parse_cpuinfo(INFO)
    assert info["model"].startswith("AMD Ryzen 9")
    assert info["procs"] == {0: (0, 0), 1: (0, 0), 2: (0, 1)}
    f = cpu.cpu_flags(info["flags"])
    assert f == {"avx2": True, "fma": True, "avx512": True, "vnni": True, "bf16": True}


def test_incomplete_avx512_is_not_avx512():
    assert cpu.cpu_flags({"avx2", "fma", "avx512f"})["avx512"] is False


def test_cpu_list():
    assert cpu.parse_cpu_list("0-3,8\n") == {0, 1, 2, 3, 8}


def test_physical_cores_from_topology_and_fallbacks():
    topo = {0: (0, 0), 1: (0, 0), 2: (0, 1), 3: (0, 1)}
    assert cpu.physical_cores([0, 1, 2, 3], topo.get, {}) == 2
    assert cpu.physical_cores([0, 2], topo.get, {}) == 2
    assert cpu.physical_cores([0, 1], lambda c: None, {0: (0, 5), 1: (0, 5)}) == 1  # cpuinfo ids
    assert cpu.physical_cores([0, 1, 2, 3], lambda c: None, {}) == 2  # logical // 2


def test_cgroup_quota():
    assert cpu.parse_cpu_max("max 100000") is None
    assert cpu.parse_cpu_max("400000 100000\n") == 4.0
    assert cpu.parse_cfs("-1", "100000") is None
    assert cpu.parse_cfs("150000", "100000") == 1.5
    assert cpu.parse_cpu_max("garbage") is None


def test_threads():
    assert cpu.pick_threads(16, None, None) == 16
    assert cpu.pick_threads(16, 4.0, None) == 4
    assert cpu.pick_threads(2, 8.0, None) == 2
    assert cpu.pick_threads(16, 0.5, None) == 1
    assert cpu.pick_threads(16, 4.0, "6") == 6
    assert cpu.pick_threads(16, None, "abc") == 16


def test_detect_with_text_and_quota():
    d = cpu.detect(env={"VISION_THREADS": "3"}, cpuinfo_text=INFO, quota=None)
    assert d["threads"] == 3 and d["capable"] is True and d["flags"]["avx512"] is True
    assert cpu.detect(env={}, cpuinfo_text="flags: sse2\n", quota=2.0)["capable"] is False
