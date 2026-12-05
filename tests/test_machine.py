"""Machine read: every value carries its kind; RAM and card memory agree with the OS's own tools (within 1%)."""
import os
import shutil
import subprocess
import sys

import pytest

from icecore import machine

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))


def _llama_dir():
    for d in (os.environ.get("ICECORE_LLAMA_DIR"), os.path.join(ROOT, "local", "llama", "cuda"),
              os.path.join(ROOT, "local", "llama", "vulkan"), os.path.join(ROOT, "local", "llama", "cpu")):
        if d and machine.server_path(d):
            return d
    return None


def _leaves(d, path=""):
    if isinstance(d, dict) and "kind" in d:
        yield path, d
    elif isinstance(d, dict):
        for k, v in d.items():
            yield from _leaves(v, f"{path}.{k}")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _leaves(v, f"{path}[{i}]")


def test_parse_list_devices():
    text = ("ggml_cuda_init: found 1 CUDA devices:\nAvailable devices:\n"
            "  CUDA0: NVIDIA GeForce RTX 5090 (32606 MiB, 30991 MiB free)\n"
            "  Vulkan1: AMD Radeon(TM) Graphics (48756 MiB, 46319 MiB free)\n")
    devs = machine.parse_list_devices(text)
    assert devs == [{"id": "CUDA0", "name": "NVIDIA GeForce RTX 5090", "total_mib": 32606, "free_mib": 30991},
                    {"id": "Vulkan1", "name": "AMD Radeon(TM) Graphics", "total_mib": 48756, "free_mib": 46319}]
    assert machine.parse_list_devices("Available devices:\n  (none)\n") == []


def test_every_value_has_its_kind():
    m = machine.read_machine(_llama_dir())
    leaves = list(_leaves({k: v for k, v in m.items() if k != "when"}))
    assert len(leaves) >= 8
    for path, v in leaves:
        assert v["kind"] in ("measured", "not-available"), path
        if v["kind"] == "measured":
            assert v["how"] and v["value"] is not None, path
        else:
            assert v["value"] is None and v["why"], path
    for g in m["gpus"]:
        for k in ("name", "total_mib", "free_mib", "busy_pct", "temp_c", "used_mib"):
            assert k in g


def test_no_llama_means_not_available(tmp_path):
    gpus, note = machine.read_gpus(str(tmp_path))
    assert gpus == [] and note["kind"] == "not-available" and note["value"] is None


def test_ram_matches_os():
    m = machine.read_ram()["total_bytes"]["value"]
    if sys.platform == "win32":
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                           capture_output=True, text=True, timeout=120)
        ref = int(r.stdout.strip())
    elif sys.platform.startswith("linux"):
        r = subprocess.run(["free", "-b"], capture_output=True, text=True, timeout=30)
        ref = int(r.stdout.splitlines()[1].split()[1])
    else:
        pytest.skip("no reference tool on this OS")
    assert abs(m - ref) / ref <= 0.01, (m, ref)


def test_card_memory_matches_nvidia_smi():
    if not shutil.which("nvidia-smi"):
        pytest.skip("no nvidia-smi")
    d = _llama_dir()
    if not d:
        pytest.skip("no llama.cpp build in local/llama")
    gpus, _ = machine.read_gpus(d)
    nv = [g for g in gpus if "nvidia" in g["name"]["value"].lower()]
    if not nv:
        pytest.skip("this llama.cpp build lists no NVIDIA card")
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=60)
    ref = [int(x) for x in r.stdout.split()]
    for g in nv:
        got = g["total_mib"]["value"]
        assert any(abs(got - x) / x <= 0.01 for x in ref), (got, ref)


def test_gpu_live_shape():
    cards = machine.gpu_live()
    for c in cards:
        assert set(c) == {"name", "used_mib", "total_mib", "busy_pct", "temp_c"}
        for v in c.values():
            assert v["kind"] in ("measured", "not-available")
