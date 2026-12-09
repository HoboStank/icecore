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


# ---- several cards with the same name (faked lists: no PC here has twins) ----
TWIN = "Quadro RTX 4000"


def nvml(*buses, name=TWIN):
    """NVML's cards in index order; a card's readings are its index, so a mix-up shows."""
    return [{"index": i, "name": name, "bus": machine.bus_key(b), "busy_pct": machine.measured(i, "test", "%"),
             "temp_c": machine.measured(40 + i, "test", "C"), "used_mib": machine.measured(100 + i, "test", "MiB")}
            for i, b in enumerate(buses)]


def read(monkeypatch, devs, cards, found):
    """read_gpus with these lists -> ({device id: NVML index}, how often the probe was asked)."""
    asked = []

    def devices(home=None, llama_dir=None, timeout=60):
        asked.append(llama_dir)
        if isinstance(found, Exception):
            raise found
        return [{"name": k, "bus_id": v} for k, v in found.items()]
    listed = [{"id": i, "name": n, "total_mib": 8192, "free_mib": 8000} for i, n in devs]
    monkeypatch.setattr(machine, "list_devices", lambda d: (listed, "test", ""))
    monkeypatch.setattr(machine, "read_nvml", lambda: cards)
    monkeypatch.setattr(machine.probe, "devices", devices)
    gpus, _ = machine.read_gpus("llama")
    for g in gpus:
        if "nvml_index" in g:          # all three readings come from the one matched card
            i = g["nvml_index"]
            assert (g["busy_pct"]["value"], g["temp_c"]["value"], g["used_mib"]["value"]) == (i, 40 + i, 100 + i)
        else:
            assert g["busy_pct"]["kind"] == g["temp_c"]["kind"] == g["used_mib"]["kind"] == "not-available"
    return {g["id"]: (g.get("nvml_index"), g.get("nvml_matched_by")) for g in gpus}, len(asked)


A, B, C = "00000000:04:00.0", "00000000:05:00.0", "00000000:84:00.0"     # as NVML writes them
a, b, c = "0000:04:00.0", "0000:05:00.0", "0000:84:00.0"                 # as llama.cpp does


def test_bus_key():
    assert machine.bus_key(A) == machine.bus_key(a) == (0, 4, 0)
    assert machine.bus_key("0001:C1:1f.0") == (1, 0xC1, 0x1F)
    assert machine.bus_key("0000:04:00.0-v1") == (0, 4, 0)               # llama.cpp's mark for a card listed twice
    assert [machine.bus_key(x) for x in (None, "", "GPU-1234")] == [None] * 3


def test_twin_cards_get_their_own_readings(monkeypatch):
    three = [("CUDA0", TWIN), ("CUDA1", TWIN), ("CUDA2", TWIN)]
    got, asked = read(monkeypatch, three, nvml(A, B, C), {"CUDA0": c, "CUDA1": a, "CUDA2": b, "CPU": None})
    assert got == {"CUDA0": (2, "bus id"), "CUDA1": (0, "bus id"), "CUDA2": (1, "bus id")} and asked == 1
    # icecore sees one card (CUDA_VISIBLE_DEVICES=2), NVML always sees all three
    got, _ = read(monkeypatch, three[:1], nvml(A, B, C), {"CUDA0": c})
    assert got == {"CUDA0": (2, "bus id")}


def test_twin_cards_without_a_bus_id_are_matched_as_before(monkeypatch):
    two = [("Vulkan0", TWIN), ("Vulkan1", TWIN)]
    in_order = {"Vulkan0": (0, "name"), "Vulkan1": (1, "name")}
    for found in ({"Vulkan0": None, "Vulkan1": None}, {}, machine.probe.ProbeError("unknown command 'devices'"), OSError("gone")):
        assert read(monkeypatch, two, nvml(A, B), found)[0] == in_order
    assert read(monkeypatch, two, nvml(None, None), {"Vulkan0": b, "Vulkan1": a})[0] == in_order    # NVML has none
    # one twin has an id: it gets its own card, the other gets the one that is left
    assert read(monkeypatch, two, nvml(A, B), {"Vulkan0": None, "Vulkan1": a})[0] == {"Vulkan0": (1, "name"), "Vulkan1": (0, "bus id")}
    # an id that NVML doesn't have: no reading is better than another card's
    assert read(monkeypatch, two[:1], nvml(A, B), {"Vulkan0": c})[0] == {"Vulkan0": (None, None)}


def test_one_card_is_matched_by_name_and_nothing_extra_runs(monkeypatch):
    devs = [("CUDA0", "NVIDIA GeForce RTX 5090")]
    got, asked = read(monkeypatch, devs, nvml(A, name="NVIDIA GeForce RTX 5090"), AssertionError("must not be asked"))
    assert got == {"CUDA0": (0, "name")} and asked == 0
    devs.append(("Vulkan1", "AMD Radeon(TM) Graphics"))
    got, asked = read(monkeypatch, devs, nvml(A, name="NVIDIA GeForce RTX 5090"), AssertionError("must not be asked"))
    assert got == {"CUDA0": (0, "name"), "Vulkan1": (None, None)} and asked == 0
