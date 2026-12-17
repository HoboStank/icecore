"""#23: ICECORE_NO_MMAP=1 loads models without mapping their file, in every program icecore starts that loads one.

Mapping lets the system page the model in from the file as it is read. With a model near the size of RAM plus the card
(a 22 GB file on Windows, in #23) that paging can stall the load; reading the file into memory once does not. These
tests check that the switch reaches each program. tests/test_probe.py checks what the probe does with it."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "helper"))

from icecore import fit, live, probe, runner  # noqa: E402


@pytest.fixture
def probe_cmds(tmp_path, monkeypatch):
    """Every command line probe.run starts, without starting anything."""
    exe = tmp_path / probe.EXE_NAME
    exe.write_text("")
    monkeypatch.setenv("ICECORE_PROBE", str(exe))
    monkeypatch.setattr(probe.winrt, "check", lambda *a: None)
    seen = []

    def run(cmd, **k):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, b'{"ok": true}', b"")
    monkeypatch.setattr(probe.subprocess, "run", run)
    return seen


def calls(model):
    probe.trace(model, "one")
    probe.eval_run(model, {"text": "x"})
    probe.lora_run(model, {"prompt": "x"})
    probe.tokenize(model, "one")
    probe.weights(model, "blk.0.attn_q.weight", [0])


@pytest.mark.parametrize("value", [None, "0", ""])
def test_models_are_mapped_unless_asked(probe_cmds, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("ICECORE_NO_MMAP", raising=False)
    else:
        monkeypatch.setenv("ICECORE_NO_MMAP", value)
    calls("m.gguf")
    assert len(probe_cmds) == 5 and not any("--load-mode" in c for c in probe_cmds)


@pytest.mark.parametrize("value", ["1", "1 "])      # Windows: `set ICECORE_NO_MMAP=1 && ...` keeps the space
def test_no_mmap_reaches_every_probe_command_that_loads_weights(probe_cmds, monkeypatch, value):
    monkeypatch.setenv("ICECORE_NO_MMAP", value)
    calls("m.gguf")
    loads = {c[1]: c[c.index("--load-mode") + 1] if "--load-mode" in c else None for c in probe_cmds}
    # tokenize and weights read the file themselves and never load the model's weights: an older probe needn't know it
    assert loads == {"trace": "none", "eval": "none", "lora": "none", "tokenize": None, "weights": None}


def test_no_mmap_reaches_the_live_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("ICECORE_NO_MMAP", "1")
    monkeypatch.setattr(fit, "fit", lambda *a, **k: {"ok": True, "argv": ["-c", "4096", "-ngl", "5"], "notes": []})
    monkeypatch.setattr(live.probe_mod, "find_probe", lambda home=None: "icecore-probe")
    seen = []
    popen = subprocess.Popen

    def start(c, **k):
        seen.append(c)
        return popen([sys.executable, "-c", ""], **k)       # an engine that says nothing and stops
    monkeypatch.setattr(live.subprocess, "Popen", start)
    with pytest.raises(live.LiveError):
        live.Session(str(tmp_path / "home")).on(str(tmp_path / "m.gguf"), str(tmp_path))
    assert seen and seen[0][1] == "live" and seen[0][seen[0].index("--load-mode") + 1] == "none"


def test_no_mmap_reaches_llama_server(tmp_path, monkeypatch):
    monkeypatch.setenv("ICECORE_NO_MMAP", "1")
    (tmp_path / runner.EXE).write_text("")
    monkeypatch.setattr(runner.winrt, "check", lambda *a: None)
    monkeypatch.setattr(runner.winrt, "explain", lambda *a: None)
    seen = []
    popen = subprocess.Popen

    def start(c, **k):
        seen.append(c)
        return popen([sys.executable, "-c", ""], **{n: v for n, v in k.items() if n != "cwd"})
    monkeypatch.setattr(runner.subprocess, "Popen", start)
    with pytest.raises(RuntimeError, match="stopped while loading"):
        runner.start(str(tmp_path), str(tmp_path / "m.gguf"), ["-c", "4096"], str(tmp_path))
    runner.stop()
    assert seen[0][seen[0].index("--load-mode") + 1] == "none"


OLD_PROBE = '{"ok": false, "command": "", "error": "unknown option \'--load-mode\'"}'     # what icecore 1.3.0's probe answers


def test_an_older_probe_says_what_to_do(probe_cmds, monkeypatch):
    monkeypatch.setenv("ICECORE_NO_MMAP", "1")
    monkeypatch.setattr(probe.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, 1, OLD_PROBE.encode(), b""))
    with pytest.raises(probe.ProbeError, match="older than this icecore.*start it without ICECORE_NO_MMAP"):
        probe.trace("m.gguf", "one")


@pytest.mark.parametrize("log, says", [("", "older than this icecore.*start it without ICECORE_NO_MMAP"),
                                       ("llama.cpp's own reason", "stopped while loading the model: llama.cpp's own reason")])
def test_live_passes_on_why_the_probe_stopped(tmp_path, monkeypatch, log, says):
    """An older probe refuses the option before it logs anything: Live said only that the engine stopped."""
    monkeypatch.setenv("ICECORE_NO_MMAP", "1")
    monkeypatch.setattr(live.probe_mod, "find_probe", lambda home=None: "icecore-probe")
    monkeypatch.setattr(live.winrt, "check", lambda *a: None)
    popen = subprocess.Popen
    code = "import sys; sys.stderr.write(sys.argv[1]); sys.stderr.flush(); print(sys.argv[2]); sys.exit(1)"
    monkeypatch.setattr(live.subprocess, "Popen", lambda c, **k: popen([sys.executable, "-c", code, log, OLD_PROBE], **k))
    with pytest.raises(live.LiveError, match=says):
        live.Session(str(tmp_path / "home")).on(str(tmp_path / "m.gguf"), str(tmp_path), {"-ngl": "0"})
