"""Microsoft's Visual C++ runtime check: a PC without it gets a clear message and a link, not an exit code.

Windows is faked (sys.platform and SystemRoot), so this runs on Linux too and never needs a PC without the runtime.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "helper"))
from icecore import machine, probe, runner, winrt  # noqa: E402


@pytest.fixture
def bare_windows(tmp_path, monkeypatch):
    """A Windows whose own folder has none of the runtime files."""
    root = tmp_path / "Windows"
    (root / "System32").mkdir(parents=True)
    monkeypatch.setattr(winrt.sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(root))
    return root / "System32"


def _put(folder, names):
    for n in names:
        (folder / n).write_bytes(b"")


def test_missing_lists_each_file_not_found(tmp_path, bare_windows):
    assert winrt.missing() == list(winrt.DLLS)
    _put(bare_windows, ["msvcp140.dll", "vcruntime140.dll"])
    assert winrt.missing() == ["vcruntime140_1.dll"]
    prog = tmp_path / "prog"
    prog.mkdir()
    _put(prog, ["vcruntime140_1.dll"])           # a copy next to the program counts too
    assert winrt.missing(str(prog), None) == []


def test_message_names_the_files_and_microsofts_link(bare_windows):
    with pytest.raises(RuntimeError) as e:
        winrt.check()
    text = str(e.value)
    assert "Visual C++ runtime" in text and winrt.URL in text and "vcruntime140_1.dll" in text


def test_explain_only_for_windows_dll_not_found(bare_windows):
    assert winrt.explain(1) is None
    assert winrt.URL in winrt.explain(0xC0000135)
    assert winrt.URL in winrt.explain(-1073741515)
    _put(bare_windows, winrt.DLLS)
    assert winrt.explain(0xC0000135) is None     # the files are there: some other DLL is missing


def test_not_windows_never_complains(monkeypatch):
    monkeypatch.setattr(winrt.sys, "platform", "linux")
    assert winrt.missing() == []
    winrt.check()


def test_probe_stops_before_starting(tmp_path, bare_windows, monkeypatch):
    exe = tmp_path / "icecore-probe.exe"
    exe.write_bytes(b"not a program")             # never run: the check comes first
    monkeypatch.setenv("ICECORE_PROBE", str(exe))
    with pytest.raises(probe.ProbeError) as e:
        probe.run(["version"], llama_dir=str(tmp_path))
    assert winrt.URL in str(e.value)


def test_llama_server_stops_before_starting(tmp_path, bare_windows):
    (tmp_path / runner.EXE).write_bytes(b"not a program")
    with pytest.raises(RuntimeError) as e:
        runner.start(str(tmp_path), str(tmp_path / "m.gguf"), [], str(tmp_path))
    assert winrt.URL in str(e.value)
    assert runner.status() == {"running": False}


def test_machine_page_says_why_no_card_is_listed(tmp_path, bare_windows, monkeypatch):
    monkeypatch.setattr(machine, "server_path", lambda d: str(tmp_path / "llama-server.exe"))
    gpus, note = machine.read_gpus(str(tmp_path))
    assert gpus == [] and winrt.URL in note["why"]
