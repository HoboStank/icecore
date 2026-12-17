"""The start scripts: line endings, and the sha256 check that refuses a wrong download (M2-2).

The check-file tests run offline on every system (each runs its own script). With ICECORE_NET_TESTS=1 a first run
into an empty folder is also started with ICECORE_TEST_BAD_SHA=UV: the real uv download must be refused, deleted and
never unpacked, and the script must stop with an error that says what to try and where the log is.
"""
import hashlib
import os
import subprocess
import sys

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BAT = os.path.join(ROOT, "icecore-windows.bat")
SH = os.path.join(ROOT, "icecore-linux.sh")
WINDOWS = sys.platform == "win32"
NET = os.environ.get("ICECORE_NET_TESTS") == "1"


def run_script(args, env_extra=None, timeout=120):
    env = dict(os.environ)
    env.pop("ICECORE_SOURCE", None)
    env["ICECORE_NO_SHORTCUT"] = "1"  # never put a shortcut on the real desktop from a test
    env.update(env_extra or {})
    if WINDOWS:
        quoted = " ".join(f'"{a}"' for a in args)
        cmd = f'cmd /d /s /c ""{BAT}" {quoted}"'
    else:
        cmd = ["bash", SH] + list(args)
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")


def test_windows_script_has_crlf_line_endings():
    data = open(BAT, "rb").read()
    assert b"\r\n" in data
    assert data.count(b"\n") == data.count(b"\r\n"), "every line of the .bat must end in CRLF"


def test_linux_script_has_lf_line_endings():
    data = open(SH, "rb").read()
    assert b"\r" not in data
    assert data.startswith(b"#!/usr/bin/env bash\n")


@pytest.mark.skipif(WINDOWS, reason="bash syntax check runs on Linux")
def test_linux_script_parses():
    assert subprocess.run(["bash", "-n", SH]).returncode == 0


def test_scripts_use_no_powershell_and_no_admin():
    bat = open(BAT, encoding="utf-8").read().lower()
    assert "powershell" not in bat and "runas" not in bat
    sh = open(SH, encoding="utf-8").read().replace("sudo apt install curl", "")
    assert "sudo " not in sh.replace('root="sudo "', ""), "it may say what to type, never run it"


def _sample(tmp_path, name="sample file.bin"):
    p = tmp_path / name
    p.write_bytes(b"icecore sha256 test\n" * 1000)
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_check_file_accepts_the_right_sha256(tmp_path):
    p, sha = _sample(tmp_path)
    rc, out = run_script(["--check-file", str(p), sha])
    assert rc == 0, out
    assert "sha256 OK" in out
    assert p.exists(), "a good file is kept"


def test_check_file_accepts_upper_case_sha256(tmp_path):
    p, sha = _sample(tmp_path)
    rc, out = run_script(["--check-file", str(p), sha.upper()])
    assert rc == 0, out


def test_check_file_refuses_a_wrong_sha256_and_deletes_the_file(tmp_path):
    p, sha = _sample(tmp_path)
    wrong = ("0" if sha[0] != "0" else "1") + sha[1:]  # one digit off
    rc, out = run_script(["--check-file", str(p), wrong])
    assert rc == 1, out
    assert "REFUSED" in out and sha in out and wrong in out
    assert not p.exists(), "a file with a wrong sha256 must be deleted"


def test_check_file_refuses_an_empty_expected_value(tmp_path):
    p, _ = _sample(tmp_path)
    rc, out = run_script(["--check-file", str(p), "x"])
    assert rc == 1 and not p.exists(), out


@pytest.mark.skipif(not NET, reason="network test: set ICECORE_NET_TESTS=1")
def test_first_run_refuses_a_download_with_a_wrong_sha256(tmp_path):
    home = tmp_path / "home"
    rc, out = run_script(["--no-browser"], {"ICECORE_HOME": str(home), "ICECORE_TEST_BAD_SHA": "UV",
                                            "ICECORE_NO_PAUSE": "1", "ICECORE_NO_BROWSER": "1"}, timeout=600)
    print(out)
    assert rc != 0, "the script must stop"
    assert "TEST: expecting a wrong sha256" in out
    assert "REFUSED" in out and "The file was deleted" in out
    assert "What to try:" in out and "start.log" in out
    uv = home / "uv" / ("uv.exe" if WINDOWS else "uv")
    assert not uv.exists(), "nothing from a refused download may be unpacked"
    dl = home / "downloads"
    assert not dl.exists() or not [f for f in os.listdir(dl) if f.startswith("uv-")], "the refused file is deleted"
    log = (home / "logs" / "start.log").read_text(encoding="utf-8", errors="replace")
    assert "REFUSED" in log


@pytest.mark.skipif(not WINDOWS, reason="Windows start script")
def test_missing_cpp_runtime_stops_before_any_download(tmp_path):
    home = tmp_path / "home"
    rc, out = run_script(["--no-browser"], {"ICECORE_HOME": str(home), "ICECORE_TEST_NO_VCRUNTIME": "1",
                                            "ICECORE_NO_PAUSE": "1", "ICECORE_NO_BROWSER": "1"})
    assert rc == 1, out
    assert "Visual C++ runtime is missing" in out and "https://aka.ms/vc14/vc_redist.x64.exe" in out, out
    assert not (home / "uv").exists() and not (home / "llama").exists(), "nothing is downloaded first"
