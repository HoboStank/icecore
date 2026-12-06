"""The desktop shortcut the start script makes once on the first run."""
import os
import subprocess
import sys

import pytest

from icecore import shortcut

WINDOWS = sys.platform == "win32"


def test_linux_launcher_runs_the_script_in_a_terminal(tmp_path):
    text = shortcut.desktop_entry("/home/a b/icecore/icecore-linux.sh", "/home/a b/icecore", "/x/icecore.png")
    assert text.startswith("[Desktop Entry]\n")
    assert 'Exec=bash "/home/a b/icecore/icecore-linux.sh"' in text
    assert "Terminal=true" in text and "Path=/home/a b/icecore" in text and "Icon=/x/icecore.png" in text


@pytest.mark.skipif(not WINDOWS, reason="Windows shortcut")
def test_windows_shortcut_opens_the_start_script(tmp_path):
    home = tmp_path / "hömé folder"  # a name outside plain ASCII
    home.mkdir()
    script = home / "icecore-windows.bat"
    script.write_text("@echo off\r\n", encoding="ascii")
    desk = tmp_path / "desk"
    desk.mkdir()
    icon = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "shell32.dll")
    written = shortcut.make(str(home), str(script), icon, str(desk))
    assert written == [str(desk / "icecore.lnk")]
    # read it back with Windows' own shell (the test may use PowerShell; the start scripts don't)
    ps = ("$s=(New-Object -ComObject WScript.Shell).CreateShortcut($env:LNK);"
          "[Console]::OutputEncoding=[Text.Encoding]::UTF8;$s.TargetPath;$s.WorkingDirectory;$s.IconLocation")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], env=dict(os.environ, LNK=written[0]),
                         capture_output=True, timeout=60).stdout.decode("utf-8").splitlines()
    assert out[0] == str(script)
    assert out[1] == str(home)
    assert out[2].lower() == icon.lower() + ",0"


def test_made_once_and_never_again(tmp_path, monkeypatch, capsys):
    home, desk = tmp_path / "home", tmp_path / "desk"
    home.mkdir()
    desk.mkdir()
    script = home / ("icecore-windows.bat" if WINDOWS else "icecore-linux.sh")
    script.write_text("x", encoding="ascii")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.delenv("ICECORE_NO_SHORTCUT", raising=False)
    args = ["--home", str(home), "--script", str(script), "--desktop", str(desk)]
    assert shortcut.main(args) == 0
    made = list(desk.iterdir())
    assert len(made) == 1 and (home / "data" / "shortcut.txt").is_file()
    made[0].unlink()  # the user deletes it
    assert shortcut.main(args) == 0
    assert list(desk.iterdir()) == [], "a deleted shortcut is not made again"


def test_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("ICECORE_NO_SHORTCUT", "1")
    desk = tmp_path / "desk"
    desk.mkdir()
    assert shortcut.main(["--home", str(tmp_path), "--script", str(tmp_path / "s"), "--desktop", str(desk)]) == 0
    assert list(desk.iterdir()) == []


@pytest.mark.skipif(not WINDOWS, reason="Windows shortcut")
def test_relative_folders_still_work(tmp_path, monkeypatch):
    """Windows' ShellLink refuses to save to a relative path, so make() turns every folder into a full path."""
    (tmp_path / "home").mkdir()
    (tmp_path / "desk").mkdir()
    (tmp_path / "home" / "icecore-windows.bat").write_text("x", encoding="ascii")
    monkeypatch.chdir(tmp_path)
    icon = os.path.join(os.path.dirname(shortcut.__file__), "icons", "icecore.ico")
    written = shortcut.make("home", os.path.join("home", "icecore-windows.bat"), icon, "desk")
    assert written == [str(tmp_path / "desk" / "icecore.lnk")] and os.path.isfile(written[0])
