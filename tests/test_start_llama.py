"""Linux: a llama.cpp build that can't start is not "no card" (#45).

Without libgomp1 every build exits 127 before it looks for a card. The whole start script runs here, offline, on the
stand-in downloads of test_card_check.py. Its llama-server acts like the real one on a PC that lacks STUB_NOLIB.
"""
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_card_check import STUB_SH, WINDOWS, Install  # noqa: E402

pytestmark = pytest.mark.skipif(WINDOWS, reason="the Linux start script")

SERVER = '  llama-server) cat "$dir/devices.txt"; exit 0 ;;\n'
STUB = STUB_SH.replace(SERVER, r"""  llama-server)
    [ -f "$dir/llama-server.broken" ] && { echo "no good" >&2; exit 1; }
    if [ -n "$STUB_NOLIB" ]; then
      echo "$0: error while loading shared libraries: $STUB_NOLIB: cannot open shared object file: No such file or directory" >&2
      exit 127
    fi
    if [ "$1" = --version ]; then echo "version: 1 (stand-in)" >&2; else cat "$dir/devices.txt"; fi; exit 0 ;;
""")
GOMP = "libgomp.so.1"
BLAME = ("found no card", "driver may be too old", "is ready")


@pytest.fixture
def ic(tmp_path):
    assert STUB != STUB_SH
    return Install(tmp_path, STUB.encode())


def old_blind_install(ic, build="cpu"):
    """What 1.3.0 left on a PC without libgomp1: the CPU build, no note, and the loader's error in the log."""
    ic.start(ICECORE_BACKEND=build)
    for name in ("icecore-started.txt", "icecore-unpacked.txt", "icecore-asked.txt"):
        (ic.llama / name).unlink(missing_ok=True)
    with open(ic.home / "logs" / "start.log", "a") as fh:
        fh.write(f"{ic.llama}/llama-server: error while loading shared libraries: {GOMP}: cannot open shared object file\n")


def test_a_missing_library_is_named_and_stops_before_another_build(ic):
    rc, out = ic.run(STUB_NOLIB=GOMP)
    assert rc == 1 and "HELPER STARTED" not in out, out
    assert "the library libgomp.so.1 is not installed on this Linux" in out, out
    assert not [b for b in BLAME if b in out], out
    assert out.count("Unpacking llama-") == 1 and "vulkan" not in out.lower(), out
    assert not (ic.llama / "icecore-build.txt").exists(), "a build that can't start is not set up"
    assert "error while loading shared libraries" in (ic.home / "logs" / "start.log").read_text()


def test_with_the_library_there_it_goes_on_without_a_second_download(ic):
    ic.run(STUB_NOLIB=GOMP)
    for a in ic.pins["llama.cpp"]["linux"].values():
        if isinstance(a, dict) and "url" in a:
            a["url"] += ".gone"
    out = ic.start()
    assert ic.build() == "cuda" and ic.passed() and "The cuda build was already downloaded." in out, out
    assert (ic.llama / "cudart.txt").exists()


@pytest.mark.parametrize("backend", ["cuda", "vulkan", "cpu"])
def test_every_build_is_started_once_before_it_is_ready(ic, backend):
    rc, out = ic.run(STUB_NOLIB=GOMP, ICECORE_BACKEND=backend)
    assert rc == 1 and GOMP in out and not [b for b in BLAME if b in out], out


def test_a_cpu_build_chosen_blind_by_an_older_script_is_chosen_again(ic):
    old_blind_install(ic)
    out = ic.start()
    assert "Now it can, so choosing again." in out and ic.build() == "cuda" and ic.passed(), out
    out = ic.start()
    assert "choosing again" not in out and "already set up" in out, out


def test_choosing_again_offline_keeps_the_old_build_and_tries_later(ic):
    old_blind_install(ic)
    cuda = ic.pins["llama.cpp"]["linux"]["cuda"]
    url, cuda["url"] = cuda["url"], cuda["url"] + ".gone"
    out = ic.start()
    assert ic.build() == "cpu" and "The cpu build is back in place" in out, out
    cuda["url"] = url
    ic.start()
    assert ic.build() == "cuda"


def test_a_healthy_older_install_stays_as_it_is(ic):
    ic.start(ICECORE_BACKEND="cpu")
    for name in ("icecore-started.txt", "icecore-unpacked.txt", "icecore-asked.txt"):
        (ic.llama / name).unlink(missing_ok=True)
    out = ic.start()
    assert ic.build() == "cpu" and "already set up" in out and "Downloading" not in out, out


def test_a_cpu_build_somebody_asked_for_stays(ic):
    old_blind_install(ic)
    (ic.llama / "icecore-asked.txt").write_text("cpu\n")
    out = ic.start()
    assert ic.build() == "cpu" and "choosing again" not in out, out


def test_a_library_that_goes_missing_later_stops_and_keeps_the_build(ic):
    ic.start()
    rc, out = ic.run(STUB_NOLIB=GOMP)
    assert rc == 1 and "libgomp.so.1 is not installed" in out and "already set up." not in out.split("Step 3")[1], out
    out = ic.start()
    assert ic.build() == "cuda" and ic.tests_run() == 1 and "Downloading" not in out, out


@pytest.mark.parametrize("damage", ["broken", "own library"])
def test_an_installed_build_that_does_not_start_is_set_up_again(ic, damage):
    ic.start()
    if damage == "broken":
        (ic.llama / "llama-server.broken").write_text("")
        out = ic.start()
        assert "does not start any more, so setting up llama.cpp again" in out and ic.build() == "cuda", out
    else:                                              # still missing after a fresh copy: say so, don't loop
        rc, out = ic.run(STUB_NOLIB="libllama.so.0")
        assert rc == 1 and "does not start any more" in out and "llama.cpp itself does not start on this PC" in out, out
        assert "is not installed on this Linux" not in out, "nothing to install: it is llama.cpp's own file"


# ---------- what to type ----------

ONLY = {"apt-get": "apt update && {s}apt install libgomp1", "zypper": "zypper install libgomp1",
        "dnf": "dnf install libgomp", "pacman": "pacman -S libgomp", None: None}


@pytest.mark.parametrize("tool", ONLY)
@pytest.mark.parametrize("uid", ["0", "1000"])
def test_the_line_to_type_fits_this_linux(ic, tool, uid):
    """A PATH with this system's commands, one package tool, and an id command that answers with UID."""
    farm = ic.tmp / "farm"
    farm.mkdir()
    for d in ("/usr/bin", "/bin"):
        for name in os.listdir(d):
            if name not in ("apt", "apt-get", "zypper", "dnf", "pacman", "id") and not (farm / name).is_symlink():
                (farm / name).symlink_to(os.path.join(d, name))
    for name, text in ((tool, "exit 99"), ("id", f"echo {uid}")):
        if name:
            (farm / name).write_text(f"#!{shutil.which('bash')}\n{text}\n")
            (farm / name).chmod(0o755)
    rc, out = ic.run(STUB_NOLIB=GOMP, PATH=f"{ic.tmp / 'bin'}{os.pathsep}{farm}")
    assert rc == 1, out
    lines = [line.strip() for line in out.splitlines()]
    s = "" if uid == "0" else "sudo "
    if tool:
        assert s + ONLY[tool].format(s=s) in lines, out
    else:
        assert "install the package of your Linux that has libgomp.so.1 in it" in out, out
    assert f"bash {ic.tmp / 'icecore-linux.sh'}" in lines, out


def test_another_missing_library_is_named_without_a_guess(ic):
    rc, out = ic.run(STUB_NOLIB="libssl.so.3")
    assert rc == 1 and "the library libssl.so.3 is not installed" in out, out
    assert "that has libssl.so.3 in it" in out and "libgomp" not in out, out
