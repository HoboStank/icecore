"""The CUDA build must compute something on the card before it counts as ready, and a build that can't is replaced.

The start-script tests run the whole script of this system, offline: its pins point at tiny stand-in downloads made
here, whose programs only act (STUB_CHECK says how the card test ends). On Windows the stand-ins are compiled with the
C# compiler that comes with Windows. The last tests use the real icecore-probe, when it is built.
"""
import copy
import hashlib
import io
import os
import subprocess
import sys
import tarfile

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "helper"))
import sync_pins  # noqa: E402
from icecore import cardcheck, live, probe, shortcut  # noqa: E402

WINDOWS = sys.platform == "win32"
SYSTEM = "windows" if WINDOWS else "linux"
EXE = ".exe" if WINDOWS else ""
CSC = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Microsoft.NET", "Framework64", "v4.0.30319", "csc.exe")
REASON = "the NVIDIA driver is too old for the code this build has for this card"

STUB_CS = r"""
using System; using System.IO; using System.Diagnostics;
class Stub {
  static string Arg(string[] a, string n) { int i = Array.IndexOf(a, n); return i < 0 ? null : a[i + 1]; }
  static int Main(string[] a) {
    string me = Process.GetCurrentProcess().MainModule.FileName, dir = Path.GetDirectoryName(me);
    string name = Path.GetFileNameWithoutExtension(me).ToLower(), how = Environment.GetEnvironmentVariable("STUB_CHECK") ?? "pass";
    if (name == "uv" && Array.IndexOf(a, "icecore.shortcut") >= 0) {
      File.WriteAllText(Environment.GetEnvironmentVariable("STUB_COUNT") + ".shortcut", string.Join("\n", a)); return 0; }
    if (name == "uv") { if (Array.IndexOf(a, "icecore") >= 0) Console.WriteLine("HELPER STARTED"); return 0; }
    if (name == "llama-server") { Console.Write(File.ReadAllText(Path.Combine(dir, "devices.txt"))); return 0; }
    if (name == "nvidia-smi") { Console.WriteLine(Environment.GetEnvironmentVariable("STUB_SMI")); return 0; }
    if (name != "icecore-probe") return 0;
    if (a[0] == "help") { Console.WriteLine(how == "old" ? "{\"commands\": [\"trace\"]}" : "{\"commands\": [\"trace\", \"check\"]}"); return 0; }
    File.AppendAllText(Environment.GetEnvironmentVariable("STUB_COUNT"), "x");
    File.WriteAllText(Environment.GetEnvironmentVariable("STUB_COUNT") + ".cwd", Environment.CurrentDirectory);
    if (how == "crash") return -1073740791;
    if (how == "pass") { File.WriteAllText(Arg(a, "--out"), "{\"ok\": true}\n"); return 0; }
    if (how == "silent") return 0;
    File.WriteAllText(Arg(a, "--why"), (how == "memory" ? "the card's memory is full" : "REASON") + "\n");
    File.WriteAllText(Arg(a, "--out"), "{\"ok\": false}\n");
    return how == "memory" ? 3 : 1;
  }
}
""".replace("REASON", REASON)

STUB_SH = r"""#!/usr/bin/env bash
dir=$(dirname "$(readlink -f "$0")"); how=${STUB_CHECK:-pass}
case "$(basename "$0")" in
  uv) case " $* " in *" icecore.shortcut "*) printf '%s\n' "$@" >"$STUB_COUNT.shortcut" ;; *" icecore "*) echo "HELPER STARTED" ;; esac; exit 0 ;;
  llama-server) cat "$dir/devices.txt"; exit 0 ;;
  nvidia-smi) [ -z "$STUB_SMI" ] || printf '%s\n' "$STUB_SMI"; exit 0 ;;
  icecore-probe) ;;
  *) exit 0 ;;
esac
if [ "$1" = help ]; then
  if [ "$how" = old ]; then echo '{"commands": ["trace"]}'; else echo '{"commands": ["trace", "check"]}'; fi; exit 0
fi
printf x >>"$STUB_COUNT"
while [ $# -gt 0 ]; do case "$1" in --out) out=$2 ;; --why) why=$2 ;; esac; shift; done
case "$how" in
  crash) kill -SEGV $$ ;;
  hang) trap '' TERM; while :; do sleep 1; done ;;
  pass) echo '{"ok": true}' >"$out"; exit 0 ;;
  silent) exit 0 ;;
  memory) echo "the card's memory is full" >"$why"; exit 3 ;;
esac
echo "REASON" >"$why"; echo '{"ok": false}' >"$out"; exit 1
""".replace("REASON", REASON)


@pytest.fixture(scope="module")
def stub(tmp_path_factory):
    d = tmp_path_factory.mktemp("stub")
    if not WINDOWS:
        return STUB_SH.encode()
    if not os.path.isfile(CSC):
        pytest.skip("Windows' own C# compiler is not on this machine")
    (d / "stub.cs").write_text(STUB_CS, encoding="utf-8")
    subprocess.run([CSC, "/nologo", "/out:" + str(d / "stub.exe"), str(d / "stub.cs")], check=True, capture_output=True)
    return (d / "stub.exe").read_bytes()


class Install:
    """A pretend release, and one icecore folder the real start script works on."""

    def __init__(self, tmp, stub):
        self.tmp, self.stub = tmp, stub
        self.home, self.count = tmp / "home folder", tmp / "count.txt"
        self.llama = self.home / "llama"
        (tmp / "dl").mkdir()
        (tmp / "bin").mkdir()
        smi = tmp / "bin" / ("nvidia-smi" + EXE)
        smi.write_bytes(stub)
        smi.chmod(0o755)
        self.pins = copy.deepcopy(sync_pins.load_pins())
        llama = self.pins["llama.cpp"][SYSTEM]
        server = "llama-server" + EXE
        self.pin(self.pins["uv"][SYSTEM], {"uv" + EXE: stub})
        self.pin(llama["cuda"], {server: stub, "devices.txt": b"  CUDA0: A card (8192 MiB)\n"})
        self.pin(llama["cudart"], {"cudart.txt": b"runtime"})
        self.pin(llama["vulkan"], {server: stub, "devices.txt": b"  Vulkan0: A card (8192 MiB)\n"})
        self.pin(llama["cpu"], {server: stub, "devices.txt": b"  (none)\n"})
        self.version("1")

    def version(self, v):
        self.pin(self.pins["icecore"], {"helper/icecore/__main__.py": b"# " + v.encode()})
        self.pin(self.pins["icecore-probe"][SYSTEM], {"icecore-probe" + EXE: self.stub, "version.txt": v.encode()})

    def pin(self, a, files):
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w:gz") as tf:      # Windows' tar.exe reads it under any name
            for name, data in files.items():
                ti = tarfile.TarInfo("top/" + name)
                ti.size, ti.mode = len(data), 0o755
                tf.addfile(ti, io.BytesIO(data))
        path = self.tmp / "dl" / a["name"]
        path.write_bytes(raw.getvalue())
        a["url"], a["sha256"] = path.as_uri(), hashlib.sha256(raw.getvalue()).hexdigest()

    def start(self, check="pass", **env):
        name = sync_pins.SCRIPTS[SYSTEM]
        with open(os.path.join(ROOT, name), "rb") as fh:
            text = sync_pins.apply(fh.read().decode("utf-8"), self.pins, SYSTEM)
        script = self.tmp / name
        script.write_bytes(text.encode("utf-8"))
        e = {k: v for k, v in os.environ.items() if not k.startswith("ICECORE_")}
        e.update(ICECORE_HOME=str(self.home), ICECORE_NO_SHORTCUT="1", ICECORE_NO_PAUSE="1", ICECORE_NO_BROWSER="1",
                 STUB_CHECK=check, STUB_COUNT=str(self.count), PATH=str(self.tmp / "bin") + os.pathsep + e["PATH"])
        e.update(env)
        cmd = f'cmd /d /s /c ""{script}""' if WINDOWS else ["bash", str(script)]
        r = subprocess.run(cmd, env=e, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        out = (r.stdout + r.stderr).decode("utf-8", "replace")
        assert r.returncode == 0 and "HELPER STARTED" in out, out
        assert not list(self.home.glob("*.old")) and not list(self.home.glob("*.new")), "nothing half-done is left"
        return out

    def build(self):
        return (self.llama / "icecore-build.txt").read_text().split()[1]

    def passed(self):
        return (self.llama / cardcheck.PASSED).exists()

    def tests_run(self):
        return len(self.count.read_text()) if self.count.exists() else 0

    def make_1_0_0(self):
        """What the 1.0.0 scripts left behind: a CUDA build nobody tested, and no note of which version is there."""
        self.start()
        for f in (self.llama / cardcheck.PASSED, self.home / "app" / "icecore-pin.txt", self.home / "probe" / "icecore-pin.txt"):
            f.unlink()
        self.count.unlink()
        self.version("2")


@pytest.fixture
def ic(tmp_path, stub):
    return Install(tmp_path, stub)


def test_a_working_cuda_build_stays_and_is_tested_once(ic):
    out = ic.start()
    assert ic.build() == "cuda" and ic.passed() and "The CUDA build works on the card." in out, out
    out = ic.start("fail")                            # not asked again
    assert ic.build() == "cuda" and ic.tests_run() == 1 and "already set up" in out, out


@pytest.mark.parametrize("seconds,used", [("soon", "120"), ("0", "120"), ("5x", "120"), ("7", "7")])
def test_the_time_limit_must_be_a_number(ic, seconds, used):
    out = ic.start(ICECORE_CHECK_SECONDS=seconds)
    assert ic.build() == "cuda" and f"{used} at most" in out, out


@pytest.mark.parametrize("how,why", [("fail", REASON), ("crash", "the test crashed"), ("silent", "the test crashed")])
def test_a_cuda_build_that_cannot_compute_gives_way_to_vulkan(ic, how, why):
    out = ic.start(how)
    assert ic.build() == "vulkan" and not (ic.llama / "cudart.txt").exists(), out
    assert f"The CUDA build sees your card but can't compute on it ({why}), so trying the Vulkan build." in out, out
    assert "(cuda) is ready" not in out and "(vulkan) is ready" in out, out
    assert "egmentation" not in out and "icecore-linux.sh: line" not in out, "a crash is told in our words only"
    ic.start("fail")
    assert ic.build() == "vulkan" and ic.tests_run() == 1


def test_a_driver_too_old_for_the_build_says_which_driver_would_do(ic):
    smi = "| NVIDIA-SMI 595.104.02     Driver Version: 595.104.02     CUDA Version: 13.2     |"
    out = ic.start("fail", STUB_SMI=smi)
    assert ic.build() == "vulkan", out
    need = ic.pins["llama.cpp"][SYSTEM]["cuda"]["name"].split("-cuda-")[1].split("-")[0]
    assert f"Your NVIDIA driver goes up to CUDA 13.2, and this build is made with CUDA {need}." in out, out
    shows = "CUDA Version (or CUDA UMD Version)" if WINDOWS else "CUDA Version"
    assert f"nvidia-smi shows {shows} {need} or higher" in out, out
    out = ic.start("fail", STUB_SMI=smi, ICECORE_BACKEND="cuda")       # asked for CUDA: the same hint
    assert "Your NVIDIA driver goes up to CUDA 13.2" in out, out
    ic2 = ic.start("crash", STUB_SMI=smi, ICECORE_BACKEND="")          # another reason: no hint
    assert "Your NVIDIA driver goes up to" not in ic2, ic2


@pytest.mark.skipif(not WINDOWS, reason="the start file for Linux reads nvidia-smi in its own way")
def test_windows_reads_both_kinds_of_nvidia_smi_and_never_guesses(ic):
    def hint(smi):
        out = ic.start("fail", STUB_SMI=smi, ICECORE_BACKEND="cuda")   # asked for CUDA: each start tests again
        assert REASON in out, out
        return [line.strip() for line in out.splitlines() if "goes up to" in line or "nvidia-smi shows" in line]

    name = ic.pins["llama.cpp"][SYSTEM]["cuda"]["name"]
    need = name.split("-cuda-")[1].split("-")[0]
    major, minor = need.split(".")
    new = "| NVIDIA-SMI 610.88                 KMD Version: 610.88        CUDA UMD Version: %s     |"
    assert hint(new % "13.3")[0].startswith(f"Your NVIDIA driver goes up to CUDA 13.3, and this build is made with CUDA {need}.")
    assert hint(new % "9.10")[0].startswith("Your NVIDIA driver goes up to CUDA 9.10,"), "numbers, not text: 9 is below 13"
    for smi in (new % need, new % f"{major}.{int(minor) + 5}", new % f"{int(major) + 1}.0",     # new enough: not the reason
                new % "N/A", new % "13", new % "13.2x", new % "", "", "NVIDIA-SMI has failed & stopped",
                "CUDA version        : Deprecated, see \"CUDA UMD version\" instead"):
        assert hint(smi) == [], smi


@pytest.mark.skipif(WINDOWS, reason="on Windows only the probe's own watchdog can end a hung test (tested below)")
def test_a_probe_that_hangs_is_stopped_from_outside_too(ic):
    out = ic.start("hang", ICECORE_CHECK_SECONDS="1")
    assert ic.build() == "vulkan" and "it gave no answer within 1 seconds" in out, out


@pytest.mark.parametrize("how,why", [("memory", "the card's memory is full"), ("old", "this icecore-probe can't run the test")])
def test_a_test_that_cannot_tell_keeps_cuda_and_asks_again(ic, how, why):
    out = ic.start(how)
    assert ic.build() == "cuda" and not ic.passed(), out
    assert f"could not be tested on the card ({why})" in out, out
    ic.start()
    assert ic.build() == "cuda" and ic.passed()


def test_a_1_0_0_install_with_a_broken_cuda_build_recovers(ic):
    ic.make_1_0_0()
    out = ic.start("fail")
    assert ic.build() == "vulkan" and REASON in out, out
    assert (ic.home / "app" / "helper" / "icecore" / "__main__.py").read_text() == "# 2", "the helper is updated"
    assert (ic.home / "probe" / "version.txt").read_text() == "2", "the probe is updated: 1.0.0's can't test"
    out = ic.start("fail")
    assert "updating" not in out and ic.tests_run() == 1, out


def test_a_1_0_0_install_that_works_keeps_its_cuda_build(ic):
    ic.make_1_0_0()
    (ic.llama / "mine.txt").write_text("same folder")
    ic.start()
    assert ic.build() == "cuda" and ic.passed() and (ic.llama / "mine.txt").exists()


def test_offline_an_old_install_still_starts(ic):
    ic.make_1_0_0()
    for a in (ic.pins["llama.cpp"][SYSTEM]["vulkan"], ic.pins["icecore"], ic.pins["icecore-probe"][SYSTEM]):
        a["url"] += ".gone"
    out = ic.start("fail")
    assert ic.build() == "cuda" and (ic.llama / "cudart.txt").exists() and not ic.passed(), out
    assert "The cuda build is back in place, and icecore starts with it. The next start tries again." in out, out
    assert "The helper could not be updated" in out and "icecore-probe could not be updated" in out, out
    assert (ic.home / "app" / "helper" / "icecore" / "__main__.py").read_text() == "# 1"


def test_an_interrupted_switch_is_undone_first(ic):
    ic.start()
    ic.llama.rename(ic.home / "llama.old")
    ic.llama.mkdir()
    (ic.llama / "half.txt").write_text("half a download")
    ic.start()
    assert ic.build() == "cuda" and ic.passed() and not (ic.llama / "half.txt").exists()


def test_asking_for_cuda_keeps_it_but_says_the_test_failed(ic):
    out = ic.start("fail", ICECORE_BACKEND="cuda")
    assert ic.build() == "cuda" and not ic.passed(), out
    assert f"Warning: the CUDA build can't compute on your card ({REASON})" in out and "ICECORE_BACKEND=vulkan" in out, out
    ic.start("fail")                                  # no longer asked for: icecore chooses
    assert ic.build() == "vulkan"


def test_asking_for_another_build_switches_an_existing_install(ic):
    ic.start()
    out = ic.start(ICECORE_BACKEND="Vulkan")
    assert ic.build() == "vulkan" and "you asked for vulkan" in out, out
    ic.start(ICECORE_BACKEND="cpu")
    assert ic.build() == "cpu"
    out = ic.start(ICECORE_BACKEND="banana")
    assert ic.build() == "cpu" and "is not cuda, vulkan or cpu" in out, out


def test_asking_for_vulkan_without_a_card_downloads_once(ic):
    ic.pin(ic.pins["llama.cpp"][SYSTEM]["vulkan"], {"llama-server" + EXE: ic.stub, "devices.txt": b"  (none)\n"})
    ic.start(ICECORE_BACKEND="vulkan")
    assert ic.build() == "cpu"
    out = ic.start(ICECORE_BACKEND="vulkan")
    assert "already set up" in out and "Downloading" not in out, out


@pytest.mark.skipif(not WINDOWS, reason="only Windows looks for libraries in the current folder")
def test_the_card_test_does_not_run_in_the_users_folder(ic):
    """A stray llama.dll next to the downloaded script must not be loaded."""
    ic.start()
    assert os.path.samefile((ic.tmp / "count.txt.cwd").read_text(encoding="utf-8"), ic.llama)


def test_the_shortcut_command_really_makes_one(ic, monkeypatch):
    """1.0.0's Linux script passed a stray "n" here, so no shortcut was ever made."""
    ic.start(ICECORE_NO_SHORTCUT="")
    sent = (ic.tmp / "count.txt.shortcut").read_text(encoding="utf-8").splitlines()
    (ic.tmp / "desk").mkdir()
    monkeypatch.setenv("ICECORE_DESKTOP", str(ic.tmp / "desk"))
    monkeypatch.setenv("XDG_DATA_HOME", str(ic.tmp / "share"))
    monkeypatch.delenv("ICECORE_NO_SHORTCUT", raising=False)
    assert shortcut.main(sent[sent.index("icecore.shortcut") + 1:]) == 0
    assert (ic.tmp / "desk" / ("icecore.lnk" if WINDOWS else "icecore.desktop")).is_file()
    assert (ic.home / "data" / "shortcut.txt").is_file()


# ---------- what the pages say ----------

def _fake_probe(tmp_path, body):
    """A probe that is a Python program (run through a wrapper this system can start)."""
    (tmp_path / "fake.py").write_text(body, encoding="utf-8")
    return [sys.executable, str(tmp_path / "fake.py")]


def _run_fake(tmp_path, monkeypatch, body):
    cmd = _fake_probe(tmp_path, body)
    real = subprocess.run
    monkeypatch.setattr(probe, "find_probe", lambda home=None: "icecore-probe")
    monkeypatch.setattr(probe.subprocess, "run", lambda c, **k: real(cmd + c[1:], **k))
    (tmp_path / cardcheck.PASSED).write_text("passed")
    (tmp_path / cardcheck.BUILD).write_text("b1 cuda")
    with pytest.raises(probe.ProbeError) as e:
        probe.run(["trace"], llama_dir=str(tmp_path))
    return str(e.value)


def test_a_card_failure_is_said_plainly_with_the_way_out(tmp_path, monkeypatch):
    text = _run_fake(tmp_path, monkeypatch, "import json, sys\nout = sys.argv[sys.argv.index('--out') + 1]\n"
                     "open(out, 'w').write(json.dumps({'ok': False, 'crash': 'card', 'why': %r, 'error': 'x'}))\n"
                     "sys.exit(1)\n" % REASON)
    assert text.startswith("llama.cpp's CUDA build could not run on this card: " + REASON), text
    assert "Vulkan" in text and "ICECORE_BACKEND=vulkan" in text
    assert not (tmp_path / cardcheck.PASSED).exists(), "the next start must test the card again"


def test_a_crash_dump_is_never_called_not_json(tmp_path, monkeypatch):
    """What 1.0.0's probe did on Linux: a debugger's dump on stdout, the reason on stderr."""
    text = _run_fake(tmp_path, monkeypatch, "import sys\nprint('[New LWP 4242]\\n#0 0x00007f in wait4 ()')\n"
                     "sys.stderr.write('CUDA error: the provided PTX was compiled with an unsupported toolchain.')\n"
                     "sys.exit(134)\n")
    assert "CUDA build could not run on this card" in text and "JSON" not in text and "LWP" not in text


def test_another_crash_does_not_blame_the_card(tmp_path, monkeypatch):
    text = _run_fake(tmp_path, monkeypatch, "print('[New LWP 4242]')\nraise SystemExit(134)\n")
    assert "exit code 134" in text and "could not run on this card" not in text
    assert (tmp_path / cardcheck.PASSED).exists()


def test_live_says_the_same(tmp_path, monkeypatch):
    s = live.Session(str(tmp_path))
    fake = tmp_path / "fake.py"
    fake.write_text("import json\nprint(json.dumps({'event': 'error', 'fatal': True, 'crash': 'card', 'why': %r, "
                    "'error': 'x'}), flush=True)\nraise SystemExit(1)\n" % REASON, encoding="utf-8")
    real = subprocess.Popen
    monkeypatch.setattr(live.probe_mod, "find_probe", lambda home=None: "icecore-probe")
    monkeypatch.setattr(live.subprocess, "Popen", lambda c, **k: real([sys.executable, str(fake)], **k))
    with pytest.raises(live.LiveError) as e:
        s.on(str(tmp_path / "m.gguf"), str(tmp_path), args={})
    assert "CUDA build could not run on this card: " + REASON in str(e.value)
    assert s.state()["phase"] == "crashed" and REASON in s.state()["error"]


# ---------- the real probe ----------

PROBE = probe.find_probe()
CPU = os.environ.get("ICECORE_LLAMA_DIR") or os.path.join(ROOT, "local", "llama", "cpu")
real_probe = pytest.mark.skipif(PROBE is None or not os.path.isfile(os.path.join(CPU, probe.LIB_NAME)),
                                reason="icecore-probe or llama.cpp's libraries are not on this machine")


def _check(tmp_path, *args, lib=CPU, **env):
    why = tmp_path / "why.txt"
    e = dict(os.environ, PATH=lib + os.pathsep + os.environ["PATH"], LD_LIBRARY_PATH=lib, **env)
    r = subprocess.run([PROBE, "check", "--llama-dir", lib, "--why", str(why), *args], capture_output=True, env=e, timeout=60)
    return r.returncode, why.read_text().strip() if why.exists() else None, r.stdout.decode()


@real_probe
def test_real_probe_ends_every_way_the_scripts_expect(tmp_path):
    assert _check(tmp_path, ICECORE_TEST_CARD_CHECK="fail")[:2] == (1, "TEST: made to fail")
    assert _check(tmp_path, ICECORE_TEST_CARD_CHECK="memory")[0] == 3
    assert _check(tmp_path, "--seconds", "1", ICECORE_TEST_CARD_CHECK="hang")[:2] == (1, "it gave no answer within 1 seconds")
    (tmp_path / "why.txt").unlink()
    rc, why, out = _check(tmp_path, ICECORE_TEST_CARD_CHECK="crash")
    assert rc not in (0, 1, 3) and why is None and out == ""
    rc, why, out = _check(tmp_path, "--backend", "CUDA")       # the CPU build has no card to test
    assert rc == 3 and why == "the test found no card" and '"ok": false' in out


@real_probe
def test_real_probe_computes_on_the_card(tmp_path):
    lib = os.path.join(ROOT, "local", "llama", "cuda")
    if not os.environ.get("ICECORE_TEST_CARD") or not os.path.isfile(os.path.join(lib, probe.LIB_NAME)):
        pytest.skip("set ICECORE_TEST_CARD=1 on a machine with an NVIDIA card and the CUDA build in local/llama/cuda")
    rc, why, out = _check(tmp_path, "--backend", "CUDA", lib=lib)
    assert rc == 0 and why is None and '"ok": true' in out and "CUDA0" in out
