"""The release archives build the same bytes every time and hold what the start scripts expect."""
import os
import sys
import tarfile

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import make_release  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(ROOT, "web", "dist", "index.html")),
                                reason="pages not built (python tools/build.py)")


def test_app_archive_is_reproducible(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = make_release.build_app(str(tmp_path / "a"))
    b = make_release.build_app(str(tmp_path / "b"))
    assert make_release.sha256(a) == make_release.sha256(b)


def test_app_archive_has_the_helper_and_pages_under_one_folder(tmp_path):
    path = make_release.build_app(str(tmp_path))
    with tarfile.open(path) as tf:
        names = [m.name for m in tf.getmembers() if m.isfile()]
    assert all(n.startswith("icecore-app/") for n in names)
    for need in ("icecore-app/helper/icecore/__main__.py", "icecore-app/web/dist/index.html", "icecore-app/LICENSE",
                 "icecore-app/THIRD-PARTY-NOTICES.md", "icecore-app/pins.json"):
        assert need in names
    assert not [n for n in names if "__pycache__" in n or n.endswith(".pyc")]


def test_rehearsal_scripts_leave_the_real_scripts_alone(tmp_path):
    real = {n: open(os.path.join(ROOT, n), "rb").read() for n in ("icecore-windows.bat", "icecore-linux.sh")}
    built = {"app": make_release.build_app(str(tmp_path))}
    make_release.rehearsal_scripts(str(tmp_path), "http://127.0.0.1:1", built)
    text = open(tmp_path / "rehearse-icecore-windows.bat", encoding="utf-8").read()
    assert 'set "PIN_APP_URL=http://127.0.0.1:1/icecore-app.tar.gz"' in text
    assert f'set "PIN_APP_SHA={make_release.sha256(built["app"])}"' in text
    assert {n: open(os.path.join(ROOT, n), "rb").read() for n in real} == real


def test_versions_agree_and_dev_needs_a_flag(tmp_path):
    import make_release
    v = make_release.versions()
    assert len(set(v.values())) == 1, v
    if ".dev" in next(iter(v.values())):
        assert make_release.main([str(tmp_path / "out")]) == 2, "a dev version must not build a real release"
        assert not (tmp_path / "out").exists()


def test_third_party_notices_carry_llama_cpp_licence_for_the_pinned_build():
    """icecore-probe is compiled against llama.cpp's headers, so its licence ships with every archive."""
    import json
    with open(os.path.join(make_release.ROOT, "THIRD-PARTY-NOTICES.md"), encoding="utf-8") as fh:
        text = fh.read()
    with open(os.path.join(make_release.ROOT, "pins.json"), encoding="utf-8") as fh:
        build = json.load(fh)["llama.cpp"]["build"]
    assert f"llama.cpp release {build}" in text, "the notices name the pinned llama.cpp build"
    assert "Copyright (c) 2023-2026 The ggml authors" in text
    assert "The above copyright notice and this permission notice shall be included in all" in text
    with open(os.path.join(make_release.ROOT, ".github", "workflows", "probe.yml"), encoding="utf-8") as fh:
        assert "LICENSE THIRD-PARTY-NOTICES.md dist/" in fh.read(), "the CI probe archives carry both files"


def test_windows_probe_archive_carries_the_notices(tmp_path):
    import zipfile
    path = make_release.build_probe_windows(str(tmp_path))
    if path is None:
        pytest.skip("icecore-probe.exe is not built here")
    with zipfile.ZipFile(path) as zf:
        assert {"icecore-probe.exe", "LICENSE", "THIRD-PARTY-NOTICES.md"} <= set(zf.namelist())



def _fake_artifact(d, binary, data):
    """A probe-workflow artifact as `gh run download` unpacks it: the probe, the notices and SHA256SUMS."""
    import hashlib
    import shutil
    d.mkdir(parents=True)
    (d / binary).write_bytes(data)
    for n in ("LICENSE", "THIRD-PARTY-NOTICES.md"):
        shutil.copy(os.path.join(ROOT, n), d / n)
    (d / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n"
                                          for n in (binary, "LICENSE", "THIRD-PARTY-NOTICES.md")))


def _fake_ci(monkeypatch, run=None, diff=0, linux=b"\x7fELF linux probe"):
    """Stand-ins for gh and git: `run` is what `gh run view` says, `diff` the exit code of the probe-source diff."""
    import json
    import subprocess
    run = run or {"headSha": "a" * 40, "conclusion": "success", "workflowName": "probe"}
    calls = []

    def fake(cmd):
        calls.append(cmd)
        if cmd[:3] == ["gh", "run", "view"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(run), "")
        if cmd[:2] == ["git", "diff"]:
            return subprocess.CompletedProcess(cmd, diff, "", "bad object" if diff > 1 else "")
        if cmd[:3] == ["gh", "run", "download"]:
            import pathlib
            dest = pathlib.Path(cmd[cmd.index("-D") + 1])
            _fake_artifact(dest / make_release.CI_WINDOWS, "icecore-probe.exe", b"MZ windows probe")
            _fake_artifact(dest / make_release.CI_LINUX, "icecore-probe", b"\x7fELF linux probe")
            if linux != b"\x7fELF linux probe":
                (dest / make_release.CI_LINUX / "icecore-probe").write_bytes(linux)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise AssertionError(cmd)
    monkeypatch.setattr(make_release, "_run", fake)
    return calls


def test_ci_probes_are_packed_the_same_every_time(tmp_path, monkeypatch):
    import zipfile
    calls = _fake_ci(monkeypatch)
    sums = []
    for out in ("a", "b"):
        assert make_release.main([str(tmp_path / out), "--allow-dev", "--ci-run", "123"]) == 0
        sums.append((tmp_path / out / "SHA256SUMS").read_text())
    assert sums[0] == sums[1]
    assert "icecore-probe-linux-x64.tar.gz" in sums[0] and "icecore-probe-windows-x64.zip" in sums[0]
    assert ["git", "diff", "--quiet", "a" * 40, "--", *make_release.PROBE_SOURCE] in calls
    with tarfile.open(tmp_path / "a" / "icecore-probe-linux-x64.tar.gz") as tf:
        m = {x.name: x for x in tf.getmembers()}
        assert set(m) == {"icecore-probe", "LICENSE", "THIRD-PARTY-NOTICES.md"}
        assert m["icecore-probe"].mode == 0o755 and tf.extractfile(m["icecore-probe"]).read() == b"\x7fELF linux probe"
    with zipfile.ZipFile(tmp_path / "a" / "icecore-probe-windows-x64.zip") as zf:
        assert zf.read("icecore-probe.exe") == b"MZ windows probe"


@pytest.mark.parametrize("case, match", [
    ({"diff": 1}, "probe source differs"),                     # an older run: its files all check out, but it's stale
    ({"diff": 128}, "git fetch first"),                        # a commit this checkout doesn't have
    ({"run": {"headSha": "a" * 40, "conclusion": "failure", "workflowName": "probe"}}, "successful run"),
    ({"run": {"headSha": "a" * 40, "conclusion": "success", "workflowName": "ci"}}, "successful run"),
    ({"linux": b"\x7fELF something else"}, "SHA256SUMS says"),  # a file changed after the run
])
def test_ci_probes_refuse_a_run_that_isnt_this_checkouts(tmp_path, monkeypatch, case, match):
    _fake_ci(monkeypatch, **case)
    with pytest.raises(SystemExit, match=match):
        make_release.main([str(tmp_path / "out"), "--allow-dev", "--ci-run", "123"])
    assert not (tmp_path / "out" / "SHA256SUMS").exists(), "nothing is written when a check fails"
