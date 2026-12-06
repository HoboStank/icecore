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
                 "icecore-app/pins.json"):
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
