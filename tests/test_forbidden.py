import os
import subprocess
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import check_forbidden  # noqa: E402


def test_repo_is_clean():
    assert check_forbidden.main(["check_forbidden"]) == 0


def test_check_catches_each_word(tmp_path):
    for w in check_forbidden.WORDS:
        p = tmp_path / "x.txt"
        p.write_text("hello " + w.upper() + " world\n", encoding="utf-8")
        assert check_forbidden.scan(str(p)), w
