"""tools/contributors.py: who gets added to CONTRIBUTORS.md, and how (offline)."""
import os
import subprocess
import sys
import textwrap

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import contributors as C  # noqa: E402

TABLE = """# Contributors

| Who | How they helped |
|---|---|
| [HoboStank](https://github.com/HoboStank) | started icecore |
| [RayJoeMan](https://github.com/RayJoeMan) | tested 1.0.0 |

Missing? Open an issue.
"""


def _i(n, login, title, pr=None, typ="User"):
    it = {"number": n, "title": title, "user": {"login": login, "type": typ}}
    if pr is not None:
        it["pull_request"] = {"merged_at": pr}
    return it


def test_who_is_added_and_how():
    items = [_i(1, "Forrhouse", "Tester: RTX8000 48GB\""), _i(2, "RayJoeMan", "Read NVML", pr="2026-12-06"),
             _i(3, "HoboStank", "Plan"), _i(4, "dependabot[bot]", "Bump", pr="x", typ="Bot"),
             _i(5, "someone", "Fix a word", pr=None and "") , _i(6, "Newbie", "Live | crashes <b>on</b> `start`"),
             _i(7, "Newbie", "second issue"), _i(8, "Helper", "Fix a typo", pr="2026-12-11")]
    items[4]["pull_request"] = {"merged_at": None}   # an unmerged pull request doesn't count
    rows = C.new_rows(items, "HoboStank", C.listed(TABLE))
    assert rows == [("Forrhouse", "tester: RTX8000 48GB (#1)"), ("Newbie", "reported #6: Live crashes b on /b start"),
                    ("Helper", "pull request #8: Fix a typo")]


def test_rows_go_at_the_end_of_the_table_and_nothing_else_changes():
    out = C.add(TABLE, [("Newbie", "reported #6: x")])
    assert out.replace("| [Newbie](https://github.com/Newbie) | reported #6: x |\n", "") == TABLE
    assert out.index("Newbie") > out.index("RayJoeMan") and out.index("Newbie") < out.index("Missing?")
    assert C.listed(out) == {"hobostank", "rayjoeman", "newbie"}


def test_the_real_file_lists_people_the_script_can_read():
    with open(os.path.join(ROOT, "CONTRIBUTORS.md"), encoding="utf-8") as fh:
        assert {"hobostank", "rayjoeman", "zwehn", "gymnast4777"} <= C.listed(fh.read())
    assert len(C.clean("x" * 200)) == 80


@pytest.mark.skipif(sys.platform == "win32", reason="the workflow's step is bash and runs on Linux")
def test_the_workflow_leaves_a_hand_edited_pull_request_alone():
    with open(os.path.join(ROOT, ".github", "workflows", "contributors.yml"), encoding="utf-8") as fh:
        step = textwrap.dedent(fh.read().split("start its tests", 1)[1].split("run: |\n", 1)[1])
    # stand-ins: CONTRIBUTORS.md has a new line, and `gh pr list` answers for the open pull request (AUTHORS' emails)
    fake = """
git() { case "$1" in diff) return 1;; push) echo PUSHED;; esac; }
gh() { case "$*" in *"--json commits"*) [ -z "$GH_DOWN" ] || return 1; printf '%s' "$AUTHORS";; esac; }
"""
    bot = "41898282+github-actions[bot]@users.noreply.github.com"

    def run(authors, down=""):
        r = subprocess.run(["bash", "-e", "-c", fake + step], capture_output=True, text=True,
                           env=dict(os.environ, AUTHORS=authors, GH_DOWN=down))
        return r.returncode == 0, "PUSHED" in r.stdout

    assert run("") == (True, True)                                    # no open pull request
    assert run(bot) == (True, True)                                   # only the workflow's own commit
    assert run(bot + "\nsomeone@example.com") == (True, False)        # a person added a commit: left as it is
    assert run(bot, down="1") == (False, False)                       # gh can't answer: nothing is overwritten
