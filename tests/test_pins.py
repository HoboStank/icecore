"""pins.json: every pinned download is well formed, and the start scripts carry exactly the same values.

With ICECORE_NET_TESTS=1 the sha256 values are also compared with GitHub's own release asset digests (M2-2).
"""
import json
import os
import re
import subprocess
import sys
import urllib.request

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import sync_pins  # noqa: E402

PINS = sync_pins.load_pins()
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def all_assets():
    """(label, repo, tag, asset) for every pinned file that has a url."""
    out = []
    for system in ("windows", "linux"):
        out.append((f"uv/{system}", "astral-sh/uv", PINS["uv"]["version"], PINS["uv"][system]))
        for kind, a in PINS["llama.cpp"][system].items():
            out.append((f"llama.cpp/{system}/{kind}", "ggml-org/llama.cpp", PINS["llama.cpp"]["build"], a))
    return out


def test_llama_build_is_the_pinned_one():
    assert PINS["llama.cpp"]["build"] == "b13019"
    assert set(PINS["llama.cpp"]["windows"]) == {"cuda", "cudart", "vulkan", "cpu"}
    assert set(PINS["llama.cpp"]["linux"]) == {"cuda", "cudart", "vulkan", "cpu"}


@pytest.mark.parametrize("label,repo,tag,a", all_assets(), ids=[x[0] for x in all_assets()])
def test_asset_is_well_formed(label, repo, tag, a):
    assert HEX64.match(a["sha256"]), f"{label}: sha256 must be 64 lower-case hex digits"
    assert a["url"] == f"https://github.com/{repo}/releases/download/{tag}/{a['name']}", label
    assert a["size"] > 0


def test_unreleased_parts_are_placeholders_until_release():
    app = PINS["icecore"]
    assert app["name"].endswith(".tar.gz")
    for a in (app, PINS["icecore-probe"]["windows"], PINS["icecore-probe"]["linux"]):
        assert (a["url"] is None) == (a["sha256"] is None), "url and sha256 are filled together"
        if a["sha256"] is not None:
            assert HEX64.match(a["sha256"])


def test_scripts_carry_the_same_pins():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "sync_pins.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_sync_renders_every_value():
    for system in ("windows", "linux"):
        block = "\n".join(sync_pins.render(PINS, system))
        for _, a in [(x[0], x[3]) for x in all_assets() if f"/{system}" in x[0]]:
            assert a["sha256"] in block and a["url"] in block


def _release_digests(repo, tag):
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/tags/{tag}",
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "icecore-tests"})
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as r:
        rel = json.load(r)
    return {a["name"]: a.get("digest") for a in rel["assets"]}


@pytest.mark.skipif(os.environ.get("ICECORE_NET_TESTS") != "1", reason="network test: set ICECORE_NET_TESTS=1")
def test_pins_match_githubs_published_digests():
    cache = {}
    for label, repo, tag, a in all_assets():
        if (repo, tag) not in cache:
            cache[(repo, tag)] = _release_digests(repo, tag)
        assert cache[(repo, tag)].get(a["name"]) == "sha256:" + a["sha256"], label
