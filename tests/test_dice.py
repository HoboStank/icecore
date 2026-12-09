"""Floor 7, the dice tray: icecore-probe's `dice` request, the helper's /api/live/dice, and the page's claims about the
code. The engine test skips when icecore-probe, llama.cpp's libraries or the small test model are not on this machine.
"""
import io
import json
import os
import re
import sys

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "helper"))

from icecore import live, probe  # noqa: E402

PAGE = os.path.join(ROOT, "web", "src", "floor_sampling.js")
EXE = probe.find_probe()
CPU = os.environ.get("ICECORE_LLAMA_DIR") or os.path.join(ROOT, "local", "llama", "cpu")
SMALL = os.environ.get("ICECORE_TEST_SMALL") or os.path.join(ROOT, "local", "models", "Qwen3-0.6B-Q8_0.gguf")


# ---- the page cites the code: every citation must still point at what the page says it does ----
def _sources():
    with open(PAGE, encoding="utf-8") as fh:
        src = fh.read()
    block = re.search(r"const DT_SRC = \{(.*?)\n\};", src, re.S).group(1)
    return dict(re.findall(r'(\w+): "([^"]+)"', block))


def _lines(path, spec):
    with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    a, _, b = spec.partition("-")
    return "\n".join(lines[int(a) - 1:int(b or a)])


@pytest.mark.parametrize("key, must", [
    ("liveAsk", '"/api/live/ask"'),                 # the dock asks with no temp ...
    ("helperTemp", 'if body.get("temp"):'),         # ... the helper passes one on only when it is sent ...
    ("probeTemp", "const double temp = jt ? jt->n : 0.0;"),   # ... the probe's default is 0 ...
    ("probeGreedy", "if (temp <= 0.0) llama_sampler_chain_add(smpl, llama_sampler_init_greedy());"),   # ... 0 is greedy
    ("probeChain", "llama_sampler_init_dist(seed)"),
    ("probeDice", "the dice tray"),
])
def test_the_page_cites_lines_that_say_what_it_claims(key, must):
    path, _, spec = _sources()[key].partition(":")
    assert must in _lines(path, spec), f"{key} ({path}:{spec}) no longer holds {must!r}: update DT_SRC in floor_sampling.js"


def test_live_today_sends_no_temperature():
    """The claim the whole floor starts from: the Live dock's ask carries no temp, so every Live answer is greedy."""
    path, _, spec = _sources()["liveAsk"].partition(":")
    line = _lines(path, spec)
    assert "temp" not in line and "think" in line


# ---- the helper, no engine ----
def test_dice_needs_live_on(tmp_path):
    s = live.Session(str(tmp_path))
    with pytest.raises(live.LiveError, match="Live is off"):
        s.dice({"prompt": "hi"})
    with pytest.raises(live.LiveError, match="needs messages or a prompt"):
        s.dice({})


class _FakeProc:
    def __init__(self):
        self.stdin = io.BytesIO()
        self.pid = 1

    def poll(self):
        return None

    def wait(self, timeout=None):
        return 0

    terminate = kill = lambda self: None
    returncode = 0


def _ready(tmp_path, probe_info):
    s = live.Session(str(tmp_path))
    s.phase, s.proc = "ready", _FakeProc()
    s.ready = {"probe": probe_info, "model": {}}
    s.model = {"path": "m.gguf", "file": "m.gguf"}
    import atexit
    atexit.unregister(s.off)       # nothing to stop: the engine here is a stand-in
    return s


def test_an_older_probe_is_named_not_sent_a_request_it_does_not_know(tmp_path):
    s = _ready(tmp_path, {"name": "icecore-probe", "version": "1.0.1", "llama_build": "b13019"})
    with pytest.raises(live.LiveError, match=r"icecore-probe \(1\.0\.1\) is older than the dice tray"):
        s.dice({"prompt": "hi"})
    assert s.proc.stdin.getvalue() == b"" and s.phase == "ready"


def test_ask_passes_the_dials_on_only_with_a_temperature(tmp_path):
    s = _ready(tmp_path, {"features": ["dice", "top_k_top_p"]})
    s.ask({"prompt": "hi", "top_k": 7, "top_p": 0.5})                          # no temp: greedy, the dials mean nothing
    first = json.loads(s.proc.stdin.getvalue().decode().splitlines()[0])
    assert "temp" not in first and "top_k" not in first and "top_p" not in first
    s.phase, s.cur = "ready", None
    s.ask({"prompt": "hi", "temp": 0.8, "top_k": 7, "top_p": 0.5, "seed": 9})
    second = json.loads(s.proc.stdin.getvalue().decode().splitlines()[1])
    assert (second["temp"], second["top_k"], second["top_p"], second["seed"]) == (0.8, 7, 0.5, 9)


# ---- the engine ----
def test_dice_is_the_chain_live_writes_with(tmp_path):
    """The dice tray runs llama.cpp's own samplers on the real scores, and its first roll is the word an answer with the
    same dials and seed really writes first (the same chain, the same seeded die)."""
    if EXE is None or not os.path.isfile(os.path.join(CPU, probe.LIB_NAME)):
        pytest.skip("icecore-probe or llama.cpp's libraries are not on this machine")
    if not os.path.isfile(SMALL):
        pytest.skip("missing " + SMALL)
    s = live.Session(str(tmp_path))
    try:
        st = s.on(SMALL, CPU, args={"-ngl": "0", "-c": "1024"})
        assert "dice" in st["engine"]["probe"]["features"]
        msgs = [{"role": "user", "content": "Name a colour."}]
        dials = {"top_k": 40, "top_p": 0.95, "temp": 1.5}
        # a seed whose first roll is not the top word, so the match below means something
        for seed in range(1, 400):
            r = s.dice(dict(dials, messages=msgs, seed=seed, rolls=1))
            d = r["dice"]
            if d["rolls"][0] != d["greedy"]["at"]:
                break
        else:
            pytest.fail("400 seeds all rolled the top word")
        C, sz = d["cands"], d["sizes"]
        assert d["chain"] == ["top-k", "top-p", "temp", "dist"]
        assert sz["vocab"] >= sz["top_k"] == 40 >= sz["top_p"] == sz["temp"] >= 1
        assert [c["kept_p"] for c in C] == sorted((c["kept_p"] for c in C), reverse=True)   # top-p keeps a head of the list
        assert abs(sum(c["p_final"] for c in C if c["p_final"] is not None) - 1) < 1e-4
        assert abs(sum(c["p_topk"] for c in C) - 1) < 1e-4
        assert C[d["greedy"]["at"]]["logit"] == max(c["logit"] for c in C)
        assert d["u"] is not None, d["u_check"]                    # the die's own number, reproduced and checked
        a = s.ask(dict(dials, messages=msgs, seed=seed, max=1))
        evs = [ev for _, ev in s.follow(a["answer"])]
        first = next(e for e in evs if e.get("phase") == "read-end")["chosen"]
        assert first["id"] == C[d["rolls"][0]]["id"]
        # temperature 0: the die has one slice, the top word, and it is the greedy sampler's word
        z = s.dice(dict(dials, messages=msgs, temp=0, seed=seed, rolls=20))["dice"]
        assert set(z["rolls"]) == {z["greedy"]["at"]} and [c["p_final"] for c in z["cands"]].count(1) == 1
    finally:
        s.off()
