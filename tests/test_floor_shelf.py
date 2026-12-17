"""Floor 2's shelf (helper/icecore/shelf.py, the shelf in web/src/floor_placement.js): icecore-engine's expert cache,
watched while it writes.

The engine itself needs an NVIDIA card for the lookup on the card, so these tests use a stand-in llama-server that
answers like icecore-engine's (GET /moe-cache, schema moe_cache_state/1, tools/server/README.md there). The stand-in's
shelf is the real shape the engine sent on a run on llama.cpp's RPC stand-in card (CPU lookup, ClassLRU), plus a
lookup-on-the-card group in the shape state_json writes for it."""
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "helper"))

from icecore import runner, shelf  # noqa: E402

JS = os.path.join(ROOT, "web", "src", "floor_placement.js")


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


# two groups: the card's own lookup (each layer its own 4 slots) and the CPU lookup's shared ClassLRU shelf
STATE = {
    "schema": "moe_cache_state/1", "lookup": "mixed", "n_expert_used": 2, "half_life": 128, "n_class": 8,
    "totals": {"small": {"hits": 30, "misses": 10, "cpu": 0, "bytes": 491520}, "large": {"hits": 0, "misses": 0, "cpu": 0, "bytes": 0},
               "gpu": {"hits": 50, "misses": 14}, "copied": {"experts": 0, "bytes": 0}},
    "groups": [
        {"id": 0, "device": "CUDA0", "lookup": "GPU", "rule": "lru", "n_expert": 16, "n_slots": 8, "slots_per_layer": 4,
         "expert_bytes": 49152, "age_unit": "lookups of the layer", "layers": [0, 1],
         "slots": [[0, 3, 0, -1, -1], [0, 9, 5, -1, -1], [0, 1, 2, -1, -1], [0, 7, 5, -1, -1],
                   [1, 2, 1, -1, -1], None, [1, 4, 9, -1, -1], [1, 5, 0, -1, -1]]},
        {"id": 1, "device": "CUDA0", "lookup": "CPU", "rule": "classlru", "n_expert": 16, "n_slots": 4, "slots_per_layer": 2,
         "expert_bytes": 49152, "age_unit": "tokens of the layer", "layers": [2, 3],
         "slots": [[2, 7, 8, 1, 2.1], [3, 1, 6, 0, 1.2], [2, 12, 2, 3, 8.4], [3, 7, 9, 3, 9.0]]},
    ],
    "layers": [{"il": 0, "group": 0, "hits": 30, "misses": 6, "cpu": 0, "prompt_hits": 0, "prompt_misses": 0},
               {"il": 1, "group": 0, "hits": 20, "misses": 8, "cpu": 0, "prompt_hits": 0, "prompt_misses": 0},
               {"il": 2, "group": 1, "hits": 16, "misses": 5, "cpu": 0, "prompt_hits": 0, "prompt_misses": 0},
               {"il": 3, "group": 1, "hits": 14, "misses": 5, "cpu": 0, "prompt_hits": 0, "prompt_misses": 0}],
}

FAKE = textwrap.dedent('''\
    import json, sys
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    if "--help" in sys.argv:
        print("--moe-cache-nopause N   run the MoE cache lookup on the GPU" if %(engine)r else "--n-cpu-moe N")
        sys.exit(0)
    port = int(sys.argv[sys.argv.index("--port") + 1])
    open(%(argv)r, "w").write(json.dumps(sys.argv[1:]))
    STATE = json.loads(%(state)r)
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send(self, obj):
            b = json.dumps(obj).encode(); self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            self.send({"status": "ok"} if self.path == "/health" else STATE)
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for w in ["Ice", " floats"][:body["n_predict"]]:
                self.wfile.write(("data: " + json.dumps({"content": w, "stop": False}) + "\\n\\n").encode())
            self.wfile.write(("data: " + json.dumps({"content": "", "stop": True}) + "\\n\\n").encode())
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
''')


def fake_engine(folder, engine=True):
    """A llama-server stand-in in `folder` that answers like icecore-engine's (or like the official one)."""
    os.makedirs(folder, exist_ok=True)
    src = os.path.join(folder, "fake_engine.py")
    with open(src, "w", encoding="utf-8") as fh:
        fh.write(FAKE % {"engine": engine, "argv": os.path.join(folder, "argv.json"), "state": json.dumps(STATE)})
    exe = os.path.join(folder, runner.EXE)
    with open(exe, "w", encoding="utf-8") as fh:
        fh.write(f'#!/bin/sh\nexec "{sys.executable}" "{src}" "$@"\n')
    os.chmod(exe, 0o755)
    return folder


def test_in_the_room_and_cited_lines_hold():
    js = read(JS)
    assert "shStart();" in js and "/api/shelf/state" in js and "Math.rand" + "om" not in js
    a, b = map(int, re.search(r'helper/icecore/shelf\.py:(\d+)-(\d+)', js).groups())
    cited = "\n".join(read(os.path.join(ROOT, "helper", "icecore", "shelf.py")).splitlines()[a - 1:b])
    assert cited.startswith("def engine_args(") and "--moe-cache-nopause" in cited and "--load-mode" in cited


def test_the_command_is_the_engines_own():
    a = shelf.engine_args(64)
    assert a[a.index("--moe-cache-nopause") + 1] == "64" and a[a.index("--n-cpu-moe") + 1] == "99"
    assert a[a.index("--load-mode") + 1] == "none" and a[a.index("-ngl") + 1] == "99"


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in llama-server is a shell script")
def test_only_icecore_engine_opens_the_shelf(tmp_path):
    s = shelf.Shelf(str(tmp_path))
    with pytest.raises(shelf.ShelfError, match="no llama-server"):
        s.on(str(tmp_path / "m.gguf"), str(tmp_path / "nothing"))
    with pytest.raises(shelf.ShelfError, match="not icecore-engine's"):
        s.on(str(tmp_path / "m.gguf"), fake_engine(str(tmp_path / "official"), engine=False))
    with pytest.raises(shelf.ShelfError, match="slots per layer"):
        s.on(str(tmp_path / "m.gguf"), fake_engine(str(tmp_path / "eng")), slots=0)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in llama-server is a shell script")
def test_open_write_watch_close(tmp_path):
    folder = fake_engine(str(tmp_path / "eng"))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    s = shelf.Shelf(str(tmp_path))
    assert s.state()["on"] is False
    try:
        st = s.on(str(model), folder, slots=32)
        assert st["on"] and st["cache"] == STATE                # the engine's shelf, passed on unchanged
        argv = json.loads((tmp_path / "eng" / "argv.json").read_text())
        assert argv[argv.index("--moe-cache-nopause") + 1] == "32"
        s.write("Why does ice float?", 2)
        t0 = time.time()
        while not s.state()["writing"]["done"] and time.time() - t0 < 20:
            time.sleep(0.1)
        w = s.state()["writing"]
        assert w["done"] and w["text"] == "Ice floats" and w["error"] is None
    finally:
        s.off()
    assert s.state()["on"] is False and runner.status() == {"running": False}


def run_js(expr):
    code = read(JS) + "\nconsole.log(JSON.stringify(" + expr + "));"
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", check=True).stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not on this machine")
def test_the_next_to_leave_follows_each_rule():
    g = json.dumps(STATE["groups"])
    # lru: in each layer's own row, the slot used longest ago (layer 0: slots 1 and 3 tie at age 5, the lowest wins);
    # layer 1 still has an empty slot, so nothing there has to leave
    assert run_js(f"[...shNext({g}[0])]") == [1]
    # ClassLRU: age / 2^class over the whole shared shelf: 8/2, 6/1, 2/8, 9/8 -> slot 1 (6.0) beats slot 0 (4.0)
    assert run_js(f"[...shNext({g}[1])]") == [1]
    assert run_js(f"shRows({g}[0]).map(r => r.label)") == ["layer 0", "layer 1"]
    assert run_js(f"shRows({g}[1]).map(r => r.label)") == ["slots 0–1", "slots 2–3"]
