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

from icecore import api, finder, runner, shelf  # noqa: E402
from icecore.server import App  # noqa: E402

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
            if self.path == "/moe-cache" and %(refuse)r:
                code, said = %(refuse)r
                b = json.dumps({"error": {"code": code, "message": said}}).encode()
                self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
                return
            self.send({"status": "ok"} if self.path == "/health" else STATE)
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for w in ["Ice", " floats"][:body["n_predict"]]:
                self.wfile.write(("data: " + json.dumps({"content": w, "stop": False}) + "\\n\\n").encode())
            self.wfile.write(("data: " + json.dumps({"content": "", "stop": True, "tokens_predicted": 2}) + "\\n\\n").encode())
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
''')


def fake_engine(folder, engine=True, shelf_json=True, refuse=None):
    """A llama-server stand-in in `folder` that answers like icecore-engine's (or like the official one).
    shelf_json: its files name the shelf's JSON, as every build with GET /moe-cache does. refuse: (code, words) it answers there."""
    os.makedirs(folder, exist_ok=True)
    src = os.path.join(folder, "fake_engine.py")
    with open(src, "w", encoding="utf-8") as fh:
        fh.write(FAKE % {"engine": engine, "argv": os.path.join(folder, "argv.json"), "state": json.dumps(STATE), "refuse": refuse})
    exe = os.path.join(folder, runner.EXE)
    with open(exe, "w", encoding="utf-8") as fh:
        fh.write(f'#!/bin/sh\n{"# moe_cache_state/1" if shelf_json else ""}\nexec "{sys.executable}" "{src}" "$@"\n')
    os.chmod(exe, 0o755)
    return folder


class _Windows:
    """subprocess, except that the stand-in (a shell script, which Windows can't start) runs with this Python."""
    def __getattr__(self, name):
        return getattr(subprocess, name)

    def _cmd(self, cmd):
        return [sys.executable, os.path.join(os.path.dirname(cmd[0]), "fake_engine.py"), *cmd[1:]]

    def run(self, cmd, **kw):
        return subprocess.run(self._cmd(cmd), **kw)

    def Popen(self, cmd, **kw):
        return subprocess.Popen(self._cmd(cmd), **kw)


@pytest.fixture(autouse=True)
def stand_in_runs(monkeypatch):
    if sys.platform == "win32":
        monkeypatch.setattr(runner, "subprocess", _Windows())
        monkeypatch.setattr(shelf, "subprocess", _Windows())
        monkeypatch.setattr(runner.winrt, "check", lambda *a: None)
    yield
    runner.stop()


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


def test_only_icecore_engine_opens_the_shelf(tmp_path):
    s = shelf.Shelf(str(tmp_path))
    with pytest.raises(shelf.ShelfError, match="no llama-server"):
        s.on(str(tmp_path / "m.gguf"), str(tmp_path / "nothing"))
    with pytest.raises(shelf.ShelfError, match="not icecore-engine's"):
        s.on(str(tmp_path / "m.gguf"), fake_engine(str(tmp_path / "official"), engine=False))
    with pytest.raises(shelf.ShelfError, match="slots per layer"):
        s.on(str(tmp_path / "m.gguf"), fake_engine(str(tmp_path / "eng")), slots=0)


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
        assert w["done"] and w["text"] == "Ice floats" and w["error"] is None and w["tokens"] == 2
    finally:
        s.off()
    assert s.state()["on"] is False and runner.status() == {"running": False}


def run_js(expr):
    code = read(JS) + "\nconsole.log(JSON.stringify(" + expr + "));"
    return json.loads(subprocess.run(["node", "-"], input=code, capture_output=True, text=True, encoding="utf-8", check=True).stdout)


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


def test_an_engine_without_the_shelf_is_refused_before_it_loads(tmp_path):
    folder = fake_engine(str(tmp_path / "v012"), shelf_json=False)      # like every release up to 0.1.2
    s = shelf.Shelf(str(tmp_path))
    with pytest.raises(shelf.ShelfError, match="can't hand out its shelf.*0.1.2"):
        s.on(str(tmp_path / "m.gguf"), folder)
    assert not os.path.exists(os.path.join(folder, "argv.json")), "the model was never loaded"
    assert s.state()["opening"] is False


@pytest.mark.parametrize("refuse,words", [((404, "File Not Found"), "can't hand out its shelf"),
                                          ((501, "This server has no MoE cache."), "This server has no MoE cache")])
def test_a_server_that_refuses_the_shelf_is_stopped_and_says_why(tmp_path, refuse, words):
    s = shelf.Shelf(str(tmp_path))
    with pytest.raises(shelf.ShelfError, match=words):
        s.on(str(tmp_path / "m.gguf"), fake_engine(str(tmp_path / "eng"), refuse=refuse))
    assert runner.status() == {"running": False} and s.state()["on"] is False


@pytest.mark.parametrize("folder", ["\\\\server\\share\\engine", "//server/share/engine", "engine", "some/engine"])
def test_only_a_full_folder_on_this_pc(tmp_path, folder, monkeypatch):
    monkeypatch.setattr(shelf, "is_engine", lambda f: pytest.fail("nothing may be started from there"))
    with pytest.raises(shelf.ShelfError, match="on this PC|in full"):
        shelf.Shelf(str(tmp_path)).on(str(tmp_path / "m.gguf"), folder)


def test_live_and_the_shelf_never_both_hold_the_card(tmp_path, monkeypatch):
    """Live is switched on at the worst moment: the shelf has closed the old Live and is still checking its engine."""
    holds, both, checking, go = set(), [], threading.Event(), threading.Event()

    def take(who):
        holds.add(who)
        if len(holds) > 1:
            both.append(set(holds))
    monkeypatch.setattr(finder, "find_models", lambda extra_paths=(): {"models": [{"path": str(tmp_path / "m.gguf")}]})
    app = App(str(tmp_path / "home"))
    api.register(app)

    def live_on(*a, **k):
        with app.live.on_lock:
            take("live")
    monkeypatch.setattr(app.live, "on", live_on)
    monkeypatch.setattr(app.live, "off", lambda: holds.discard("live"))
    monkeypatch.setattr(runner, "start", lambda *a, **k: take("shelf") or {})
    monkeypatch.setattr(runner, "stop", lambda: holds.discard("shelf"))
    monkeypatch.setattr(runner, "call", lambda *a, **k: STATE)
    monkeypatch.setattr(shelf, "is_engine", lambda f: checking.set() or go.wait(20))
    body = {"id": api.model_id(str(tmp_path / "m.gguf")), "engine_dir": fake_engine(str(tmp_path / "eng"))}
    a = app.routes["POST"]["/api/shelf/on"]({}, body)
    assert checking.wait(20)
    b = app.routes["POST"]["/api/live/on"]({}, body)
    time.sleep(0.3)
    go.set()
    t0 = time.time()
    while "running" in (a["state"], b["state"]) and time.time() - t0 < 20:
        time.sleep(0.02)
    assert both == [] and holds == {"live"}, "the one asked for last wins"
    assert b["state"] == "done" and a["state"] == "failed" and "was closed while" in a["error"]


def test_a_forgotten_shelf_closes_itself_but_not_while_it_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(shelf, "IDLE_CLOSE", 0.4)
    s = shelf.Shelf(str(tmp_path))
    s.on(str(tmp_path / "m.gguf"), fake_engine(str(tmp_path / "eng")))
    s.writing = {"done": False}
    time.sleep(1.2)
    assert runner.status()["running"], "it is writing"
    s.writing = None
    t0 = time.time()
    while runner.status()["running"] and time.time() - t0 < 10:
        time.sleep(0.05)
    assert runner.status() == {"running": False}
    assert "closed by itself" in s.state()["note"]


@pytest.mark.parametrize("end", ["sys.exit(0)", "os._exit(1)"])
def test_the_server_stops_with_the_helper(tmp_path, end):
    """os._exit: the helper's window is closed, so Python runs no exit handlers. Windows' job object still ends the server."""
    if end.startswith("os.") and sys.platform != "win32":
        pytest.skip("a closed terminal signals the server itself")
    model = "import time; print('up', flush=True); time.sleep(60)"
    code = (f"import os, subprocess, sys; sys.path.insert(0, {os.path.join(ROOT, 'helper')!r}); from icecore import runner\n"
            f"p = subprocess.Popen([sys.executable, '-c', {model!r}], stdout=subprocess.PIPE)\n"
            "runner._tie(p); runner._srv = {'proc': p}; p.stdout.readline(); print(p.pid, flush=True)\n" + end)
    pid = int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False).stdout)
    t0 = time.time()
    while alive(pid) and time.time() - t0 < 10:
        time.sleep(0.1)
    assert not alive(pid)


def alive(pid):
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not on this machine")
def test_the_pooled_rule_counts_the_clock_the_way_the_engine_does():
    # icecore-engine moves the pool's clock on before it picks: (4+1)/1 = 5 beats
    # (8+1)/2 = 4.5, though 4/1 and 8/2 look equal now. Without the +1 the first slot would be named.
    g = {"rule": "pooled_classlru", "id": 0, "slots_per_layer": 2, "layers": [0], "slots": [[0, 1, 8, 1, 2.0], [0, 2, 4, 0, 1.0]]}
    assert run_js(f"[...shNext({json.dumps(g)})]") == [1]
    # the processor's lookup, same score: the lowest class goes first (llama-moe-cache.cpp, victim())
    g = {"rule": "classlru", "id": 0, "slots_per_layer": 2, "layers": [0], "slots": [[0, 1, 8, 1, 2.0], [0, 2, 4, 0, 1.0]]}
    assert run_js(f"[...shNext({json.dumps(g)})]") == [1]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not on this machine")
def test_what_prompts_fetch_is_carried_up_too():
    c = json.loads(json.dumps(STATE))
    c["layers"][0].update(prompt_hits=3, prompt_misses=5)
    got = run_js(f"shCounts({json.dumps(c)})")
    assert (got["hits"], got["misses"], got["pHits"], got["pMiss"]) == (80, 24, 3, 5)
    assert got["gpuB"] == (6 + 8 + 5) * 49152 and got["cpuB"] == 491520


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not on this machine")
def test_an_expert_every_word_uses_is_seen_as_used_again():
    prev = {"0:0": {"id": "0:3", "age": 0}, "0:1": {"id": "0:9", "age": 5}, "0:2": {"id": "0:1", "age": 2}}
    g = {"id": 0, "rule": "lru", "slots": [[0, 3, 0, -1, -1], [0, 9, 12, -1, -1], [0, 8, 1, -1, -1]]}
    # the layer's clock moved by 7: expert 3 is still at age 0, so it was used; expert 9 got 7 older; slot 2 has a new one
    assert run_js(f"[...shUsed({json.dumps(prev)}, [{json.dumps(g)}])]") == ["0:0"]
    assert run_js(f"[...shUsed({json.dumps(prev)}, [])]") == []
