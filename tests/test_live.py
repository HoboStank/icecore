"""Live mode's engine in the helper (helper/icecore/live.py) and its API: switch on, stream, keep for replay,
switch off (proof L-4: Live off leaves no model process). The engine tests skip when icecore-probe, llama.cpp's
libraries or the test models are not on this machine; the MoE test on the graphics card needs ICECORE_TEST_MOE=1.
"""
import contextlib
import http.client
import json
import os
import subprocess
import sys
import textwrap
import threading
import time

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "helper"))

import standin  # noqa: E402
from icecore import fit, live, probe  # noqa: E402
from icecore.server import serve  # noqa: E402

EXE = probe.find_probe()
CPU = os.environ.get("ICECORE_LLAMA_DIR") or os.path.join(ROOT, "local", "llama", "cpu")
CUDA = os.path.join(ROOT, "local", "llama", "cuda")
MODELS = os.path.join(ROOT, "local", "models")
SMALL = os.path.join(MODELS, "Qwen3-0.6B-Q8_0.gguf")
MOE = os.path.join(MODELS, "Qwen3-30B-A3B-Q4_K_M.gguf")


def need_engine(lib, model):
    if EXE is None or not os.path.isfile(os.path.join(lib, probe.LIB_NAME)):
        pytest.skip("icecore-probe or llama.cpp's libraries are not on this machine")
    if not os.path.isfile(model):
        pytest.skip("missing " + os.path.relpath(model, ROOT))


def alive(pid):
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out.split()
    return os.path.exists(f"/proc/{pid}")


# ---- no engine needed ----
def test_settings_from_the_fit_calculator():
    assert live.settings_from_fit(["-c", "8192", "-ngl", "-1"]) == {"-c": "8192", "-ngl": "999"}
    assert live.settings_from_fit(["--ctx-size", "4096", "--n-gpu-layers", "20", "--n-cpu-moe", "12", "-fa", "on"]) == \
        {"-c": "4096", "-ngl": "20", "--n-cpu-moe": "12", "-fa": "on"}


PLAN = standin.like_the_calculator([2, 3], partial=1)


def test_a_plan_for_a_model_bigger_than_the_card_is_passed_on_unchanged():
    line = '-c 8192 -ngl 5 -ot "%s"' % PLAN                       # what llama-fit-params prints, quote marks and all
    assert fit.split_args(line) == ["-c", "8192", "-ngl", "5", "-ot", PLAN]
    assert live.settings_from_fit(fit.split_args(line)) == {"-c": "8192", "-ngl": "5", "-ot": PLAN}
    assert fit.split_args("  -c 8192   -ngl -1 ") == ["-c", "8192", "-ngl", "-1"]      # no quote marks: as before
    assert fit.split_args('-a "" b') == ["-a", "", "b"] and fit.split_args("") == []


def test_settings_live_cannot_use_say_what_to_do():
    with pytest.raises(live.LiveError) as e:                       # the calculator's form for two cards
        live.settings_from_fit(fit.split_args('-c 8192 -ngl 49 -ts 20,29 -ot "blk\\.20\\.ffn_down.*=CUDA1"'))
    said = str(e.value)
    assert "several graphics cards (-ts 20,29)" in said and "CUDA_VISIBLE_DEVICES=0" in said
    assert "GGML_VK_VISIBLE_DEVICES=0" in said and "blk" not in said
    with pytest.raises(live.LiveError, match="can't use yet: --new-thing 3.*smaller file"):
        live.settings_from_fit(["-c", "8192", "--new-thing", "3"])


def test_several_cards_says_which_number_is_which_card():
    """A laptop: Vulkan lists the chip in the processor first, so "0 is the first card" would pick it (#30)."""
    devices = ["Vulkan0 (Intel(R) UHD Graphics (CML GT2)) (0000:00:02.0) - 7982 MiB free",
               "Vulkan1 (NVIDIA GeForce RTX 2070) (0000:01:00.0) - 8021 MiB free",
               "Vulkan0 (Intel(R) UHD Graphics (CML GT2)) (0000:00:02.0) - 7982 MiB free"]   # again for the next plan
    with pytest.raises(live.LiveError) as e:
        live.settings_from_fit(["-c", "8192", "-ts", "20,29"], devices)
    said = str(e.value)
    assert "On this PC 0 is Intel(R) UHD Graphics (CML GT2), 1 is NVIDIA GeForce RTX 2070. What" in said, said
    assert "0 is the first card" not in said
    with pytest.raises(live.LiveError, match="0 is the first card, 1 the second"):     # no names: as before
        live.settings_from_fit(["-c", "8192", "-ts", "20,29"], devices[:1])


def test_answer_ids_cannot_reach_outside_the_live_folder(tmp_path):
    s = live.Session(str(tmp_path))
    for bad in (None, "", "../x", "..\\x", "a/b", "C:x", "ä", "a b"):
        assert not s.exists(bad)
        with pytest.raises(KeyError):
            s.answer(bad)
    with pytest.raises(live.LiveError, match="Live is off"):
        s.ask({"prompt": "hi"})


def _get(port, path, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("GET", path, headers={"Host": f"127.0.0.1:{port}", **(headers or {})})
    r = c.getresponse()
    return r.status, r.getheader("Content-Type"), r.read()


def _post(port, path, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("POST", path, body=json.dumps(body).encode(), headers={"Host": f"127.0.0.1:{port}",
                                                                     "Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, json.loads(r.read() or b"{}")


def sse(raw):
    """Parse a server-sent events body into (id, event name, data) triples."""
    out = []
    for block in raw.decode("utf-8").split("\n\n"):
        eid, name, data = None, "message", None
        for ln in block.split("\n"):
            if ln.startswith("id: "):
                eid = int(ln[4:])
            elif ln.startswith("event: "):
                name = ln[7:]
            elif ln.startswith("data: "):
                data = json.loads(ln[6:])
        if data is not None:
            out.append((eid, name, data))
    return out


def test_event_stream_route(tmp_path):
    httpd = serve(str(tmp_path), port=18720)
    port = httpd.server_address[1]

    def items(q, headers):
        if q.get("x") == "missing":
            raise KeyError("no such thing")
        start = int(headers.get("Last-Event-ID", -1)) + 1
        for i in range(start, 3):
            if i == 1:
                yield None            # a keep-alive in between
            yield i, {"n": i, "text": "é"}
    httpd.app.stream("/api/test/stream", items)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        code, ctype, body = _get(port, "/api/test/stream")
        assert code == 200 and ctype.startswith("text/event-stream")
        assert b": still here" in body
        assert sse(body) == [(0, "message", {"n": 0, "text": "é"}), (1, "message", {"n": 1, "text": "é"}),
                             (2, "message", {"n": 2, "text": "é"}), (None, "end", {})]
        assert [e for e, _, _ in sse(_get(port, "/api/test/stream", {"Last-Event-ID": "1"})[2])] == [2, None]
        assert _get(port, "/api/test/stream?x=missing")[0] == 404
        assert _get(port, "/api/test/stream", {"Host": f"evil.example:{port}"})[0] == 403
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---- the engine, small model on the CPU ----
def test_live_on_stream_replay_off_small_model_on_cpu(tmp_path, monkeypatch):
    need_engine(CPU, SMALL)
    monkeypatch.setenv("ICECORE_LLAMA_DIR", CPU)
    from icecore import finder   # only the test model, no scan of this PC's folders
    monkeypatch.setattr(finder, "find_models", lambda extra_paths=(): {"models": [{"path": SMALL}], "helpers": [],
                                                                         "unmatched_helpers": []})
    httpd = serve(str(tmp_path), port=18730)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        models = json.loads(_get(port, "/api/models")[2])
        mid = models["models"][0]["id"]
        assert _get(port, "/api/live/state")[2] and json.loads(_get(port, "/api/live/state")[2])["phase"] == "off"
        code, job = _post(port, "/api/live/on", {"id": mid, "args": {"-ngl": "0", "-c": "2048"}})
        assert code == 200
        t0 = time.time()
        while job["state"] == "running" and time.time() - t0 < 300:
            time.sleep(0.5)
            job = json.loads(_get(port, "/api/job?id=" + job["id"])[2])
        assert job["state"] == "done", job
        st = json.loads(_get(port, "/api/live/state")[2])
        assert st["on"] and st["phase"] == "ready" and alive(st["pid"])
        sp = st["speeds"]
        assert sp["live_off"]["kind"] == "measured" and sp["live_on"]["kind"] == "measured"
        assert sp["same_answer"] is True and sp["tokens"] == [live.SPEED_TOKENS] * 4
        assert len(sp["runs"]["live_off"]) == len(sp["runs"]["live_on"]) == 2
        assert abs(sp["live_off"]["value"] - sum(sp["runs"]["live_off"]) / 2) < 0.11   # the mean of the two runs
        assert st["engine"]["settings"]["callback"] is True and st["engine"]["model"]["n_expert"] == 0

        code, a = _post(port, "/api/live/ask", {"messages": [{"role": "user", "content": "Say hello."}], "max": 12})
        assert code == 200, a
        aid = a["answer"]
        code, ctype, body = _get(port, "/api/live/stream?answer=" + aid)
        assert code == 200
        evs = sse(body)
        assert evs[-1][1] == "end"
        events = [d for _, name, d in evs if name == "message"]
        assert [e for e, name, _ in evs if name == "message"] == list(range(len(events)))
        assert events[-1]["event"] == "done" and events[-1]["watched"] is True
        writes = [e for e in events if e.get("phase") == "write"]
        assert len(writes) == events[-1]["write"]["tokens"] <= 12
        assert [e for e in events if e.get("phase") == "read"]           # the prompt's own steps are streamed too

        # kept for replay: the same events from memory, from the file, and after a restart
        whole = json.loads(_get(port, "/api/live/answer?id=" + aid)[2])
        assert whole["events"] == events and whole["state"] == "done" and whole["meta"]["picks_are"] == "this run's picks"
        assert sse(_get(port, f"/api/live/stream?answer={aid}&from=3")[2])[0][2] == events[3]
        listed = json.loads(_get(port, "/api/live/answers")[2])["answers"]
        assert listed[0]["id"] == aid and listed[0]["write"]["tokens"] == len(writes)
        # where it ran and both speeds are kept with the answer (a replay with Live off shows them), not in the list
        assert whole["meta"]["engine"]["probe"] == st["engine"]["probe"] and whole["meta"]["engine"]["n_expert"] == 0
        assert whole["meta"]["engine"]["devices"] == st["engine"]["devices"] and whole["meta"]["speeds"] == sp
        assert "engine" not in listed[0] and "speeds" not in listed[0]
        fresh = live.Session(str(tmp_path))
        assert fresh.answer(aid)["events"] == events
        assert [ev for _, ev in fresh.follow(aid)] == events
        assert _get(port, "/api/live/answer?id=nope")[0] == 404

        # L-4: switched off, the engine process is gone and Live refuses to answer
        pid = st["pid"]
        code, off = _post(port, "/api/live/off", {})
        assert code == 200 and off["process_gone"] and off["exit_code"] == 0 and off["pid"] == pid
        assert not alive(pid)
        assert off["state"]["phase"] == "off" and not off["state"]["on"]
        assert _post(port, "/api/live/ask", {"prompt": "hi"})[0] == 409
        # replay with Live off: the kept answer is still listed and read whole, and nothing starts
        assert json.loads(_get(port, "/api/live/answers")[2])["answers"][0]["id"] == aid
        assert json.loads(_get(port, "/api/live/answer?id=" + aid)[2])["events"] == events
        st = json.loads(_get(port, "/api/live/state")[2])
        assert st["phase"] == "off" and st["pid"] is None
    finally:
        httpd.app.live.off()
        httpd.shutdown()
        httpd.server_close()


def test_the_engine_stops_when_the_helper_dies(tmp_path):
    """L-4 the hard way: the helper is killed without a word; the engine reads the end of its input and stops."""
    need_engine(CPU, SMALL)
    script = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {os.path.join(ROOT, 'helper')!r})
        from icecore import live
        s = live.Session({str(tmp_path)!r})
        st = s.on({SMALL!r}, {CPU!r}, args={{"-ngl": "0", "-c": "1024"}})
        print(st["pid"], flush=True)
        time.sleep(600)
    """)
    p = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        pid = int(p.stdout.readline())
        assert alive(pid)
        p.kill()                 # no clean-up runs in the helper
        p.wait(30)
        t0 = time.time()
        while alive(pid) and time.time() - t0 < 30:
            time.sleep(0.5)
        assert not alive(pid)
    finally:
        if p.poll() is None:
            p.kill()


def test_choosing_one_card_reaches_the_calculator_and_the_engine(tmp_path, monkeypatch):
    """What the several-cards message tells people to set is passed on to both programs."""
    want = {"CUDA_VISIBLE_DEVICES": "2", "GGML_VK_VISIBLE_DEVICES": "1"}
    for k, v in want.items():
        monkeypatch.setenv(k, v)
    saw = tmp_path / "saw.txt"
    fake = tmp_path / "fake.py"
    fake.write_text("import json, os, sys\n"
                    "with open(%r, 'a') as fh: fh.write(json.dumps([sys.argv[1], {k: os.environ.get(k) for k in %r}]) + '\\n')\n"
                    "print('-c 8192 -ngl 5' if sys.argv[1] == 'fit' else '')\n" % (str(saw), list(want)), encoding="utf-8")
    (tmp_path / fit.EXE).write_text("")
    run, popen = subprocess.run, subprocess.Popen
    monkeypatch.setattr(fit.subprocess, "run", lambda c, **k: run([sys.executable, str(fake), "fit"], **k))
    monkeypatch.setattr(live.probe_mod, "find_probe", lambda home=None: "icecore-probe")
    s = live.Session(str(tmp_path / "home"))

    def start(c, **k):
        return popen([sys.executable, str(fake), "engine" if c[0] == "icecore-probe" else c[2]], **k)
    monkeypatch.setattr(live.subprocess, "Popen", start)
    with pytest.raises(live.LiveError):            # the fake engine says nothing and stops
        s.on(str(tmp_path / "m.gguf"), str(tmp_path))
    assert [json.loads(x) for x in saw.read_text().splitlines()] == [["fit", want], ["engine", want]]


def on_with_plan(tmp_path, monkeypatch, model, lib, line):
    """Switch Live on with this line as the fit calculator's answer -> (the session, its state)."""
    monkeypatch.setattr(fit, "fit", lambda *a, **k: {"ok": True, "argv": fit.split_args(line), "notes": []})
    s = live.Session(str(tmp_path / "home"))
    return s, s.on(model, lib)


@pytest.mark.parametrize("card", [False, True], ids=["cpu", "stand-in card"])
def test_live_follows_an_ot_plan(tmp_path, monkeypatch, card):
    """Live takes the calculator's -ot plan; the tables are where it says; Live on and off write the same words."""
    pytest.importorskip("gguf")
    need_engine(CPU, ROOT + os.sep + "pyproject.toml")
    model = standin.make_moe(str(tmp_path / "tiny.gguf"))
    rig = standin.Card(CPU)
    if card and not rig.available():
        pytest.skip("no test build of the probe (probe/README.md, A stand-in card)")
    s = None
    with rig if card else contextlib.nullcontext():      # the stand-in card stops, also when the test fails
        for k, v in (rig.env if card else standin.NO_REAL_CARD).items():
            monkeypatch.setenv(k, v)
        try:
            s, st = on_with_plan(tmp_path, monkeypatch, model, CPU, '-c 2048 -ngl 5 -ot "%s"' % PLAN)
            assert st["phase"] == "ready" and st["engine"]["settings"]["override_tensor"] == PLAN
            on = st["engine"]["weights_on"]
            assert on["plan"]["not_as_planned"] == []
            ram = {p["name"] for p in on["places"] if p["system_memory"]}
            cards = {p["name"] for p in on["places"]} - ram
            assert ram and bool(cards) == card
            assert sum(len(v) for k, v in on["plan"]["tensors"].items() if k in ram) == 3 + 3 + 3   # layers 1 (its router too), 2, 3
            assert not cards & set(on["plan"]["tensors"])
            assert st["speeds"]["same_answer"] is True
            body = {"prompt": "one two ice core", "max": 48}
            watched = [ev for _, ev in s.follow(s.ask(body)["answer"])]
            writes = [e for e in watched if e.get("phase") == "write"]
            assert writes and all(len(e["experts"]) == 4 and all(len(x) == 2 for x in e["experts"]) for e in writes)
            plain = s._run_sync(dict(body, top=5, watch=False))
            assert plain["watched"] is False and plain["text"] == watched[-1]["text"]
        finally:
            if s:
                s.off()


# ---- the MoE model on the graphics card ----
def gpu_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def test_live_moe_on_the_card_speeds_and_off_frees_the_card(tmp_path):
    if not os.environ.get("ICECORE_TEST_MOE"):
        pytest.skip("set ICECORE_TEST_MOE=1 to load the 18 GB MoE test model")
    need_engine(CUDA, MOE)
    before = gpu_used_mib()
    s = live.Session(str(tmp_path))
    try:
        st = s.on(MOE, CUDA)          # settings from llama.cpp's fit calculator
        during = gpu_used_mib()
        sp = st["speeds"]
        assert st["phase"] == "ready" and sp["same_answer"] is True
        assert sp["live_off"]["value"] > sp["live_on"]["value"] > 0     # watching the routers costs
        a = s.ask({"messages": [{"role": "user", "content": "What is the capital of France?"}], "max": 24})
        events = [ev for _, ev in s.follow(a["answer"])]
        writes = [e for e in events if e.get("phase") == "write"]
        assert writes and all(len(e["experts"]) == 48 and all(len(x) == 8 for x in e["experts"]) for e in writes)
        pid = st["pid"]
        off = s.off()
        assert off["process_gone"] and not alive(pid)
        time.sleep(2)
        after = gpu_used_mib()
        print(json.dumps({"speeds": sp, "settings": st["settings"], "gpu_mib": [before, during, after]}))
        assert during - before > 15000            # the model was on the card
        assert after - before < 1000              # and it is gone
    finally:
        s.off()
