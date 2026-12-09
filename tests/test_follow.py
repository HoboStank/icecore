"""Follow one word with a model bigger than the card: the trace follows the fit calculator's plan, the same way as Live, and
the pages say where the model really is."""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "helper"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import standin  # noqa: E402
from icecore import api, finder, fit, live, machine, probe  # noqa: E402
from icecore.server import serve  # noqa: E402

LIB = os.environ.get("ICECORE_LLAMA_DIR") or os.path.join(ROOT, "local", "llama", "cpu")
SMALL = os.path.join(ROOT, "local", "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
PLAN = standin.like_the_calculator([2, 3], partial=1)
needs_engine = pytest.mark.skipif(probe.find_probe() is None or not os.path.isfile(os.path.join(LIB, probe.LIB_NAME)),
                                  reason="icecore-probe or llama.cpp's libraries are not on this machine")


def calculator(monkeypatch, line=None, **failed):
    """The fit calculator answers this line, or fails like this. -> the arguments it was asked with"""
    asked = []

    def answer(lib, model, extra_args=(), **k):
        asked.append(list(extra_args))
        return {"ok": True, "argv": fit.split_args(line), "notes": []} if line else {"ok": False, **failed}
    monkeypatch.setattr(fit, "fit", answer)
    monkeypatch.setattr(probe, "find_probe", lambda home=None: "icecore-probe")
    monkeypatch.setattr(probe, "find_llama_dir", lambda home=None, exe=None: "lib")
    monkeypatch.setattr(probe, "knows_plans", lambda home=None, llama_dir=None: True)
    return asked


# ---- no engine needed ----
def test_a_trace_gets_the_calculators_plan(monkeypatch):
    asked = calculator(monkeypatch, '-c 2048 -ngl 5 -ot "%s"' % PLAN)
    assert api.trace_settings("home", "m.gguf", "one two") == {
        "ctx": 2048, "ngl": "5", "n_cpu_moe": 0, "override_tensor": PLAN, "flash_attn": "auto"}
    assert asked == [["-c", "2048"]]


def test_a_model_that_fits_runs_as_before(monkeypatch):
    calculator(monkeypatch, "-c 2048 -ngl -1")
    got = api.trace_settings("home", "m.gguf", "one two")
    assert got == {"ctx": 2048, "ngl": "999", "n_cpu_moe": 0, "override_tensor": "", "flash_attn": "auto"}


def test_a_long_prompt_is_planned_with_enough_room(monkeypatch):
    asked = calculator(monkeypatch, "-c 9999 -ngl -1")
    assert api.trace_settings("home", "m.gguf", "é" * 3000)["ctx"] == 9999
    assert asked == [["-c", str(6000 + api.TRACE_CHAT)]]         # a word piece is at least one byte


def test_without_a_calculator_or_a_card_a_trace_runs_as_before(monkeypatch):
    calculator(monkeypatch, why="llama.cpp's fit calculator is not installed")
    assert api.trace_settings("home", "m.gguf", "x") == {}
    calculator(monkeypatch, notes=["it failed"], devices=[])
    assert api.trace_settings("home", "m.gguf", "x") == {}


def test_no_plan_for_the_card_says_what_to_do(monkeypatch):
    calculator(monkeypatch, notes=["first", "cannot meet the target", "giving up"], devices=["CUDA0"])
    with pytest.raises(live.LiveError) as e:
        api.trace_settings("home", "m.gguf", "x")
    assert "(cannot meet the target giving up)" in str(e.value) and "smaller file" in str(e.value) and "Live" not in str(e.value)
    with pytest.raises(live.LiveError, match="Live is on and uses the card too: switch it off"):
        api.trace_settings("home", "m.gguf", "x", live_on=True)
    calculator(monkeypatch, "-c 2048 -ngl 49 -ts 20,29")
    with pytest.raises(live.LiveError, match=r"several graphics cards \(-ts 20,29\), and icecore can't follow") as e:
        api.trace_settings("home", "m.gguf", "x")
    assert "Live" not in str(e.value)


def test_an_older_probe_gets_a_clear_message_only_when_it_matters(monkeypatch):
    calculator(monkeypatch, '-c 2048 -ngl 5 -ot "%s"' % PLAN)
    monkeypatch.setattr(probe, "knows_plans", lambda home=None, llama_dir=None: False)
    with pytest.raises(live.LiveError, match="this icecore-probe is older than this icecore"):
        api.trace_settings("home", "m.gguf", "x")
    calculator(monkeypatch, "-c 2048 -ngl -1")
    monkeypatch.setattr(probe, "knows_plans", lambda home=None, llama_dir=None: pytest.fail("asked for nothing"))
    assert api.trace_settings("home", "m.gguf", "x")["ngl"] == "999"


def test_how_an_older_probe_is_recognised(monkeypatch):
    def says(text):
        def run(*a, **k):
            raise probe.ProbeError(text)
        monkeypatch.setattr(probe, "run", run)
        return probe.knows_plans()
    assert says("unknown command 'devices'; use tokenize, trace, live, weights or check") is False
    assert says("the card gave no answer") is True               # another trouble: the run itself will say it


# ---- through the helper ----
@pytest.fixture
def helper(tmp_path, monkeypatch):
    """A helper that knows one model. -> (its app, trace(body) -> the finished job)"""
    model = str(tmp_path / "m.gguf")
    monkeypatch.setattr(finder, "find_models", lambda extra_paths=(): {"models": [{"path": model}]})
    httpd = serve(str(tmp_path / "home"), port=18760)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def call(method, path, body=None):
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request(method, path, body=json.dumps(body).encode() if body is not None else None,
                  headers={"Host": "127.0.0.1:%d" % port, "Content-Type": "application/json"})
        return json.loads(c.getresponse().read())

    def trace(body, wait=True):
        mid = call("GET", "/api/models")["models"][0]["id"]
        job = call("POST", "/api/trace", dict(body, id=mid))
        t0 = time.time()
        while wait and job["state"] == "running" and time.time() - t0 < 120:
            time.sleep(0.05)
            job = call("GET", "/api/job?id=" + job["id"])
        return job
    trace.model, trace.call = model, call
    yield httpd.app, trace
    httpd.shutdown()
    httpd.server_close()


def test_messages_reach_the_page_without_code_names(helper, monkeypatch):
    _, trace = helper
    calculator(monkeypatch, "-c 2048 -ngl 49 -ts 20,29")
    job = trace({"prompt": "x"})
    assert job["state"] == "failed" and job["error"].startswith("llama.cpp's fit calculator spread this model")


def test_a_trace_and_lives_loading_never_plan_at_the_same_time(helper, monkeypatch):
    app, trace = helper
    asked = calculator(monkeypatch, "-c 2048 -ngl -1")
    monkeypatch.setattr(probe, "trace", lambda *a, **k: {"ok": True, "held": app.live.on_lock.locked()})
    with app.live.on_lock:                       # Live is loading a model
        job = trace({"prompt": "x"}, wait=False)
        time.sleep(0.5)
        assert asked == [] and trace.call("GET", "/api/job?id=" + job["id"])["state"] == "running"
        assert app.live.off()["process_gone"]    # switching Live off never waits for that
    t0 = time.time()
    while trace.call("GET", "/api/job?id=" + job["id"])["state"] == "running" and time.time() - t0 < 10:
        time.sleep(0.05)
    assert trace.call("GET", "/api/job?id=" + job["id"])["result"] == {"ok": True, "held": True} and len(asked) == 1


WHAT = ("tokens", "layers", "next")


@needs_engine
def test_a_small_model_gives_the_same_trace_as_before(helper, monkeypatch):
    """CPU only, with the real calculator: the numbers of icecore 1.0.1's own call."""
    if not os.path.isfile(SMALL):
        pytest.skip("missing " + os.path.relpath(SMALL, ROOT))
    _, trace = helper
    for k, v in dict(standin.NO_REAL_CARD, ICECORE_LLAMA_DIR=LIB).items():
        monkeypatch.setenv(k, v)
    shutil.copy(SMALL, trace.model)
    for prompt in ("The capital of France is", "ice core " * 1100):       # the second: more than 2048 word pieces
        got, was = trace({"prompt": prompt})["result"], probe.trace(SMALL, prompt, top=10)
        assert {k: got[k] for k in WHAT} == {k: was[k] for k in WHAT}
        assert got["observation_check"]["logits_identical"] is True
    assert len(was["tokens"]) > 2048 and got["settings"]["n_ctx"] >= len(was["tokens"])


@needs_engine
@pytest.mark.skipif(sys.platform != "win32", reason="the stand-in card's memory limit is a Windows one")
def test_a_model_bigger_than_the_card_can_be_traced(helper, monkeypatch):
    """A stand-in card with a hard limit: 1.0.1's request can't load the model, the plan's trace works and is right."""
    pytest.importorskip("gguf")
    card = standin.Card(LIB, mib=180)
    if not card.available():
        pytest.skip("no test build of the probe (probe/README.md, A stand-in card)")
    _, trace = helper
    standin.make_moe(trace.model, layers=8, embd=256, ff=512, experts=32, used=4, heads=4)      # 196 MiB
    with card:
        for k, v in dict(card.env, ICECORE_LLAMA_DIR=LIB).items():
            monkeypatch.setenv(k, v)
        with pytest.raises(probe.ProbeError, match="failed to allocate|unable to allocate"):
            probe.trace(trace.model, "one two ice core")
        plan = standin.like_the_calculator(range(8))
        monkeypatch.setattr(fit, "fit", lambda *a, **k: {"ok": True, "argv": fit.split_args('-c 2048 -ngl 9 -ot "%s"' % plan), "notes": []})
        job = trace({"prompt": "one two ice core"})
        assert job["state"] == "done", job["error"]
        got = job["result"]
        same = probe.trace(trace.model, "one two ice core", ngl=9, n_cpu_moe=8)
    assert got["observation_check"]["logits_identical"] is True and got["weights_on"]["plan"]["not_as_planned"] == []
    assert got["settings"]["override_tensor"] == plan
    assert {p["system_memory"]: p["layer_tensors"] for p in got["weights_on"]["places"]} == {True: 24, False: 72}
    assert {k: got[k] for k in WHAT} == {k: same[k] for k in WHAT}          # --n-cpu-moe 8 means the same


# ---- other programs on the card ----
CARD = "CUDA0 (NVIDIA GeForce RTX 5090) (0000:01:00.0) - 30991 MiB free"
BUS = (0, 1, 0)


@pytest.mark.parametrize("empty, whole, bus, env, want", [
    (30526, 18649, BUS, None, None),            # only the desktop: nothing changes (numbers from a real RTX 5090)
    (11379, 18649, BUS, None, 1024 + 30991 - 11379 - 512),      # Live holds the 30B: leave its part free too
    (11379, 900, BUS, None, None),              # a small model fits beside Live: no second question
    (11379, 18649, BUS, "2000", 2000 + 30991 - 11379 - 512),    # the person's own margin stays, on top
    (30991, 40000, BUS, None, None),            # the driver and llama.cpp agree (Linux): nothing to add
    (11379, 18649, (0, 2, 0), None, None),      # another card's reading is never used
    (11379, 18649, None, None, None),
    (None, 18649, BUS, None, None),             # no NVIDIA driver
])
def test_the_plan_counts_what_other_programs_hold(monkeypatch, empty, whole, bus, env, want):
    """On Windows llama.cpp doesn't see other programs' card memory. The calculator is told, with its own -fitt."""
    asked = []

    def calculator(lib, model, extra_args=()):
        asked.append(extra_args)
        return {"ok": True, "argv": ["-c", "2048", "-ngl", "-1"], "notes": [], "devices": [CARD] * 3,
                "breakdown": [{"device": "CUDA0 (RTX 5090)", "free_mib": 30991, "self_mib": whole}, {"device": "Host", "self_mib": 6}]}

    def driver():
        if empty is None:
            raise OSError("no NVML")
        return [{"bus": bus, "free_mib": empty}]
    monkeypatch.setattr(fit, "fit", calculator)
    monkeypatch.setattr(machine, "read_nvml", driver)
    monkeypatch.delenv("LLAMA_ARG_FIT_TARGET", raising=False)
    if env:
        monkeypatch.setenv("LLAMA_ARG_FIT_TARGET", env)
    live.plan("home", "lib", "model.gguf", 2048)
    assert asked == [("-c", "2048")] + ([("-c", "2048", "-fitt", str(want))] if want else [])


def test_each_card_gets_its_own_margin(monkeypatch):
    two = [CARD, CARD.replace("CUDA0", "CUDA1").replace(":01:", ":02:")]
    monkeypatch.setattr(machine, "read_nvml", lambda: [{"bus": (0, 2, 0), "free_mib": 10000}, {"bus": BUS, "free_mib": 30900}])
    monkeypatch.delenv("LLAMA_ARG_FIT_TARGET", raising=False)
    assert fit._margins({"devices": two * 2, "breakdown": []}) == [1024, 1024 + 30991 - 10000 - 512]


# ---- what the pages say ----
def words(devices, on):
    """The two pages' own code for where a model ran. -> (Live's words, or "" for the CPU, the trace's words)"""
    with open(os.path.join(ROOT, "web", "src", "follow.js"), encoding="utf-8") as fh:
        code = re.search(r"function whereRan.*?(?=// how many of this layer)", fh.read(), re.S).group(0)
    with open(os.path.join(ROOT, "web", "src", "util.js"), encoding="utf-8") as fh:
        code += re.search(r"function fmtBytes.*?\n}\n", fh.read(), re.S).group(0)
    tr = {"system": {"devices": devices}, "weights_on": on, "probe": {"version": "V", "llama_build": "B"}}
    code += "const tr = %s, w = whereRan(tr.system.devices, tr.weights_on);\n" % json.dumps(tr)
    code += "console.log(JSON.stringify([w && whereWords(w), traceHow(tr).split(' eval callback) on ')[1]]))"
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", check=True).stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not on this machine")
def test_the_pages_say_where_the_model_is():
    card = {"name": "CUDA0", "description": "Card X", "type": "gpu"}
    cpu = {"name": "CPU", "description": "Chip Y   ", "type": "cpu"}

    def place(name, ram, layers, size):
        return {"name": name, "system_memory": ram, "tensors": layers + 1, "layer_tensors": layers, "bytes": size}
    split = {"places": [place("CUDA0", False, 478, 6220000000), place("CPU_Mapped", True, 99, 12000000000), place("CPU_REPACK", True, 1, 330000000)]}
    assert words([card, cpu], split) == ["Card X (6.22 GB) and in normal memory (12.33 GB)"] * 2
    whole = {"places": [place("CUDA0", False, 576, 18000000000), place("CPU_Mapped", True, 0, 175000000)]}      # the word table
    assert words([card, cpu], whole) == ["Card X", "Card X"]
    none = {"places": [place("CPU_Mapped", True, 576, 18000000000)]}
    assert words([card, cpu], none) == ["", "Chip Y"] and words([cpu], none) == ["", "Chip Y"]
    old = {"places": [{"name": "CUDA0", "system_memory": False, "tensors": 1, "bytes": 1}]}
    assert words([card, cpu], None) == words([card, cpu], old) == [None, "Card X, Chip Y"]       # an older probe: as before
