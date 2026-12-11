"""Floor 10, the renovation (web/src/floor_lora.js and icecore-probe's `lora` command): the room is built into the page,
the places in the code it cites still say what it says, the job reaches the probe byte for byte, and, where the probe,
llama.cpp and the tiny test pair are on this machine (tools/fetch_test_models.py --only stories stories-lora), a real
run: at strength 0 the answer is the base model's own, the adapter changes it, and scoring the base answer in one
pass agrees with writing it word by word."""
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "helper"))

from icecore import diff, probe  # noqa: E402

MODELS = os.path.join(ROOT, "local", "models")
BASE = os.path.join(MODELS, "stories15M_MOE-F16.gguf")
LORA = os.path.join(MODELS, "moe_shakespeare15M.gguf")
LIB = os.environ.get("ICECORE_LLAMA_DIR") or os.path.join(ROOT, "local", "llama", "cpu")
PROBE = "probe/icecore-probe.cpp"


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def lines(rel, a, b):
    return "\n".join(read(rel).splitlines()[a - 1:b])


def test_in_build_order_and_registered():
    order = re.search(r"JS_ORDER = \[(.*?)\]", read("tools/build.py"), re.S).group(1)
    names = re.findall(r'"([^"]+)"', order)
    assert names.index("floors.js") < names.index("building.js") < names.index("floor_lora.js") < names.index("app.js")
    js = read("web/src/floor_lora.js")
    assert re.search(r"registerFloor\(10, \{ room:", js)
    assert "Math.rand" + "om" not in js


def test_cited_lines_say_what_the_room_says():
    assert lines(PROBE, 2767, 2767).startswith("// ------------------------------------------------------------------ lora")
    body = lines(PROBE, 2767, 2948)
    assert "static std::string cmd_lora(" in body and "llama_adapter_lora_init(model" in body
    assert "llama_set_adapters_lora(ctx, &ad, 1, &s)" in body and "llama_set_adapters_lora(ctx, nullptr, 0, nullptr)" in body
    assert lines(PROBE, 2948, 2948) == "}"
    assert lines("helper/icecore/probe.py", 241, 241).startswith("def lora_run(")
    assert '"--file", path' in lines("helper/icecore/probe.py", 254, 254)
    assert "floor 10" in lines("helper/icecore/api.py", 349, 349)
    assert lines("helper/icecore/api.py", 365, 365).strip() == 'app.route("POST", "/api/lora", lora_job)'
    assert lines("helper/icecore/diff.py", 63, 63).startswith("def lora_targets(")
    assert "probe/icecore-probe.cpp#L2767-L2948" in read("web/src/floors.js")


def test_the_strengths_offered_fit_the_route():
    js = read("web/src/floor_lora.js")
    sets = re.search(r"const LO_SETS = \{ 1: \[([^\]]*)\], 2: \[([^\]]*)\] \};", js)
    assert sets, "LO_SETS: the strengths the room offers"
    offered = [float(x) for g in sets.groups() for x in g.split(",")]
    assert 0 in offered and max(offered) == 2.0
    assert "scales: LO_SETS[LO.top]" in js
    # the route clamps every strength to 0..2 (api.py:353, cited in the comment above LO_SETS), and the probe to 0..4
    assert "min(float(x), 2.0)" in lines("helper/icecore/api.py", 353, 353) and "api.py:353" in js
    assert "std::min(4.0, v.n)" in lines(PROBE, 2767, 2948)
    assert ".s2 {" in read("web/src/style.css")    # a colour for strength 2 in the bars


def test_a_new_model_starts_from_its_own_adapter():
    js = read("web/src/floor_lora.js")
    body = js[js.index("function loraRoom("):js.index("function loFor(")]
    reset = body.index("if (LO.model !== STATE.modelId)")
    assert 'LO.lora = ""' in body[reset:reset + 160] and "LO.res = null" in body[reset:reset + 160]
    assert reset < body.index("if (!ads.some(a => a.h.id === LO.lora)) LO.lora = ads[0].h.id;")
    # loAdapters lists the opened model's own adapters first, so ads[0] is one of them when it has any
    la = js[js.index("function loAdapters("):js.index("function loraRoom(")]
    assert la.index("mine && mine.helpers") < la.index("if (m !== mine)")
    # a run still going when the model or the adapter changes is dropped, not drawn in the new room
    run = js[js.index("async function loRun("):js.index("function loStatus(")]
    guard = run.index("if (STATE.modelId !== ask.id || LO.lora !== ask.lora)")
    assert run.index("res = await pollJob(job)") < guard < run.index("if (res) LO.res = res;")
    assert "LO.res = await" not in run


def test_lora_job_goes_through_a_file(monkeypatch):
    seen = {}

    def fake_run(args, home=None, **kw):
        seen["args"] = args
        with open(args[args.index("--file") + 1], encoding="utf-8") as fh:
            seen["job"] = json.load(fh)
        return {"ok": True}
    monkeypatch.setattr(probe, "run", fake_run)
    job = {"lora": "/x/a b.gguf", "prompt": "Once upon\na time", "scales": [0, 0.5, 1], "max": 9, "top": 3}
    probe.lora_run("m.gguf", job, ngl=10, ctx=512, n_cpu_moe=2)
    assert seen["args"][:3] == ["lora", "-m", "m.gguf"] and "--n-cpu-moe" in seen["args"]
    assert seen["job"] == job


def need_real():
    if probe.find_probe() is None or not os.path.isfile(os.path.join(LIB, probe.LIB_NAME)):
        pytest.skip("icecore-probe or llama.cpp's libraries are not on this machine")
    for p in (BASE, LORA):
        if not os.path.isfile(p):
            pytest.skip("missing " + os.path.relpath(p, ROOT))


def test_the_adapter_targets_read_from_both_headers():
    for p in (BASE, LORA):
        if not os.path.isfile(p):
            pytest.skip("missing " + os.path.relpath(p, ROOT))
    t = diff.lora_targets(BASE, LORA)
    assert t["kind"] == "lora" and t["alpha"] == 128.0 and t["n_targets"] == 43
    assert {x["rank"] for x in t["targets"]} == {64} and all(x["in_base"] for x in t["targets"])


def test_real_run_on_the_tiny_pair(monkeypatch):
    monkeypatch.setenv("ICECORE_LLAMA_DIR", LIB)
    need_real()
    try:
        r = probe.lora_run(BASE, {"lora": LORA, "prompt": "Once upon a time", "scales": [0, 1], "max": 24, "top": 3},
                           ngl=0, ctx=256)
    except probe.ProbeError as e:
        if "unknown command" in str(e):
            pytest.skip("this icecore-probe has no lora command (an older build)")
        raise
    assert r["ok"] and r["adapter"]["meta"]["adapter.type"] == "lora"
    runs = {x["scale"]: x for x in r["runs"]}
    assert set(runs) == {0, 1}
    assert runs[0]["text"] != runs[1]["text"]          # the wallpaper shows
    same = {x["scale"]: x["words"] for x in r["same_words"]}
    base_ids = [s["id"] for s in runs[0]["steps"]][:len(same[0])]
    assert [w["id"] for w in same[0]] == base_ids       # the base answer, scored
    # strength 0 reading in one pass agrees with writing word by word (the same weights; sums in another order)
    assert max(abs(w["p"] - s["p"]) for w, s in zip(same[0], runs[0]["steps"])) < 0.01
    assert all(w["rank"] == 0 for w in same[0])         # greedy: every base word was the top word at strength 0
    assert any(abs(a["p"] - b["p"]) > 0.01 for a, b in zip(same[0], same[1]))
