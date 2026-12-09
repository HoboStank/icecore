"""Floor 11, the inspector (web/src/floor_evals.js): the room is in the build, the helper grades answers the way the
page says, the eval job reaches the probe through a file, and every cited place still says what the room says."""
import json
import os
import re

from icecore import probe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def lines(rel, a, b):
    return "\n".join(read(rel).splitlines()[a - 1:b])


def test_in_build_order_and_registered():
    names = re.findall(r'"([^"]+)"', re.search(r"JS_ORDER = \[(.*?)\]", read("tools/build.py"), re.S).group(1))
    assert names.index("floors.js") < names.index("floor_evals.js") < names.index("app.js")
    assert re.search(r"registerFloor\(11, \{ room:", read("web/src/floor_evals.js"))


def test_cited_lines_say_what_the_room_says():
    assert lines("probe/icecore-probe.cpp", 2036, 2036).startswith("static std::string cmd_eval(")
    assert lines("probe/icecore-probe.cpp", 2269, 2269) == "}"
    assert lines("helper/icecore/probe.py", 186, 186).startswith("def grade(")
    assert lines("helper/icecore/api.py", 297, 297).strip().startswith("def eval_job(")
    assert '"/api/eval"' in lines("helper/icecore/api.py", 320, 320)


def test_grade_whole_words_ignoring_case_and_punctuation():
    assert probe.grade("The capital is Paris.", "Paris")[0]
    assert probe.grade("PACIFIC ocean", "Pacific")[0]
    assert probe.grade("They take in carbon dioxide, mostly.", "carbon dioxide")[0]
    assert not probe.grade("Parisian", "Paris")[0]          # a whole word, not a piece of one
    assert not probe.grade("", "ice")[0]
    assert not probe.grade("anything", "")[0]               # no known answer: never a pass


def test_eval_job_goes_through_a_file(monkeypatch):
    seen = {}

    def fake_run(args, home=None, **kw):
        seen["args"] = args
        with open(args[args.index("--file") + 1], encoding="utf-8") as fh:
            seen["job"] = json.load(fh)
        return {"ok": True}
    monkeypatch.setattr(probe, "run", fake_run)
    job = {"text": "Ice floats.\nWhy?", "questions": [{"id": "q1", "ask": "Capital of France?", "answer": "Paris"}]}
    probe.eval_run("m.gguf", job, ngl=10, ctx=4096, n_cpu_moe=3)
    assert seen["args"][:3] == ["eval", "-m", "m.gguf"] and "--n-cpu-moe" in seen["args"]
    assert seen["job"] == job
