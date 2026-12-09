"""Floors 3 and 4, the envelope and numbered bricks (web/src/floor_template.js, web/src/floor_tokenizer.js): the rooms
are in the build, the helper's /api/chat and /api/tokenize hand the right command to the probe, and every place in the
code the rooms cite still says what they say."""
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
    for f, n in (("floor_template.js", 3), ("floor_tokenizer.js", 4)):
        assert names.index("floors.js") < names.index(f) < names.index("app.js")
        assert re.search(r"registerFloor\(%d, \{ room:" % n, read("web/src/" + f))


def test_cited_lines_say_what_the_rooms_say():
    assert lines("probe/icecore-probe.cpp", 2675, 2675).startswith("static std::string cmd_chat(")
    assert lines("probe/icecore-probe.cpp", 2745, 2745) == "}"
    assert "llama_chat_builtin_templates" in lines("probe/icecore-probe.cpp", 2706, 2711)
    live = lines("probe/icecore-probe.cpp", 1848, 1868)
    assert "llama_chat_apply_template" in live and '<think>\\n\\n</think>\\n\\n' in live
    assert lines("probe/icecore-probe.cpp", 616, 616).startswith("static std::string cmd_tokenize(")
    assert '"/api/chat"' in lines("helper/icecore/api.py", 286, 286)
    assert '"/api/tokenize"' in lines("helper/icecore/api.py", 294, 294)
    assert os.path.isfile(os.path.join(ROOT, "probe", "check_tokenize.py"))


def test_chat_sends_the_messages_in_a_file(monkeypatch):
    seen = {}

    def fake_run(args, home=None, **kw):
        seen["args"] = args
        with open(args[args.index("--file") + 1], encoding="utf-8") as fh:
            seen["body"] = fh.read()
        return {"ok": True, "renders": []}
    monkeypatch.setattr(probe, "run", fake_run)
    probe.chat("m.gguf", [{"role": "user", "content": "Why does ice float?", "extra": 1}])
    assert seen["args"][:3] == ["chat", "-m", "m.gguf"]
    assert '"content": "Why does ice float?"' in seen["body"] and "extra" not in seen["body"]
