"""Floor 9, helpers in the shop (web/src/floor_helpers.js): the room is built into the page after what it uses (Live's
page code and the notepad's sizes), the places in the code it cites still say what it says, and its made-up notes
really hold the numbers its graded answers are worked out from."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = "web/src/floor_helpers.js"


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def lines(rel, a, b):
    return "\n".join(read(rel).splitlines()[a - 1:b])


def test_in_build_order_and_registered():
    order = re.search(r"JS_ORDER = \[(.*?)\]", read("tools/build.py"), re.S).group(1)
    names = re.findall(r'"([^"]+)"', order)
    assert names.index("live_explore.js") < names.index("floor_kv.js") < names.index("floor_helpers.js") < names.index("app.js")
    js = read(JS)
    assert re.search(r"registerFloor\(9, \{ room:", js)
    assert "Math.rand" + "om" not in js and "eval(" not in js     # the calculator parses; it never runs text as code


def test_cited_lines_say_what_the_room_says():
    probe = "probe/icecore-probe.cpp"
    assert lines(probe, 2451, 2451).strip().startswith("// the notepad after this answer")
    done = lines(probe, 2451, 2467)
    for k in ("prompt_tokens", "reused_tokens", "state_bytes", "decode_ms"):
        assert k in done
    assert "const double temp = jt ? jt->n : 0.0;" in lines(probe, 2292, 2292)
    assert "if (temp <= 0.0) llama_sampler_chain_add(smpl, llama_sampler_init_greedy());" in lines(probe, 2405, 2405)
    assert lines("helper/icecore/live.py", 264, 264).strip() == "def ask(self, body):"
    assert 'req["messages"] = [{"role": str(m["role"]), "content": str(m["content"])}' in lines("helper/icecore/live.py", 264, 300)
    assert lines("web/src/floor_kv.js", 31, 31).startswith("// ---- the notepad's shape")
    assert lines("web/src/floor_kv.js", 60, 60).startswith("function kvBytes(")
    assert "probe/icecore-probe.cpp#L2451-L2467" in read("web/src/floors.js")


def test_the_notes_hold_the_numbers_the_answers_use():
    js = read(JS)
    notes = re.search(r"const HL_NOTES = \[(.*?)\];", js, re.S).group(1)
    for n in ("sells 487 blocks of ice on an average winter day", "lasts 113 days", "costs 3.75 kroner"):
        assert n in notes
    assert "truth: 487 * 113" in js and "truth: 487 * 3.75" in js and "truth: 48213 * 7951" in js
