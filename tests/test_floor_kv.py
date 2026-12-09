"""Floor 6, the notepad (web/src/floor_kv.js): the room is built into the page, and every place in the code it cites
still says what the room says it does. The probe's `done` event carries the notepad it measured."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "web", "src", "floor_kv.js")


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def lines(rel, a, b):
    return "\n".join(read(rel).splitlines()[a - 1:b])


def test_in_build_order_after_floors_and_building():
    order = re.search(r"JS_ORDER = \[(.*?)\]", read("tools/build.py"), re.S).group(1)
    names = re.findall(r'"([^"]+)"', order)
    assert "floor_kv.js" in names
    assert names.index("floors.js") < names.index("floor_kv.js") < names.index("app.js")


def test_registers_floor_6_with_a_room():
    js = read("web/src/floor_kv.js")
    assert re.search(r"registerFloor\(6, \{ room:", js)
    assert "Math.rand" + "om" not in js


def test_note_size_comes_from_the_file_and_f16():
    js = read("web/src/floor_kv.js")
    # the key and value columns are the attn_k / attn_v tables' second dimension, with the header as a fallback
    assert "attn_k.weight" in js and "attn_v.weight" in js and "tk.shape[1]" in js and "tv.shape[1]" in js
    assert "KV_NOTE_BYTES = 2" in js
    # the probe leaves llama.cpp's note types as they are (no type_k / type_v anywhere in it)
    probe = read("probe/icecore-probe.cpp")
    assert "type_k" not in probe and "type_v" not in probe
    assert "llama_context_default_params()" in lines("probe/icecore-probe.cpp", 1690, 1699)


def test_cited_lines_say_what_the_room_says():
    assert "CTX = 8192" in lines("helper/icecore/live.py", 27, 27)
    assert 'setdefault("-c", str(CTX))' in lines("helper/icecore/live.py", 169, 169)
    assert "cp.swa_full = false" in lines("probe/icecore-probe.cpp", 1695, 1695)
    done = lines("probe/icecore-probe.cpp", 1952, 1961)
    for name in ("llama_memory_seq_pos_min", "llama_memory_seq_pos_max", "llama_state_seq_get_size", '\\"memory\\"', '\\"state_bytes\\"'):
        assert name in done, name
    assert "reused_tokens" in read("probe/icecore-probe.cpp")


def test_probe_readme_documents_memory():
    readme = read("probe/README.md")
    assert '"memory": {"pos_min", "pos_max", "n_ctx", "state_bytes"}' in readme


def test_the_helper_passes_done_through_to_the_page():
    # the page reads LX.ans.done.memory: the done event must reach it whole, not cut down to a few fields
    lx = read("web/src/live_explore.js")
    assert re.search(r'ev\.event === "done"\) \{\s*\n\s*const a = .*\n\s*a\.done = ev;', lx) or "a.done = ev;" in lx
