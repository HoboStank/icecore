"""Floor 1, the warehouse (web/src/floor_file.js): the room is built into the page, the places in the code it cites
still say what it says, and the sizes it works out from the tensor table (the header's size, the padding between
tables) match what the GGUF reader itself finds in a real file."""
import os
import re

import pytest

from icecore import api, gguf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "local", "models")


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def lines(rel, a, b):
    return "\n".join(read(rel).splitlines()[a - 1:b])


def test_in_build_order_after_floors_and_storage():
    order = re.search(r"JS_ORDER = \[(.*?)\]", read("tools/build.py"), re.S).group(1)
    names = re.findall(r'"([^"]+)"', order)
    assert names.index("floors.js") < names.index("storage.js") < names.index("floor_file.js") < names.index("app.js")


def test_registers_floor_1_with_a_room():
    js = read("web/src/floor_file.js")
    assert re.search(r"registerFloor\(1, \{ room:", js)
    assert "Math.rand" + "om" not in js


def test_cited_lines_say_what_the_room_says():
    assert "def read_gguf(path" in lines("helper/icecore/gguf.py", 294, 294)
    assert "gf.data_offset = gf.header_size + (gf.alignment - pad if pad else 0)" in lines("helper/icecore/gguf.py", 345, 346)
    assert "self.offset = data_offset + rel_offset" in lines("helper/icecore/gguf.py", 100, 101)
    assert "DEFAULT_ALIGNMENT = 32" in lines("helper/icecore/gguf.py", 16, 16)
    page = lines("helper/icecore/api.py", 22, 39)
    assert "def header_json(gf):" in page and '"tensor_fields": ["name", "shape", "type", "n_elements", "n_bytes", "offset"]' in page


def _layout(h):
    """What fiLayout works out, from the same header the page gets."""
    i = {f: k for k, f in enumerate(h["tensor_fields"])}
    ts = sorted(h["tensors"], key=lambda t: t[i["offset"]])
    head = ts[0][i["offset"]]
    end = max(t[i["offset"]] + t[i["n_bytes"]] for t in ts)
    packed = sum(t[i["n_bytes"]] for t in ts)
    return head, end - head - packed, h["file_bytes"] - end


def _files():
    return [os.path.join(MODELS, f) for f in sorted(os.listdir(MODELS)) if f.endswith(".gguf")] if os.path.isdir(MODELS) else []


def test_worked_sizes_match_the_reader_on_a_tiny_file(tmp_path):
    pytest.importorskip("gguf")
    import standin
    gf = gguf.read_gguf(standin.make_moe(str(tmp_path / "tiny.gguf")))
    head, gaps, tail = _layout(api.header_json(gf))
    assert head == gf.data_offset and head % gf.alignment == 0
    assert gaps >= 0 and tail >= 0
    assert head + sum(t.n_bytes for t in gf.tensors) + gaps + tail == gf.file_size


@pytest.mark.parametrize("path", _files() or [None])
def test_worked_sizes_match_the_reader_on_a_real_file(path):
    if path is None:
        pytest.skip("no test model in local/models (tools/fetch_test_models.py)")
    gf = gguf.read_gguf(path, load_big_arrays=False)
    head, gaps, tail = _layout(api.header_json(gf))
    assert head == gf.data_offset and tail == 0
    assert head + sum(t.n_bytes for t in gf.tensors) + gaps == gf.file_size
