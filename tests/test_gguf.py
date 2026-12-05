"""GGUF reader: synthetic files cover every value type; the real test models are compared with gguf.GGUFReader."""
import glob
import importlib.util
import os
import shutil
import struct

import pytest

from icecore.gguf import GGUFError, SkippedArray, is_gguf, read_gguf

gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = os.environ.get("ICECORE_TEST_MODELS", os.path.join(ROOT, "local", "models"))


def _compare_tool():
    spec = importlib.util.spec_from_file_location("compare_gguf_all", os.path.join(ROOT, "tools", "compare_gguf_all.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_synthetic(path, alignment=None, big=3000):
    w = gguf.GGUFWriter(path, "testarch")
    if alignment:
        w.add_custom_alignment(alignment)
    w.add_uint8("t.u8", 200)
    w.add_int8("t.i8", -100)
    w.add_uint16("t.u16", 60000)
    w.add_int16("t.i16", -30000)
    w.add_uint32("t.u32", 4000000000)
    w.add_int32("t.i32", -2000000000)
    w.add_float32("t.f32", 0.1)
    w.add_uint64("t.u64", 2 ** 63 + 5)
    w.add_int64("t.i64", -(2 ** 62))
    w.add_float64("t.f64", 0.1)
    w.add_bool("t.bool", True)
    w.add_string("t.str", "héllo wörld")
    w.add_array("t.arr_i32", [1, -2, 3])
    w.add_array("t.arr_f32", [0.5, 1.25])
    w.add_array("t.arr_str", ["a", "bc", ""])
    w.add_array("t.nested", [[1, 2], [3, 4, 5]])
    w.add_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(big)])
    w.add_array("tokenizer.ggml.scores", [float(i) for i in range(big)])
    w.add_tensor("a.weight", np.arange(64, dtype=np.float32).reshape(2, 32))
    w.add_tensor("b.weight", np.ones((3, 5, 7), dtype=np.float16))
    q = gguf.quants.quantize(np.linspace(-1, 1, 256 * 2, dtype=np.float32).reshape(2, 256), gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("c.weight", q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_synthetic_all_types(tmp_path):
    p = str(tmp_path / "s.gguf")
    write_synthetic(p)
    gf = read_gguf(p)
    assert gf.version == 3 and gf.arch == "testarch" and gf.alignment == 32
    kv = gf.kv
    assert kv["t.u8"] == 200 and kv["t.i8"] == -100 and kv["t.u16"] == 60000 and kv["t.i16"] == -30000
    assert kv["t.u32"] == 4000000000 and kv["t.i32"] == -2000000000 and kv["t.u64"] == 2 ** 63 + 5
    assert kv["t.i64"] == -(2 ** 62) and kv["t.f64"] == 0.1 and kv["t.bool"] is True
    assert kv["t.f32"] == struct.unpack("<f", struct.pack("<f", 0.1))[0]
    assert kv["t.str"] == "héllo wörld"
    assert kv["t.arr_i32"] == [1, -2, 3] and gf.kv_types["t.arr_i32"] == "array[int32]"
    assert kv["t.arr_f32"] == [0.5, 1.25] and kv["t.arr_str"] == ["a", "bc", ""]
    assert kv["t.nested"] == [[1, 2], [3, 4, 5]] and gf.kv_types["t.nested"] == "array[array[int32]]"
    assert gf.kv_types["t.u64"] == "uint64" and gf.kv_types["t.bool"] == "bool"
    a = gf.by_name["a.weight"]
    assert a.shape == [32, 2] and a.type_name == "F32" and a.n_bytes == 256
    b = gf.by_name["b.weight"]
    assert b.shape == [7, 5, 3] and b.type_name == "F16" and b.n_bytes == 210
    c = gf.by_name["c.weight"]
    assert c.shape == [256, 2] and c.type_name == "Q8_0" and c.n_bytes == 2 * 8 * 34
    r = _compare_tool().compare_file(p)
    assert r["status"] == "equal", r["diffs"]


def test_alignment_and_big_arrays(tmp_path):
    p = str(tmp_path / "a.gguf")
    write_synthetic(p, alignment=64)
    gf = read_gguf(p)
    assert gf.alignment == 64 and gf.data_offset % 64 == 0
    assert all(t.offset % 64 == 0 for t in gf.tensors)
    cheap = read_gguf(p, load_big_arrays=False)
    toks = cheap.kv["tokenizer.ggml.tokens"]
    assert isinstance(toks, SkippedArray) and len(toks) == 3000 and toks.item_type == "string"
    assert len(cheap.kv["tokenizer.ggml.scores"]) == 3000
    assert cheap.array_lengths["tokenizer.ggml.tokens"] == 3000
    assert cheap.kv["t.arr_str"] == ["a", "bc", ""]   # short arrays are still read
    assert [t.to_dict() for t in cheap.tensors] == [t.to_dict() for t in gf.tensors]
    assert _compare_tool().compare_file(p)["status"] == "equal"


def test_version_2_and_ollama_blob(tmp_path):
    p = str(tmp_path / "v.gguf")
    write_synthetic(p, big=10)
    data = bytearray(open(p, "rb").read())
    data[4:8] = struct.pack("<I", 2)
    blob = tmp_path / "sha256-0123abcd"   # Ollama-style name, no .gguf ending
    blob.write_bytes(bytes(data))
    assert is_gguf(str(blob))
    gf = read_gguf(str(blob))
    assert gf.version == 2 and len(gf.tensors) == 3
    assert _compare_tool().compare_file(str(blob))["status"] == "equal"


def test_not_gguf(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"NOTGGUF" * 10)
    assert not is_gguf(str(p))
    with pytest.raises(GGUFError):
        read_gguf(str(p))
    p2 = tmp_path / "v1.gguf"
    p2.write_bytes(b"GGUF" + struct.pack("<I", 1) + b"\0" * 16)
    with pytest.raises(GGUFError):
        read_gguf(str(p2))


def test_cut_short_header(tmp_path):
    p = str(tmp_path / "s.gguf")
    write_synthetic(p, big=10)
    data = open(p, "rb").read()
    q = tmp_path / "cut.gguf"
    q.write_bytes(data[:200])
    with pytest.raises(GGUFError):
        read_gguf(str(q))


def test_model_files():
    files = sorted(glob.glob(os.path.join(MODELS, "*.gguf")))
    if not files:
        pytest.skip(f"no test models in {MODELS}")
    tool = _compare_tool()
    for f in files:
        r = tool.compare_file(f)
        assert r["status"] == "equal", (f, r.get("diffs"))
