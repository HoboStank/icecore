"""Decoding must match gguf.quants.dequantize exactly (max difference 0, compared as float32, bit for bit).

Random blocks cover every supported type (any bit pattern, so every scale and code path); the real test models
cover the types they hold. Set ICECORE_EXTRA_GGUF (os.pathsep-separated files) to check more files too.
"""
import glob
import os

import pytest

from icecore import dequant
from icecore.gguf import read_gguf

gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = os.environ.get("ICECORE_TEST_MODELS", os.path.join(ROOT, "local", "models"))


def same_f32(a, b):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        return False, None
    nan = np.isnan(a)
    if not np.array_equal(nan, np.isnan(b)):
        return False, None
    bits = np.array_equal(a.view(np.uint32)[~nan], b.view(np.uint32)[~nan])
    fin = np.isfinite(a) & np.isfinite(b)
    diff = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else 0.0
    return bits, diff


@pytest.mark.parametrize("type_name", dequant.SUPPORTED)
def test_random_blocks(type_name):
    if type_name not in gguf.GGMLQuantizationType.__members__:
        pytest.skip(f"this gguf package has no {type_name}")
    qt = gguf.GGMLQuantizationType[type_name]
    bs, ts = gguf.GGML_QUANT_SIZES[qt]
    rng = np.random.default_rng(1234 + qt.value)
    raw = rng.integers(0, 256, size=(64 if bs > 1 else 1024) * ts, dtype=np.uint8)
    with np.errstate(all="ignore"):
        ref = gguf.quants.dequantize(raw.reshape(1, -1), qt)
    ok, diff = same_f32(dequant.decode_bytes(type_name, raw.tobytes()), ref)
    assert ok and diff == 0.0


def _ref_rows(reader_tensor, rows):
    data = reader_tensor.data
    flat = data.reshape(-1, data.shape[-1])
    return gguf.quants.dequantize(flat[rows], reader_tensor.tensor_type)


def check_file(path, per_type=2):
    """Compare read_rows / read_block with gguf on up to per_type tensors of every supported type in the file.
    -> {type: {"tensors": n, "values": n, "max_diff": d}}"""
    gf = read_gguf(path, load_big_arrays=False)
    ref = gguf.GGUFReader(path)
    by_name = {t.name: t for t in ref.tensors}
    seen, out = {}, {}
    for t in gf.tensors:
        if t.type_name not in dequant.DECODERS or seen.get(t.type_name, 0) >= per_type:
            continue
        seen[t.type_name] = seen.get(t.type_name, 0) + 1
        n = t.n_rows
        rows = sorted({0, n // 2, n - 1})
        mine = dequant.read_rows(gf, t.name, rows)
        want = _ref_rows(by_name[t.name], rows)
        ok, diff = same_f32(mine, want)
        assert ok and diff == 0.0, (path, t.name, t.type_name, diff)
        blk = dequant.read_block(gf, t.name, dequant.n_blocks(t) - 1)
        ok2, _ = same_f32(blk["values"],
                          np.asarray(want[-1], dtype=np.float32)[blk["first_column"]:blk["first_column"] + blk["n_values"]])
        assert ok2 and blk["row"] == n - 1, (path, t.name)
        if len(t.shape) == 3:   # expert tensors: expert e, row r is row e * ne1 + r
            e = t.shape[2] - 1
            got = dequant.read_expert_rows(gf, t.name, e, [1])
            ok3, _ = same_f32(got, _ref_rows(by_name[t.name], [e * t.shape[1] + 1]))
            assert ok3, (path, t.name)
        o = out.setdefault(t.type_name, {"tensors": 0, "values": 0, "max_diff": 0.0})
        o["tensors"] += 1
        o["values"] += sum(len(r) for r in mine) + len(blk["values"])
        o["max_diff"] = max(o["max_diff"], diff)
    return out


def _files():
    files = sorted(glob.glob(os.path.join(MODELS, "*.gguf")))
    files += [f for f in os.environ.get("ICECORE_EXTRA_GGUF", "").split(os.pathsep) if f and os.path.isfile(f)]
    return files


@pytest.mark.parametrize("path", _files() or [None])
def test_model_rows(path):
    if path is None:
        pytest.skip(f"no test models in {MODELS}")
    res = check_file(path)
    assert res, f"no supported tensor types in {path}"


def test_block_fields_q4_k():
    """A Q4_K block's fields put back together give its values."""
    qt = gguf.GGMLQuantizationType.Q4_K
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, size=gguf.GGML_QUANT_SIZES[qt][1], dtype=np.uint8)
    raw[1] &= 0x3B   # keep d and dmin finite and small
    raw[3] &= 0x3B
    fields, values = dequant.DECODERS["Q4_K"](raw.tobytes())
    import struct
    f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]  # noqa: E731
    for k in range(256):
        j = k // 32
        ds = f32(fields["d"] * fields["scales"][j])
        dm = f32(fields["dmin"] * fields["mins"][j])
        assert values[k] == f32(f32(ds * fields["quants"][k]) - dm)
