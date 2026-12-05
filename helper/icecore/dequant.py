"""Decode real rows and blocks of a tensor, straight from the file (standard library only).

The values are the same as `gguf.quants.dequantize` gives (checked to max difference 0 as float32 in
tests/test_dequant.py): every step numpy does in float32 is rounded to float32 here too. A product or sum of two
float32 numbers worked out in Python's double precision and then rounded to float32 is exactly the float32 result,
so the numbers match bit for bit.

    read_rows(gf, "blk.0.attn_q.weight", [0, 5])      -> [[ne0 floats], [ne0 floats]]
    read_expert_rows(gf, "blk.0.ffn_up_exps.weight", expert=3, rows=[0])
    read_block(gf, "blk.0.attn_q.weight", 0)          -> raw bytes (hex), the decoded fields, the values

A "row" is ne0 values (the first number of the shape). For a 3-D expert tensor [ne0, ne1, n_expert] the row index
runs over ne1 * n_expert: expert e, row r is row e * ne1 + r.
"""
import struct
from array import array

from .gguf import GGML_TYPES, TYPE_BY_NAME, GGUFError, QK_K, read_tensor_bytes

_F32 = struct.Struct("<f")
_U32 = struct.Struct("<I")
FLOAT_GROUP = 32   # read_block on a plain float tensor (F32/F16/BF16) shows this many values as one "block"


def _r32(vals):
    """Round a list of Python floats to float32 (round to nearest even, as numpy does)."""
    return array("f", vals).tolist()


def _f32(x):
    return _F32.unpack(_F32.pack(x))[0]


def _f16(b, i=0):
    return struct.unpack_from("<e", b, i)[0]


def _bits_to_f32(u):
    return _F32.unpack(_U32.pack(u & 0xFFFFFFFF))[0]


# ---- one decoder per type: bytes of ONE block -> (fields, values) -------------------------------------------------

def _dec_f32(b):
    vals = list(struct.unpack(f"<{len(b) // 4}f", b))
    return {"layout": "4 bytes per value: 1 sign bit, 8 exponent bits, 23 mantissa bits"}, vals


def _dec_f16(b):
    vals = list(struct.unpack(f"<{len(b) // 2}e", b))
    return {"layout": "2 bytes per value: 1 sign bit, 5 exponent bits, 10 mantissa bits"}, vals


def _dec_bf16(b):
    n = len(b) // 2
    vals = [_bits_to_f32(u << 16) for u in struct.unpack(f"<{n}H", b)]
    return {"layout": "2 bytes per value: the top half of a float32 (1 sign, 8 exponent, 7 mantissa bits)"}, vals


def _dec_q8_0(b):
    d = _f16(b, 0)
    q = list(struct.unpack_from("<32b", b, 2))
    return {"d": d, "quants": q, "formula": "value = d * q"}, _r32([x * d for x in q])


def _nibbles_lo_hi(qs):
    """ggml's 4-bit order for 32-value blocks: first the low nibbles of all bytes, then the high nibbles."""
    return [x & 0x0F for x in qs] + [x >> 4 for x in qs]


def _dec_q4_0(b):
    d = _f16(b, 0)
    q = [x - 8 for x in _nibbles_lo_hi(b[2:18])]
    return {"d": d, "quants": q, "formula": "value = d * (q - 8); quants shown with the 8 taken off"}, \
        _r32([d * x for x in q])


def _dec_q4_1(b):
    d, m = _f16(b, 0), _f16(b, 2)
    q = _nibbles_lo_hi(b[4:20])
    dq = _r32([d * x for x in q])
    return {"d": d, "m": m, "quants": q, "formula": "value = d * q + m"}, _r32([x + m for x in dq])


def _q5_quants(qh_bytes, qs):
    qh = _U32.unpack(qh_bytes)[0]
    lo = _nibbles_lo_hi(qs)
    return [lo[i] | (((qh >> i) & 1) << 4) for i in range(32)]


def _dec_q5_0(b):
    d = _f16(b, 0)
    q = [x - 16 for x in _q5_quants(b[2:6], b[6:22])]
    return {"d": d, "qh_hex": b[2:6].hex(), "quants": q,
            "formula": "value = d * (q - 16); q is 4 low bits plus 1 high bit; quants shown with the 16 taken off"}, \
        _r32([d * x for x in q])


def _dec_q5_1(b):
    d, m = _f16(b, 0), _f16(b, 2)
    q = _q5_quants(b[4:8], b[8:24])
    dq = _r32([d * x for x in q])
    return {"d": d, "m": m, "qh_hex": b[4:8].hex(), "quants": q, "formula": "value = d * q + m"}, \
        _r32([x + m for x in dq])


def _dec_q2_k(b):
    scales = b[0:16]
    qs = b[16:80]
    d, dmin = _f16(b, 80), _f16(b, 82)
    sc = [x & 0xF for x in scales]
    mn = [x >> 4 for x in scales]
    dl = _r32([d * x for x in sc])
    ml = _r32([dmin * x for x in mn])
    q = [0] * QK_K
    for g in range(2):
        for j in range(4):
            for i in range(32):
                q[g * 128 + j * 32 + i] = (qs[g * 32 + i] >> (2 * j)) & 3
    prod = _r32([dl[k // 16] * q[k] for k in range(QK_K)])
    vals = _r32([prod[k] - ml[k // 16] for k in range(QK_K)])
    return {"d": d, "dmin": dmin, "scales": sc, "mins": mn, "sub_block_size": 16, "quants": q,
            "formula": "value = (d * scale) * q - (dmin * min), per 16-value sub-block"}, vals


def _dec_q3_k(b):
    hmask = b[0:32]
    qs = b[32:96]
    s = b[96:108]
    d = _f16(b, 108)
    lsc = [(s[k] & 0xF) if k < 8 else (s[k - 8] >> 4) for k in range(16)]
    hsc = [(s[8 + (k % 4)] >> (2 * (k // 4))) & 3 for k in range(16)]
    sc = [(lsc[k] | (hsc[k] << 4)) - 32 for k in range(16)]
    dl = _r32([d * x for x in sc])
    q = [0] * QK_K
    for g in range(2):
        for j in range(4):
            for i in range(32):
                k = g * 128 + j * 32 + i
                low = (qs[g * 32 + i] >> (2 * j)) & 3
                hbit = (hmask[i] >> (k // 32)) & 1
                q[k] = low - ((hbit ^ 1) << 2)
    vals = _r32([dl[k // 16] * q[k] for k in range(QK_K)])
    return {"d": d, "scales": sc, "sub_block_size": 16, "quants": q,
            "formula": "value = (d * scale) * q, per 16-value sub-block; q = 2 low bits minus 4 if the mask bit is 0"}, vals


def _k_scale_min(s):
    """Q4_K / Q5_K: the 12 scale bytes hold 8 six-bit scales and 8 six-bit mins."""
    sc = [s[j] & 0x3F for j in range(4)] + [(s[8 + j] & 0x0F) | ((s[j] >> 2) & 0x30) for j in range(4)]
    mn = [s[4 + j] & 0x3F for j in range(4)] + [(s[8 + j] >> 4) | ((s[4 + j] >> 2) & 0x30) for j in range(4)]
    return sc, mn


def _k_values(d, dmin, sc, mn, q):
    ds = _r32([d * x for x in sc])
    dm = _r32([dmin * x for x in mn])
    prod = _r32([ds[k // 32] * q[k] for k in range(QK_K)])
    return _r32([prod[k] - dm[k // 32] for k in range(QK_K)])


def _dec_q4_k(b):
    d, dmin = _f16(b, 0), _f16(b, 2)
    sc, mn = _k_scale_min(b[4:16])
    qs = b[16:144]
    q = [0] * QK_K
    for g in range(4):
        for s in range(2):
            for i in range(32):
                q[g * 64 + s * 32 + i] = (qs[g * 32 + i] >> (4 * s)) & 0xF
    return {"d": d, "dmin": dmin, "scales": sc, "mins": mn, "sub_block_size": 32, "quants": q,
            "formula": "value = (d * scale) * q - (dmin * min), per 32-value sub-block"}, \
        _k_values(d, dmin, sc, mn, q)


def _dec_q5_k(b):
    d, dmin = _f16(b, 0), _f16(b, 2)
    sc, mn = _k_scale_min(b[4:16])
    qh = b[16:48]
    qs = b[48:176]
    q = [0] * QK_K
    for g in range(4):
        for s in range(2):
            j = g * 2 + s
            for i in range(32):
                q[j * 32 + i] = ((qs[g * 32 + i] >> (4 * s)) & 0xF) | (((qh[i] >> j) & 1) << 4)
    return {"d": d, "dmin": dmin, "scales": sc, "mins": mn, "sub_block_size": 32, "quants": q,
            "formula": "value = (d * scale) * q - (dmin * min), per 32-value sub-block; q is 4 low bits + 1 high bit"}, \
        _k_values(d, dmin, sc, mn, q)


def _dec_q6_k(b):
    ql = b[0:128]
    qh = b[128:192]
    sc = list(struct.unpack_from("<16b", b, 192))
    d = _f16(b, 208)
    ds = _r32([d * x for x in sc])
    q = [0] * QK_K
    for g in range(2):
        for s in range(2):
            for i in range(64):
                k = g * 128 + s * 64 + i
                q[k] = (ql[g * 64 + i] >> (4 * s)) & 0xF
        for s in range(4):
            for i in range(32):
                k = g * 128 + s * 32 + i
                q[k] |= ((qh[g * 32 + i] >> (2 * s)) & 3) << 4
    q = [x - 32 for x in q]
    vals = _r32([ds[k // 16] * q[k] for k in range(QK_K)])
    return {"d": d, "scales": sc, "sub_block_size": 16, "quants": q,
            "formula": "value = (d * scale) * (q - 32), per 16-value sub-block; quants shown with the 32 taken off"}, vals


_MXFP4_K = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def _dec_mxfp4(b):
    e = b[0]
    bits = (0x00200000 << e) if e < 2 else ((e - 1) << 23)
    d = _bits_to_f32(bits)
    q = _nibbles_lo_hi(b[1:17])
    k = [_MXFP4_K[x] for x in q]
    return {"e": e, "d": d, "codes": q, "quants": k,
            "formula": "value = d * kvalue[code]; d = 2^(e - 128) (shared exponent), kvalues are doubled e2m1 numbers"}, \
        _r32([d * x for x in k])


_IQ4_K = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _dec_iq4_nl(b):
    d = _f16(b, 0)
    q = _nibbles_lo_hi(b[2:18])
    k = [_IQ4_K[x] for x in q]
    return {"d": d, "codes": q, "quants": k, "formula": "value = d * kvalue[code] (a fixed non-linear table)"}, \
        _r32([d * x for x in k])


def _dec_iq4_xs(b):
    d = _f16(b, 0)
    sh = struct.unpack_from("<H", b, 2)[0]
    sl = b[4:8]
    qs = b[8:136]
    sc = []
    for k in range(8):
        lo = (sl[k // 2] >> (4 * (k % 2))) & 0xF
        hi = (sh >> (2 * k)) & 3
        sc.append((lo | (hi << 4)) - 32)
    dl = _r32([d * x for x in sc])
    codes = [0] * QK_K
    for g in range(8):
        for s in range(2):
            for i in range(16):
                codes[g * 32 + s * 16 + i] = (qs[g * 16 + i] >> (4 * s)) & 0xF
    k = [_IQ4_K[x] for x in codes]
    return {"d": d, "scales": sc, "sub_block_size": 32, "codes": codes, "quants": k,
            "formula": "value = (d * scale) * kvalue[code], per 32-value sub-block"}, \
        _r32([dl[i // 32] * k[i] for i in range(QK_K)])


def _dec_tq2_0(b):
    qs = b[0:64]
    d = _f16(b, 64)
    q = [0] * QK_K
    for g in range(2):
        for j in range(4):
            for i in range(32):
                q[g * 128 + j * 32 + i] = ((qs[g * 32 + i] >> (2 * j)) & 3) - 1
    return {"d": d, "quants": q, "formula": "value = d * q, q in -1, 0, 1"}, _r32([d * x for x in q])


DECODERS = {
    "F32": _dec_f32, "F16": _dec_f16, "BF16": _dec_bf16,
    "Q4_0": _dec_q4_0, "Q4_1": _dec_q4_1, "Q5_0": _dec_q5_0, "Q5_1": _dec_q5_1, "Q8_0": _dec_q8_0,
    "Q2_K": _dec_q2_k, "Q3_K": _dec_q3_k, "Q4_K": _dec_q4_k, "Q5_K": _dec_q5_k, "Q6_K": _dec_q6_k,
    "MXFP4": _dec_mxfp4, "IQ4_NL": _dec_iq4_nl, "IQ4_XS": _dec_iq4_xs, "TQ2_0": _dec_tq2_0,
}
SUPPORTED = sorted(DECODERS)


def _tensor(gf, name):
    t = gf.by_name.get(name)
    if t is None:
        raise KeyError(f"no tensor named {name}")
    if t.type_name not in DECODERS:
        raise NotImplementedError(f"decoding {t.type_name} is not supported yet (supported: {', '.join(SUPPORTED)})")
    if gf.byte_order != "<":
        raise NotImplementedError("decoding big-endian GGUF files is not supported")
    return t


def decode_bytes(type_name, data):
    """Decode a run of whole blocks of `type_name` -> list of float values."""
    dec = DECODERS[type_name]
    if type_name in ("F32", "F16", "BF16"):
        return dec(data)[1]
    ts = GGML_TYPES[TYPE_BY_NAME[type_name]][2]
    out = []
    for i in range(0, len(data), ts):
        out.extend(dec(data[i:i + ts])[1])
    return out


def row_bytes(t):
    ne0 = t.shape[0] if t.shape else 1
    if ne0 % t.block_size:
        raise GGUFError(f"{t.name}: row of {ne0} values is not a whole number of {t.type_name} blocks")
    return ne0 // t.block_size * t.type_size


def read_rows(gf, tensor_name, rows):
    """Rows of a tensor (each ne0 values), decoded exactly as the gguf package does. -> list of lists of floats."""
    t = _tensor(gf, tensor_name)
    rb = row_bytes(t)
    n_rows = t.n_rows
    out = []
    for r in rows:
        r = int(r)
        if not 0 <= r < n_rows:
            raise IndexError(f"{tensor_name} has rows 0..{n_rows - 1}, not {r}")
        out.append(decode_bytes(t.type_name, read_tensor_bytes(gf, t, r * rb, rb)))
    return out


def read_expert_rows(gf, tensor_name, expert, rows):
    """Rows of one expert in a 3-D expert tensor [ne0, ne1, n_expert]: expert e, row r is row e * ne1 + r."""
    t = _tensor(gf, tensor_name)
    if len(t.shape) != 3:
        raise ValueError(f"{tensor_name} is not a 3-D expert tensor (shape {t.shape})")
    ne1, n_exp = t.shape[1], t.shape[2]
    if not 0 <= expert < n_exp:
        raise IndexError(f"{tensor_name} has experts 0..{n_exp - 1}, not {expert}")
    for r in rows:
        if not 0 <= r < ne1:
            raise IndexError(f"{tensor_name} has rows 0..{ne1 - 1} per expert, not {r}")
    return read_rows(gf, tensor_name, [expert * ne1 + r for r in rows])


def n_blocks(t):
    if t.type_name in ("F32", "F16", "BF16"):
        return (t.n_elements + FLOAT_GROUP - 1) // FLOAT_GROUP
    return t.n_elements // t.block_size


def read_block(gf, tensor_name, block_index):
    """One storage block, byte by byte: its raw bytes (hex), the decoded fields (d, dmin, scales, mins, quants...)
    and its values. For plain float tensors (F32/F16/BF16) a "block" is a group of FLOAT_GROUP values."""
    t = _tensor(gf, tensor_name)
    nb = n_blocks(t)
    block_index = int(block_index)
    if not 0 <= block_index < nb:
        raise IndexError(f"{tensor_name} has blocks 0..{nb - 1}, not {block_index}")
    if t.type_name in ("F32", "F16", "BF16"):
        start_val = block_index * FLOAT_GROUP
        count = min(FLOAT_GROUP, t.n_elements - start_val)
        start, length, per = start_val * t.type_size, count * t.type_size, 1
    else:
        start_val = block_index * t.block_size
        count = t.block_size
        start, length, per = block_index * t.type_size, t.type_size, t.block_size
    raw = read_tensor_bytes(gf, t, start, length)
    fields, values = DECODERS[t.type_name](raw)
    if t.type_name in ("F32", "F16", "BF16"):
        fields = dict(fields)
        fields["value_hex"] = [raw[i:i + t.type_size][::-1].hex() for i in range(0, len(raw), t.type_size)]
    ne0 = t.shape[0] if t.shape else 1
    return {
        "tensor": t.name, "type": t.type_name, "block_index": block_index, "n_blocks": nb,
        "values_per_block": per if per > 1 else FLOAT_GROUP, "bytes_per_block": t.type_size if per > 1 else
        FLOAT_GROUP * t.type_size, "file_offset": t.offset + start,
        "row": start_val // ne0, "first_column": start_val % ne0, "n_values": count,
        "raw_hex": raw.hex(), "fields": fields, "values": values,
    }
