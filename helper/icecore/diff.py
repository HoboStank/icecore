"""Your project: compare a starting model with a fine-tuned file (table by table), or list what a LoRA adapter targets.

Every result is measured on the two files: which tables differ (byte for byte), how many of their bytes and rows
changed, and how far the numbers moved (relative change, worked out from decoded rows). Nothing is estimated.
"""
import os
import re

from . import dequant
from .gguf import read_gguf

CHUNK = 8 << 20


def _changed_bytes(a, b):
    """Count the bytes that differ between two equal-length byte strings (C-speed XOR)."""
    if a == b:
        return 0
    x = (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(len(a), "little")
    return len(a) - x.count(0)


def _rows_changed(fa, fb, ta, tb, row_bytes, n_rows, progress):
    changed_rows, changed_bytes, first_rows = 0, 0, []
    rows_per_chunk = max(1, CHUNK // max(row_bytes, 1))
    fa.seek(ta.offset)
    fb.seek(tb.offset)
    r = 0
    while r < n_rows:
        k = min(rows_per_chunk, n_rows - r)
        a = fa.read(k * row_bytes)
        b = fb.read(k * row_bytes)
        if a != b:
            for i in range(k):
                sa, sb = a[i * row_bytes:(i + 1) * row_bytes], b[i * row_bytes:(i + 1) * row_bytes]
                if sa != sb:
                    changed_rows += 1
                    changed_bytes += _changed_bytes(sa, sb)
                    if len(first_rows) < 64:
                        first_rows.append(r + i)
        r += k
        if progress:
            progress(len(a))
    return changed_rows, changed_bytes, first_rows


def _rel_change(ga, gb, name, rows):
    """How far the numbers moved: |new - old| / |old| over the given rows (decoded from both files)."""
    num = den = 0.0
    va = dequant.read_rows(ga, name, rows)
    vb = dequant.read_rows(gb, name, rows)
    for ra, rb in zip(va, vb):
        for x, y in zip(ra, rb):
            num += (y - x) ** 2
            den += x * x
    return (num ** 0.5) / (den ** 0.5) if den else None


def is_lora(gf):
    return gf.get("general.type") == "adapter" or any(t.name.endswith((".lora_a", ".lora_b")) for t in gf.tensors)


def lora_targets(base_path, lora_path):
    gb = read_gguf(lora_path, load_big_arrays=False)
    ga = read_gguf(base_path, load_big_arrays=False) if base_path else None
    targets = {}
    for t in gb.tensors:
        m = re.match(r"^(.*)\.lora_([ab])$", t.name)
        if m:
            targets.setdefault(m.group(1), {})[m.group(2)] = t
    out = []
    for base, ab in sorted(targets.items()):
        a = ab.get("a")
        row = {"table": base, "rank": a.shape[1] if a is not None and len(a.shape) > 1 else None,
               "lora_a": a.shape if a is not None else None, "lora_b": ab["b"].shape if "b" in ab else None,
               "in_base": (base in ga.by_name) if ga else None,
               "base_shape": ga.by_name[base].shape if ga and base in ga.by_name else None}
        out.append(row)
    return {"kind": "lora", "adapter": os.path.basename(lora_path), "alpha": gb.get("adapter.lora.alpha"),
            "adapter_type": gb.get("adapter.type"), "arch": gb.arch, "targets": out, "n_targets": len(out),
            "base": os.path.basename(base_path) if base_path else None}


def compare(path_a, path_b, progress=None):
    """Table-by-table comparison of two model files (A = starting model, B = your file)."""
    gb_probe = read_gguf(path_b, load_big_arrays=False)
    if is_lora(gb_probe):
        return lora_targets(path_a, path_b)
    ga = read_gguf(path_a, load_big_arrays=False)
    gb = gb_probe
    names_a, names_b = set(ga.by_name), set(gb.by_name)
    total = sum(t.n_bytes or 0 for t in ga.tensors if t.name in names_b)
    done = [0]

    def tick(n):
        done[0] += n
        if progress:
            progress(done[0], total)

    tables, n_changed = [], 0
    with open(path_a, "rb") as fa, open(path_b, "rb") as fb:
        for t in ga.tensors:
            if t.name not in names_b:
                continue
            u = gb.by_name[t.name]
            row = {"table": t.name, "shape": t.shape, "type": t.type_name, "n_bytes": t.n_bytes}
            if u.shape != t.shape or u.type_name != t.type_name:
                row.update(status="reshaped", new_shape=u.shape, new_type=u.type_name)
                n_changed += 1
                tables.append(row)
                tick(t.n_bytes or 0)
                continue
            rb = dequant.row_bytes(t)
            rows, nbytes, first = _rows_changed(fa, fb, t, u, rb, t.n_rows, tick)
            if rows:
                n_changed += 1
                sample = first[:8]
                row.update(status="changed", rows_changed=rows, n_rows=t.n_rows, bytes_changed=nbytes,
                           rel_change=_rel_change(ga, gb, t.name, sample), rel_change_rows=sample)
                tables.append(row)
    only_a = sorted(names_a - names_b)
    only_b = sorted(names_b - names_a)
    return {"kind": "files", "a": os.path.basename(path_a), "b": os.path.basename(path_b),
            "n_tables_a": len(names_a), "n_tables_b": len(names_b), "n_compared": len(names_a & names_b),
            "n_changed": n_changed, "changed": tables, "only_in_a": only_a, "only_in_b": only_b,
            "same_file": os.path.abspath(path_a) == os.path.abspath(path_b)}
