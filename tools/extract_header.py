"""Write a model file's HEADER (metadata and tensor table, never the weights) as the JSON the pages read.

Run:  python tools/extract_header.py MODEL.gguf OUT.json      (needs the dev dependency `gguf`)
The helper produces the same shape live (helper/icecore/api.py); this tool makes the built-in demo snapshot and
test fixtures. Big arrays (the token list, merges) are replaced by their length and a few first entries.
"""
import json
import os
import sys

from gguf import GGUFReader, GGUFValueType

BIG = 64  # arrays longer than this are summarised


def value(f):
    t = f.types[0] if f.types else None
    if t == GGUFValueType.ARRAY:
        sub = f.types[1] if len(f.types) > 1 else None
        n = len(f.data)
        idx = f.data if n <= BIG else f.data[:8]
        if sub == GGUFValueType.STRING:
            vals = [bytes(f.parts[i]).decode("utf-8", "replace") for i in idx]
        else:
            vals = [f.parts[i].tolist()[0] for i in idx]
        if n <= BIG:
            return vals
        return {"array_len": n, "first": vals, "type": sub.name if sub else None}
    if t == GGUFValueType.STRING:
        s = bytes(f.parts[f.data[0]]).decode("utf-8", "replace")
        return s if len(s) <= 2000 else {"string_len": len(s)}
    return f.parts[f.data[0]].tolist()[0]


def header(path):
    r = GGUFReader(path, "r")
    meta = {k: value(f) for k, f in r.fields.items() if not k.startswith("GGUF.")}
    tensors = [[t.name, [int(x) for x in t.shape], t.tensor_type.name, int(t.n_elements), int(t.n_bytes),
                int(t.data_offset)] for t in r.tensors]
    return {"file_name": os.path.basename(path), "file_bytes": os.path.getsize(path), "gguf_version": int(r.fields["GGUF.version"].parts[-1][0]),
            "metadata": meta, "tensor_fields": ["name", "shape", "type", "n_elements", "n_bytes", "offset"],
            "tensors": tensors}


if __name__ == "__main__":
    h = header(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as fh:
        json.dump(h, fh, ensure_ascii=False, separators=(",", ":"))
    print(sys.argv[2], len(h["metadata"]), "keys", len(h["tensors"]), "tensors", h["metadata"].get("general.name"))
