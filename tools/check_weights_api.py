"""M3-3 and M5-1 check: the numbers the pages show (from the running helper's /api/rows and /api/block, the same calls the
neuron page and the storage page make) against the `gguf` package's own dequantization of the same bytes.

    uv run --group dev python tools/check_weights_api.py http://127.0.0.1:8710 CASES.json

CASES.json: [{"id": helper model id, "path": file, "t": tensor, "row": r | "column": k, "expert": e | "block": i}, ...]
Pass = max difference 0 on every case, for at least 3 quant types per page.
"""
import json
import sys
import urllib.parse
import urllib.request

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


def api(base, path):
    with urllib.request.urlopen(base + path, timeout=120) as r:
        return json.load(r)


def main(base, cases_file):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cases = json.load(open(cases_file, encoding="utf-8"))
    readers = {}
    types = {"neuron": set(), "storage": set()}
    bad = 0
    for c in cases:
        r = readers.setdefault(c["path"], GGUFReader(c["path"]))
        t = next(x for x in r.tensors if x.name == c["t"])
        q = f"/api/{'block' if 'block' in c else 'rows'}?id={c['id']}&t={urllib.parse.quote(c['t'])}"
        data = t.data
        if "block" in c:
            got = api(base, q + f"&i={c['block']}")
            raw = np.asarray(data).reshape(-1)
            n = got["bytes_per_block"]
            ref = dequantize(raw.view(np.uint8)[c["block"] * n:(c["block"] + 1) * n] if raw.dtype == np.uint8 else
                             raw[c["block"] * got["values_per_block"]:(c["block"] + 1) * got["values_per_block"]], t.tensor_type).reshape(-1)
            mine = np.array(got["values"], dtype=np.float64)
            page, what = "storage", f"block {c['block']}"
        elif "column" in c:
            got = api(base, q + f"&column={c['column']}" + (f"&expert={c['expert']}" if "expert" in c else ""))
            sl = data[c["expert"]] if "expert" in c else data
            ref = dequantize(np.asarray(sl), t.tensor_type).reshape(-1, t.shape[0])[:, c["column"]]
            mine = np.array(got["column"], dtype=np.float64)
            page, what = "neuron", f"column {c['column']}" + (f" of expert {c['expert']}" if "expert" in c else "")
        else:
            got = api(base, q + f"&rows={c['row']}")
            flat = np.asarray(data).reshape(-1, np.asarray(data).shape[-1])
            ref = dequantize(flat[c["row"]:c["row"] + 1], t.tensor_type).reshape(-1)
            mine = np.array(got["rows"][0], dtype=np.float64)
            page, what = "neuron", f"row {c['row']}"
        ref = ref.astype(np.float64)
        same = mine.shape == ref.shape
        d = float(np.max(np.abs(mine - ref))) if same else float("inf")
        ok = same and d == 0.0
        bad += not ok
        types[page].add(t.tensor_type.name)
        print(f"{'PASS' if ok else 'FAIL'} [{page}] {c['t']} ({t.tensor_type.name}) {what}: {mine.size} values, max difference {d}")
    for page, mark in (("neuron", "M3-3"), ("storage", "M5-1")):
        n_t = len(types[page])
        good = bad == 0 and n_t >= 3
        print(f"{mark} {'PASS' if good else 'FAIL'}: {page} page, quant types {sorted(types[page])}, all differences 0: {bad == 0}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
