"""M3-1 check: the block map the page builds (web/src/arch.js, run in Node by tools/blockmap_dump.js) against the
model file itself, read by the `gguf` package. Per layer: the token mixer (attention / fast memory), whether
attention looks back only a window, and the thinking half (dense / experts). Also the layer count.

    uv run --group dev python tools/check_blockmap.py MODEL.gguf HEADER.json [MODEL.gguf HEADER.json ...]

The window rule is llama.cpp b13019's (src/llama-hparams.cpp set_swa_pattern; gemma3.cpp: period 6; phi3.cpp:
window switched off), written out here on its own so the check doesn't reuse the page's code.
"""
import json
import os
import re
import subprocess
import sys

from gguf import GGUFReader

HERE = os.path.dirname(os.path.abspath(__file__))


def field(r, key):
    f = r.fields.get(key)
    if f is None:
        return None
    if len(f.data) == 1 and len(f.types) == 1:
        v = f.parts[f.data[0]]
        return bytes(v).decode() if f.types[0].name == "STRING" else v.tolist()[0]
    return [f.parts[i].tolist()[0] for i in f.data]


def expected(path):
    r = GGUFReader(path)
    arch = field(r, "general.architecture")
    n = field(r, f"{arch}.block_count")
    names = [t.name for t in r.tensors]
    window = field(r, f"{arch}.attention.sliding_window")
    pattern = field(r, f"{arch}.attention.sliding_window_pattern")
    layers = []
    for il in range(n):
        mine = [x[len(f"blk.{il}."):] for x in names if x.startswith(f"blk.{il}.")]
        attn = any(re.match(r"attn_(q|k|v|qkv)\.weight$", x) for x in mine)
        ssm = any(x.startswith("ssm_") for x in mine)
        mixer = "attention" if attn else "linear" if ssm else "none"
        w = 0
        if mixer == "attention" and window:
            if isinstance(pattern, list):
                w = window if pattern[il] else 0
            elif arch == "phi3":
                w = 0
            else:
                p = pattern if isinstance(pattern, int) else 6 if arch == "gemma3" else None
                if p is not None:
                    w = window if (p == 0 or il % p < p - 1) else 0
        ffn = "experts" if any(x.startswith("ffn_gate_exps") or x.startswith("ffn_up_exps") for x in mine) else \
            "dense" if any(re.match(r"ffn_(gate|up|down)\.weight$", x) for x in mine) else "none"
        layers.append([mixer, w, ffn])
    return arch, n, layers


def page(header):
    out = subprocess.run(["node", os.path.join(HERE, "blockmap_dump.js"), header], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def summary(layers):
    from collections import Counter
    return ", ".join(f"{k}: {v}" for k, v in Counter(f"{m}{' (window ' + str(w) + ')' if w else ''} + {f}" for m, w, f in layers).items())


def main(args):
    pairs = list(zip(args[0::2], args[1::2]))
    ok_all = True
    for gg, hdr in pairs:
        arch, n, exp = expected(gg)
        got = page(hdr)
        bad = [i for i in range(max(len(exp), len(got["layers"]))) if i >= len(exp) or i >= len(got["layers"]) or exp[i] != got["layers"][i]]
        ok = got["n_layers"] == n and not bad
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'} {os.path.basename(gg)} [{arch}]: {got['n_layers']} layers (file {n}); {summary(got['layers'])}"
              + (f"; differs at layers {bad[:10]}: page {[got['layers'][i] for i in bad[:3] if i < len(got['layers'])]} file {[exp[i] for i in bad[:3] if i < len(exp)]}" if bad else ""))
    print(f"M3-1 {'PASS' if ok_all else 'FAIL'}: {sum(1 for _ in pairs)} families checked")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
