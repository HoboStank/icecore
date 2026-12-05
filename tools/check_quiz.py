"""M5-3 check: every right answer the quiz gives (web/src/quiz.js run in Node by tools/quiz_dump.js) against the model
file itself, worked out here separately with the `gguf` package.

    uv run --group dev python tools/check_quiz.py MODEL.gguf HEADER.json [MODEL.gguf HEADER.json ...]

Pass = the quiz builds questions for every family and every right answer equals the file's own value.
"""
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

from gguf import GGUFReader

HERE = os.path.dirname(os.path.abspath(__file__))


def kv(r, key):
    f = r.fields.get(key)
    if f is None:
        return None
    if f.types[0].name == "ARRAY":
        return len(f.data)
    v = f.parts[f.data[0]]
    return bytes(v).decode() if f.types[0].name == "STRING" else v.tolist()[0]


def truth(path):
    r = GGUFReader(path)
    a = kv(r, "general.architecture")
    K = lambda k: kv(r, f"{a}.{k}")
    ts = r.tensors
    by_type = defaultdict(lambda: [0, 0])
    for t in ts:
        by_type[t.tensor_type.name][0] += int(t.n_bytes)
        by_type[t.tensor_type.name][1] += int(t.n_elements)
    top = max(by_type.items(), key=lambda x: x[1][0])
    names = {t.name for t in ts}
    n_layer = K("block_count")
    lin = sum(1 for il in range(n_layer) if any(n.startswith(f"blk.{il}.ssm_") for n in names)
              and not any(re.match(rf"blk\.{il}\.attn_(q|k|v|qkv)\.weight$", n) for n in names))
    hd, hkv = K("attention.head_count"), K("attention.head_count_kv")
    f = lambda n: f"{n:,}"
    return a, {
        "How many layers": f(n_layer),
        "How many numbers describe each word": f(K("embedding_length")),
        "How many different tokens": f(kv(r, "tokenizer.ggml.tokens")),
        "Which table is the biggest": max(ts, key=lambda t: int(t.n_bytes)).name,
        "Which storage type holds most": top[0],
        "About how many bits does one": f"{top[1][0] * 8 / top[1][1]:.2f}",
        "How many experts does each": f(K("expert_count")) if K("expert_count") else None,
        "How many experts wake up": f(K("expert_used_count")) if K("expert_used_count") else None,
        "Does every word use every number": "Yes: it is a dense model" if not any("_exps" in n for n in names) else None,
        "How many question (query) heads share": f(hd // hkv) if isinstance(hd, int) and isinstance(hkv, int) and hd != hkv else None,
        "What is the longest text": f(K("context_length")),
        "Does it have its own output table": "Its own output table" if "output.weight" in names else "It reuses the input table",
        "How many layers use fast memory": f(lin) if lin else None,
        "How many tables (tensors)": f(len(ts)),
    }


def main(args):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok_all, total = True, 0
    for gg, hdr in zip(args[0::2], args[1::2]):
        arch, want = truth(gg)
        qs = json.loads(subprocess.run(["node", os.path.join(HERE, "quiz_dump.js"), hdr], capture_output=True, text=True,
                                       encoding="utf-8", check=True).stdout)
        bad, unknown = [], []
        for q in qs:
            key = next((k for k in sorted(want, key=len, reverse=True) if re.sub("<[^>]+>", "", q["q"]).startswith(k)), None)
            if key is None:
                unknown.append(q["q"])
            elif want[key] != q["right"]:
                bad.append((key, q["right"], want[key]))
        ok = not bad and not unknown and len(qs) >= 8
        ok_all &= ok
        total += len(qs)
        print(f"{'PASS' if ok else 'FAIL'} {os.path.basename(gg)} [{arch}]: {len(qs)} questions, {len(qs) - len(bad) - len(unknown)} right answers equal the file"
              + (f"; WRONG {bad}" if bad else "") + (f"; not checked {unknown}" if unknown else ""))
    print(f"M5-3 {'PASS' if ok_all else 'FAIL'}: {len(args) // 2} families, {total} questions")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
