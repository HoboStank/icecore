"""M1-4 check: icecore-probe tokenize against the official llama-tokenize of the same llama.cpp build.

  python probe/check_tokenize.py --probe PROBE_EXE --llama-dir DIR --out RESULT.json MODEL [MODEL ...]

DIR holds llama-tokenize and the release libraries. Each sentence goes to llama-tokenize alone, as a file with
exactly its bytes (-f, --ids), and to the probe as one line of a --file; both use llama-tokenize's defaults
(BOS when the model asks for it, special tokens parsed, \\n-style escapes processed). The ids must be equal.
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

SENTENCES = [
    "Hello, world! How are you today?",
    "The price rose 12.5% to $1,234.56 on 2026-12-06 at 05:30.",
    "Café, naïve, façade, jalapeño, Zürich, São Paulo, Ångström.",
    "Emoji test: 😀🎉👍🏽 and a family 👨‍👩‍👧 in one line.",
    "def add(a, b):    return a + b  # adds two numbers",
    "    four leading spaces, then text",
    "  two leading spaces and trailing spaces   ",
    "for (int i = 0; i < n; ++i) { sum += x[i] * 2; }",
    "日本語のテキストと中文的句子，还有한국어 문장도 있습니다.",
    "Привет, мир! Γειά σου κόσμε! مرحبا بالعالم",
    "Numbers: 0 1 22 333 4444 55555 666666 7777777 3.14159 1e-9 -42",
    "\"Quotes\" and 'single quotes' and `backticks` -- dashes — and … ellipsis",
    "URL https://example.com/path?q=1&x=y#frag and email someone@example.org",
    "line one\\nline two\\ttabbed",
    "<html><body><p class=\"x\">Hi &amp; bye</p></body></html>",
]


def run(cmd, env):
    p = subprocess.run(cmd, capture_output=True, env=env)
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


def parse_ids(text):
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            inner = line[1:-1].strip()
            return [int(x) for x in inner.split(",")] if inner else []
    raise ValueError("no id list in llama-tokenize output: " + text[:200])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--llama-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("models", nargs="+")
    a = ap.parse_args(argv)
    a.probe = os.path.abspath(a.probe)
    exe = ".exe" if os.name == "nt" else ""
    tok = os.path.join(a.llama_dir, "llama-tokenize" + exe)
    env = dict(os.environ)
    env["PATH"] = a.llama_dir + os.pathsep + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = a.llama_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    result = {"check": "M1-4 tokenize", "llama_tokenize": tok, "probe": a.probe, "sentences": SENTENCES,
              "models": [], "matched": 0, "total": 0}
    with tempfile.TemporaryDirectory() as td:
        lines = os.path.join(td, "all.txt")
        with open(lines, "wb") as f:
            f.write("\n".join(SENTENCES).encode("utf-8") + b"\n")
        for model in a.models:
            rc, out, err = run([a.probe, "tokenize", "-m", model, "--file", lines, "--llama-dir", a.llama_dir], env)
            pj = json.loads(out)
            if not pj.get("ok"):
                raise SystemExit("probe failed on %s: %s" % (model, pj.get("error")))
            rows = []
            for i, s in enumerate(SENTENCES):
                one = os.path.join(td, "s%d.txt" % i)
                with open(one, "wb") as f:
                    f.write(s.encode("utf-8"))
                rc, out, err = run([tok, "-m", model, "-f", one, "--ids", "--log-disable"], env)
                if rc != 0:
                    raise SystemExit("llama-tokenize failed (%d): %s" % (rc, err[-500:]))
                ref = parse_ids(out)
                got = pj["texts"][i]["ids"]
                same = ref == got
                rows.append({"sentence": i, "match": same, "n_tokens": len(ref), "llama_tokenize": ref,
                             "probe": got, "probe_pieces": [t["piece"] for t in pj["texts"][i]["tokens"]]})
                result["total"] += 1
                result["matched"] += int(same)
            result["models"].append({"model": model, "arch": pj["arch"], "settings": pj["settings"],
                                     "matched": sum(r["match"] for r in rows), "of": len(rows), "rows": rows})
    result["pass"] = result["matched"] == result["total"] == 15 * len(a.models)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    for m in result["models"]:
        print("%s (%s): %d of %d" % (os.path.basename(m["model"]), m["arch"], m["matched"], m["of"]))
    print("total %d of %d -> %s" % (result["matched"], result["total"], "PASS" if result["pass"] else "FAIL"))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
