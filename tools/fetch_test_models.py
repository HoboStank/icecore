"""Download the official test GGUFs (one per model family icecore V1 explains) and check each one's sha256
against the one Hugging Face lists for that file.

Run:  python tools/fetch_test_models.py [--dest DIR] [--only NAME ...]
Default dest: local/models (ignored by git). Standard library only; resumes partial downloads.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# name -> (Hugging Face repo, file, family/architecture it stands for)
TEST_MODELS = {
    "llama": ("hugging-quants/Llama-3.2-1B-Instruct-Q8_0-GGUF", "llama-3.2-1b-instruct-q8_0.gguf", "llama"),
    "qwen2": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf", "qwen2"),
    "qwen3": ("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf", "qwen3"),
    "qwen3moe": ("Qwen/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf", "qwen3moe"),
    "gemma3": ("ggml-org/gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_K_M.gguf", "gemma3"),
    "phi3": ("microsoft/Phi-3-mini-4k-instruct-gguf", "Phi-3-mini-4k-instruct-q4.gguf", "phi3"),
    # floor 10: a tiny base model and a LoRA adapter made for it (llama.cpp's own LoRA tests use this pair)
    "stories": ("ggml-org/stories15M_MOE", "stories15M_MOE-F16.gguf", "llama"),
    "stories-lora": ("ggml-org/stories15M_MOE", "moe_shakespeare15M.gguf", "llama (LoRA adapter)"),
}


def hf_sha256(repo, fname):
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        info = json.load(r)
    for s in info.get("siblings", []):
        if s["rfilename"] == fname:
            return s["lfs"]["sha256"], s["size"]
    raise SystemExit(f"{fname} not listed in {repo}")


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, dest):
    repo, fname, _ = TEST_MODELS[name]
    want, size = hf_sha256(repo, fname)
    os.makedirs(dest, exist_ok=True)
    out = os.path.join(dest, fname)
    if os.path.exists(out) and os.path.getsize(out) == size:
        got = sha256_of(out)
        if got == want:
            print(f"{name}: already here, sha256 ok", flush=True)
            return out
    part = out + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{fname}")
    if have:
        req.add_header("Range", f"bytes={have}-")
    print(f"{name}: downloading {fname} ({size / 1e9:.2f} GB) from {repo}", flush=True)
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as fh:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            fh.write(chunk)
    got = sha256_of(part)
    if got != want:
        raise SystemExit(f"{name}: sha256 MISMATCH, got {got}, want {want}; kept {part} for a look")
    os.replace(part, out)
    print(f"{name}: sha256 ok {want}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=os.path.join(ROOT, "local", "models"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for name in (a.only or TEST_MODELS):
        fetch(name, a.dest)


if __name__ == "__main__":
    sys.exit(main())
