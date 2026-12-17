"""Run icecore-probe (C++, on llama.cpp's own library) and return its JSON answer.

    from icecore import probe
    exe = probe.find_probe(home)              # None if it is not there
    d = probe.trace(model, "The capital of France is", home=home, ngl=99, top=10)
    d = probe.tokenize(model, "Hello", home=home)              # or texts=[...]
    d = probe.weights(model, "blk.0.attn_q.weight", [0, 1], home=home)

Where the probe is looked for, in order: env ICECORE_PROBE (a file), <home>/probe/, <home>/llama/ (it can ship next
to llama.cpp's libraries), then probe/build/ in a source checkout. llama.cpp's libraries are found from env
ICECORE_LLAMA_DIR, then <home>/llama/, then the probe's own folder. Every answer is the probe's JSON as a dict; a
failure raises ProbeError with the probe's plain message. Standard library only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

from . import cardcheck, winrt

EXE_NAME = "icecore-probe.exe" if sys.platform == "win32" else "icecore-probe"
LIB_NAME = "llama.dll" if sys.platform == "win32" else "libllama.so"
_REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


class ProbeError(RuntimeError):
    """The probe is missing, failed, or answered {"ok": false, "error": ...}."""


def find_probe(home=None):
    """Path of the icecore-probe binary, or None."""
    env = os.environ.get("ICECORE_PROBE")
    if env:
        return env if os.path.isfile(env) else None
    places = []
    if home:
        places += [os.path.join(home, "probe"), os.path.join(home, "llama")]
    places += [os.path.join(_REPO, "probe", "build"), os.path.join(_REPO, "probe", "build", "Release"),
               os.path.join(_REPO, "probe", "build", "bin")]
    for d in places:
        p = os.path.join(d, EXE_NAME)
        if os.path.isfile(p):
            return p
    return None


def find_llama_dir(home=None, exe=None):
    """Folder with llama.cpp's shared libraries (llama.dll / libllama.so and the ggml backends), or None."""
    places = []
    env = os.environ.get("ICECORE_LLAMA_DIR")
    if env:
        places.append(env)
    if home:
        places.append(os.path.join(home, "llama"))
    if exe:
        places.append(os.path.dirname(os.path.abspath(exe)))
    for d in places:
        if os.path.isfile(os.path.join(d, LIB_NAME)):
            return d
    return None


def run(args, home=None, llama_dir=None, timeout=1800):
    """Run the probe with these arguments (the command first) and return its JSON answer as a dict."""
    exe = find_probe(home)
    if not exe:
        raise ProbeError("icecore-probe was not found (looked in ICECORE_PROBE, <home>/probe, <home>/llama and "
                         "probe/build)")
    lib = llama_dir or find_llama_dir(home, exe)
    try:
        winrt.check(os.path.dirname(exe), lib)
    except RuntimeError as e:
        raise ProbeError(str(e)) from None
    env = dict(os.environ)
    cmd = [exe] + [str(a) for a in args] + (load_mode_args() if args and args[0] in LOADS_WEIGHTS else [])
    if lib:
        # Windows finds DLLs on PATH, Linux on LD_LIBRARY_PATH; --llama-dir tells ggml where the backends are
        env["PATH"] = lib + os.pathsep + env.get("PATH", "")
        if sys.platform != "win32":
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [lib, env.get("LD_LIBRARY_PATH")]))  # an empty entry is "here"
        cmd += ["--llama-dir", lib]
    with tempfile.TemporaryDirectory(prefix="icecore-probe-") as td:
        out = os.path.join(td, "out.json")
        cmd += ["--out", out]
        try:
            p = subprocess.run(cmd, capture_output=True, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ProbeError("icecore-probe took longer than %d s and was stopped" % timeout) from None
        except OSError as e:
            raise ProbeError("icecore-probe could not start: %s" % e) from None
        text = None
        if os.path.isfile(out):
            with open(out, "rb") as f:
                text = f.read().decode("utf-8")
        elif p.stdout.strip():
            text = p.stdout.decode("utf-8", "replace")
    said = (text or "") + p.stderr.decode("utf-8", "replace")
    try:
        d = json.loads(text) if text else None
    except ValueError:
        d = None
    if d is None and cardcheck.is_card_failure(said):     # llama.cpp gave up before the probe could answer
        raise ProbeError(cardcheck.failed(lib))
    if not text:
        hint = winrt.explain(p.returncode, os.path.dirname(exe), lib)
        if hint:
            raise ProbeError(hint)
        tail = p.stderr.decode("utf-8", "replace").strip()[-600:]
        raise ProbeError("icecore-probe stopped (exit code %d) without an answer%s" %
                         (p.returncode, (": " + tail) if tail else ""))
    if d is None:
        raise ProbeError("icecore-probe stopped (exit code %d) and its answer can't be read: %r" % (p.returncode, text[:200]))
    if d.get("crash") == "card":
        raise ProbeError(cardcheck.failed(lib, d.get("why")))
    if not d.get("ok", False):
        raise ProbeError(in_plain_words(d.get("error")) or "icecore-probe failed (exit code %d)" % p.returncode)
    return d


def version(home=None):
    return run(["version"], home=home)


def devices(home=None, llama_dir=None, timeout=60):
    """Every device llama.cpp finds: name ("CUDA0"), description, type, memory, bus_id ("0000:01:00.0", or None)."""
    return run(["devices"], home=home, llama_dir=llama_dir, timeout=timeout)["devices"]


def knows_plans(home=None, llama_dir=None):
    """Can this probe follow a plan that splits a model (-ot)? icecore 1.0.1's can't. It got `devices` at the same time."""
    try:
        devices(home=home, llama_dir=llama_dir)
    except ProbeError as e:
        return "unknown command" not in str(e)
    return True


def tokenize(model, text=None, texts=None, home=None, no_bos=False, parse_special=True, escapes=True):
    """The model's own tokenizer, with llama-tokenize's defaults. Give text (one string) or texts (a list)."""
    extra = (["--no-bos"] if no_bos else []) + ([] if parse_special else ["--no-parse-special"]) + \
            ([] if escapes else ["--no-escape"])
    if texts is not None:
        if any("\n" in t or "\r" in t for t in texts):
            raise ProbeError("each text must be one line (use text= for one text with line breaks)")
        with tempfile.TemporaryDirectory(prefix="icecore-tok-") as td:
            path = os.path.join(td, "texts.txt")
            with open(path, "wb") as f:
                f.write("\n".join(texts).encode("utf-8") + b"\n")
            return run(["tokenize", "-m", model, "--file", path] + extra, home=home)
    if text is None:
        raise ProbeError("tokenize needs text or texts")
    return run(["tokenize", "-m", model, "-p", text] + extra, home=home)


def chat(model, messages, home=None):
    """The chat template at work: the messages rendered as a Live request renders them (thinking on and off), each cut
    into tokens, and which of llama.cpp's built-in templates give the same text (icecore-probe `chat`)."""
    msgs = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    if not msgs:
        raise ProbeError("chat needs at least one message")
    with tempfile.TemporaryDirectory(prefix="icecore-chat-") as td:
        path = os.path.join(td, "request.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"messages": msgs}, f, ensure_ascii=False)
        return run(["chat", "-m", model, "--file", path], home=home)


def eval_run(model, job, home=None, ngl=99, ctx=4096, n_cpu_moe=0, override_tensor="", flash_attn="auto", timeout=1800):
    """Floor 11, the inspector (icecore-probe `eval`): perplexity on job["text"], and job["questions"] answered greedily
    with each known answer scored word by word. The job goes through a file, byte for byte."""
    args = ["eval", "-m", model, "-ngl", ngl, "-c", ctx, "-fa", flash_attn]
    if n_cpu_moe:
        args += ["--n-cpu-moe", n_cpu_moe]
    if override_tensor:
        args += ["-ot", override_tensor]
    with tempfile.TemporaryDirectory(prefix="icecore-eval-") as td:
        path = os.path.join(td, "job.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(job, f, ensure_ascii=False)
        return run(args + ["--file", path], home=home, timeout=timeout)


def grade(answer, known):
    """Does the model's answer contain the known answer? Case and surrounding punctuation are ignored. Returns
    (passed, how) so the page can say exactly what was checked."""
    norm = lambda t: " ".join("".join(c.lower() if c.isalnum() else " " for c in t).split())
    a, k = norm(answer or ""), norm(known or "")
    return (bool(k) and (" " + k + " ") in (" " + a + " ")), \
        "the answer contains the known answer as whole words, ignoring case and punctuation"


def roads(type_name="q4_K", mib=512, home=None, timeout=300):
    """Floor 0, the memory roads (icecore-probe `roads`, no model loaded): how fast each device reads its own memory,
    timed with one table times one column (the step writing a word is made of), and each card's link."""
    return run(["roads", "--type", str(type_name), "--mib", int(mib)], home=home, timeout=timeout)


def trace(model, prompt, home=None, ngl=99, top=10, chat=False, ctx=2048, batch=512, ubatch=512, flash_attn="auto",
          n_cpu_moe=0, override_tensor="", threads=0, split="server", all_outputs=False, check=True, timeout=1800):
    """One prompt through the model: tokens, per-layer router picks and output sizes, top-K next words.

    Defaults read the prompt exactly as llama-server does (split="server": the same graph runs; output only at the
    last token, so the last layer runs only that token and earlier tokens show null there). all_outputs=True runs
    every token through the last layer too (the full grid; the next-word numbers can then differ slightly for
    batch-sensitive models). check=True runs the prompt a second time without observing and reports in
    observation_check whether every logit came out identical.
    """
    args = ["trace", "-m", model, "-ngl", ngl, "--top", top, "-c", ctx, "-b", batch, "-ub", ubatch,
            "-fa", flash_attn, "--split", split]
    if chat:
        args.append("--chat")
    if all_outputs:
        args.append("--all-outputs")
    if not check:
        args.append("--no-check")
    if n_cpu_moe:
        args += ["--n-cpu-moe", n_cpu_moe]
    if override_tensor:
        args += ["-ot", override_tensor]
    if threads:
        args += ["--threads", threads]
    # the prompt goes through a file, so any text (line breaks, quotes, any language) arrives byte for byte
    with tempfile.TemporaryDirectory(prefix="icecore-trace-") as td:
        path = os.path.join(td, "prompt.txt")
        with open(path, "wb") as f:
            f.write(prompt.encode("utf-8"))
        return run(args + ["--file", path], home=home, timeout=timeout)


def weights(model, tensor, rows, home=None):
    """Real rows of a tensor, decoded with ggml's own decoders (values as floats)."""
    rows = [int(r) for r in rows]
    if not rows:
        raise ProbeError("weights needs at least one row")
    return run(["weights", "-m", model, "-t", tensor, "--rows", ",".join(str(r) for r in rows)], home=home)


def lora_run(model, job, home=None, ngl=99, ctx=4096, n_cpu_moe=0, override_tensor="", flash_attn="auto", timeout=900):
    """Floor 10, the renovation (icecore-probe `lora`): job["prompt"] answered greedily with the adapter job["lora"] at
    each of job["scales"] (0 = the base model alone), and the base model's answer scored word by word at every scale.
    The job goes through a file, byte for byte."""
    args = ["lora", "-m", model, "-ngl", ngl, "-c", ctx, "-fa", flash_attn]
    if n_cpu_moe:
        args += ["--n-cpu-moe", n_cpu_moe]
    if override_tensor:
        args += ["-ot", override_tensor]
    with tempfile.TemporaryDirectory(prefix="icecore-lora-") as td:
        path = os.path.join(td, "job.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(job, f, ensure_ascii=False)
        return run(args + ["--file", path], home=home, timeout=timeout)


# How a model's weights are loaded (#23). Mapping the file lets the system page it in as it is read; with a model near
# the size of RAM plus the card, that paging can stall the load (Windows, a 22 GB file). ICECORE_NO_MMAP=1 reads the
# file into memory once instead. tokenize and weights only read the file, so an older probe still runs them.
LOADS_WEIGHTS = ("trace", "live", "eval", "lora")


def load_mode_args():
    """llama.cpp's --load-mode for a program that loads a model's weights (the probe and llama-server take the same)."""
    return ["--load-mode", "none"] if os.environ.get("ICECORE_NO_MMAP", "").strip() == "1" else []


def in_plain_words(error):
    """The probe's own error; when it is too old for ICECORE_NO_MMAP, what to do about it instead."""
    if "unknown option '--load-mode'" not in (error or ""):
        return error
    return ("ICECORE_NO_MMAP=1 is set, but this icecore-probe is older than this icecore: it can't load a model without "
            "memory mapping yet. Close icecore and start it again with its start file, which fetches the right "
            "icecore-probe, or start it without ICECORE_NO_MMAP.")
