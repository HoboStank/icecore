"""For the tests of models that are bigger than the card, on a PC where no card may be used.

make_moe(path): a tiny model with experts (qwen3moe) and random weights. Its words mean nothing; its tables, routers and
layers are real to llama.cpp.
Card(): llama.cpp's own ggml-rpc-server, from the same official build, on 127.0.0.1 only. llama.cpp treats it as a
graphics card, but the processor does the work. It needs the probe's test build (probe/README.md, "A stand-in card").
"""
import os
import re
import socket
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXE = ".exe" if sys.platform == "win32" else ""
PROBE = os.environ.get("ICECORE_TEST_RPC_PROBE") or os.path.join(ROOT, "build", "probe-rpc", "icecore-probe" + EXE)


def make_moe(path, layers=4, embd=64, ff=128, experts=8, used=2, heads=4, tied=False):
    import gguf
    import numpy as np
    rng = np.random.default_rng(7)
    pieces = ["<unk>", "<s>", "</s>"] + ["<0x%02X>" % i for i in range(256)]
    kinds = [gguf.TokenType.UNKNOWN, gguf.TokenType.CONTROL, gguf.TokenType.CONTROL] + [gguf.TokenType.BYTE] * 256
    letters = ["▁"] + [chr(c) for c in range(ord("a"), ord("z") + 1)] + ["▁" + w for w in ("one", "two", "ice", "core")]
    pieces, kinds = pieces + letters, kinds + [gguf.TokenType.NORMAL] * len(letters)
    w = gguf.GGUFWriter(path, "qwen3moe")
    w.add_name("icecore tiny test model")
    w.add_block_count(layers)
    w.add_context_length(8192)
    w.add_embedding_length(embd)
    w.add_feed_forward_length(ff)
    w.add_expert_feed_forward_length(ff)
    w.add_head_count(heads)
    w.add_head_count_kv(heads)
    w.add_key_length(embd // heads)
    w.add_value_length(embd // heads)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(10000.0)
    w.add_expert_count(experts)
    w.add_expert_used_count(used)
    w.add_tokenizer_model("llama")
    w.add_tokenizer_pre("default")
    w.add_token_list(pieces)
    w.add_token_scores([0.0] * 259 + [-float(i + 1) for i in range(len(letters))])
    w.add_token_types([int(k) for k in kinds])
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    def table(name, *shape, kind=np.float16):
        w.add_tensor(name, (rng.standard_normal(shape, dtype=np.float32) / np.sqrt(shape[-1])).astype(kind))

    def ones(name, n):
        w.add_tensor(name, np.ones(n, dtype=np.float32))
    table("token_embd.weight", len(pieces), embd)
    ones("output_norm.weight", embd)
    if not tied:                 # tied: the word table is the output table too, as in many small models
        table("output.weight", len(pieces), embd)
    for i in range(layers):
        b = "blk.%d." % i
        for n in ("attn_norm", "ffn_norm"):
            ones(b + n + ".weight", embd)
        for n in ("attn_q_norm", "attn_k_norm"):
            ones(b + n + ".weight", embd // heads)
        for n in ("attn_q", "attn_k", "attn_v", "attn_output"):
            table(b + n + ".weight", embd, embd)
        table(b + "ffn_gate_inp.weight", experts, embd, kind=np.float32)
        table(b + "ffn_gate_exps.weight", experts, ff, embd)
        table(b + "ffn_up_exps.weight", experts, ff, embd)
        table(b + "ffn_down_exps.weight", experts, embd, ff)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def planned(names, plan):
    """What an -ot plan says, worked out here and not by the probe: {tensor name: place}, the first match wins."""
    items = [x.rsplit("=", 1) for x in plan.split(",")]
    out = {}
    for n in names:
        place = next((p for pat, p in items if re.search(pat, n)), None)
        if place:
            out[n] = place
    return out


def like_the_calculator(layers, partial=None):
    """An -ot plan in llama-fit-params' own form (common/fit.cpp): the expert tables of these layers stay in normal memory;
    of the first one, `partial`, only some tables do."""
    items = ["blk\\.%d\\.ffn_(up|down|gate_up|gate)_(ch|)exps=CPU" % i for i in layers]
    if partial is not None:
        items.insert(0, "blk\\.%d\\.ffn_(gate|gate_up|down).*=CPU" % partial)
    return ",".join(items)


# Hides the real graphics cards from llama.cpp, so these tests mean the same with a CUDA build as with the CPU build.
NO_REAL_CARD = {"CUDA_VISIBLE_DEVICES": "-1"}


class Card:
    """with Card(llama_dir) as card: the stand-in card runs; card.env is what the probe and llama.cpp's tools need."""

    def __init__(self, llama_dir):
        self.exe = os.path.join(llama_dir, "ggml-rpc-server" + EXE)
        self.dir = llama_dir

    def available(self):
        return os.path.isfile(self.exe) and os.path.isfile(PROBE)

    def __enter__(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        env = dict(os.environ, **NO_REAL_CARD)
        if sys.platform != "win32":
            env["LD_LIBRARY_PATH"] = self.dir
        self.proc = subprocess.Popen([self.exe, "-d", "CPU", "-H", "127.0.0.1", "-p", str(self.port)], cwd=self.dir, env=env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.name = "RPC0"
        self.env = {**NO_REAL_CARD, "ICECORE_PROBE": PROBE, "ICECORE_TEST_RPC_PORT": str(self.port),
                    "LLAMA_ARG_RPC": "127.0.0.1:%d" % self.port}
        t0 = time.time()
        while time.time() - t0 < 30:
            if self.proc.poll() is not None:
                raise RuntimeError("ggml-rpc-server stopped (exit code %s)" % self.proc.returncode)
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
                return self
            except OSError:
                time.sleep(0.1)
        self.__exit__()
        raise RuntimeError("ggml-rpc-server did not answer")

    def __exit__(self, *_):
        self.proc.kill()
        self.proc.wait(10)
