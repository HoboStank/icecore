"""icecore-probe through the helper's wrapper (helper/icecore/probe.py).

Skips cleanly when the probe binary, llama.cpp's libraries or the test models are not on this machine.
Where things are looked for: the probe as in probe.find_probe(); the libraries from env ICECORE_LLAMA_DIR, else
local/llama/cpu (the official CPU build, unzipped); vocab files from local/llama.cpp-src/models; small models from
local/models (tools/fetch_test_models.py).
"""
import math
import os
import subprocess
import sys

import pytest

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "helper"))

from icecore import probe  # noqa: E402

EXE = probe.find_probe()
LIB = os.environ.get("ICECORE_LLAMA_DIR") or os.path.join(ROOT, "local", "llama", "cpu")
VOCABS = os.path.join(ROOT, "local", "llama.cpp-src", "models")
MODELS = os.path.join(ROOT, "local", "models")
SMALL = os.path.join(MODELS, "qwen2.5-0.5b-instruct-q4_k_m.gguf")

pytestmark = pytest.mark.skipif(EXE is None or not os.path.isfile(os.path.join(LIB, probe.LIB_NAME)),
                                reason="icecore-probe or llama.cpp's libraries are not on this machine")


@pytest.fixture(autouse=True)
def _llama_dir(monkeypatch):
    monkeypatch.setenv("ICECORE_LLAMA_DIR", LIB)


def need(path):
    if not os.path.isfile(path):
        pytest.skip("missing " + os.path.relpath(path, ROOT))
    return path


def test_version():
    d = probe.version()
    assert d["probe"]["name"] == "icecore-probe"
    assert d["probe"]["llama_build"].startswith("b")


@pytest.mark.skipif(sys.platform == "win32", reason="Linux library search")
def test_libraries_are_never_taken_from_the_current_folder(tmp_path, monkeypatch):
    """The released file must not carry the build machine's folders or an empty entry (the current folder)."""
    with open(EXE, "rb") as fh:
        assert b"\0$ORIGIN:$ORIGIN/../llama\0" in fh.read(), "the probe looks next to itself and in ../llama only"
    (tmp_path / "libm.so.6").write_text("not a library")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    assert probe.version()["probe"]["name"] == "icecore-probe"


def test_error_is_json_with_a_plain_message():
    model = need(os.path.join(VOCABS, "ggml-vocab-qwen2.gguf"))
    with pytest.raises(probe.ProbeError, match="no tensor named"):
        probe.weights(model, "no.such.tensor", [0])
    with pytest.raises(probe.ProbeError, match="unknown option"):
        probe.run(["trace", "--nonsense"])


@pytest.mark.parametrize("vocab", ["ggml-vocab-qwen2.gguf", "ggml-vocab-llama-spm.gguf"])
def test_tokenize_matches_llama_tokenize(vocab, tmp_path):
    model = need(os.path.join(VOCABS, vocab))
    tok = os.path.join(LIB, "llama-tokenize" + (".exe" if sys.platform == "win32" else ""))
    if not os.path.isfile(tok):
        pytest.skip("no llama-tokenize next to the libraries")
    texts = ["Hello, world!", "  leading spaces", "Café 😀 12.5%", "def f(x): return x*2"]
    d = probe.tokenize(model, texts=texts)
    env = dict(os.environ, PATH=LIB + os.pathsep + os.environ.get("PATH", ""),
               LD_LIBRARY_PATH=LIB + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
    for i, t in enumerate(texts):
        f = tmp_path / ("t%d.txt" % i)
        f.write_bytes(t.encode("utf-8"))
        out = subprocess.run([tok, "-m", model, "-f", str(f), "--ids", "--log-disable"], capture_output=True,
                             env=env, check=True).stdout.decode()
        line = [x for x in out.splitlines() if x.startswith("[")][0]
        ref = [int(x) for x in line.strip("[] \r\n").split(",") if x.strip()]
        assert d["texts"][i]["ids"] == ref, t


def test_weights_match_the_gguf_package():
    gguf = pytest.importorskip("gguf")
    np = pytest.importorskip("numpy")
    model = need(SMALL)
    r = gguf.GGUFReader(model)
    seen = set()
    for t in r.tensors:
        kind = t.tensor_type.name
        if kind in seen or kind not in ("Q4_K", "Q6_K", "Q8_0", "Q5_0", "F32", "F16"):
            continue
        seen.add(kind)
        ref = gguf.quants.dequantize(t.data, t.tensor_type)
        ref = ref.reshape(-1, int(t.shape[0]))
        rows = [0, ref.shape[0] - 1]
        d = probe.weights(model, t.name, rows)
        assert d["type"].upper() == kind
        for row, got in zip(rows, d["rows"]):
            assert got["row"] == row
            diff = np.max(np.abs(np.asarray(got["values"], dtype=np.float32) - ref[row].astype(np.float32)))
            assert diff == 0.0, (t.name, row, diff)
    assert len(seen) >= 2


def test_trace_small_model_on_cpu():
    model = need(SMALL)
    d = probe.trace(model, "The capital of France is", ngl=0, top=5)
    n = len(d["tokens"])
    assert n == 5 and d["model"]["n_layer"] == len(d["layers"]) == 24
    for L in d["layers"][:-1]:
        assert len(L["out_norm"]) == n and all(x > 0 for x in L["out_norm"])
        assert L["router"] is None          # a dense model has no router
        assert L["ran_on"] == "CPU"
    # like llama-server, only the last token has an output, so the last layer runs only that token
    assert d["layers"][-1]["out_norm"][:-1] == [None] * (n - 1) and d["layers"][-1]["out_norm"][-1] > 0
    assert d["observation_check"]["done"] and d["observation_check"]["logits_identical"] is True
    full = probe.trace(model, "The capital of France is", ngl=0, top=5, all_outputs=True, check=False)
    assert all(x > 0 for x in full["layers"][-1]["out_norm"])
    top = d["next"]["top"]
    assert len(top) == 5
    assert all(top[i]["logit"] >= top[i + 1]["logit"] for i in range(4))
    assert 0 < sum(t["prob"] for t in top) <= 1.0000001
    assert math.isclose(math.exp(top[0]["logprob"]), top[0]["prob"], rel_tol=1e-9)


def test_trace_moe_router_picks():
    if not os.environ.get("ICECORE_TEST_MOE"):
        pytest.skip("set ICECORE_TEST_MOE=1 to load the 18 GB MoE test model")
    model = need(os.path.join(MODELS, "Qwen3-30B-A3B-Q4_K_M.gguf"))
    d = probe.trace(model, "Hello there", ngl=99, top=3, all_outputs=True)
    n = len(d["tokens"])
    assert d["observation_check"]["logits_identical"] is True
    for L in d["layers"]:
        R = L["router"]
        assert len(R["experts"]) == n and all(len(e) == 8 for e in R["experts"])
        assert all(len(set(e)) == 8 and all(0 <= x < 128 for x in e) for e in R["experts"])
        assert all(abs(sum(w) - 1.0) < 1e-3 for w in R["weights"])   # qwen3moe normalises the 8 weights


def live(model, requests, *extra):
    """Run `icecore-probe live`, send the requests (then quit), return the events."""
    import json
    env = dict(os.environ)
    env["PATH"] = LIB + os.pathsep + env.get("PATH", "")
    if sys.platform != "win32":
        env["LD_LIBRARY_PATH"] = LIB + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    lines = "".join(json.dumps(r) + "\n" for r in list(requests) + [{"quit": True}])
    p = subprocess.run([EXE, "live", "-m", model, "--llama-dir", LIB] + list(extra), input=lines.encode("utf-8"),
                       capture_output=True, env=env, timeout=1800)
    assert p.returncode == 0, p.stdout.decode("utf-8", "replace")[-2000:]
    return [json.loads(x) for x in p.stdout.decode("utf-8").splitlines() if x.strip()]


def test_live_small_model_on_cpu():
    model = need(SMALL)
    req = {"prompt": "The capital of France is", "max": 6, "top": 3}
    ev = live(model, [req, req, {"nothing": 1}, dict(req, prompt="The capital of France is Paris and")], "-ngl", "0")
    assert ev[0]["event"] == "ready" and ev[0]["settings"]["observe"] == "router"
    done = [e for e in ev if e["event"] == "done"]
    assert len(done) == 3 and [e for e in ev if e["event"] == "error"][0]["error"]
    a, b, c = done
    assert a["text"] == b["text"] and a["write"]["tokens"] == 6           # greedy: the same answer twice
    assert a["reused_tokens"] == 0 and b["reused_tokens"] == a["prompt_tokens"] - 1   # the memory is kept
    assert c["reused_tokens"] >= a["prompt_tokens"] - 1
    first = ev[1:ev.index(a) + 1]
    reads = [e for e in first if e.get("phase") == "read"]
    writes = [e for e in first if e.get("phase") == "write"]
    assert [e["pos"] for e in reads] == list(range(a["prompt_tokens"]))
    assert [e["pos"] for e in writes] == list(range(a["prompt_tokens"], a["prompt_tokens"] + 6))
    assert all("experts" not in e for e in reads + writes)                 # a dense model has no experts
    end = [e for e in first if e.get("phase") == "read-end"][0]
    assert end["chosen"]["id"] == writes[0]["token"]["id"] == end["next"][0]["id"]   # greedy takes the top word
    for w, nxt in zip(writes, writes[1:]):
        assert w["chosen"]["id"] == nxt["token"]["id"]


def test_live_picks_equal_a_trace_of_the_same_text():
    """L-1: live and trace, both one token per decode, pick the same experts with the same weights."""
    if not os.environ.get("ICECORE_TEST_MOE"):
        pytest.skip("set ICECORE_TEST_MOE=1 to load the 18 GB MoE test model")
    model = need(os.path.join(MODELS, "Qwen3-30B-A3B-Q4_K_M.gguf"))
    ev = live(model, [{"prompt": "Water", "max": 12}], "-ngl", "99")
    steps = [e for e in ev if e.get("phase") in ("read", "write")]
    text = "Water" + [e for e in ev if e["event"] == "done"][0]["text"]
    d = probe.trace(model, text, ngl=99, top=3, batch=1, ubatch=1, all_outputs=True, check=False)
    assert [t["id"] for t in d["tokens"]] == [e["token"]["id"] for e in steps]
    for L in d["layers"]:
        for e in steps:
            assert e["experts"][L["layer"]] == L["router"]["experts"][e["pos"]]
            assert all(abs(x - y) < 1e-3 for x, y in zip(e["weights"][L["layer"]], L["router"]["weights"][e["pos"]]))
