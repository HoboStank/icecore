"""classify / match / finder on small synthetic GGUF files, plus the real test models when present."""
import glob
import os

import pytest

from icecore.classify import classify, group, name_stem
from icecore.finder import find_models
from icecore.gguf import read_gguf

gguf = pytest.importorskip("gguf")
np = pytest.importorskip("numpy")

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = os.environ.get("ICECORE_TEST_MODELS", os.path.join(ROOT, "local", "models"))
W = 64      # model width
V = 100     # vocabulary


def _write(path, arch, kv=(), tensors=(), general_type=None):
    w = gguf.GGUFWriter(path, arch)
    if general_type:
        w.add_type(general_type)
    for k, v in kv:
        if isinstance(v, bool):
            w.add_bool(k, v)
        elif isinstance(v, int):
            w.add_uint32(k, v)
        elif isinstance(v, float):
            w.add_float32(k, v)
        elif isinstance(v, list):
            w.add_array(k, v)
        else:
            w.add_string(k, v)
    for name, shape in tensors:
        w.add_tensor(name, np.zeros(tuple(reversed(shape)), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _model_tensors(blocks):
    t = [("token_embd.weight", [W, V]), ("output_norm.weight", [W])]
    for b in blocks:
        t += [(f"blk.{b}.attn_q.weight", [W, W]), (f"blk.{b}.ffn_up.weight", [W, 2 * W])]
    return t


@pytest.fixture()
def family(tmp_path):
    d = tmp_path / "toy"
    d.mkdir()
    p = {}
    p["model"] = _write(str(d / "toy-7b-Q4_K_M.gguf"), "llama", [("general.name", "Toy 7B"), ("llama.block_count", 4),
                        ("llama.embedding_length", W)], _model_tensors(range(4)), "model")
    p["mmproj"] = _write(str(d / "mmproj-toy-7b-f16.gguf"), "clip",
                         [("clip.has_vision_encoder", True), ("clip.vision.projection_dim", W)],
                         [("v.blk.0.attn_q.weight", [32, 32]), ("mm.0.weight", [32, W])])
    p["mtp"] = _write(str(d / "mtp-toy-7b-Q8_0.gguf"), "llama", [("llama.block_count", 5), ("llama.embedding_length", W),
                      ("llama.nextn_predict_layers", 1)], [("token_embd.weight", [W, V])] +
                      [(n, s) for n, s in _model_tensors([4]) if n.startswith("blk.")], "model")
    im = []
    for b in range(4):
        for n in ("attn_q", "ffn_up"):
            im += [(f"blk.{b}.{n}.weight.in_sum2", [W]), (f"blk.{b}.{n}.weight.counts", [1])]
    p["imatrix"] = _write(str(tmp_path / "imatrix-toy-7b.gguf"), "llama", [("imatrix.chunk_count", 10),
                          ("imatrix.datasets", ["text.txt"])], im, "imatrix")
    p["lora"] = _write(str(tmp_path / "my-lora.gguf"), "llama", [("adapter.type", "lora"), ("adapter.lora.alpha", 16.0)],
                       [("blk.0.attn_q.weight.lora_a", [W, 8]), ("blk.0.attn_q.weight.lora_b", [8, W])], "adapter")
    p["vocab"] = _write(str(tmp_path / "vocab-only.gguf"), "llama", [("llama.block_count", 4)], [])
    p["other"] = _write(str(tmp_path / "other-model.gguf"), "qwen2", [("qwen2.block_count", 2),
                        ("qwen2.embedding_length", 32)], [("token_embd.weight", [32, V]), ("blk.0.attn_q.weight", [32, 32]),
                                                          ("blk.1.attn_q.weight", [32, 32])], "model")
    return p


def test_classify_kinds(family):
    kinds = {k: classify(read_gguf(v, load_big_arrays=False)) for k, v in family.items()}
    assert kinds["model"]["kind"] == "model"
    assert kinds["other"]["kind"] == "model"
    assert kinds["mmproj"]["kind"] == "vision-helper"
    assert kinds["mtp"]["kind"] == "mtp-draft" and "block 4 of 5" in kinds["mtp"]["why"]
    assert kinds["imatrix"]["kind"] == "imatrix" and kinds["imatrix"]["imatrix_entries"] == 8
    assert kinds["lora"]["kind"] == "lora" and kinds["lora"]["lora_targets"] == 1
    assert kinds["vocab"]["kind"] == "unknown"
    for c in kinds.values():
        assert c["why"]


def test_group_matches(family):
    entries = []
    for k, v in family.items():
        gf = read_gguf(v, load_big_arrays=False)
        entries.append({"path": v, "gf": gf, "class": classify(gf), "key": k})
    models, helpers, unmatched = group(entries)
    by_key = {e["key"]: e for e in entries}
    toy = by_key["model"]
    got = sorted(h["key"] for h in toy["helpers"])
    assert got == ["imatrix", "lora", "mmproj", "mtp"], [(h["key"], h.get("match")) for h in helpers]
    assert by_key["other"]["helpers"] == []
    assert unmatched == []


def test_name_stem():
    assert name_stem("mmproj-Qwen3-8B-F16.gguf") == "qwen3-8b"
    assert name_stem("Qwen4-35B-A3B-Q4_K_M.gguf") == "qwen4-35b-a3b"
    assert name_stem("mtp-Qwen4-35B-A3B-Q8_0.gguf") == "qwen4-35b-a3b"
    assert name_stem("moondream2-text-model-f16.gguf") == name_stem("moondream2-mmproj-f16.gguf") == "moondream2"


def test_finder_ollama_store_and_hardlinks(tmp_path, family, monkeypatch):
    store = tmp_path / "ollama"
    blobs = store / "blobs"
    blobs.mkdir(parents=True)
    man = store / "manifests" / "registry.ollama.ai" / "library" / "toy" / "7b"
    man.parent.mkdir(parents=True)
    data_m = open(family["model"], "rb").read()
    data_p = open(family["mmproj"], "rb").read()
    (blobs / "sha256-aaaa").write_bytes(data_m + b"\0" * (1 << 20))   # blobs are at least 1 MiB
    (blobs / "sha256-bbbb").write_bytes(data_p + b"\0" * (1 << 20))
    (blobs / "sha256-cccc").write_bytes(b"{{ .Prompt }}")              # a template blob: not a GGUF
    man.write_text('{"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:aaaa"},'
                   '{"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:bbbb"},'
                   '{"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:cccc"}]}')
    monkeypatch.setenv("OLLAMA_MODELS", str(store))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    extra = tmp_path / "extra"
    extra.mkdir()
    a = extra / "linked-a.gguf"
    os.link(family["other"], a)            # a hardlink: the same file under a second name
    skipme = extra / "private"
    skipme.mkdir()
    (skipme / "hidden.gguf").write_bytes(open(family["other"], "rb").read())
    r = find_models([str(extra), str(os.path.dirname(family["other"]))], skip=(str(skipme),))
    names = {m["name"]: m for m in r["models"]}
    assert "toy:7b" in names and names["toy:7b"]["source"] == "Ollama"
    proj = [h for h in names["toy:7b"]["helpers"] if h["source"] == "Ollama"]
    assert [h["kind"] for h in proj] == ["vision-helper"]
    assert any("Ollama manifest" in why for why in proj[0]["match"]["reasons"])
    assert not any(e["name"] == "sha256-cccc" for e in r["other"])     # the template blob is not a GGUF
    other = [m for m in r["models"] if m["arch"] == "qwen2"]
    assert len(other) == 1 and len(other[0]["paths"]) == 2      # counted once, both names listed
    assert not any("hidden.gguf" in p for m in r["models"] for p in m["paths"])


def test_finder_added_ollama_store_and_nulls(tmp_path, family, monkeypatch):
    # issue #62: an Ollama store added by hand (not OLLAMA_MODELS), a manifest with "layers": null, and None in the list
    store = tmp_path / "OLLAMA models"
    blobs = store / "blobs"
    blobs.mkdir(parents=True)
    lib = store / "manifests" / "registry.ollama.ai" / "library"
    (lib / "toy").mkdir(parents=True)
    (lib / "empty").mkdir(parents=True)
    (blobs / "sha256-aaaa").write_bytes(open(family["model"], "rb").read() + b"\0" * (1 << 20))
    (lib / "toy" / "7b").write_text('{"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:aaaa"}, null]}')
    (lib / "empty" / "latest").write_text('{"layers": null}')
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "nowhere"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    for added in ([str(store), None, 7], [str(blobs)]):          # the store, or its blobs folder
        r = find_models(added, skip=None)
        names = {m["name"]: m for m in r["models"]}
        assert "toy:7b" in names and names["toy:7b"]["source"] == "Ollama"
    assert "models" in find_models(None)                           # nothing added: no crash


def test_test_models_are_models():
    files = sorted(glob.glob(os.path.join(MODELS, "*.gguf")))
    if not files:
        pytest.skip(f"no test models in {MODELS}")
    for f in files:
        g = read_gguf(f, load_big_arrays=False)
        c = classify(g)
        # the floor 10 test pair includes a LoRA adapter (general.type "adapter"): it must be seen as one
        want = "lora" if g.kv.get("general.type") == "adapter" else "model"
        assert c["kind"] == want, (f, c["why"])
