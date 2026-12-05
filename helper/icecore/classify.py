"""Tell models from helper files by their headers, and match each helper to the model it belongs to.

classify(gf) -> {"kind": ..., "why": plain words, ...facts read from the header}
kinds: "model", "vision-helper" (image or audio encoder, architecture clip / mmproj), "mtp-draft" (the
next-token-prediction layers of a model, no full model inside), "imatrix" (importance numbers used when
quantizing; no model at all), "lora" (LoRA adapter), "control-vector", "unknown".

match_score(helper, model) -> (score, reasons): how well a helper fits a model, from the headers and the file names.
group(entries) puts each helper under its best model.
"""
import os
import re

_BLK = re.compile(r"^blk\.(\d+)\.")


def _blocks(gf):
    out = set()
    for t in gf.tensors:
        m = _BLK.match(t.name)
        if m:
            out.add(int(m.group(1)))
    return out


def _int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _vocab_size(gf):
    t = gf.by_name.get("token_embd.weight")
    if t is not None and len(t.shape) >= 2:
        return t.shape[1]
    toks = gf.kv.get("tokenizer.ggml.tokens")
    return len(toks) if toks is not None else None


def facts(gf):
    """The header numbers the classifier and the matcher use (all read from the file)."""
    arch = gf.arch
    blocks = _blocks(gf)
    return {
        "arch": arch,
        "name": gf.kv.get("general.name") if isinstance(gf.kv.get("general.name"), str) else None,
        "general_type": gf.kv.get("general.type") if isinstance(gf.kv.get("general.type"), str) else None,
        "tensor_count": len(gf.tensors),
        "block_count": _int(gf.arch_kv("block_count")) if arch else None,
        "blocks_present": len(blocks),
        "first_block": min(blocks) if blocks else None,
        "last_block": max(blocks) if blocks else None,
        "embedding_length": _int(gf.arch_kv("embedding_length")) if arch else None,
        "vocab_size": _vocab_size(gf),
        "nextn_layers": _int(gf.arch_kv("nextn_predict_layers")) if arch else None,
        "has_token_embd": "token_embd.weight" in gf.by_name,
    }


def classify(gf):
    f = facts(gf)
    kv = gf.kv
    gtype = (f["general_type"] or "").lower()
    arch = f["arch"]
    res = dict(f)

    def out(kind, why, **extra):
        res.update(kind=kind, why=why, **extra)
        return res

    imatrix_keys = [k for k in kv if k.startswith("imatrix.")]
    if gtype == "imatrix" or imatrix_keys:
        n_entries = sum(1 for t in gf.tensors if t.name.endswith(".in_sum2"))
        return out("imatrix",
                   "An importance matrix: numbers about how much each weight matters, used when making a "
                   f"quantized file. It holds no model (general.type is {gtype or 'not set'}, "
                   f"{len(imatrix_keys)} imatrix.* keys, {n_entries} weight tables measured).",
                   imatrix_entries=n_entries, chunk_count=_int(kv.get("imatrix.chunk_count")),
                   datasets=kv.get("imatrix.datasets") if isinstance(kv.get("imatrix.datasets"), list) else None)
    if gtype == "adapter" or arch == "controlvector":
        atype = kv.get("adapter.type") if isinstance(kv.get("adapter.type"), str) else None
        if atype == "lora":
            n = sum(1 for t in gf.tensors if t.name.endswith(".lora_a"))
            return out("lora",
                       f"A LoRA adapter (general.type adapter, adapter.type lora) for architecture {arch or 'not set'}: "
                       f"small add-on tables for {n} weight tables, used on top of a model.",
                       lora_targets=n, lora_alpha=kv.get("adapter.lora.alpha"))
        if atype == "control_vector" or arch == "controlvector":
            return out("control-vector",
                       "A control vector: one direction per layer that is added to the model's numbers while it runs "
                       f"({len(gf.tensors)} directions). It holds no model.",
                       model_hint=kv.get("controlvector.model_hint"),
                       layer_count=_int(kv.get("controlvector.layer_count")))
        return out("unknown", f"An adapter of a type icecore does not know yet (adapter.type {atype or 'not set'}).")
    if arch == "clip" or gtype == "mmproj" or kv.get("clip.has_vision_encoder") is True \
            or kv.get("clip.has_audio_encoder") is True:
        parts = [p for p, k in (("images", "clip.has_vision_encoder"), ("sound", "clip.has_audio_encoder"))
                 if kv.get(k) is True]
        what = " and ".join(parts) or "images"
        return out("vision-helper",
                   f"An encoder for {what} (architecture {arch or 'not set'}"
                   f"{', general.type mmproj' if gtype == 'mmproj' else ''}): it turns {what} into numbers the "
                   "language model can read. It is not a model on its own.",
                   projection_dim=_int(kv.get("clip.vision.projection_dim")),
                   projector_type=kv.get("clip.projector_type"), audio=kv.get("clip.has_audio_encoder") is True)
    if not gf.tensors:
        return out("unknown", "The file holds no weight tables at all (0 tensors): for example a tokenizer-only "
                              "(vocab) file.")
    split_count = _int(kv.get("split.count"))
    if split_count and split_count > 1:
        no = _int(kv.get("split.no"))
        return out("model", f"Part {no + 1 if no is not None else '?'} of a model split into {split_count} files "
                            "(split.count). Open the first part to see the whole model.",
                   split_no=no, split_count=split_count)
    bc, bp = f["block_count"], f["blocks_present"]
    if arch and bc:
        nextn = f["nextn_layers"] or 0
        if nextn and bp and f["first_block"] >= bc - nextn:
            return out("mtp-draft",
                       f"A next-token-prediction (MTP) draft for {arch}: it holds only block {f['first_block']}"
                       f"{'-' + str(f['last_block']) if f['last_block'] != f['first_block'] else ''} of {bc} "
                       f"(nextn_predict_layers {nextn}), {len(gf.tensors)} tables in all, so no full model. "
                       "It helps its model guess the next words faster.")
        if bp < bc / 2:
            return out("mtp-draft",
                       f"Architecture {arch} but only {bp} of {bc} blocks are in the file ({len(gf.tensors)} tables), "
                       "so it holds no full model: a draft or add-on for that model.")
    if not f["has_token_embd"] and not bp:
        return out("unknown", f"Architecture {arch or 'not set'}, but no token table and no blocks: icecore can't tell "
                              "what this file is.")
    if not f["has_token_embd"]:
        return out("mtp-draft", f"Architecture {arch} with {bp} blocks but no token table (token_embd), so no full "
                                "model on its own: a draft or add-on for that model.")
    why = f"A language model: architecture {arch}"
    why += f", {bp} of {bc} blocks" if bc else f", {bp} blocks"
    why += f", {len(gf.tensors)} tables, token table present."
    return out("model", why)


# ---- matching helpers to models --------------------------------------------------------------------------------

_STRIP = re.compile(r"(^(mmproj|mtp|imatrix|draft|lora|adapter)[-_.]?)|([-_.](mmproj|mtp|imatrix|draft|lora|adapter|"
                    r"text[-_]model|model|vision|projector|f16|f32|bf16|q\d(_[0-9a-z]+)*|iq\d\w*|gguf|instruct|it|"
                    r"chat)(?=$|[-_.]))", re.I)


def name_stem(path_or_name):
    """'mmproj-Qwen3-8B-F16.gguf' -> 'qwen3-8b': the bit of a file name that names the model."""
    s = os.path.basename(path_or_name or "")
    if s.lower().endswith(".gguf"):
        s = s[:-5]
    prev = None
    while prev != s:
        prev = s
        s = _STRIP.sub("", s)
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _base_names(gf, suffixes):
    out = {}
    for t in gf.tensors:
        for suf in suffixes:
            if t.name.endswith(suf):
                out[t.name[: -len(suf)]] = t
    return out


def match_score(helper, model):
    """helper / model: dicts with "path", "gf" (a GGUFFile, header only is enough), "class" (from classify) and
    optionally "pair" (an id the store pairs them by, e.g. the Ollama manifest name). -> (score, reasons);
    score None means the helper can't belong to this model."""
    h, m = helper["class"], model["class"]
    hg, mg = helper["gf"], model["gf"]
    reasons = []
    score = 0
    if helper.get("pair") and helper.get("pair") == model.get("pair"):
        score += 10
        reasons.append(f"listed together in {helper.get('pair_source', 'the store')} ({helper['pair']})")
    if os.path.dirname(os.path.abspath(helper["path"])) == os.path.dirname(os.path.abspath(model["path"])):
        score += 2
        reasons.append("same folder")
    hs = name_stem(helper["path"])
    ms = {name_stem(model["path"]), name_stem(m.get("name") or "")}
    if hs and any(x and (hs in x or x in hs) for x in ms):
        score += 3
        reasons.append(f"file name '{hs}' matches")
    kind = h["kind"]
    if kind == "vision-helper":
        pd, ne = h.get("projection_dim"), m.get("embedding_length")
        if pd and ne:
            if pd != ne:
                return None, [f"its output size {pd} does not fit the model's width {ne}"]
            score += 3
            reasons.append(f"its output size {pd} is the model's width")
    elif kind == "mtp-draft":
        if h["arch"] != m["arch"]:
            return None, ["different architecture"]
        score += 3
        reasons.append(f"same architecture {m['arch']}")
        for key, label in (("embedding_length", "width"), ("vocab_size", "vocabulary")):
            if h.get(key) and m.get(key):
                if h[key] != m[key]:
                    return None, [f"different {label} ({h[key]} vs {m[key]})"]
                score += 2
                reasons.append(f"same {label} {m[key]}")
        if m.get("block_count") is not None and h.get("first_block") is not None \
                and h["first_block"] < m["block_count"]:
            return None, ["its blocks overlap the model's own blocks"]
    elif kind == "imatrix":
        used = mg.kv.get("quantize.imatrix.file")
        if isinstance(used, str) and os.path.basename(used) == os.path.basename(helper["path"]):
            score += 6
            reasons.append("the model's header names this imatrix file (quantize.imatrix.file)")
        names = _base_names(hg, (".in_sum2",))
        if names:
            hit = sum(1 for n in names if n in mg.by_name)
            frac = hit / len(names)
            if frac < 0.9:
                return None, [f"only {hit} of {len(names)} measured tables exist in the model"]
            score += 4
            reasons.append(f"{hit} of {len(names)} measured tables exist in the model")
    elif kind == "lora":
        if h["arch"] and m["arch"] and h["arch"] != m["arch"]:
            return None, ["different architecture"]
        names = _base_names(hg, (".lora_a",))
        hit = 0
        for n, ta in names.items():
            tm = mg.by_name.get(n)
            if tm is not None and ta.shape and tm.shape and ta.shape[0] == tm.shape[0]:
                hit += 1
        if names and hit < len(names):
            return None, [f"only {hit} of {len(names)} target tables fit the model"]
        if names:
            score += 4
            reasons.append(f"all {hit} target tables fit the model")
        score += 2
        reasons.append(f"same architecture {m['arch']}")
    elif kind == "control-vector":
        hint = h.get("model_hint")
        if hint and hint == m["arch"]:
            score += 3
            reasons.append(f"made for architecture {hint}")
        d = hg.tensors[0].shape[0] if hg.tensors and hg.tensors[0].shape else None
        if d and m.get("embedding_length"):
            if d != m["embedding_length"]:
                return None, [f"its directions are {d} long, the model is {m['embedding_length']} wide"]
            score += 3
            reasons.append(f"directions are {d} long, the model's width")
    return score, reasons


HELPER_KINDS = ("vision-helper", "mtp-draft", "imatrix", "lora", "control-vector")
MIN_SCORE = 3


def group(entries):
    """entries: dicts with "path", "gf", "class". Puts each helper under its best model:
    model entries get a "helpers" list; each helper gets "for" (the model path) and "match" (score, reasons).
    Returns (models, helpers, unmatched)."""
    models = [e for e in entries if e["class"]["kind"] == "model"]
    helpers = [e for e in entries if e["class"]["kind"] in HELPER_KINDS]
    for m in models:
        m.setdefault("helpers", [])
    unmatched = []
    for h in helpers:
        best = None
        for m in models:
            s, why = match_score(h, m)
            if s is not None and s >= MIN_SCORE and (best is None or s > best[0]):
                best = (s, why, m)
        if best:
            h["for"] = best[2]["path"]
            h["match"] = {"score": best[0], "reasons": best[1]}
            best[2]["helpers"].append(h)
        else:
            h["for"] = None
            unmatched.append(h)
    return models, helpers, unmatched
