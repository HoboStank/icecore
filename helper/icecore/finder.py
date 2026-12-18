"""Find GGUF files on this PC: Ollama's store, LM Studio, the Hugging Face cache, Downloads and any paths the user adds.

Header only (load_big_arrays=False), so a scan of many big files stays quick. Each file is classified (classify.py)
and helper files are put under the model they belong to.

find_models(extra_paths=()) -> {"models": [...], "helpers": [...], "unmatched_helpers": [...], "other": [...],
                                 "searched": [...], "errors": [...], "unique_bytes": n}
Hardlinked names (the same file on disk under several names) count once, but every name is listed in "paths".
Folders to leave out: env ICECORE_SKIP_DIRS (os.pathsep-separated full paths or name:<glob>), or skip=(...).
"""
import fnmatch
import json
import os

from .classify import classify, group
from .gguf import is_gguf, read_gguf

PARTIAL_ENDINGS = (".part", ".partial", "-partial", ".tmp", ".incomplete", ".downloading", ".crdownload")
SKIP_NAMES = ("node_modules", ".git", "$recycle.bin", "__pycache__")
MIN_BLOB = 1 << 20     # Ollama keeps templates and settings as small blobs too; a GGUF is far bigger
MAX_DEPTH = 3
SOURCE_LABELS = {"ollama": "Ollama", "lm-studio": "LM Studio", "huggingface": "Hugging Face cache",
                 "downloads": "Downloads", "added": "added"}
# general.file_type (llama.cpp's llama_ftype) -> the usual quant name
FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
              12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
              19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
              26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
              36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0"}


def _home():
    return os.path.expanduser("~")


def _skip_rules(skip):
    paths, names = [], [n.lower() for n in SKIP_NAMES]
    items = [s for s in (skip or ()) if isinstance(s, str)] + [s for s in os.environ.get("ICECORE_SKIP_DIRS", "").split(os.pathsep) if s]
    for s in items:
        if s.startswith("name:"):
            names.append(s[5:].lower())
        else:
            paths.append(os.path.normcase(os.path.normpath(os.path.abspath(s))))
    return paths, names


def _is_skipped(path, rules):
    paths, names = rules
    p = os.path.normcase(os.path.normpath(os.path.abspath(path)))
    if any(p == s or p.startswith(s.rstrip(os.sep) + os.sep) for s in paths):
        return True
    base = os.path.basename(p).lower()
    return any(fnmatch.fnmatch(base, n) for n in names)


def _looks_like_model_file(name, size, any_name=False):
    low = name.lower()
    if low.endswith(PARTIAL_ENDINGS) or "-partial" in low:
        return False
    if low.endswith(".gguf"):
        return True
    return any_name and size >= MIN_BLOB


def _walk_files(root, rules, max_depth, any_name=False, follow_links=False):
    """Files under root up to max_depth folders down (root itself is depth 0)."""
    stack = [(root, 0)]
    while stack:
        d, depth = stack.pop()
        if _is_skipped(d, rules):
            continue
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            try:
                if e.is_dir(follow_symlinks=follow_links):
                    if depth < max_depth:
                        stack.append((e.path, depth + 1))
                elif e.is_file(follow_symlinks=True):
                    if _looks_like_model_file(e.name, e.stat().st_size, any_name):
                        yield e.path
            except OSError:
                continue


# ---- the stores ------------------------------------------------------------------------------------------------

def ollama_dirs():
    env = os.environ.get("OLLAMA_MODELS")
    cands = [env] if env else []
    cands.append(os.path.join(_home(), ".ollama", "models"))
    if os.name != "nt":
        cands += ["/usr/share/ollama/.ollama/models", "/var/lib/ollama/.ollama/models"]
    out = []
    for c in cands:
        if c and os.path.normcase(os.path.abspath(c)) not in [os.path.normcase(os.path.abspath(x)) for x in out]:
            out.append(c)
    return out


def ollama_manifests(models_dir):
    """digest file name ("sha256-...") -> list of (model name:tag, layer kind) from the manifests."""
    out = {}
    root = os.path.join(models_dir, "manifests")
    if not os.path.isdir(root):
        return out
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root).replace(os.sep, "/").split("/")
            # registry/namespace/model/tag; show "model:tag" for the default library, else "namespace/model:tag"
            if len(rel) >= 3:
                model, tag = rel[-2], rel[-1]
                ns = rel[-3]
                name = f"{model}:{tag}" if ns == "library" else f"{ns}/{model}:{tag}"
            else:
                name = "/".join(rel)
            try:
                with open(p, encoding="utf-8") as fh:
                    man = json.load(fh)
            except (OSError, ValueError):
                continue
            if not isinstance(man, dict):
                continue
            for layer in man.get("layers") or []:      # a manifest can say "layers": null
                if not isinstance(layer, dict):
                    continue
                dig = str(layer.get("digest", ""))
                kind = str(layer.get("mediaType", "")).rsplit(".", 1)[-1]   # model / projector / adapter / ...
                if dig.startswith("sha256:"):
                    out.setdefault("sha256-" + dig[7:], []).append((name, kind))
    return out


def ollama_store(path):
    """The Ollama store a folder the user added is, or None: a folder with blobs and manifests in it (Ollama's
    OLLAMA_MODELS folder), or the blobs folder itself. Its blobs have no .gguf ending, so it is searched as Ollama's."""
    p = os.path.abspath(path)
    if os.path.basename(p).lower() == "blobs":
        p = os.path.dirname(p)
    if os.path.isdir(os.path.join(p, "blobs")) and os.path.isdir(os.path.join(p, "manifests")):
        return p
    return None


def _added(extra_paths):
    """The folders and files the user added, as paths; anything else in the list (null, a number) is left out."""
    return [os.fspath(p) for p in (extra_paths or ()) if isinstance(p, (str, os.PathLike)) and os.fspath(p)]


def _sources(extra_paths):
    home = _home()
    srcs = []
    for d in ollama_dirs():
        srcs.append(("ollama", os.path.join(d, "blobs"), 0, True))
    lm = [os.path.join(home, ".lmstudio", "models"), os.path.join(home, ".cache", "lm-studio", "models")]
    try:
        with open(os.path.join(home, ".lmstudio", "settings.json"), encoding="utf-8") as fh:
            dl = json.load(fh).get("downloadsFolder")
        if isinstance(dl, str) and dl:
            lm.insert(0, dl)
    except (OSError, ValueError, AttributeError):
        pass
    for d in lm:
        srcs.append(("lm-studio", d, 4, False))
    hf = []
    if os.environ.get("HF_HUB_CACHE"):
        hf.append(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        hf.append(os.path.join(os.environ["HF_HOME"], "hub"))
    hf.append(os.path.join(home, ".cache", "huggingface", "hub"))
    for d in hf:
        srcs.append(("huggingface", d, 6, False))
    srcs.append(("downloads", os.path.join(home, "Downloads"), MAX_DEPTH, False))
    for p in _added(extra_paths):
        store = ollama_store(p)
        if store:
            srcs.append(("ollama", os.path.join(store, "blobs"), 0, True))
        else:
            srcs.append(("added", p, MAX_DEPTH, False))
    # one entry per folder
    seen, out = set(), []
    for s in srcs:
        k = (os.path.normcase(os.path.abspath(s[1])))
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def _hf_name(path):
    """models--org--name/snapshots/<rev>/file -> org/name"""
    parts = os.path.normpath(path).split(os.sep)
    for p in parts:
        if p.startswith("models--"):
            return p[len("models--"):].replace("--", "/")
    return None


def find_models(extra_paths=(), skip=()):
    rules = _skip_rules(skip)
    searched, errors = [], []
    by_id = {}       # (dev, ino) -> entry
    order = []
    ollama_names = {}
    for d in ollama_dirs() + [s for s in map(ollama_store, _added(extra_paths)) if s]:
        ollama_names.update(ollama_manifests(d))
    for source, root, depth, any_name in _sources(extra_paths):
        exists = os.path.exists(root)
        searched.append({"source": source, "path": root, "exists": exists})
        if not exists:
            continue
        if os.path.isfile(root):
            files = [root]
        elif source == "huggingface":
            files = [f for f in _walk_files(root, rules, depth) if os.sep + "blobs" + os.sep not in f]
        else:
            files = list(_walk_files(root, rules, depth, any_name=any_name, follow_links=False))
        for f in files:
            if _is_skipped(os.path.dirname(f), rules) or not is_gguf(f):
                continue
            try:
                st = os.stat(f)
            except OSError as e:
                errors.append({"path": f, "error": str(e)})
                continue
            key = (st.st_dev, st.st_ino) if st.st_ino else ("path", os.path.normcase(os.path.abspath(f)))
            if key in by_id:
                e = by_id[key]
                if os.path.abspath(f) not in e["paths"]:
                    e["paths"].append(os.path.abspath(f))
                continue
            try:
                gf = read_gguf(f, load_big_arrays=False)
            except Exception as ex:  # noqa: BLE001 - report the file, keep going
                errors.append({"path": f, "error": f"{type(ex).__name__}: {ex}"})
                continue
            cls = classify(gf)
            ft = gf.kv.get("general.file_type")
            entry = {"path": os.path.abspath(f), "file_name": os.path.basename(f), "paths": [os.path.abspath(f)],
                     "size": st.st_size, "links": st.st_nlink, "source": SOURCE_LABELS.get(source, source),
                     "gf": gf, "class": cls,
                     "arch": cls.get("arch"), "kind": cls["kind"], "why": cls["why"],
                     "name": cls.get("name") or os.path.splitext(os.path.basename(f))[0],
                     "complete": gf.complete}
            if isinstance(ft, int) and not isinstance(ft, bool) and ft in FILE_TYPES:
                entry["quant"] = FILE_TYPES[ft]
            if source == "huggingface":
                entry["repo"] = _hf_name(f)
            if source == "ollama":
                tags = ollama_names.get(os.path.basename(f), [])
                if tags:
                    entry["ollama"] = [{"name": n, "layer": k} for n, k in tags]
                    entry["name"] = tags[0][0]
                    entry["pair"] = tags[0][0]
                    entry["pair_source"] = "an Ollama manifest"
                    # Ollama marks the image encoder as a "projector" layer; trust that over the header if unsure
                    if tags[0][1] == "projector" and cls["kind"] == "unknown":
                        entry["kind"] = cls["kind"] = "vision-helper"
                        entry["why"] = cls["why"] = "Ollama lists it as the projector (image encoder) of " + tags[0][0]
            by_id[key] = entry
            order.append(entry)
    models, helpers, unmatched = group(order)
    others = [e for e in order if e not in models and e not in helpers]
    unique_bytes = sum(e["size"] for e in order)

    def public(e, with_helpers=False):
        d = {k: v for k, v in e.items() if k not in ("gf", "class", "helpers", "pair", "pair_source")}
        d["facts"] = {k: v for k, v in e["class"].items() if k not in ("kind", "why")}
        if "for" in e:
            d["for"] = e["for"]
        if with_helpers:
            d["helpers"] = [public(h) for h in e.get("helpers", [])]
        return d

    return {"models": [public(m, True) for m in models], "helpers": [public(h) for h in helpers],
            "unmatched_helpers": [public(h) for h in unmatched], "other": [public(o) for o in others],
            "searched": searched, "errors": errors, "unique_files": len(order), "unique_bytes": unique_bytes}
