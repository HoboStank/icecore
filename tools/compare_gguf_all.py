"""M1-1: check icecore's GGUF reader against the `gguf` package (GGUFReader) on every GGUF file it can find.

Compares, per file: version, alignment, data offset, every metadata key with its type and value, and every tensor's
name, shape, type, element count, byte count and data offset. Header only: no weights are read.

Run (needs the dev deps gguf + numpy):
    python tools/compare_gguf_all.py [--out DIR] [--no-walk] [PATH ...]
PATHs are files or folders to add. Without --no-walk it also walks the home folder, the model stores the finder
knows (Ollama, LM Studio, Hugging Face cache, from their env vars too) and every folder listed in env
ICECORE_WALK_ROOTS (os.pathsep-separated). Folders listed in local/skip-dirs.txt (one per line: a full path, or
name:<glob>) are never entered. Files checked: any *.gguf, plus any file of 1 MiB or more with no extension, a .bin
ending, or a sha256-style name, if it starts with the GGUF magic bytes (Ollama and Hugging Face blobs).
Writes the proof JSON to --out (default: no file) and prints a summary.
"""
import argparse
import datetime
import fnmatch
import json
import os
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "helper"))

from icecore.gguf import is_gguf, read_gguf, SkippedArray  # noqa: E402

PARTIAL_ENDINGS = (".part", ".partial", "-partial", ".tmp", ".incomplete", ".downloading", ".crdownload")


def load_skips():
    paths, names = [], []
    f = os.path.join(ROOT, "local", "skip-dirs.txt")
    if os.path.isfile(f):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("name:"):
                names.append(line[5:].lower())
            else:
                paths.append(os.path.normcase(os.path.normpath(line)))
    return paths, names


def skipped(path, skip_paths, skip_names):
    p = os.path.normcase(os.path.normpath(path))
    if any(p == s or p.startswith(s + os.sep) for s in skip_paths):
        return True
    base = os.path.basename(p).lower()
    return any(fnmatch.fnmatch(base, n) for n in skip_names)


def candidate(entry):
    name = entry.name.lower()
    if name.endswith(PARTIAL_ENDINGS):
        return False
    if name.endswith(".gguf"):
        return True
    try:
        size = entry.stat().st_size
    except OSError:
        return False
    if size < (1 << 20):
        return False
    stem, ext = os.path.splitext(name)
    return ext == "" or ext == ".bin" or name.startswith("sha256")


def walk(root, skip_paths, skip_names, out, stats):
    stack = [root]
    while stack:
        d = stack.pop()
        if skipped(d, skip_paths, skip_names):
            stats["skipped_dirs"] += 1
            continue
        try:
            it = list(os.scandir(d))
        except OSError:
            stats["unreadable_dirs"] += 1
            continue
        stats["dirs"] += 1
        for e in it:
            try:
                if e.is_dir(follow_symlinks=False):
                    stack.append(e.path)
                elif e.is_file(follow_symlinks=False) and candidate(e):
                    stats["candidates"] += 1
                    if is_gguf(e.path):
                        out.append(e.path)
            except OSError:
                continue


def flat(v):
    if isinstance(v, list):
        r = []
        for x in v:
            r.extend(flat(x)) if isinstance(x, list) else r.append(x)
        return r
    return v


def same_value(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    return type(a) is type(b) and a == b


def ref_type_string(types):
    names = [t.name.lower() for t in types]
    s = names[-1]
    for n in reversed(names[:-1]):
        s = f"{n}[{s}]"
    return s


def _tolerant_reader(path):
    """GGUFReader that keeps going past tensor types the gguf package does not know (files from forked builds):
    such tensors get type name UNKNOWN_<id> and no byte count; everything else is the package's own reading."""
    import types
    import gguf

    class Tolerant(gguf.GGUFReader):
        def _build_tensors(self, start_offs, fields):
            out = []
            for field in fields:
                _nl, name_data, _nd, dims, raw_dtype, offset_tensor = field.parts
                tid = int(raw_dtype[0])
                n = 1
                for d in dims.tolist():
                    n *= int(d)
                try:
                    qt = gguf.GGMLQuantizationType(tid)
                    bs, ts = gguf.GGML_QUANT_SIZES[qt]
                    tname, nb = qt.name, n * ts // bs
                except ValueError:
                    tname, nb = f"UNKNOWN_{tid}", None
                out.append(types.SimpleNamespace(name=str(bytes(name_data), encoding="utf-8"), type_name=tname,
                                                 shape=dims, n_elements=n, n_bytes=nb,
                                                 data_offset=int(start_offs + offset_tensor[0])))
            self.tensors = out
    return Tolerant(path)


def compare_file(path, max_diffs=20):
    """Compare our reader with gguf.GGUFReader on one file. -> dict with "status" equal / differ / errors."""
    import gguf
    res = {"path": path, "size": None, "status": None, "diffs": []}
    try:
        st = os.stat(path)
        res["size"] = st.st_size
        res["links"] = st.st_nlink
    except FileNotFoundError as e:   # deleted between the walk and the check (e.g. a test's temp file)
        res["status"] = "gone"
        res["error"] = str(e)
        return res
    except OSError as e:
        res["status"] = "unreadable"
        res["error"] = str(e)
        return res
    t0 = time.time()
    mine_err = ref_err = None
    try:
        mine = read_gguf(path)
    except Exception as e:  # noqa: BLE001 - report any failure
        mine_err = f"{type(e).__name__}: {e}"
    res["mine_s"] = round(time.time() - t0, 3)
    t0 = time.time()
    unknown_types = False
    try:
        ref = gguf.GGUFReader(path)
    except ValueError as e:
        if "is not a valid GGMLQuantizationType" not in str(e):
            ref_err = f"{type(e).__name__}: {e}"
        else:   # a forked build's own tensor types: compare everything the package can still read
            try:
                ref = _tolerant_reader(path)
                unknown_types = True
                res["note"] = f"gguf package does not know some tensor types ({e}); compared with its reader "                               "told to skip only the type lookup: names, shapes, type ids, offsets, metadata"
            except Exception as e2:  # noqa: BLE001
                ref_err = f"{type(e2).__name__}: {e2}"
    except Exception as e:  # noqa: BLE001
        ref_err = f"{type(e).__name__}: {e}"
    res["ref_s"] = round(time.time() - t0, 3)
    if mine_err or ref_err:
        res["mine_error"], res["ref_error"] = mine_err, ref_err
        res["status"] = "both-refuse" if (mine_err and ref_err) else ("mine-error" if mine_err else "ref-error")
        return res
    diffs = res["diffs"]

    def diff(what, a, b):
        if len(diffs) < max_diffs:
            diffs.append({"what": what, "mine": repr(a)[:200], "ref": repr(b)[:200]})
        res["n_diffs"] = res.get("n_diffs", 0) + 1

    ref_version = int(ref.fields["GGUF.version"].parts[0][0])
    if mine.version != ref_version:
        diff("version", mine.version, ref_version)
    if mine.alignment != int(ref.alignment):
        diff("alignment", mine.alignment, int(ref.alignment))
    if mine.data_offset != int(ref.data_offset):
        diff("data_offset", mine.data_offset, int(ref.data_offset))
    ref_keys = [k for k in ref.fields if not k.startswith("GGUF.")]
    if list(mine.kv) != ref_keys:
        diff("metadata keys (in order)", list(mine.kv), ref_keys)
    n_vals = 0
    for k in ref_keys:
        if k not in mine.kv:
            continue
        f = ref.fields[k]
        rt = ref_type_string(f.types)
        mt = mine.kv_types[k]
        if rt != mt and not (rt == "array" and mt.startswith("array[")):
            diff(f"type of {k}", mt, rt)
        try:
            rv = f.contents()
        except Exception as e:  # noqa: BLE001
            diff(f"value of {k} (reference could not decode it)", "", str(e))
            continue
        mv = flat(mine.kv[k])
        if isinstance(mv, SkippedArray):
            diff(f"value of {k}", mv, "loaded")
            continue
        n_vals += len(mv) if isinstance(mv, list) else 1
        if not same_value(mv, rv):
            diff(f"value of {k}", mv, rv)
    res["values_compared"] = n_vals
    if len(mine.tensors) != len(ref.tensors):
        diff("tensor count", len(mine.tensors), len(ref.tensors))
    for a, b in zip(mine.tensors, ref.tensors):
        exp = (b.name, [int(x) for x in b.shape], getattr(b, "type_name", None) or b.tensor_type.name,
               int(b.n_elements), None if b.n_bytes is None else int(b.n_bytes), int(b.data_offset))
        got = (a.name, list(a.shape), a.type_name, a.n_elements, a.n_bytes, a.offset)
        if got != exp:
            diff(f"tensor {b.name}", got, exp)
    res["tensors"] = len(ref.tensors)
    res["keys"] = len(ref_keys)
    res["arch"] = mine.arch
    res["status"] = ("equal-unknown-types" if unknown_types else "equal") if not res.get("n_diffs") else "differ"
    # the cheap read (big arrays skipped) must agree with the full read on everything else
    cheap = read_gguf(path, load_big_arrays=False)
    for k, v in cheap.kv.items():
        if isinstance(v, SkippedArray):
            if len(v) != len(mine.kv[k]):
                diff(f"cheap read length of {k}", len(v), len(mine.kv[k]))
        elif not same_value(flat(v), flat(mine.kv[k])):
            diff(f"cheap read value of {k}", v, mine.kv[k])
    if [t.to_dict() for t in cheap.tensors] != [t.to_dict() for t in mine.tensors]:
        diff("cheap read tensor table", "differs", "")
    if res.get("n_diffs"):
        res["status"] = "differ"
    del ref
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--out", help="folder for the proof JSON")
    ap.add_argument("--no-walk", action="store_true")
    a = ap.parse_args(argv)
    skip_paths, skip_names = load_skips()
    stats = {"dirs": 0, "skipped_dirs": 0, "unreadable_dirs": 0, "candidates": 0}
    found = []
    t0 = time.time()
    roots = []
    for p in a.paths:
        if os.path.isfile(p):
            found.append(p)
        elif os.path.isdir(p):
            roots.append(p)
    if not a.no_walk:
        roots.append(os.path.expanduser("~"))
        roots += [r for r in os.environ.get("ICECORE_WALK_ROOTS", "").split(os.pathsep) if r]
        # plus the model stores the finder knows (Ollama, LM Studio, Hugging Face cache: they can sit elsewhere)
        from icecore.finder import _sources
        roots += [s[1] for s in _sources(()) if os.path.isdir(s[1])]
    for r in roots:
        walk(r, skip_paths, skip_names, found, stats)
    # one entry per path (a path can be reached twice when roots overlap)
    seen, files = set(), []
    for f in found:
        key = os.path.normcase(os.path.abspath(f))
        if key not in seen:
            seen.add(key)
            files.append(os.path.abspath(f))
    stats["walk_s"] = round(time.time() - t0, 1)
    results = []
    for i, f in enumerate(sorted(files), 1):
        r = compare_file(f)
        results.append(r)
        print(f"[{i}/{len(files)}] {r['status']:<11} {r.get('tensors', '-'):>5} tensors {f}", flush=True)
        for d in r.get("diffs", [])[:3]:
            print(f"      {d['what']}: mine {d['mine'][:80]} | ref {d['ref'][:80]}")
    # hardlinked names: same file id, listed once each but counted as one file
    ids = {}
    for r in results:
        try:
            st = os.stat(r["path"])
            ids.setdefault((st.st_dev, st.st_ino), []).append(r["path"])
        except OSError:
            pass
    linked = [v for v in ids.values() if len(v) > 1]
    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    n_ok = counts.get("equal", 0) + counts.get("equal-unknown-types", 0)
    gone = counts.get("gone", 0)
    checked = len(results) - gone
    summary = {"when": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
               "files": len(results), "unique_files": len(ids), "counts": counts,
               "equal": f"{n_ok} of {checked}", "gone_before_check": gone, "hardlinked_sets": linked, "walk": stats, "roots": roots,
               "skip_list": {"paths": skip_paths, "names": skip_names},
               "pass": n_ok == checked and checked > 0}
    print(json.dumps({k: v for k, v in summary.items() if k not in ("hardlinked_sets",)}, indent=1))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out = os.path.join(a.out, f"compare-gguf-{stamp}.json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "results": results}, fh, indent=1)
        print("proof:", out)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
