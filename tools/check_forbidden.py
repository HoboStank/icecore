"""M0-2: fail the build if any private word appears anywhere in the repo or in the built pages.

Run: python tools/check_forbidden.py            (checks every file git tracks, plus web/dist/)
     python tools/check_forbidden.py FILE ...   (checks just those files)
The word list is stored rot13-encoded so this file does not trip its own check. Matching ignores case and
also looks inside longer words (so a plural or a path still counts).
"""
import codecs
import os
import subprocess
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_ENCODED = ["onxr", "hapratbe", "ershfny", "puvyq-fnsrgl", "pnel", "xvagfhtv", "ubobf-fghss", "vepue", "urezrf", "zvenv"]
WORDS = [codecs.decode(w, "rot13") for w in _ENCODED]


def tracked_files():
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                         capture_output=True, check=True).stdout
    files = [f for f in out.decode("utf-8").split("\0") if f]
    dist = os.path.join(ROOT, "web", "dist")
    if os.path.isdir(dist):
        for name in os.listdir(dist):
            files.append(os.path.relpath(os.path.join(dist, name), ROOT))
    return sorted(set(files))


def scan(path):
    """Return a list of (line number, word, line) for every hit; the file name counts too (line 0)."""
    hits = []
    low_name = path.replace("\\", "/").lower()
    for w in WORDS:
        if w in low_name:
            hits.append((0, w, path))
    full = path if os.path.isabs(path) else os.path.join(ROOT, path)
    if not os.path.isfile(full):
        return hits
    with open(full, "rb") as fh:
        data = fh.read()
    if path.endswith(".gz"):
        import gzip
        data = gzip.decompress(data)
    text = data.decode("utf-8", "replace").lower()
    for i, line in enumerate(text.splitlines(), 1):
        for w in WORDS:
            if w in line:
                hits.append((i, w, line.strip()[:160]))
    return hits


def main(argv):
    files = argv[1:] or tracked_files()
    bad = 0
    for f in files:
        for line, word, ctx in scan(f):
            bad += 1
            print(f"FORBIDDEN '{word}' in {f}:{line}: {ctx}")
    print(f"check_forbidden: {len(files)} files, {bad} hits")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
