"""Developer preview: run the helper from this checkout with its home in local/home (git-ignored), no browser.

Run:  python tools/dev_serve.py [--port 8710]
"""
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "helper"))
os.environ.setdefault("ICECORE_HOME", os.path.join(ROOT, "local", "home"))
os.environ.setdefault("ICECORE_LLAMA_DIR", os.path.join(ROOT, "local", "llama", "cuda"))

from icecore.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["--no-browser"] + sys.argv[1:]))
