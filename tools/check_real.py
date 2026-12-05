"""M7-1: fail the build on any random-number generator in page code, any "PRETEND", or any number on screen without
its kind (read / measured / worked out).

Two parts:
1. Static: web/src/*.js and the built page must not contain a random-number generator or the word PRETEND.
2. On screen: the built page is opened in a headless Chrome or Edge with ?audit=1; it visits every view (built-in
   example model) and lists every number that isn't wrapped with its kind or marked as a plain label (web/src/audit.js).
   If no headless browser is found, part 2 is reported as skipped (CI installs one; set ICECORE_REQUIRE_AUDIT=1 to fail).

Run: python tools/check_real.py
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# assembled from pieces so this file doesn't trip its own check
BANNED = [re.compile(p) for p in (r"Math\.rand" + r"om", r"getRandom" + r"Values", r"\brng\(", r"\bgauss\(")]
WORD = re.compile("PRET" + "END", re.I)


def static_check():
    bad = []
    files = sorted(glob.glob(os.path.join(ROOT, "web", "src", "*"))) + [os.path.join(ROOT, "web", "dist", "index.html")]
    for f in files:
        if not os.path.isfile(f):
            continue
        with open(f, encoding="utf-8") as fh:
            for i, line in enumerate(fh, 1):
                for p in BANNED:
                    if p.search(line):
                        bad.append(f"{os.path.relpath(f, ROOT)}:{i}: random-number generator: {line.strip()[:100]}")
                if WORD.search(line):
                    bad.append(f"{os.path.relpath(f, ROOT)}:{i}: the word for made-up numbers: {line.strip()[:100]}")
    return bad


def find_browser():
    cands = [os.environ.get("ICECORE_BROWSER"), shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser"),
             shutil.which("chrome"), shutil.which("msedge"),
             r"C:\Program Files\Google\Chrome\Application\chrome.exe", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]
    return next((c for c in cands if c and os.path.isfile(c)), None)


def screen_check():
    page = os.path.join(ROOT, "web", "dist", "index.html")
    browser = find_browser()
    if not browser:
        return None, "no headless Chrome/Edge found"
    url = "file:///" + page.replace("\\", "/").lstrip("/") + "?audit=1#/model"
    with tempfile.TemporaryDirectory() as prof:
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={prof}", "--window-size=1366,768",
               "--virtual-time-budget=60000", "--dump-dom", url]
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180).stdout
    m = re.search(r'<pre id="audit-result">(.*?)</pre>', out, re.S)
    if not m:
        return ["the audit did not finish (no result in the page)"], None
    import html
    res = json.loads(html.unescape(m.group(1)))
    probs = [json.dumps(p, ensure_ascii=False) for p in res["problems"]]
    print(f"check_real: on-screen audit visited {res['routes']} views of the built-in example ({res['model']})")
    return probs, None


def main():
    bad = static_check()
    probs, skipped = screen_check()
    if skipped:
        msg = f"check_real: on-screen audit SKIPPED ({skipped})"
        if os.environ.get("ICECORE_REQUIRE_AUDIT") == "1":
            bad.append(msg)
        print(msg)
    else:
        bad += probs
    for b in bad:
        print("REAL RULE:", b)
    print(f"check_real: {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
