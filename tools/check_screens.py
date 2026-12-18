"""M3-4 check: every page fits one screen at 1366x768, 1536x864 and 1920x1080, and screenshots of every page.

    python tools/check_screens.py OUT_DIR [HELPER_URL MODEL_ID ...]

Runs the page's own audit walk (?audit=1&fit=1) in a headless Chrome/Edge at each size: once on the built-in example
(no helper) and once per model id against a running helper. A view fails if, after the page has shrunk itself to fit,
the page or either pane still scrolls. The same walk reports any number without its kind (the M7-1 rule) online too.
The top bar is tried at every width from 981 to 1920, one by one ("Start here" once fell off between the three sizes): it
fails if an item is cut off, or if the bar takes a second line: with Windows' own font at any width, with a wider one at
the three sizes. Everything runs twice, the second time with a wide font (?wide=1), because other systems have one.
Screenshots of each page at each size go to OUT_DIR/screens/.
"""
import html
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_real import find_browser  # noqa: E402

ROOT = os.path.dirname(HERE)
SIZES = [(1366, 768), (1536, 864), (1920, 1080)]
SHOTS = ["building", "building/7", "floor/1", "floor/9", "tapes", "tapes?at=end", "start", "help", "model", "model/embed", "layer/{L}", "layer/{L}/part/{P}", "{NEURON}", "follow", "storage", "project",
         "quiz"]


def run(browser, url, size, extra=(), timeout=300):
    with tempfile.TemporaryDirectory() as prof:
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", f"--user-data-dir={prof}",
               f"--window-size={size[0]},{size[1]}", "--virtual-time-budget=90000", *extra, url]
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout).stdout


def audit(browser, base, size):
    out = run(browser, base.replace("?", "?audit=1&fit=1&wait=500&", 1), size, ["--dump-dom"])
    m = re.search(r'<pre id="audit-result">(.*?)</pre>', out, re.S)
    return json.loads(html.unescape(m.group(1))) if m else None


def bar_faults(res, wide=sys.platform != "win32"):
    """The widths where the top bar is wrong. A second line is never right with Windows' own font; with a wider one it is
    the way out between the three sizes (a page is 16 pixels narrower than its window)."""
    return sorted({b["width"] for b in res["bar"] if b["cut"] or not wide or b["width"] in [w - 16 for w, _ in SIZES]})


def main(out_dir, targets):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out_dir = os.path.abspath(out_dir)  # the browser writes screenshots relative to its own folder otherwise
    browser = find_browser()
    page = "file:///" + os.path.join(ROOT, "web", "dist", "index.html").replace("\\", "/").lstrip("/")
    runs = [("built-in example", page + "?x=1#/model", "demo")]
    for base, mid in zip(targets[0::2], targets[1::2]):
        runs.append((f"helper, model {mid}", f"{base}/?model={mid}#/start", mid))
    runs += [(label + ", wide font", url.replace("?", "?wide=1&", 1), tag + "-wide") for label, url, tag in runs]
    bad, total, report = 0, 0, []
    for label, url, tag in runs:
        for size in SIZES:
            res = audit(browser, url, size)
            if res is None:
                bad += 1
                print(f"FAIL {label} {size[0]}x{size[1]}: the walk did not finish")
                continue
            over = [f for f in res["fit"] if f["over"]]
            bar = bar_faults(res, "wide=1" in url or sys.platform != "win32")
            if bar:
                print(f"FAIL {label}: the top bar does not fit at {len(bar)} widths between {bar[0]} and {bar[-1]}")
            shrunk = [f for f in res["fit"] if f["zoom"] < 1]
            total += len(res["fit"])
            bad += len(over) + len(res["problems"]) + len(bar)
            print(f"{'PASS' if not over and not res['problems'] else 'FAIL'} {label} ({res['model']}) {size[0]}x{size[1]}: "
                  f"{len(res['fit'])} views, {len(over)} scroll, {len(shrunk)} shrunk to fit (smallest zoom "
                  f"{min([f['zoom'] for f in res['fit']] or [1])}), {len(res['problems'])} numbers without a kind"
                  + "".join(f"\n    {f['route']}: {', '.join(f['over'])}" for f in over)
                  + "".join(f"\n    {json.dumps(p, ensure_ascii=False)}" for p in res["problems"][:10]))
            report.append({"run": label, "model": res["model"], "size": size, "fit": res["fit"], "problems": res["problems"],
                           "bar": res["bar"]})
            if True:
                shots = os.path.join(out_dir, "screens", f"{size[0]}x{size[1]}", tag)
                os.makedirs(shots, exist_ok=True)
                routes = [f["route"] for f in res["fit"]]
                lay = next((r for r in routes if re.match(r"#/layer/\d+$", r)), "#/layer/0")
                part = next((r for r in routes if re.match(r"#/layer/\d+/part/(experts|ffn)$", r)), None) or \
                    next((r for r in routes if "/part/" in r), lay)
                neuron = next((r for r in routes if "/neuron/" in r), None)
                L = lay.split("/")[-1]
                for s in SHOTS:
                    if s == "{NEURON}":
                        if not neuron:
                            continue
                        r = neuron
                    else:
                        r = "#/" + s.replace("{L}", L).replace("{P}", part.split("/")[-1] if "/part/" in part else "ffn")
                    name = re.sub(r"[/?=]", "_", r[2:]) or "home"
                    run(browser, url.split("#")[0] + r, size, [f"--screenshot={os.path.join(shots, name + '.png')}"], timeout=120)
    with open(os.path.join(out_dir, "screens.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(f"M3-4 {'PASS' if bad == 0 else 'FAIL'}: {total} view checks over {len(runs)} runs x {len(SIZES)} sizes, {bad} problems")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
