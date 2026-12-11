"""Build the pages into ONE file, web/dist/index.html, then run the build checks.

Run (from the repo root):  python tools/build.py
Inputs: web/src/template.html, web/src/style.css, web/src/*.js (order below), data/demo/*.json (the built-in example:
the header of the stock Qwen4 35B A3B Q4_K_M file, never its weights). After writing, the private-word check
(M0-2) and the real-numbers check (M7-1) run; the build fails if either finds anything.
"""
import base64
import os
import subprocess
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "web", "src")
JS_ORDER = ["util.js", "floors.js", "arch.js", "content.js", "views_model.js", "views_layer.js", "views_neuron.js", "start.js", "follow.js", "storage.js", "project.js", "live.js", "quiz.js", "help.js", "audit.js", "live_explore.js", "building.js", "floor_kv.js", "floor_helpers.js", "floor_attn.js", "floor_placement.js", "floor_template.js", "floor_tokenizer.js", "floor_evals.js", "floor_machine.js", "floor_file.js", "floor_lora.js", "floor_serving.js", "floor_sampling.js", "floor_tapes.js", "app.js"]
DEMO = os.path.join(ROOT, "data", "demo", "qwen4-35b-a3b-q4_k_m.json")


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def main():
    html = read(os.path.join(SRC, "template.html"))
    css = read(os.path.join(SRC, "style.css"))
    # the font and the tab icon go inside the page as data, so the one file works offline
    with open(os.path.join(SRC, "fonts", "icecore-facet.woff2"), "rb") as fh:
        font = "data:font/woff2;base64," + base64.b64encode(fh.read()).decode("ascii")
    assert "url(fonts/icecore-facet.woff2)" in css
    css = css.replace("url(fonts/icecore-facet.woff2)", f"url({font})")
    with open(os.path.join(SRC, "favicon.svg"), "rb") as fh:
        icon = "data:image/svg+xml;base64," + base64.b64encode(fh.read()).decode("ascii")
    missing = [n for n in JS_ORDER if not os.path.exists(os.path.join(SRC, n))]
    js = "\n".join(f"// ---- {n} ----\n" + read(os.path.join(SRC, n)) for n in JS_ORDER if n not in missing)
    demo = read(DEMO).replace("</", "<\\/")  # safe inside a <script> tag, still valid JSON
    for key, val in (("/*__FAVICON__*/", icon), ("/*__CSS__*/", css), ("/*__DEMO__*/", demo), ("/*__JS__*/", js)):
        assert key in html, key
        html = html.replace(key, val)
    out_dir = os.path.join(ROOT, "web", "dist")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "index.html")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)
    print("wrote web/dist/index.html", round(os.path.getsize(out) / 1e3, 1), "KB", ("(not yet written: " + ", ".join(missing) + ")") if missing else "")
    rc = 0
    for check in ("check_forbidden.py", "check_real.py"):
        p = os.path.join(ROOT, "tools", check)
        if os.path.exists(p):
            rc |= subprocess.call([sys.executable, p], cwd=ROOT)
    if rc:
        print("BUILD FAILED: a build check found a problem (see above)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
