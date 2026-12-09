"""The page while it loads, in a headless Chrome or Edge: a request that gets no answer must not leave it on the built-in
example without a word, and Live waits until a model is open. The server is the helper's own, with stand-in answers: no model file is read and no engine runs.

Needs the built page (python tools/build.py) and a browser; skipped without them."""
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import threading

import pytest

from icecore import server

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from check_real import find_browser  # noqa: E402

PAGE, BROWSER = os.path.join(ROOT, "web", "dist", "index.html"), find_browser()
pytestmark = pytest.mark.skipif(not os.path.isfile(PAGE) or not BROWSER, reason="needs the built page and Chrome or Edge")
NAME = "My own model"

# Runs before the page's own code. FAIL: which request gets no answer, and how many times. Then it looks at the page.
DRIVER = """<script>
const PLAN = %s, SENT = [], SEEN = [], realFetch = window.fetch;
window.fetch = (u, o) => {
  if (o && o.method === "POST") SENT.push([u, JSON.parse(o.body)]);
  if (u.split("?")[0] === PLAN.path && PLAN.times-- > 0) return Promise.reject(new TypeError("Failed to fetch"));
  return realFetch(u, o);
};
const look = () => { const q = s => document.querySelector(s), n = q("#load-note"), s = q("#model-switch").selectedOptions[0], l = q("#live-switch");
  SEEN.push({ open: M && M.name, id: STATE.modelId, note: n && !n.hidden ? n.querySelector("span").textContent : "", list: s && s.text, grey: l.disabled,
    tip: l.dataset.tip }); };
const until = async f => { for (let i = 0; i < 400 && !f(); i++) await new Promise(r => setTimeout(r, 25)); };
const pause = ms => new Promise(r => setTimeout(r, ms));
window.addEventListener("load", async () => {
  try { await (async () => { %s })(); } catch (e) { SEEN.push(String(e)); }
  const out = document.createElement("pre"); out.id = "seen"; out.textContent = JSON.stringify({ seen: SEEN, sent: SENT }); document.body.appendChild(out);
});
</script>"""
DRAWN = "await until(() => CURRENT_ROUTE); await pause(100); look();"


@pytest.fixture
def load(tmp_path, monkeypatch):
    """load(script, path, times, models): what the page showed at each look(), and the posts it sent"""
    with open(PAGE, encoding="utf-8") as fh:
        page = fh.read()
    for src in ("app.js", "util.js", "live_explore.js"):     # an old build would test old code
        with open(os.path.join(ROOT, "web", "src", src), encoding="utf-8") as fh:
            assert fh.read() in page, "web/dist/index.html is older than web/src: run python tools/build.py"
    with open(os.path.join(ROOT, "data", "demo", "qwen4-35b-a3b-q4_k_m.json"), encoding="utf-8") as fh:
        header = json.load(fh)
    header["metadata"]["general.name"] = NAME
    app = server.App(str(tmp_path))
    found = [{"id": "abc", "name": NAME, "file_name": "x.gguf", "path": "x.gguf"}]
    app.route("GET", "/api/models", lambda q, b: {"models": found})
    app.route("GET", "/api/model", lambda q, b: header)
    app.route("GET", "/api/live/state", lambda q, b: {"on": False, "phase": "off"})
    app.route("GET", "/api/live/answers", lambda q, b: {"answers": []})
    app.route("POST", "/api/live/on", lambda q, b: (409, {"error": "stand-in"}))
    built = tmp_path / "index.html"
    monkeypatch.setattr(server, "find_pages", lambda: str(built))
    httpd = server._Server(("127.0.0.1", 0), server.make_handler(app))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def go(script, path="", times=0, models=True, route="#/model", before=""):
        if not models:
            found.clear()
        mark = '<script id="demo-data"'
        assert page.count(mark) == 1
        built.write_text(page.replace(mark, DRIVER % (json.dumps({"path": path, "times": times}), script) + f"<script>{before}</script>" + mark), encoding="utf-8")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
            out = subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={prof}", "--window-size=1366,768",
                                  "--virtual-time-budget=20000", "--dump-dom", f"http://127.0.0.1:{httpd.server_address[1]}/{route}"],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120).stdout
        m = re.search(r'<pre id="seen">(.*?)</pre>', out, re.S)
        assert m, "the page did not finish: " + out[-300:]
        got = json.loads(html.unescape(m.group(1)))
        return got["seen"], got["sent"]
    yield go
    httpd.shutdown()
    httpd.server_close()


PATHS = ["/api/health", "/api/models", "/api/model"]


@pytest.mark.parametrize("path", PATHS)
def test_one_lost_answer_still_opens_the_model(load, path):
    (s,), _ = load(DRAWN, path, 1)
    assert (s["open"], s["id"], s["note"], s["list"]) == (NAME, "abc", "", NAME)


@pytest.mark.parametrize("path", PATHS)
def test_no_answer_at_all_is_said_and_can_be_tried_again(load, path):
    (bad, good), _ = load(DRAWN + "PLAN.times = 0; document.querySelector('#load-again').click(); await until(() => STATE.modelId); await pause(100); look();",
                          path, 99)
    assert bad["id"] is None and "built-in example" in bad["note"]
    assert "built-in example" in bad["list"]        # not a model that isn't open, and not "no models found"
    assert (good["open"], good["id"], good["note"], good["list"]) == (NAME, "abc", "", NAME)


CLICK = "document.querySelector('#live-switch').click(); await pause(300); look();"


def test_live_waits_until_a_model_is_open(load):
    """Clicked while the model list is still on its way, Live used to send an empty model id."""
    hold = "const f = window.fetch; window.fetch = (u, o) => u === '/api/models' ? new Promise(r => window.letGo = r).then(() => f(u, o)) : f(u, o);"
    script = "await until(() => API.online && window.letGo);" + CLICK + "letGo(); await until(() => STATE.modelId && CURRENT_ROUTE); await pause(100);" + CLICK
    (early, ready), sent = load(script, before=hold)
    assert early["id"] is None and early["grey"]
    assert ready["id"] == "abc" and not ready["grey"]
    assert sent == [["/api/live/on", {"id": "abc"}]]


@pytest.mark.parametrize("route", ["#/model", "#/live"])
def test_live_stays_off_without_a_model(load, route):
    (s,), sent = load("await until(() => CURRENT_ROUTE); await pause(500);" + CLICK, models=False, route=route)
    assert s["grey"] and "open one first" in s["tip"] and s["note"] == "" and s["list"] == "no models found yet"
    assert sent == []
