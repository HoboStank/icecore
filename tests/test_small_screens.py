"""The dice tray, Start here and the tapes fit a 1366x768 laptop without scrolling, also with a font wider than Windows' own
(issue 47: on Linux all three scrolled a little). Runs the page's own audit walk over the three pages in a headless Chrome or
Edge, with the tapes as they look once they are downloaded: the runs here are made up by test_replay.py.

Needs the built page (python tools/build.py) and a browser; skipped without them."""
import json
import os
import re
import sys
import threading

import pytest

from icecore import replay, server
from test_replay import made_up_run, pin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from check_screens import audit, find_browser, run  # noqa: E402

PAGE, BROWSER = os.path.join(ROOT, "web", "dist", "index.html"), find_browser()
pytestmark = pytest.mark.skipif(not os.path.isfile(PAGE) or not BROWSER, reason="needs the built page and Chrome or Edge")


@pytest.fixture
def helper(tmp_path, monkeypatch):
    """The helper's own server with a stand-in model and a made-up tape on disk; gives its address."""
    with open(PAGE, encoding="utf-8") as fh:
        page = fh.read()
    for src in ("audit.js", "help.js", "floor_tapes.js", "floor_sampling.js"):     # an old build would test old code
        with open(os.path.join(ROOT, "web", "src", src), encoding="utf-8") as fh:
            assert fh.read() in page, "web/dist/index.html is older than web/src: run python tools/build.py"
    home, files = str(tmp_path), {k: v.encode() for k, v in made_up_run(sys_text="You are a small agent. Use the tools. " * 40).items()}
    moment = replay.PACKS["moment"]
    trials = [dict(t) for t in moment["trials"] if t["attempt"] == 1]
    monkeypatch.setitem(replay.PACKS, "moment", dict(moment, trials=trials))
    for t in trials:
        pin(t, files)
        os.makedirs(replay.trial_dir(home, moment, t))
        for name, data in files.items():
            with open(replay._local(home, moment, t, name), "wb") as fh:
                fh.write(data)
    with open(os.path.join(ROOT, "data", "demo", "qwen4-35b-a3b-q4_k_m.json"), encoding="utf-8") as fh:
        header = json.load(fh)
    app = server.App(home)
    app.route("GET", "/api/models", lambda q, b: {"models": [{"id": "abc", "name": "A model", "file_name": "x.gguf", "path": "x.gguf"}]})
    app.route("GET", "/api/model", lambda q, b: header)
    app.route("GET", "/api/live/state", lambda q, b: {"on": False, "phase": "off"})
    app.route("GET", "/api/live/answers", lambda q, b: {"answers": []})
    app.route("GET", "/api/replay/packs", lambda q, b: {"packs": replay.packs(home)})
    app.route("GET", "/api/replay/run", lambda q, b: replay.read_run(home, q["pack"], q["trial"]))
    httpd = server._Server(("127.0.0.1", 0), server.make_handler(app))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("wide", ["", "&wide=1", "&wide=115"], ids=["own font", "wide font", "wider font"])
def test_dice_help_and_tapes_fit_a_small_laptop(helper, wide):
    res = audit(BROWSER, f"{helper}?only=dice,help,tapes,tapes%3Fat%3Dend{wide}#/start", (1366, 768))
    assert res, "the walk did not finish"
    assert [f["route"] for f in res["fit"]] == ["#/dice", "#/help", "#/tapes", "#/tapes?at=end"]
    assert {f["route"]: f["over"] for f in res["fit"] if f["over"]} == {}


def test_every_number_before_the_tape_is_downloaded_says_its_kind(helper, tmp_path):
    """The "2.0" of the licence's name once had no mark; the audit only sees that page when the tape isn't there."""
    os.rename(tmp_path / "data" / "replay", tmp_path / "data" / "elsewhere")
    res = audit(BROWSER, f"{helper}?only=tapes#/start", (1366, 768))
    assert res, "the walk did not finish"
    assert res["problems"] == [] and res["fit"][0]["over"] == []


@pytest.mark.parametrize("size", [(1920, 900), (1366, 768)], ids=["1920x900", "1366x768"])
def test_the_end_view_fits_and_shows_the_verdicts(helper, size):
    """#/tapes?at=end opens both rows at their last call, with the tests' verdict (the made-up run: 1 of 2 tests pass), and
    that view fits the screen too."""
    res = audit(BROWSER, f"{helper}?only=tapes%3Fat%3Dend#/start", size)
    assert res and res["fit"][0]["route"] == "#/tapes?at=end" and res["fit"][0]["over"] == [] and res["problems"] == []
    dom = re.sub(r"<script.*?</script>|<style.*?</style>", "", run(BROWSER, f"{helper}#/tapes?at=end", size, ["--dump-dom"]), flags=re.S)
    assert dom.count('class="tape-res bad"') == 2 and "tape-res wait" not in dom
    assert '<span data-nonum="label">call 3</span>' in dom
