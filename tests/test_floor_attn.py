"""Floor 5, looking back (web/src/floor_attn.js): the room is in the build, the helper's /api/live/attn hands the probe's
`attn` request over and returns its answer, and every place in the code the room cites still says what it says."""
import os
import re
import tempfile
import threading

import pytest

from icecore import live

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def lines(rel, a, b):
    return "\n".join(read(rel).splitlines()[a - 1:b])


def test_in_build_order_and_registered():
    names = re.findall(r'"([^"]+)"', re.search(r"JS_ORDER = \[(.*?)\]", read("tools/build.py"), re.S).group(1))
    assert names.index("floors.js") < names.index("floor_attn.js") < names.index("app.js")
    assert re.search(r"registerFloor\(5, \{ room:", read("web/src/floor_attn.js"))


def test_cited_lines_say_what_the_room_says():
    assert lines("probe/icecore-probe.cpp", 1603, 1603).startswith("static void attn_request(")
    assert lines("probe/icecore-probe.cpp", 1509, 1509).startswith("static bool attn_cb(")
    assert lines("probe/icecore-probe.cpp", 1559, 1559) == "}"
    assert lines("probe/icecore-probe.cpp", 1683, 1683) == "}"
    assert "LLAMA_FLASH_ATTN_TYPE_DISABLED" in lines("probe/icecore-probe.cpp", 1625, 1625)
    assert "cp.swa_full = true" in lines("probe/icecore-probe.cpp", 1624, 1624)
    assert "ATTN_MAX_TOKENS = 512" in lines("probe/icecore-probe.cpp", 1489, 1489)
    assert "def attn(" in lines("helper/icecore/live.py", 305, 305)
    assert '"/api/live/attn"' in lines("helper/icecore/api.py", 241, 241)


class _Fake(live.Session):
    """A session whose engine answers at once with the events given."""

    def __init__(self, home, events, features=("attn",)):
        super().__init__(home)
        self.phase = "ready"
        self.ready = {"probe": {"version": "test", "features": list(features)}}
        self.sent = []
        self._events = events

    def _send(self, run):
        self.sent.append(run.request)
        self.cur = run
        run.state = "writing"

        def answer():
            with self.cv:
                for ev in self._events:
                    self._add(run, ev)
                self.cv.notify_all()
        threading.Thread(target=answer).start()


def test_attn_passes_the_request_and_returns_the_table():
    table = {"event": "attn", "word": 2, "tokens": [], "layers": []}
    with tempfile.TemporaryDirectory() as home:
        s = _Fake(home, [table, {"event": "done", "reason": "attn"}])
        r = s.attn({"messages": [{"role": "user", "content": "Why does ice float?"}], "word": -1, "think": False})
    assert s.sent == [{"attn": {"think": False, "word": -1, "messages": [{"role": "user", "content": "Why does ice float?"}]}}]
    assert r["attn"] is table and r["done"]["reason"] == "attn"
    assert s.phase == "ready"


def test_attn_says_why_it_cant_run():
    with tempfile.TemporaryDirectory() as home:
        with pytest.raises(live.LiveError, match="older than the look-back table"):
            _Fake(home, [], features=()).attn({"prompt": "x"})
        with pytest.raises(live.LiveError, match="needs messages or a prompt"):
            _Fake(home, []).attn({})
        s = _Fake(home, [{"event": "error", "error": "attn: the word must be one of the first 512 tokens"}])
        with pytest.raises(live.LiveError, match="first 512 tokens"):
            s.attn({"prompt": "x", "word": 600})
