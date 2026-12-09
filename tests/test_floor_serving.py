"""Floor 8, the counter (web/src/floor_serving.js): the room is built into the page, the helper turns the page's
request into the probe's `speed` request and hands back the probe's event, and every place in the code the room cites
still says what the room says it does."""
import os
import re
import threading

import pytest

from icecore import live

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE = "probe/icecore-probe.cpp"


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def lines(rel, a, b):
    return "\n".join(read(rel).splitlines()[a - 1:b])


def test_in_build_order_after_floors_and_building():
    order = re.search(r"JS_ORDER = \[(.*?)\]", read("tools/build.py"), re.S).group(1)
    names = re.findall(r'"([^"]+)"', order)
    assert "floor_serving.js" in names
    assert names.index("floors.js") < names.index("floor_serving.js") < names.index("app.js")


def test_registers_floor_8_with_a_room():
    js = read("web/src/floor_serving.js")
    assert re.search(r"registerFloor\(8, \{ room:", js)
    assert "Math.rand" + "om" not in js
    assert '"/api/live/speed"' in js


def test_cited_lines_say_what_the_room_says():
    assert "static std::string speed_render(" in lines(PROBE, 1698, 1698)
    assert "static void speed_run(" in lines(PROBE, 1736, 1736)
    run = lines(PROBE, 1736, 1866)
    for name in ("llama_decode", "llama_synchronize", "steady_clock", "llama_memory_clear", '\\"sweep\\"', '\\"serve\\"',
                 'emit("{\\"event\\": \\"done\\", \\"reason\\": \\"speed\\"}")'):
        assert name in run, name
    assert lines(PROBE, 1866, 1866).strip() == "}"
    req = lines(PROBE, 2277, 2283)
    assert 'req.get("speed")' in req and "cached.clear();" in req and "speed_run(" in req
    feats = re.search(r'\\"features\\": \[([^\]]*)\]', read(PROBE)).group(1)
    assert '\\"speed\\"' in feats
    assert "def speed(self, body" in lines("helper/icecore/live.py", 348, 348)
    api = lines("helper/icecore/api.py", 250, 255)
    assert "def live_speed(q, b):" in api and 'app.route("POST", "/api/live/speed", live_speed)' in api


def test_probe_readme_documents_speed():
    readme = read("probe/README.md")
    assert '{"speed": {"sweep": {"text", "tokens": 256' in readme
    assert '{"event": "done", "reason": "speed"}' in readme


class FakeSession(live.Session):
    """A Session with a stand-in engine: _send answers at once with the events a probe would send."""

    def __init__(self, features=("speed",)):
        self.cv = threading.Condition()
        self.phase = "ready"
        self.ready = {"probe": {"version": "1.2.0", "features": list(features)}, "settings": {"-c": "8192"},
                      "devices": [], "weights_on": {"places": {"CPU": 1}}}
        self.model = {"name": "test"}
        self.speeds = {}
        self.sent = []

    def _send(self, run):
        self.sent.append(run.request)
        run.events = [{"event": "speed", "n_ubatch": 512, "sweep": None, "serve": None}, {"event": "done", "reason": "speed"}]
        run.state = "done"
        self.phase = "ready"


def test_speed_builds_the_probe_request_and_returns_its_event():
    s = FakeSession()
    out = s.speed({"messages": [{"role": "user", "content": "Why does ice float?"}], "max": 9999, "tokens": 5, "repeat": 7})
    req = s.sent[0]["speed"]
    assert req["max"] == live.COUNTER_MAX                     # capped
    assert req["sweep"]["tokens"] == live.COUNTER_TOKENS[0]   # raised to the least
    assert req["sweep"]["repeat"] == 3 and req["sweep"]["text"] == live.COUNTER_TEXT
    assert req["messages"] == [{"role": "user", "content": "Why does ice float?"}] and req["think"] is False
    assert out["speed"]["event"] == "speed" and out["weights_on"] == {"places": {"CPU": 1}}


def test_speed_needs_a_probe_that_knows_it():
    with pytest.raises(live.LiveError):
        FakeSession(features=()).speed({"prompt": "x"})
    s = FakeSession()
    s.phase = "loading"
    with pytest.raises(live.LiveError):
        s.speed({"prompt": "x"})
    with pytest.raises(live.LiveError):
        FakeSession().speed({"sweep": False})
