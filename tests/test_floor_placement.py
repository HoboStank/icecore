"""Floor 2, the desk and the cellar (web/src/floor_placement.js): the room is in the build, it reads the probe's
weights_on.tables, and every place in the code it cites still says what the room says."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def lines(rel, a, b):
    return "\n".join(read(rel).splitlines()[a - 1:b])


def test_in_build_order_and_registered():
    names = re.findall(r'"([^"]+)"', re.search(r"JS_ORDER = \[(.*?)\]", read("tools/build.py"), re.S).group(1))
    assert names.index("floors.js") < names.index("floor_placement.js") < names.index("app.js")
    assert re.search(r"registerFloor\(2, \{ room:", read("web/src/floor_placement.js"))


def test_the_probe_sends_every_table_by_place():
    fn = lines("probe/icecore-probe.cpp", 934, 990)
    assert fn.startswith("static std::string weights_json(")
    assert '\\"tables\\": {' in fn
    assert "web/src/floor_placement.js" in read("probe/README.md")


def test_cited_lines_say_what_the_room_says():
    assert lines("helper/icecore/live.py", 89, 89).startswith("def plan(")
    assert '"weights_on"' in lines("helper/icecore/live.py", 415, 415) and '"devices"' in lines("helper/icecore/live.py", 415, 415)
    assert "`weights_on`" in lines("probe/README.md", 107, 107)


def test_room_reads_tables_not_guesses():
    js = read("web/src/floor_placement.js")
    assert "on.tables" in js and "system_memory" in js
    assert "Math.rand" + "om" not in js
