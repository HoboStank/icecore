"""Floor 0, the ground (web/src/floor_machine.js): the room is built into the page, the roads job reaches the probe
with the arguments it expects, and every place in the code the room cites still says what the room says it does."""
import os
import re

from icecore import probe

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
    assert "floor_machine.js" in names
    assert names.index("floors.js") < names.index("floor_machine.js") < names.index("app.js")


def test_registers_floor_0_with_a_room():
    js = read("web/src/floor_machine.js")
    assert re.search(r"registerFloor\(0, \{ room:", js)
    assert "Math.rand" + "om" not in js


def test_cited_lines_say_what_the_room_says():
    roads = lines(PROBE, 1995, 2123)
    assert "static road_t road_read(" in lines(PROBE, 1995, 1995)
    for name in ("ggml_backend_graph_compute", "ggml_backend_tensor_set", "ggml_backend_tensor_get",
                 '\\"live_threads\\"', '\\"all_threads\\"', '\\"devices\\"'):
        assert name in roads, name
    assert "if (a.threads > 0) { cp.n_threads = a.threads;" in lines(PROBE, 1507, 1507)
    assert "llama_context_default_params().n_threads" in lines(PROBE, 2086, 2086)
    assert "static std::string tables_on_json(" in lines(PROBE, 970, 970)
    assert '"tables_on"' in read(PROBE) or '\\"tables_on\\"' in read(PROBE)
    assert "threads" not in read("helper/icecore/live.py")  # Live never passes --threads
    route = lines("helper/icecore/api.py", 272, 282)
    assert "def roads(q, b):" in route and 'app.route("POST", "/api/roads", roads)' in route


def test_probe_reads_the_roads_flags():
    cpp = read(PROBE)
    assert 'o == "--type") r.type = val();' in cpp and 'o == "--mib") r.mib = to_int(o, val());' in cpp
    assert 'a.cmd == "roads") o = cmd_roads(a);' in cpp


def test_roads_runs_the_probe_with_type_and_mib(monkeypatch):
    seen = {}

    def fake_run(args, home=None, timeout=None):
        seen.update(args=args, timeout=timeout)
        return {"ok": True}
    monkeypatch.setattr(probe, "run", fake_run)
    assert probe.roads("q6_K", mib=256) == {"ok": True}
    assert seen["args"] == ["roads", "--type", "q6_K", "--mib", 256]


def test_live_state_carries_tables_on():
    assert '"weights_on", "tables_on", "load_ms"' in read("helper/icecore/live.py")


def test_probe_readme_documents_roads():
    readme = read("probe/README.md")
    assert "### `roads [--type q4_K] [--mib 512]`" in readme
    assert '"weights_on", "tables_on", "load_ms"}' in readme
