"""Floor 9, the tapes (web/src/floor_tapes.js): in the build, routed, linked from floor 9, walked by the audit, and safe
with text from other people's runs. Also: no two page files declare the same top-level name (the page is one script,
so a second `function tpDraw` would silently replace the first; the tapes once did, to floor 3's room)."""
import collections
import glob
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JS = "web/src/floor_tapes.js"


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def test_in_build_order_routed_and_audited():
    order = re.findall(r'"([^"]+)"', re.search(r"JS_ORDER = \[(.*?)\]", read("tools/build.py"), re.S).group(1))
    assert order.index("floors.js") < order.index("start.js") < order.index("floor_tapes.js") < order.index("app.js")
    js = read(JS)
    assert "VIEWS.tapes = " in js
    assert '"#/tapes"' in read("web/src/audit.js")
    assert 'tapes: "The tapes"' in read("web/src/app.js")
    assert re.search(r'FLOORS\[9\]\.links\.push\(\["The tapes', js)


def test_routes_match_the_helper():
    js, api = read(JS), read("helper/icecore/api.py")
    for route in ("/api/replay/packs", "/api/replay/fetch", "/api/replay/run"):
        assert route in js and f'"{route}"' in api


def test_run_text_is_escaped():
    js = read(JS)
    assert "Math.rand" + "om" not in js and "eval(" not in js
    # every piece of text from a run reaches the page through esc() (wrote, args, results, system prompt, task, errors):
    # each use of such a field is either inside esc(...) or only a condition (followed by ? && ||)
    for field in ("c.wrote.text", "t.args.text", "back.text", "c.back[0].text", "t.name", "flag"):
        for m in re.finditer(r"(?<![\w.-])" + re.escape(field) + r"(?![\w\[-])", js):
            before, after = js[max(0, m.start() - 6):m.start()], js[m.end():m.end() + 4]
            line = js[js.rfind("\n", 0, m.start()) + 1:js.find("\n", m.end())]
            if "${" not in line and "`" not in line:
                continue                                  # plain code (an assignment), not page text
            assert before.endswith("esc(") or re.match(r"\s*(\?|&&|\|\||\))", after), line.strip()[:160]
    assert "esc((r.system.text" in js and "tapeTxt(task" in js


def test_no_page_file_redeclares_a_name():
    pat = re.compile(r"^(?:async\s+)?function\s+([A-Za-z_$][\w$]*)|^(?:const|let|var|class)\s+([A-Za-z_$][\w$]*)", re.M)
    where = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(ROOT, "web", "src", "*.js"))):
        for m in pat.finditer(read(os.path.relpath(f, ROOT))):
            where[m.group(1) or m.group(2)].append(os.path.basename(f))
    assert {k: v for k, v in where.items() if len(v) > 1} == {}
