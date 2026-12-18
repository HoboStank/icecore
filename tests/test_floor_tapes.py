"""Floor 9, the tapes (web/src/floor_tapes.js): in the build, routed, linked from floor 9, walked by the audit, and safe
with text from other people's runs. Also: no two page files declare the same top-level name (the page is one script,
so a second `function tpDraw` would silently replace the first; the tapes once did, to floor 3's room)."""
import collections
import glob
import json
import os
import re
import shutil
import subprocess

import pytest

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


def broken_words(chain):
    """floor_tapes.js's own tapeBroken() for a run with this chain check; numbers come back as [n]."""
    code = re.search(r"function tapeBroken.*?\n}\n", read(JS), re.S).group(0)
    code += "const wk = t => '[' + t + ']', fmt = String;\n"
    code += "console.log(JSON.stringify(tapeBroken(%s)))" % json.dumps({"chain": chain})
    return json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", check=True).stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not on this machine")
def test_a_broken_chain_is_said_plainly():
    # the chain test_replay.py breaks: line 4 changed, so line 5's prev no longer matches (replay.check_chain says at 4)
    assert broken_words({"ok": False, "at": 4, "lines": 7}) == (
        "⚠ This run's record failed its check: its hash chain breaks between lines [4] and [5] of [7], so a line was "
        "changed after it was written. What it shows from the record is unverified.")
    assert "breaks at line [1] of [7]" in broken_words({"ok": False, "at": 0, "lines": 7})
    assert broken_words({"ok": True, "at": None, "lines": 7}) == "" and broken_words(None) == ""


def test_a_broken_chain_marks_the_row():
    row = re.search(r"function tapeRow.*?\n}\n", read(JS), re.S).group(0)
    assert "tapeBroken(r)" in row and '" unverified"' in row and "Unverified:" in row


def node_json(code):
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", check=True).stdout
    return json.loads(out)


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not on this machine")
def test_the_address_after_a_question_mark_is_options():
    """#/tapes?at=end is the tapes view with at=end (before, the router read "tapes?at=end" as a view's name)."""
    code = re.search(r"function parseRoute.*?\n}\n", read("web/src/app.js"), re.S).group(0)
    code += "let M = null; const location = { hash: '' };\n"
    code += ("console.log(JSON.stringify(['#/tapes?at=end', '#/tapes', '#/floor/9?x=1', '#/tapes?at=12&y=2'].map(h => {"
             " location.hash = h; const r = parseRoute(); return [r.view, r.parts, r.query.get('at')]; })))")
    assert node_json(code) == [["tapes", ["tapes"], "end"], ["tapes", ["tapes"], None], ["floor", ["floor", "9"], None],
                               ["tapes", ["tapes"], "12"]]


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not on this machine")
def test_to_the_end_and_to_a_call():
    """tapeGoTo with the longer run 13 calls long: end = the last call (step 12); a number is a call counted from 1,
    kept inside the run; anything else leaves the room where it was."""
    code = re.search(r"function tapeGoTo.*?\n}\n", read(JS), re.S).group(0)
    code += "const TAPE = { step: 4 }, tapeMax = () => 13;\n"
    code += ("console.log(JSON.stringify(['end', '1', '7', '99', '0', 'soon', null, '-3'].map(a => {"
             " TAPE.step = 4; tapeGoTo(a); return TAPE.step; })))")
    assert node_json(code) == [12, 0, 6, 12, -1, 4, 4, 4]


def test_to_the_end_button_key_and_audit():
    js = read(JS)
    assert 'id="tape-end"' in js and '$("#tape-end", el).onclick' in js and 'End: "#tape-end"' in js
    assert 'TAPE.want = r && r.query ? r.query.get("at") : null' in js       # the address is read on every visit
    assert '"#/tapes?at=end"' in read("web/src/audit.js")                    # the audit walks the end view too
    assert '"tapes?at=end"' in read("tools/check_screens.py")
