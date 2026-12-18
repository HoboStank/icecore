"""The tapes' cuts (compaction): the calls where a harness threw most of its history away and sent the model something
shorter instead (replay.find_cuts, replay.cuts_kept, floor_tapes.js tapeCutBox). The run here is made up in the board's
formats; a side call with a small prompt must not count as a cut."""
import json
import os
import re
import sys
import threading

import pytest

from icecore import replay, server
from test_replay import chain, pin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from check_screens import audit, find_browser, run  # noqa: E402

SUMMARY = "Summary of the work so far: the server is in app.py, port 5000. Next: run the tests."
CUT_AT, SIDE_AT, CALLS = 9, 5, 14


def cut_run():
    """CALLS calls. The prompt grows 1,000 tokens a call; call SIDE_AT is a side call (a title: 300 tokens, the same
    message count); at call CUT_AT the harness drops its history: 7,500 -> 2,500 tokens, 14 -> 3 messages, and sends the
    summary (new) with the system prompt and the task (seen before, so the record leaves them out)."""
    meter = [{"ts": 100.0, "event": "start", "reply_limits": {"context_window": 1048576}}]
    rec = [{"kind": "start", "ts": 100.0},
           {"kind": "req", "ts": 101.0, "n": 2, "new": [{"i": 0, "role": "system", "text": "You are a made-up agent."},
                                                       {"i": 1, "role": "user", "text": "Start the server."}]}]
    n, tokens = 2, 1500
    for c in range(1, CALLS + 1):
        if c == SIDE_AT:
            inp = 300
        elif c == CUT_AT:
            tokens, n = 2500, 3
            inp = tokens
        else:
            inp = tokens
        if c > 1 and c != SIDE_AT:
            new = [{"i": 2, "role": "user", "text": SUMMARY}] if c == CUT_AT else [{"i": n - 1, "role": "tool", "text": "ok %d" % c}]
            rec.append({"kind": "req", "ts": 100.0 + 2 * c, "n": n, "new": new})
        elif c == SIDE_AT:
            rec.append({"kind": "req", "ts": 100.0 + 2 * c, "n": n, "new": []})
        last = c == CALLS
        meter.append({"ts": 100.0 + 2 * c, "call": c, "rseq": len(rec) - 1, "input": inp, "cached": 0, "output": 40,
                      "finish_reason": "stop" if last or c == SIDE_AT else "tool_calls", "status": 200})
        said = {"role": "assistant", "text": "A title." if c == SIDE_AT else "Done." if last else "Step %d." % c}
        if not last and c != SIDE_AT:
            said["calls"] = [{"name": "bash", "args": json.dumps({"command": "step %d" % c})}]
        rec.append({"kind": "resp", "ts": 101.0 + 2 * c, "new": [said]})
        if c != SIDE_AT:                            # a side call adds nothing to the history
            tokens += 1000
            n += 2
    ctrf = {"results": {"summary": {"tests": 1, "passed": 1, "failed": 0}, "tests": [{"name": "t::a", "status": "passed"}]}}
    return {
        "agent/trajectory.json": json.dumps({"schema_version": "ATIF-v1.8", "agent": {"name": "made-up"}, "steps": []}),
        "agent/hlb-meter.jsonl": "\n".join(json.dumps(m) for m in meter) + "\n",
        "hlb-record.jsonl": chain(rec),
        "result.json": json.dumps({"verifier_result": {"rewards": {"reward": 1.0}}}),
        "verifier/ctrf.json": json.dumps(ctrf),
    }


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The first tape's two runs of try 1, both replaced by the made-up run with a cut."""
    files = {k: v.encode() for k, v in cut_run().items()}
    moment = replay.PACKS["moment"]
    trials = [dict(t) for t in moment["trials"] if t["attempt"] == 1]
    monkeypatch.setitem(replay.PACKS, "moment", dict(moment, trials=trials))
    for t in trials:
        pin(t, files)
        os.makedirs(replay.trial_dir(str(tmp_path), moment, t))
        for name, data in files.items():
            with open(replay._local(str(tmp_path), moment, t, name), "wb") as fh:
                fh.write(data)
    return str(tmp_path), trials


def test_a_cut_is_found_and_says_what_was_kept(home):
    h, trials = home
    r = replay.read_run(h, "moment", trials[0]["trial_id"])
    assert r["chain"]["ok"] and len(r["calls"]) == CALLS
    assert [c["input"] for c in r["calls"]][SIDE_AT - 2:SIDE_AT + 1] == [4500, 300, 5500]     # the side call: small, but n same
    assert r["cuts"] == [{"call": CUT_AT, "from": 7500, "to": 2500, "n_from": 14, "n_to": 3,
                          "kept": [{"role": "user", "text": SUMMARY, "chars": len(SUMMARY)}]}]


def test_what_was_kept_is_capped():
    calls = [{"call": 1, "rseq": 1, "input": 9000, "n": 20}, {"call": 2, "rseq": 3, "input": 1000, "n": 3}]
    rec = {3: {"new": [{"role": "user", "text": "x" * (replay.KEPT_CAP + 50)}, "not a message"]}}
    kept = replay.cuts_kept(replay.find_cuts(calls), calls, rec)[0]["kept"]
    assert kept == [{"role": "user", "text": "x" * replay.KEPT_CAP, "chars": replay.KEPT_CAP + 50}]


PAGE, BROWSER = os.path.join(ROOT, "web", "dist", "index.html"), find_browser()
needs_page = pytest.mark.skipif(not os.path.isfile(PAGE) or not BROWSER, reason="needs the built page and Chrome or Edge")


@pytest.fixture
def helper(home):
    h, _ = home
    with open(os.path.join(ROOT, "data", "demo", "qwen4-35b-a3b-q4_k_m.json"), encoding="utf-8") as fh:
        header = json.load(fh)
    app = server.App(h)
    app.route("GET", "/api/models", lambda q, b: {"models": [{"id": "abc", "name": "A model", "file_name": "x.gguf", "path": "x.gguf"}]})
    app.route("GET", "/api/model", lambda q, b: header)
    app.route("GET", "/api/live/state", lambda q, b: {"on": False, "phase": "off"})
    app.route("GET", "/api/live/answers", lambda q, b: {"answers": []})
    app.route("GET", "/api/replay/packs", lambda q, b: {"packs": replay.packs(h)})
    app.route("GET", "/api/replay/run", lambda q, b: replay.read_run(h, q["pack"], q["trial"]))
    httpd = server._Server(("127.0.0.1", 0), server.make_handler(app))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()
    httpd.server_close()


@needs_page
@pytest.mark.parametrize("size", [(1920, 900), (1366, 768)], ids=["1920x900", "1366x768"])
def test_the_cut_view_fits_and_shows_what_was_kept(helper, size):
    for wide in ("", "&wide=1"):
        res = audit(BROWSER, f"{helper}?only=tapes%3Fat%3Dcut{wide}#/start", size)
        assert res and res["fit"][0]["over"] == [] and res["problems"] == [], (wide, res and res["fit"])
    dom = re.sub(r"<script.*?</script>|<style.*?</style>", "", run(BROWSER, f"{helper}#/tapes?at=cut", size, ["--dump-dom"]), flags=re.S)
    assert f'<span data-nonum="label">call {CUT_AT}</span>' in dom                 # ?at=cut stands on the cut
    assert dom.count('class="tape-cutbox"') == 2 and dom.count('<text class="tape-cut"') == 2
    assert dom.count(SUMMARY) == 2 and 'id="tape-cut"' in dom and "the harness cut its history" in dom


def long_run(calls, passed=True, sys_text="You are a made-up agent.", task="Do the made-up task."):
    """A run of `calls` model calls in the board's formats: each call runs one shell command, the last one stops."""
    meter = [{"ts": 100.0, "event": "start", "reply_limits": {"context_window": 1048576}}]
    rec = [{"kind": "start", "ts": 100.0},
           {"kind": "req", "ts": 101.0, "n": 2, "new": [{"i": 0, "role": "system", "text": sys_text}, {"i": 1, "role": "user", "text": task}]}]
    for c in range(1, calls + 1):
        last = c == calls
        meter.append({"ts": 100.0 + 2 * c, "call": c, "rseq": 2 * c - 1, "input": 1500 + 200 * c, "cached": 1400 + 190 * c,
                      "output": 50, "finish_reason": "stop" if last else "tool_calls", "status": 200})
        said = {"role": "assistant", "text": "Done." if last else "Step %d." % c}
        if not last:
            said["calls"] = [{"name": "bash", "args": json.dumps({"command": "echo %d" % c})}]
        rec.append({"kind": "resp", "ts": 101.5 + 2 * c, "new": [said]})
        if not last:
            rec.append({"kind": "req", "ts": 102.0 + 2 * c, "n": 2 + 2 * c, "new": [{"i": 1 + 2 * c, "role": "tool", "text": str(c)}]})
    ok = 2 if passed else 1
    ctrf = {"results": {"summary": {"tests": 2, "passed": ok, "failed": 2 - ok},
                        "tests": [{"name": "t::a", "status": "passed"}, {"name": "t::b", "status": "passed" if passed else "failed"}]}}
    return {
        "agent/trajectory.json": json.dumps({"schema_version": "ATIF-v1.8", "agent": {"name": "made-up"}, "steps": []}),
        "agent/hlb-meter.jsonl": "\n".join(json.dumps(m) for m in meter) + "\n",
        "hlb-record.jsonl": chain(rec),
        "result.json": json.dumps({"verifier_result": {"rewards": {"reward": 1.0 if passed else 0.0}}}),
        "verifier/ctrf.json": json.dumps(ctrf),
    }


@needs_page
def test_a_run_of_823_calls_stays_inside_its_row(tmp_path, monkeypatch):
    """Codex's longest cut run on the board is 823 calls: every bar must start inside the row's 640 units."""
    files = {k: v.encode() for k, v in long_run(823).items()}
    moment = replay.PACKS["moment"]
    trials = [dict(t) for t in moment["trials"] if t["attempt"] == 1]
    monkeypatch.setitem(replay.PACKS, "moment", dict(moment, trials=trials))
    for t in trials:
        pin(t, files)
        os.makedirs(replay.trial_dir(str(tmp_path), moment, t))
        for name, data in files.items():
            with open(replay._local(str(tmp_path), moment, t, name), "wb") as fh:
                fh.write(data)
    gen = helper.__wrapped__((str(tmp_path), trials))
    base = next(gen)
    try:
        dom = run(BROWSER, f"{base}#/tapes?at=end", (1366, 768), ["--dump-dom"])
    finally:
        next(gen, None)
    xs = [float(x) for x in re.findall(r'<g class="tape-bar[^"]*" data-i="\d+"><rect x="([\d.]+)"', dom)]
    assert len(xs) == 2 * 823 and max(xs) < 640
