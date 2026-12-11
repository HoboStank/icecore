"""Floor 6, the big notepad (web/src/floor_kv.js, kvRoom): the helper names the word at every row of the read from
Live's own saved answers (Session.kv_words), keeps them with the read and serves the last read again (GET /api/live/kv)
for a page opened later or the window of its own; the page asks through the Live dock (one client), shows two kinds of
answers in its Chat, never colours a row that wasn't read, and says when it is replaying."""
import json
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


def _step(phase, pos, piece):
    return {"event": "step", "phase": phase, "pos": pos, "token": {"id": 0, "piece": piece}}


def _save(home, aid, path, question, steps, finished, state="done"):
    """One answer as Live keeps it: its file (head line, then events) and its line in index.jsonl."""
    d = os.path.join(home, "data", "live")
    os.makedirs(d, exist_ok=True)
    meta = {"id": aid, "model": {"path": path}, "question": question, "state": state, "finished": finished}
    req = {"messages": [{"role": "user", "content": question}]}
    with open(os.path.join(d, aid + ".jsonl"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"icecore_live_answer": 1, "meta": meta, "request": req}) + "\n")
        for e in steps + [{"event": state}]:
            fh.write(json.dumps(e) + "\n")
    with open(os.path.join(d, "index.jsonl"), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(meta) + "\n")


def _chat(home):
    # an older answer (positions 0-9), then a newer one that read position 9 again and went on (9-13); another
    # model's answer, and one that ended after the read, must not be used
    _save(home, "20000101-000001-aaaaaa", "m.gguf", "Why ice?", [
        _step("read", 0, "<|im_start|>"), _step("read", 1, "user"), _step("read", 2, "\n"), _step("read", 3, "Why"),
        _step("read", 4, " ice"), _step("read", 5, "?"), _step("read", 6, "<|im_end|>"),
        _step("write", 7, "Because"), _step("write", 8, " cold"), _step("write", 9, "<|im_end|>")], "2000-01-01 00:00:02")
    _save(home, "20000101-000003-bbbbbb", "m.gguf", "And snow?", [
        _step("read", 9, "<|im_start|>"), _step("read", 10, "And"), _step("read", 11, " snow"), _step("read", 12, "?"),
        _step("write", 13, "Flakes")], "2000-01-01 00:00:04")
    _save(home, "20000101-000005-cccccc", "other.gguf", "Hi", [_step("write", 13, "WRONG")], "2000-01-01 00:00:06")
    _save(home, "29990101-000000-dddddd", "m.gguf", "Later", [_step("write", 13, "LATER")], "2999-01-01 00:00:00")


KV_EV = {"event": "kv", "bytes": 0, "parts": [], "check": None, "layout": "test",
         "sections": [{"kind": "kv", "pos": list(range(15)), "cells": 15}]}


class _Fake(live.Session):
    """A session whose engine answers the kv request at once (as in test_floor_kv_look.py)."""

    def __init__(self, home):
        super().__init__(home)
        self.phase = "ready"
        self.ready = {"probe": {"version": "test", "features": ["kv"]}}
        self.model = {"path": "m.gguf"}

    def _send(self, run):
        self.cur = run
        run.state = "writing"
        with open(run.request["kv"]["file"], "wb"):
            pass

        def answer():
            with self.cv:
                for ev in (KV_EV, {"event": "done", "reason": "kv"}):
                    self._add(run, ev)
                self.cv.notify_all()
        threading.Thread(target=answer).start()


def test_every_row_gets_its_word_from_lives_own_answers():
    with tempfile.TemporaryDirectory() as home:
        _chat(home)
        s = live.Session(home)
        got = s.kv_words(KV_EV, "m.gguf", "2100-01-01 00:00:00")
        w = got["words"]
        assert [x[0] for x in w[:9]] == ["<|im_start|>", "user", "\n", "Why", " ice", "?", "<|im_end|>", "Because", " cold"]
        # the chat template is dim, the question one colour, the answer another (the dock's own rule, lxReadDone)
        assert [x[1] for x in w[:9]] == ["tpl", "tpl", "tpl", "you", "you", "you", "tpl", "ans", "ans"]
        # a place written again by a later answer gets the later word; another model's or a later answer's never
        assert w[9] == ["<|im_start|>", "tpl"] and w[10] == ["And", "you"] and w[13] == ["Flakes", "ans"]
        assert w[14] is None                                     # no answer says: no word made up
        assert got["after"] == {"id": "20000101-000003-bbbbbb", "question": "And snow?"}
        # read before the newer answer ended: only the older one counts
        early = s.kv_words(KV_EV, "m.gguf", "2000-01-01 00:00:03")
        assert early["after"]["id"] == "20000101-000001-aaaaaa" and early["words"][9] == ["<|im_end|>", "tpl"]
        assert early["words"][10] is None


def test_the_read_keeps_its_words_and_is_served_again():
    with tempfile.TemporaryDirectory() as home:
        s = _Fake(home)
        with pytest.raises(KeyError, match="no notepad"):
            s.kv_last()
        _chat(home)
        r = s.kv({"check": True})
        assert r["after"]["id"] == "20000101-000003-bbbbbb" and r["words"][13] == ["Flakes", "ans"]
        last = s.kv_last()
        assert last["words"] == r["words"] and last["after"] == r["after"] and last["kv"]["sections"] == KV_EV["sections"]
        # a read kept by an older icecore (no words): they are found the same way when it is served
        f = os.path.join(home, "data", "live", "kv", "notepad.json")
        with open(f, encoding="utf-8") as fh:
            old = json.load(fh)
        del old["words"], old["after"]
        with open(f, "w", encoding="utf-8") as fh:
            json.dump(old, fh)
        assert s.kv_last()["words"] == r["words"]


def test_last_read_route_and_new_code_at_the_ends():
    api = read("helper/icecore/api.py")
    assert 'app.route("GET", "/api/live/kv", live_kv_last)' in api
    assert api.index("def live_kv_last") > api.index('app.route("GET", "/api/live/kv/part", live_kv_part)')
    src = read("helper/icecore/live.py")
    # the other floors cite live.py by line number: the new code sits at the end of the file
    assert "CTX = 8192" in src.splitlines()[26] and 'setdefault("-c", str(CTX))' in src.splitlines()[176]
    assert src.index("def kv_words") > src.index("def kv_part") and src.index("def kv_last") > src.index("def kv_part")


def test_chat_lives_in_the_right_hand_panel_and_asks_through_the_dock():
    js, b, f = read("web/src/floor_kv.js"), read("web/src/building.js"), read("web/src/floors.js")
    assert re.search(r"registerFloor\(6, \{[^}]*info: kcInfo", js)
    assert "FLOOR_MODS[n].info($(\"#info\"))" in b and "info(panel)" in f
    assert 'h.textContent = "Chat"' in js and "info.insertBefore(h, first)" in js   # the first tab, so it is the one shown
    # one client: the chat hands its question to the Live dock (lxSend), it never posts to Live itself
    send = js[js.index("async function kcSend"):js.index("\n}", js.index("async function kcSend"))]
    assert "lxSend()" in send and '$("#dk-in").value = q' in send
    assert "/api/live/ask" not in js
    # two kinds of answer, plainly told apart
    assert 'KC_GUIDE = "icecore guide · ready-written"' in js and "· on your PC" in js
    for q in ("What am I looking at?", "Why blue and orange?", "Keys and values?", "Why do only "):
        assert q in js, q
    # Live off: the chat says how to switch it on, and the button does it
    assert 'id="kc-on"' in js and "lxSwitch(true)" in js


def test_no_colour_is_drawn_that_wasnt_read_and_a_replay_says_so():
    js = read("web/src/floor_kv.js")
    paint = js[js.index("function kpPaint"):js.index("\nfunction ", js.index("function kpPaint") + 10)]
    pend = paint[paint.index("if (w.pending)"):paint.index("} else if (!pic)")]
    assert "drawImage" not in pend and "not read yet" in pend
    # rows Live wrote after the read are pending; a saved answer played again (no live stream) never is
    assert "if (!a || !a.es) return null;" in js
    assert "<b>Replay</b>" in js and "not live" in js
    # when the answer ends the notepad is read the same way as before (one POST)
    assert js.count('API.post("/api/live/kv"') == 1


def test_window_of_its_own_and_what_design_a_replaced_is_gone():
    js, css = read("web/src/floor_kv.js"), read("web/src/style.css")
    assert "only=kv" in js and 'new BroadcastChannel("icecore-kv")' in js and "Open in its own window" in js
    assert '"/api/live/kv"' in js and "klLast" in js
    for gone in ("function klDraw", "function kvAsk", "kv-trace", "kv-tabs", "kl-grid"):
        assert gone not in js and gone not in css, gone
