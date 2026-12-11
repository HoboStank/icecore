"""Floor 6, look inside (web/src/floor_kv.js, klDraw): the helper hands icecore-probe's `kv` request over, keeps the
rows it wrote, and serves one part's stored numbers exactly as written; the probe's reader is wired in without moving
any line the other floors cite; and, with ICECORE_TEST_KV=1, the real probe reads a real model's memory and its own
check passes (the notes equal llama.cpp's own Kcur / Vcur, a reload gives the same scores, planted zeros change them,
planted layout mistakes are refused, and the memory is put back exactly)."""
import json
import os
import re
import struct
import subprocess
import tempfile
import threading

import pytest

from icecore import live

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


class _Fake(live.Session):
    """A session whose engine answers at once with the events given (and writes the rows it is asked to)."""

    def __init__(self, home, events, features=("kv",), rows=b""):
        super().__init__(home)
        self.phase = "ready"
        self.ready = {"probe": {"version": "test", "features": list(features)}}
        self.model = {"path": "m.gguf"}
        self.sent = []
        self._events = events
        self._rows = rows

    def _send(self, run):
        self.sent.append(run.request)
        self.cur = run
        run.state = "writing"
        if "kv" in run.request:
            with open(run.request["kv"]["file"], "wb") as fh:
                fh.write(self._rows)

        def answer():
            with self.cv:
                for ev in self._events:
                    self._add(run, ev)
                self.cv.notify_all()
        threading.Thread(target=answer).start()


def _layout():
    # two parts: keys of 3 words x 2 F16 numbers, then one running state of 4 F32 numbers
    keys = struct.pack("<6e", 0.5, -1.0, 2.0, 0.0, -0.25, 1.5)
    state = struct.pack("<4f", 1.0, -2.0, 3.0, -4.0)
    parts = [{"group": "notes", "what": "key", "rows": 3, "cols": 2, "row_bytes": 4, "offset": 0, "type": "f16"},
             {"group": "summary", "what": "state", "rows": 1, "cols": 4, "row_bytes": 16, "offset": 12, "type": "f32"}]
    return keys + state, {"event": "kv", "bytes": 99, "parts": parts, "sections": [], "check": None}


def test_kv_passes_the_request_and_keeps_the_layout():
    rows, ev = _layout()
    with tempfile.TemporaryDirectory() as home:
        s = _Fake(home, [ev, {"event": "done", "reason": "kv"}], rows=rows)
        r = s.kv({"check": True})
        assert s.sent == [{"kv": {"file": os.path.join(home, "data", "live", "kv", "notepad.new.bin"), "check": True}}]
        assert not os.path.exists(os.path.join(home, "data", "live", "kv", "notepad.new.bin"))
        assert r["kv"] is ev and r["model"]["path"] == "m.gguf" and s.phase == "ready"
        with open(os.path.join(home, "data", "live", "kv", "notepad.json"), encoding="utf-8") as fh:
            assert json.load(fh)["kv"]["parts"] == ev["parts"]
        # one part, all rows, and a slice: the bytes exactly as the probe wrote them
        data, p = s.kv_part(0)
        assert data == rows[:12] and p["what"] == "key"
        assert struct.unpack("<6e", data) == (0.5, -1.0, 2.0, 0.0, -0.25, 1.5)
        assert s.kv_part(0, 1, 1)[0] == rows[4:8]
        assert s.kv_part(0, 2, 99)[0] == rows[8:12]          # past the end: only what is there
        assert struct.unpack("<4f", s.kv_part(1)[0]) == (1.0, -2.0, 3.0, -4.0)
        with pytest.raises(KeyError):
            s.kv_part(2)
        with pytest.raises(KeyError):
            s.kv_part(-1)


def test_kv_part_refuses_a_short_file_and_a_missing_read():
    rows, ev = _layout()
    with tempfile.TemporaryDirectory() as home:
        s = _Fake(home, [ev, {"event": "done", "reason": "kv"}], rows=rows[:20])   # planted: the file is cut short
        with pytest.raises(KeyError, match="no notepad"):
            s.kv_part(0)
        s.kv({})
        assert s.kv_part(0)[0] == rows[:12]
        with pytest.raises(ValueError, match="shorter than its layout"):
            s.kv_part(1)


def test_kv_says_why_it_cant_run():
    with tempfile.TemporaryDirectory() as home:
        with pytest.raises(live.LiveError, match="can't read the notepad yet"):
            _Fake(home, [], features=("attn",)).kv({})
        s = _Fake(home, [{"event": "error", "error": "the memory is empty: ask Live something first"}])
        with pytest.raises(live.LiveError, match="ask Live something first"):
            s.kv({})
        s = _Fake(home, [])
        s.phase = "writing"
        with pytest.raises(live.LiveError, match="still busy"):
            s.kv({})


def test_routes_and_page_are_wired():
    api = read("helper/icecore/api.py")
    assert 'app.route("POST", "/api/live/kv", live_kv)' in api
    assert 'app.route("GET", "/api/live/kv/part", live_kv_part)' in api
    assert '"application/octet-stream"' in api
    js = read("web/src/floor_kv.js")
    assert '"/api/live/kv"' in js and "/api/live/kv/part?i=" in js
    assert "Math.rand" + "om" not in js
    # the page shows each stored number exactly: F16 widened without rounding
    assert "function klF16(h)" in js and "2 ** -24" in js and "getFloat32(i * 4, true)" in js


def test_probe_reader_is_wired_in_without_moving_cited_lines():
    src = read("probe/icecore-probe.cpp")
    L = src.splitlines()
    # the same-line hooks (the other floors cite this file by line number, so nothing above the end moved)
    assert L[829].startswith("static bool kv_capture_on(); static bool kv_capture_cb(") and L[829].endswith(
        "static bool trace_cb(struct ggml_tensor * t, bool ask, void * ud) {")
    assert "if (kv_capture_on()) return kv_capture_cb(t, ask);" in L[835]
    assert L[1867].endswith("static std::string cmd_live(const args_t & a) {") and "static void kv_request(" in L[1867]
    assert 'req.get("kv")' in L[2270] and "kv_request(model, ctx, batch, *jk, a, arch, n_ctx, a.plain)" in L[2270]
    assert '\\"top_k_top_p\\", \\"kv\\"]' in src
    # the reader: llama.cpp's saved bytes, every byte accounted for, and the check
    tail = src[src.index("// ---- floor 6, look inside"):]
    for name in ("llama_state_seq_get_data", "llama_state_seq_set_data", "llama_memory_clear", "kv_read_cache",
                 "kv_read_recurrent", "are left over after reading the layout", "Kcur-", "Vcur-", "ggml_fp32_to_fp16",
                 "planted_layout", "memory_restored"):
        assert name in tail, name
    readme = read("probe/README.md")
    assert '#### Look inside the notepad: `{"kv": {"file": "<path>", "check": true}}`' in readme


def test_llama_cpp_layout_is_the_one_read():
    """The reader follows llama.cpp b13019's state_write; if the source copy is here, check the fields it expects."""
    src = os.path.join(os.environ.get("ICECORE_LLAMA_SRC") or os.path.join(ROOT, "local", "llama.cpp-src"), "src")
    if not os.path.isdir(src):
        pytest.skip("no llama.cpp source copy in local/ (or set ICECORE_LLAMA_SRC)")
    kv = open(os.path.join(src, "llama-kv-cache.cpp"), encoding="utf-8").read()
    body = kv[kv.index("void llama_kv_cache::state_write_data("):]
    body = body[:body.index("\n}\n")]
    order = [body.index(s) for s in ("io.write(&v_trans", "io.write(&n_layer", "io.write(&n_rot_k", "io.write(&n_rot_v",
                                     "io.write(&k_type_i", "io.write(&k_size_row")]
    assert order == sorted(order)
    meta = kv[kv.index("void llama_kv_cache::state_write_meta("):]
    meta = meta[:meta.index("\n}\n")]
    assert [meta.index(s) for s in ("io.write(&pos", "io.write(&n_seq_id", "io.write(&ext", "io.write(&seq_id")] == sorted(
        meta.index(s) for s in ("io.write(&pos", "io.write(&n_seq_id", "io.write(&ext", "io.write(&seq_id"))
    rec = open(os.path.join(src, "llama-memory-recurrent.cpp"), encoding="utf-8").read()
    rd = rec[rec.index("void llama_memory_recurrent::state_write_data("):]
    rd = rd[:rd.index("\n}\n")]
    assert "io.write(&s_trans" in rd and "p_l[il] != nullptr" in rd
    hy = open(os.path.join(src, "llama-memory-hybrid.cpp"), encoding="utf-8").read()
    assert re.search(r"mem_attn->state_write\(io, seq_id, flags\);\s*mem_recr->state_write\(io, seq_id, flags\);", hy)


# ---- the real thing: ICECORE_TEST_KV=1, a built probe and llama.cpp ----
def _probe():
    for p in ("probe/build/Release/icecore-probe.exe", "probe/build/icecore-probe.exe", "probe/build/icecore-probe"):
        if os.path.isfile(os.path.join(ROOT, p)):
            return os.path.join(ROOT, p)
    return None


KV_MODELS = [m for m in os.environ.get("ICECORE_TEST_KV_MODELS", "local/models/Qwen3-0.6B-Q8_0.gguf").split(";") if m]


@pytest.mark.skipif(os.environ.get("ICECORE_TEST_KV") != "1", reason="set ICECORE_TEST_KV=1 (runs the real probe)")
@pytest.mark.parametrize("model", KV_MODELS)
def test_real_probe_reads_the_notepad_and_its_check_passes(model):
    exe = _probe()
    lib = os.environ.get("ICECORE_LLAMA_DIR", os.path.join(ROOT, "local", "llama", "cpu"))
    path = model if os.path.isabs(model) else os.path.join(ROOT, model)
    if not exe or not os.path.isfile(path):
        pytest.skip("no probe build or no model")
    with tempfile.TemporaryDirectory() as tmp:
        rows = os.path.join(tmp, "notepad.bin")
        env = dict(os.environ, PATH=lib + os.pathsep + os.environ.get("PATH", ""))
        ngl = os.environ.get("ICECORE_TEST_KV_NGL", "0")
        reqs = [{"messages": [{"role": "user", "content": "Why does ice float? One sentence."}], "max": 24},
                {"kv": {"file": rows, "check": True}},
                {"messages": [{"role": "user", "content": "Why does ice float? One sentence."}], "max": 24},
                {"quit": True}]
        out = subprocess.run([exe, "live", "-m", path, "--llama-dir", lib, "-ngl", ngl, "-c", "2048"],
                             input="\n".join(json.dumps(r) for r in reqs) + "\n", capture_output=True, text=True,
                             encoding="utf-8", env=env, timeout=1800)
        evs = [json.loads(x) for x in out.stdout.splitlines() if x.startswith("{")]
        errs = [e for e in evs if e.get("event") == "error"]
        assert not errs, errs
        kv = next(e for e in evs if e.get("event") == "kv")
        dones = [e for e in evs if e.get("event") == "done"]
        assert [d["reason"] for d in dones][1] == "kv"
        # every byte read, the rows file as long as its layout
        assert os.path.getsize(rows) == kv["file_bytes"] == sum(p["rows"] * p["row_bytes"] for p in kv["parts"])
        notes = [s for s in kv["sections"] if s["kind"] == "kv"]
        assert notes and notes[0]["pos"][-1] == kv["pos_max"] == dones[0]["memory"]["pos_max"]
        c = kv["check"]
        assert c["second_way"]["layers_checked"] > 0
        assert c["second_way"]["layers_equal"] == c["second_way"]["layers_checked"], c["second_way"]
        assert c["second_way"]["old_rows_unchanged"]
        assert c["reload"]["scores_identical"], c["reload"]
        assert c["planted"] and all(x["scores_changed"] for x in c["planted"]), c["planted"]
        assert c["planted_layout"] and all(x["refused"] for x in c["planted_layout"]), c["planted_layout"]
        assert c["memory_restored"]
        # Live carries on after the check: the next question is answered
        assert len(dones) == 3 and dones[2].get("text")
        # one number read back from the rows file equals the layout's own min or max somewhere
        p = kv["parts"][0]
        with open(rows, "rb") as fh:
            fh.seek(p["offset"])
            raw = fh.read(p["rows"] * p["row_bytes"])
        fmt_ = {"f16": "e", "f32": "f", "bf16": None}[p["type"]]
        if fmt_:
            vals = struct.unpack("<%d%s" % (p["rows"] * p["cols"], fmt_), raw)
            assert abs(min(vals) - p["min"]) < 1e-6 * max(1, abs(p["min"])) and abs(max(vals) - p["max"]) < 1e-6 * max(1, abs(p["max"]))


def _bare_code_refs(js):
    """Code references printed as page text (not inside <code>): the audit flags their digits (b13019, line numbers)."""
    return [m.start() for m in re.finditer(r"\$\{esc\((?:KL|KV)_SRC\.\w+\)\}", js) if not js[:m.start()].endswith("<code>")]


def test_code_references_on_the_page_sit_in_code():
    # the build's audit walks the page offline, where Look inside shows another message; this covers the online one
    assert _bare_code_refs(read("web/src/floor_kv.js")) == []
    # planted: the line as it was before the fix is caught
    assert _bare_code_refs('<p class="dim kv-small">Read with ${esc(KL_SRC.read)}.</p>') == [34]


def test_a_failed_read_keeps_the_last_good_notepad():
    # review of PR 24: the rows of a failed read must never sit next to the layout of an older one
    rows, ev = _layout()
    with tempfile.TemporaryDirectory() as home:
        s = _Fake(home, [ev, {"event": "done", "reason": "kv"}], rows=rows)
        s.kv({"check": True})
        bad = _Fake(home, [{"event": "error", "error": "the check failed"}], rows=b"\xff" * 28)
        with pytest.raises(live.LiveError):
            bad.kv({"check": True})
        assert bad.kv_part(0)[0] == rows[:12]
        with open(os.path.join(home, "data", "live", "kv", "notepad.json"), encoding="utf-8") as fh:
            assert json.load(fh)["kv"]["parts"] == ev["parts"]


def test_probe_puts_the_memory_back_on_every_way_out():
    # review of PR 24: the check changes the running memory; a throw part-way must not leave it changed,
    # and the rows file is written only after the read and its check have passed
    src = read("probe/icecore-probe.cpp")
    body = src[src.index("static void kv_request(llama_model * model"):]
    body = body[:body.index("\n}\n") if "\n}\n" in body else len(body)]
    guard = body.index("} put_back{ [&] { load(B0); } };")
    assert guard < body.index("const auto La = decode1(true);")
    assert body.index("put_back.armed = false;") > body.index("if (!restored) throw")
    assert body.count("write_out(") == 1 and body.index("write_out(") > body.index("put_back.armed = false;")
