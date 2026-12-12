"""The tapes (helper/icecore/replay.py): downloads on a click, checked against the pinned sizes and sha256; one run read from the
board's meter, record, trajectory and tests. Every file here is made up by the test in the board's formats: no run from
the board is kept in this repo."""
import hashlib
import io
import json
import os
import re

import pytest

from icecore import replay

PACK = "moment"
P = replay.PACKS[PACK]


def chain(entries):
    """Record lines with seq and prev filled in, as the board's Recorder writes them."""
    out, prev = [], ""
    for i, e in enumerate(entries):
        line = json.dumps(dict(seq=i, prev=prev, **e), separators=(",", ":"))
        out.append(line)
        prev = hashlib.sha256(line.encode()).hexdigest()[:16]
    return "\n".join(out) + "\n"


def made_up_run(sys_text="You are a small agent.", task="Start a web server on port 5000 and leave it running."):
    meter = [
        {"ts": 100.0, "event": "start", "effort": "high", "reply_limits": {"context_window": 1048576}},
        {"ts": 100.5, "method": "GET", "path": "/", "status": 200},                       # a health check, not a model call
        {"ts": 101.0, "call": 1, "rseq": 1, "input": 1800, "cached": 1700, "output": 70, "finish_reason": "tool_calls", "status": 200},
        {"ts": 104.0, "call": 2, "rseq": 3, "input": 2100, "cached": 1800, "output": 90, "finish_reason": "tool_calls", "status": 200},
        {"ts": 109.5, "call": 3, "rseq": 5, "input": 2400, "cached": 2100, "output": 60, "finish_reason": "stop", "status": 200},
        {"ts": 110.0, "event": "agent_phase_ended"},
    ]
    record = chain([
        {"kind": "start", "ts": 100.0},
        {"kind": "req", "ts": 101.0, "n": 2, "new": [{"i": 0, "role": "system", "text": sys_text}, {"i": 1, "role": "user", "text": task}]},
        {"kind": "resp", "ts": 102.0, "new": [{"role": "assistant", "text": "Starting it.", "calls": [{"name": "bash", "args": '{"command": "nohup python3 app.py &"}'}]}]},
        {"kind": "req", "ts": 104.0, "n": 4, "new": [{"i": 3, "role": "tool", "text": "[The command timed out after 60s and was stopped.]"}]},
        {"kind": "resp", "ts": 105.0, "new": [{"role": "assistant", "text": "Trying again.", "calls": [{"name": "start", "args": '{"command": "python3 app.py"}'}]}]},
        {"kind": "req", "ts": 109.5, "n": 6, "new": [{"i": 5, "role": "tool", "text": '{"status":"running"}'}]},
        {"kind": "resp", "ts": 110.0, "new": [{"role": "assistant", "text": "Done. The server is running."}]},
    ])
    traj = {"schema_version": "ATIF-v1.8", "agent": {"name": "made-up", "version": "0.1"}, "steps": [
        {"step_id": 1, "source": "user", "message": task},
        {"step_id": 2, "source": "agent", "message": "Starting it.",
         "tool_calls": [{"tool_call_id": "c1", "function_name": "bash", "arguments": {"command": "nohup python3 app.py &"}}],
         "observation": {"results": [{"source_call_id": "c1", "content": "PID 7\n[The command timed out after 60s and was stopped.]"}]}},
    ]}
    ctrf = {"results": {"tool": {"name": "pytest"}, "summary": {"tests": 2, "passed": 1, "failed": 1},
                        "tests": [{"name": "t::test_saved", "status": "passed"},
                                  {"name": "t::test_running", "status": "failed",
                                   "trace": "def test_running():\n>   requests.get(url)\nE   ConnectionError: port 5000: Connection refused\n\nt.py:9: ConnectionError"}]}}
    result = {"verifier_result": {"rewards": {"reward": 0.0}}}
    return {
        "agent/trajectory.json": json.dumps(traj),
        "agent/hlb-meter.jsonl": "\n".join(json.dumps(m) for m in meter) + "\n",
        "hlb-record.jsonl": record,
        "result.json": json.dumps(result),
        "verifier/ctrf.json": json.dumps(ctrf),
    }


@pytest.fixture
def pack(monkeypatch):
    """A one-run pack whose pinned sizes and sha256 are the made-up files' own."""
    files = {k: v.encode() for k, v in made_up_run().items()}
    t = dict(P["trials"][0])
    pin(t, files)
    monkeypatch.setitem(replay.PACKS, "test", dict(P, trials=[t]))
    return t, files


def pin(t, files):
    """List the made-up files' own sizes and sha256 in the run, as PACKS lists the board's."""
    t["sizes"] = [len(files[f]) for f in replay.FILES]
    t["sha256"] = [hashlib.sha256(files[f]).hexdigest() for f in replay.FILES]


def opener_for(t, files, override=None):
    def opener(url, timeout=None):
        assert url.startswith(replay.BUCKET + t["path"] + "/")
        rel = url[len(replay.BUCKET + t["path"] + "/"):]
        return io.BytesIO((override or {}).get(rel, files[rel]))
    return opener


def test_packs_list_is_well_formed():
    assert P["release"] and P["model"] and P["task"] == "hf-model-inference"
    hs = {(t["harness"], t["attempt"]) for t in P["trials"]}
    assert hs == {(h, a) for h in ("pi", "mistral-vibe") for a in (1, 2, 3)}
    for t in P["trials"]:
        assert len(t["sizes"]) == len(replay.FILES) and all(isinstance(s, int) and 0 < s < replay.MAX_FILE for s in t["sizes"])
        assert len(t["sha256"]) == len(replay.FILES) and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in t["sha256"])
        assert t["path"].startswith("runs/") and ".." not in t["path"] and "\\" not in t["path"]


def test_nothing_downloaded_at_first(tmp_path):
    p = next(x for x in replay.packs(str(tmp_path)) if x["name"] == PACK)
    assert not p["downloaded"] and p["bytes"] == sum(sum(t["sizes"]) for t in P["trials"])
    with pytest.raises(replay.ReplayError):
        replay.read_run(str(tmp_path), PACK, P["trials"][0]["trial_id"])


def test_unknown_pack_and_run_are_refused(tmp_path):
    with pytest.raises(replay.ReplayError):
        replay.check_pack("../../etc")
    with pytest.raises(replay.ReplayError):
        replay.read_run(str(tmp_path), PACK, "not-a-run")


def test_fetch_downloads_checks_and_skips_what_is_there(tmp_path, pack):
    t, files = pack
    home = str(tmp_path)
    seen = []
    r = replay.fetch(home, "test", prog=lambda d, tot=None: seen.append((d, tot)), opener=opener_for(t, files))
    assert r["files"] == len(replay.FILES) and seen[-1][0] == seen[-1][1] == sum(t["sizes"])
    assert next(x for x in replay.packs(home) if x["name"] == "test")["downloaded"]
    assert not any(n.endswith(".part") for n in os.listdir(replay.trial_dir(home, replay.PACKS["test"], t)))
    again = replay.fetch(home, "test", opener=lambda *a, **k: pytest.fail("downloaded twice"))
    assert again["files"] == 0


def test_fetch_refuses_a_file_of_the_wrong_size(tmp_path, pack):
    t, files = pack
    with pytest.raises(replay.ReplayError, match="pinned"):
        replay.fetch(str(tmp_path), "test", opener=opener_for(t, files, {"result.json": b"{}"}))
    d = replay.trial_dir(str(tmp_path), replay.PACKS["test"], t)
    assert not os.path.exists(os.path.join(d, "result.json")) and not os.path.exists(os.path.join(d, "result.json.part"))


def test_fetch_refuses_a_file_whose_sha256_is_not_pinned(tmp_path, pack):
    t, files = pack
    good = files["result.json"]
    bad = good[:-1] + (b"0" if good[-1:] != b"0" else b"1")              # same size, one byte changed
    with pytest.raises(replay.ReplayError, match="sha256"):
        replay.fetch(str(tmp_path), "test", opener=opener_for(t, files, {"result.json": bad}))
    d = replay.trial_dir(str(tmp_path), replay.PACKS["test"], t)
    assert not os.path.exists(os.path.join(d, "result.json")) and not os.path.exists(os.path.join(d, "result.json.part"))


def test_remove_deletes_only_the_packs_files(tmp_path, pack):
    t, files = pack
    home = str(tmp_path)
    replay.fetch(home, "test", opener=opener_for(t, files))
    other = os.path.join(home, "data", "replay", "mine.txt")
    with open(other, "w") as fh:
        fh.write("not icecore's")
    assert replay.remove(home, "test")["removed"] == len(replay.FILES)
    assert os.path.exists(other) and not os.path.exists(replay.trial_dir(home, replay.PACKS["test"], t))


def test_read_run(tmp_path, pack):
    t, files = pack
    home = str(tmp_path)
    replay.fetch(home, "test", opener=opener_for(t, files))
    r = replay.read_run(home, "test", t["trial_id"])
    assert r["chain"] == {"ok": True, "at": None, "lines": 7}
    assert r["window"] == 1048576 and r["atif"] == "ATIF-v1.8"
    assert r["system"]["text"] == "You are a small agent." and r["task_text"]["text"].startswith("Start a web server")
    c = r["calls"]
    assert [k["call"] for k in c] == [1, 2, 3]                                   # the health check is not a call
    assert [k["input"] for k in c] == [1800, 2100, 2400] and [k["n"] for k in c] == [2, 4, 6]
    assert [k["t"] for k in c] == [0.0, 3.0, 8.5]
    assert c[0]["wrote"]["text"] == "Starting it."
    bash = c[0]["tools"][0]
    assert bash["name"] == "bash" and bash["kind"] == "shell"
    assert bash["result_from"] == "agent/trajectory.json" and bash["result"]["text"].startswith("PID 7")   # the fuller text
    assert bash["flag"] == "the harness stopped the command at its time limit"
    start = c[1]["tools"][0]
    assert start["kind"] == "process" and start["result"] is None                # not in the trajectory
    assert c[1]["back"][0]["text"] == '{"status":"running"}'                    # the record's copy instead
    assert c[2]["tools"] == [] and not c[2]["repeat"] and c[2]["finish"] == "stop"
    assert r["tests_summary"] == {"tests": 2, "passed": 1, "failed": 1} and r["reward"] == 0.0
    assert r["tests"][1]["why"]["text"] == "ConnectionError: port 5000: Connection refused"
    assert r["tests"][0]["why"]["text"] == ""
    assert r["cuts"] == []


def test_a_broken_chain_is_found(tmp_path, pack):
    t, files = pack
    lines = files["hlb-record.jsonl"].decode().split("\n")
    lines[3] = lines[3].replace('"n":4', '"n":3')                                # one line changed after the fact
    bad = ("\n".join(lines)).encode()
    files["hlb-record.jsonl"] = bad
    pin(t, files)
    replay.fetch(str(tmp_path), "test", opener=opener_for(t, files))
    assert replay.read_run(str(tmp_path), "test", t["trial_id"])["chain"] == {"ok": False, "at": 4, "lines": 7}


def test_cuts_need_both_signs():
    calls = [{"call": 1, "input": 500000, "n": 300}, {"call": 2, "input": 50000, "n": 12},     # a cut: both fall
             {"call": 3, "input": 60000, "n": 14}, {"call": 4, "input": 1200, "n": 30},       # tokens fall, count rises: a side call
             {"call": 5, "input": 61000, "n": 15}]
    assert replay.find_cuts(calls) == [{"call": 2, "from": 500000, "to": 50000, "n_from": 300, "n_to": 12}]


def test_a_call_the_record_kept_once_is_a_repeat(tmp_path, pack):
    t, files = pack
    rec = files["hlb-record.jsonl"].decode().splitlines()
    entries = [json.loads(x) for x in rec]
    for e in entries:
        e.pop("seq"), e.pop("prev")
    entries[4]["new"][0].pop("calls")             # the second answer repeats a call: the record leaves it out
    new = chain(entries).encode()
    files["hlb-record.jsonl"] = new
    pin(t, files)
    replay.fetch(str(tmp_path), "test", opener=opener_for(t, files))
    c = replay.read_run(str(tmp_path), "test", t["trial_id"])["calls"]
    assert c[1]["tools"] == [] and c[1]["repeat"] and c[1]["back"][0]["text"] == '{"status":"running"}'


def test_long_text_is_cut_and_counted(tmp_path, pack):
    t, files = pack
    long_sys = "x" * (replay.SYS_CAP + 10)
    new = made_up_run(sys_text=long_sys)["hlb-record.jsonl"].encode()
    files["hlb-record.jsonl"] = new
    pin(t, files)
    replay.fetch(str(tmp_path), "test", opener=opener_for(t, files))
    s = replay.read_run(str(tmp_path), "test", t["trial_id"])["system"]
    assert len(s["text"]) == replay.SYS_CAP and s["chars"] == replay.SYS_CAP + 10


def test_tool_kinds_and_flags():
    assert replay.tool_kind("Bash") == "shell" and replay.tool_kind("run_shell_command") == "shell"
    assert replay.tool_kind("TodoWrite") == "plan" and replay.tool_kind("file_editor") == "edit"
    assert replay.tool_kind("something_new") == "other"
    assert replay.result_flag('{"type":"failure","content":[]}') == "the tool answered with an error"
    assert replay.result_flag('{"exit_code": 2}') == "the command ended with a non-zero exit code"
    assert replay.result_flag('{"exit_code": 0}') is None and replay.result_flag("all good") is None
