"""The tapes (floor 9's second room): real coding-agent runs from the Harness Leaderboard, replayed call by call.

Nothing runs here: these are files the board already made public (huggingface.co/spaces/harness-hub/harness-leaderboard,
its bucket is Apache-2.0). icecore ships only the list of runs (PACKS); each user's own icecore downloads the files from
Hugging Face when they click, into <home>/data/replay/<release>/<trial id>/. The connection log shows every download.

What a run is made of, read from the board's files:
- agent/hlb-meter.jsonl: the board's meter, outside the harness. A line with a "call" number is one model call: the
  tokens the provider reported (input, cached, output), time to first byte, why it stopped. Other lines are the
  harness's own requests to the meter (health checks) or events ("start" holds the window the harness was told).
- hlb-record.jsonl: the board's record of every request ("req": how many messages it carried, "n", and the messages not
  recorded before) and every answer ("resp": what the model wrote, its tool calls). Lines the record had already seen
  are left out of later entries. Each line carries seq and prev (the first 16 hex of the previous line's sha256): a chain
  this module checks.
- agent/trajectory.json: the harness's run in ATIF (v1.2 to v1.8 on the board). Used for the full text of tool results
  where its tool calls match the record's.
- verifier/ctrf.json: the task's own tests, each passed or failed. result.json: the reward.
The meter and the record have one format for every harness; the trajectory differs (7 of 20 harnesses give no tokens
per step), so the calls come from the meter and the record, and the trajectory only fills in results.
"""
import hashlib
import json
import os
import re
import urllib.request

BUCKET = "https://huggingface.co/buckets/harness-hub/harness-leaderboard/resolve/"
BOARD = "https://huggingface.co/spaces/harness-hub/harness-leaderboard"
FILES = ("agent/trajectory.json", "agent/hlb-meter.jsonl", "hlb-record.jsonl", "result.json", "verifier/ctrf.json")
MAX_FILE = 64 * 1024 * 1024          # the board's own cap on a record file (meter.py RECORD_MAX_BYTES)
TEXT_CAP = 6000                      # characters of one message or tool result sent to the page (the rest is counted)
SYS_CAP = 60000                      # characters of the system prompt sent to the page
CUT_FALL = 0.4                       # a cut: the prompt falls by more than this share, and the message count falls too

# The runs icecore offers. Sizes and verdicts were read from the board's bucket listing and results/trials.csv.gz
# (release v0.1.16) on 12 Dec 2026; each file's size and sha256 are pinned here and checked on every download.
PACKS = {
    "moment": {
        "title": "Same model, same task: Pi and Mistral Vibe",
        "release": "v0.1.16",
        "benchmark": "terminal-bench-2.1",
        "task": "hf-model-inference",
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "effort": "high",
        "trials": [
            {"harness": "pi", "version": "1.2.0", "attempt": 1, "verdict": "pass", "trial_id": "5b5b988d-3a3e-473a-aad9-12ea82f0b4e9",
             "path": "runs/20261204-065530-qwen4-35b-a3b-fp8-full-high-5c80/terminal-bench-2.1/hf-model-inference__tTNzPcp",
             "sizes": [14554, 3607, 14688, 6222, 1792],
             "sha256": [
                        "434c1bab7c73c82ec5c34c0904b86d0ae7165f83ae9b65338b7aa9546efa5b40",
                        "2a247c07409dee7cbd553f13308573a4ae17ffc9291246b6ffeda14dd30c652d",
                        "0f415eae22361a33d0cd8537d52ff1ca669830af9cea9614b30af4b9a826c3e7",
                        "12d68a1f72fc4c80f5572cb3ecbd3ab40aaff7e6247bf33dc7adc20d19daf48c",
                        "72cc6ce40cedf5569d78a4be05e78d5ea4f74523fa2df6304dc5f8a66ac2338b"]},
            {"harness": "pi", "version": "1.2.0", "attempt": 2, "verdict": "pass", "trial_id": "b0629fc6-ff57-4368-bef8-2ac07e659b6a",
             "path": "runs/20261204-065530-qwen4-35b-a3b-fp8-full-high-5c80/terminal-bench-2.1/hf-model-inference__nNMdpFd",
             "sizes": [16416, 4160, 15245, 6222, 1789],
             "sha256": [
                        "36d32b22664ef4b333c0dd68ad888477a427359c56916d1d7e862788f9f639e2",
                        "db70804fcd82696dd213610e97a91c87d883b3fa821e0afdd540518e8af6a245",
                        "8f3177c10584f78d29fb6d9f084e02dcc554fce791023779ce055fbb64541ede",
                        "90edd3fe3225e2d3e6e1fa28a24b6f9420ec48733cd04ac1e1256c38bac0f862",
                        "fb69374541a14f5e8af4e2de1bd23d9c5edce0a9f03eba9a24d1141783a79a60"]},
            {"harness": "pi", "version": "1.2.0", "attempt": 3, "verdict": "pass", "trial_id": "ce7ef90e-efb1-447a-a32a-3cd5f1f38c9e",
             "path": "runs/20261204-065530-qwen4-35b-a3b-fp8-full-high-5c80/terminal-bench-2.1/hf-model-inference__ESMgB6T",
             "sizes": [17962, 4158, 17853, 6222, 1792],
             "sha256": [
                        "9c530f504d3efe20264f55377d295a62cd1d13916772c1c521d981025bf9937c",
                        "56c2161ed7f6da737cc1b60d41b9104acf7a6a31bf495bfa82899c4cdbf590be",
                        "7ac6e2777e9a30ff2ee711e6caa384f244fa99d2756ddb09affe35530614c4f0",
                        "1be8ec587231db45fc5eff4f37005a7b1f83450b640f8406cd45e52a73bab295",
                        "5973f39b8007af822817abf20814fad16dc8da5a8f33d552f3683611d8230b8d"]},
            {"harness": "mistral-vibe", "version": "3.1.2", "attempt": 1, "verdict": "fail", "trial_id": "5fe21877-894e-4900-80ae-c4e1845e7061",
             "path": "runs/20261204-065530-qwen4-35b-a3b-fp8-full-high-5c80/terminal-bench-2.1/hf-model-inference__nGZw6FW",
             "sizes": [23245, 8256, 41189, 6256, 89524],
             "sha256": [
                        "b4a9ce02968d8ccf2321e63a5b4edff05f8a8ff0e68eaac200e9ef9de727280e",
                        "f144e90c2b7f45d09cbc976f94373782b4297d082207ca82004bb3b7ec2863c0",
                        "a9c8558420b956ea39929aaa32b37e7664fde75035e8a886ca258cc400d21be8",
                        "9f241fb370575bee2c74f3b811ea01bc5ec47ebd962df74b8999b140e96a617a",
                        "074d1d48ef8d89875319fa7030b8f411d2f6514c53a3e5e04facc0a7eaab65b7"]},
            {"harness": "mistral-vibe", "version": "3.1.2", "attempt": 2, "verdict": "fail", "trial_id": "be80b01a-f970-4d68-81fb-fb8c0acd1963",
             "path": "runs/20261204-065530-qwen4-35b-a3b-fp8-full-high-5c80/terminal-bench-2.1/hf-model-inference__mp7DPj2",
             "sizes": [19488, 6412, 38977, 6254, 89522],
             "sha256": [
                        "d274a526065a34cc09eba6f0472f95223b6a20fc3f157f072035132b83fc36c8",
                        "f2e133b4eaaa7dbd42e6f2452b69be54903c9bcb7a4b180984398b1ba1741c9d",
                        "db615dae79b7eef3b8e9f8b8c3960c6eac6827f87e6558d4ce2cf02ff837c378",
                        "6b1d1b1978c4b0b279b8d0cd5f82264823a87ea7c0f4ad7fbd967da149484af8",
                        "7bee54951410140aa6ff5a3002efa2d4ec1f6be6acb96c45add61e8685751403"]},
            {"harness": "mistral-vibe", "version": "3.1.2", "attempt": 3, "verdict": "fail", "trial_id": "ef551ace-2537-404e-89e3-864fef23a49e",
             "path": "runs/20261204-065530-qwen4-35b-a3b-fp8-full-high-5c80/terminal-bench-2.1/hf-model-inference__eiPvZJi",
             "sizes": [16861, 5184, 34625, 6254, 89522],
             "sha256": [
                        "546296534b1a7634ec30f3ccd8d36c0c04d14fd698496054b08a113a844b232a",
                        "5a9c05818ce6363e14d8c2cca2f5510f395fe8d9caf27b93b186b55689e9a5aa",
                        "b4044044266e3e6bfe0b31e86ac0eee35083f58a5fd0abe1308c0a2068b2c506",
                        "7e79648cb411cfef8b3156596467309495dba920f14b3dceeb35608b688b0086",
                        "225d49f92ca61ab59c1cbd66b408846591afe45bd1532e9fd5ec66ae06a0ff99"]},
        ],
    },
}

# tool names differ per harness; the kind is ours (shown next to the raw name)
KINDS = {
    "shell": ("bash", "shell", "exec", "exec_command", "run_command", "run_commands", "run_terminal_command", "run_shell_command",
              "terminal", "run_typescript"),
    "write": ("write", "write_file", "create"),
    "edit": ("edit", "edit_file", "patch", "search_replace", "editor", "file_editor", "apply_patch"),
    "read": ("read", "read_file", "read_files", "view", "glob", "grep", "search", "ls"),
    "plan": ("todo", "todo_write", "todowrite", "task_tracker", "update_plan"),
    "process": ("start", "output", "sleep", "taskstop", "kill", "process"),
    "finish": ("finish", "submit_and_exit", "complete_step", "attempt_completion"),
}
_KIND_OF = {n: k for k, names in KINDS.items() for n in names}


class ReplayError(Exception):
    """Said on the page as it is."""


def tool_kind(name):
    return _KIND_OF.get(str(name or "").lower(), "other")


def _pack(name):
    p = PACKS.get(name)
    if not p:
        raise ReplayError("no such pack: %s" % name)
    return p


def check_pack(name):
    """Raises ReplayError unless icecore offers a pack by this name."""
    _pack(name)


def _trial(pack, trial_id):
    t = next((t for t in pack["trials"] if t["trial_id"] == trial_id), None)
    if not t:
        raise ReplayError("this pack has no run %s" % trial_id)
    return t


def trial_dir(home, pack, t):
    return os.path.join(home, "data", "replay", pack["release"], t["trial_id"])


def _local(home, pack, t, f):
    return os.path.join(trial_dir(home, pack, t), f.replace("/", "__"))


def _have(home, pack, t):
    return all(os.path.isfile(_local(home, pack, t, f)) and os.path.getsize(_local(home, pack, t, f)) == s
               for f, s in zip(FILES, t["sizes"]))


def packs(home):
    """The packs icecore offers, how big they are, and which are already on this PC."""
    out = []
    for name, p in PACKS.items():
        out.append({"name": name, "title": p["title"], "release": p["release"], "benchmark": p["benchmark"], "task": p["task"],
                    "model": p["model"], "effort": p["effort"], "bytes": sum(sum(t["sizes"]) for t in p["trials"]),
                    "files": len(FILES) * len(p["trials"]), "board": BOARD, "source": BUCKET.rstrip("/"),
                    "downloaded": all(_have(home, p, t) for t in p["trials"]),
                    "trials": [{k: t[k] for k in ("harness", "version", "attempt", "verdict", "trial_id")} | {"have": _have(home, p, t)}
                               for t in p["trials"]]})
    return out


def _download_replay_file(url, dest, size, sha256, opener=urllib.request.urlopen):
    """One file from the board's public bucket (a connection the user clicked for; netlog writes it down). Kept only if
    its size and sha256 are the ones pinned in PACKS, like the start script's downloads (pins.json)."""
    tmp = dest + ".part"
    got = 0
    h = hashlib.sha256()
    with opener(url, timeout=60) as r, open(tmp, "wb") as fh:
        while True:
            chunk = r.read(65536)
            if not chunk:
                break
            got += len(chunk)
            if got > MAX_FILE or got > size:
                break
            h.update(chunk)
            fh.write(chunk)
    name = url.rsplit("/", 1)[-1]
    if got != size:
        os.remove(tmp)
        raise ReplayError("%s: the bucket sent %d bytes, icecore pinned %d. Not kept." % (name, got, size))
    if h.hexdigest() != sha256:
        os.remove(tmp)
        raise ReplayError("%s: its sha256 is not the one icecore pinned (the file changed on the bucket?). Not kept." % name)
    os.replace(tmp, dest)


def fetch(home, name, prog=lambda done, total=None: None, opener=urllib.request.urlopen):
    """Download the pack's files that are not on this PC yet. Returns what was fetched."""
    p = _pack(name)
    todo = [(t, f, s, h) for t in p["trials"] for f, s, h in zip(FILES, t["sizes"], t["sha256"])
            if not (os.path.isfile(_local(home, p, t, f)) and os.path.getsize(_local(home, p, t, f)) == s)]
    total = sum(s for _, _, s, _ in todo)
    done = 0
    prog(0, total)
    for t, f, s, h in todo:
        os.makedirs(trial_dir(home, p, t), exist_ok=True)
        _download_replay_file(BUCKET + t["path"] + "/" + f, _local(home, p, t, f), s, h, opener=opener)
        done += s
        prog(done, total)
    return {"pack": name, "files": len(todo), "bytes": total, "downloaded": True}


def remove(home, name):
    """Delete this pack's downloaded files (only the files icecore itself fetched for it)."""
    p = _pack(name)
    gone = 0
    for t in p["trials"]:
        for f in FILES:
            for path in (_local(home, p, t, f), _local(home, p, t, f) + ".part"):
                if os.path.isfile(path):
                    os.remove(path)
                    gone += 1
        try:
            os.rmdir(trial_dir(home, p, t))
        except OSError:
            pass
    return {"pack": name, "removed": gone}


# ---------------------------------------------------------------- reading one run

def _jsonl(path):
    """(raw line, parsed) for each line; lines that are not JSON are skipped."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh.read().split("\n"):
            raw = raw.removesuffix("\r")
            if not raw.strip():
                continue
            try:
                out.append((raw, json.loads(raw)))
            except ValueError:
                continue
    return out


def check_chain(lines):
    """The record's hash chain: each line's prev is the first 16 hex of the sha256 of the line before, seq counts up."""
    prev = ""
    for i, (raw, o) in enumerate(lines):
        if o.get("seq") != i or o.get("prev") != prev:
            return {"ok": False, "at": i, "lines": len(lines)}
        prev = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return {"ok": True, "at": None, "lines": len(lines)}


def _cap(text, cap=TEXT_CAP):
    text = "" if text is None else str(text)
    return {"text": text[:cap], "chars": len(text)}


def _calls_of(entry):
    """The tool calls in a record entry: a list of {name, args} (the record writes args as the text the model sent)."""
    calls = entry.get("calls") or []
    if isinstance(calls, str):           # not seen so far, but the record is not ours: read it if it is JSON
        try:
            calls = json.loads(calls)
        except ValueError:
            return []
    return [{"name": str(c.get("name", "")), "args": str(c.get("args", ""))} for c in calls if isinstance(c, dict)]


def _args_key(name, args):
    if not isinstance(args, str):
        args = json.dumps(args, sort_keys=True, ensure_ascii=False)
    else:
        try:
            args = json.dumps(json.loads(args), sort_keys=True, ensure_ascii=False)
        except ValueError:
            pass
    return (str(name), args)


def _result_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    return json.dumps(content, ensure_ascii=False)


ERROR_SIGNS = (
    (re.compile(r'"type"\s*:\s*"(failure|error)"'), "the tool answered with an error"),
    (re.compile(r"timed out after \d+\s*s", re.I), "the harness stopped the command at its time limit"),
    (re.compile(r'"exit_?code"\s*:\s*[1-9]', re.I), "the command ended with a non-zero exit code"),
    (re.compile(r"\bexit code:?\s*[1-9]", re.I), "the command ended with a non-zero exit code"),
)


def result_flag(text):
    """Why a tool result looks like a failure (the first sign that matches), or None. Signs: ERROR_SIGNS."""
    for pat, why in ERROR_SIGNS:
        if pat.search(text or ""):
            return why
    return None


def _last_line(test):
    """A failed test's last line of message or trace (pytest puts the error there), or ""."""
    if str(test.get("status")) == "passed":
        return ""
    errs = [ln[1:].strip() for ln in str(test.get("trace") or "").splitlines() if ln.startswith("E ")]
    if errs:
        return errs[-1]
    lines = str(test.get("message") or "").strip().splitlines()
    return lines[-1] if lines else ""


def find_cuts(calls):
    """Calls where the harness cut its history (a worked rule, shown on the page): the prompt falls by more than CUT_FALL
    from the call before, and the record's message count falls too. A fall in tokens alone may be a side call."""
    cuts = []
    for a, b in zip(calls, calls[1:]):
        if a.get("input") and b.get("input") is not None and a.get("n") and b.get("n") is not None:
            if b["input"] < (1 - CUT_FALL) * a["input"] and b["n"] < a["n"]:
                cuts.append({"call": b["call"], "from": a["input"], "to": b["input"], "n_from": a["n"], "n_to": b["n"]})
    return cuts


def read_run(home, name, trial_id):
    """One run, ready for the page: the calls in order (from the meter and the record), what the model wrote at each, what
    came back, the tests. Every number names the file and field it was read from (the page shows it)."""
    p = _pack(name)
    t = _trial(p, trial_id)
    if not _have(home, p, t):
        raise ReplayError("this run is not downloaded yet")
    f = lambda rel: _local(home, p, t, rel)  # noqa: E731

    meter = [o for _, o in _jsonl(f("agent/hlb-meter.jsonl"))]
    start = next((o for o in meter if o.get("event") == "start"), {})
    mcalls = [o for o in meter if o.get("event") is None and isinstance(o.get("call"), int)]
    rec_lines = _jsonl(f("hlb-record.jsonl"))
    chain = check_chain(rec_lines)
    rec = {o.get("seq"): o for _, o in rec_lines}

    # the system prompt and the task: the first request's new messages
    first_req = next((o for _, o in rec_lines if o.get("kind") == "req"), {})
    system = "\n".join(str(m.get("text", "")) for m in first_req.get("new", []) if m.get("role") == "system")
    task = "\n".join(str(m.get("text", "")) for m in first_req.get("new", []) if m.get("role") == "user")

    # full tool results from the trajectory, by (tool name, arguments)
    try:
        with open(f("agent/trajectory.json"), encoding="utf-8") as fh:
            traj = json.load(fh)
    except (OSError, ValueError):
        traj = {}
    results = {}
    for s in traj.get("steps") or []:
        by_id = {r.get("source_call_id"): r for r in ((s.get("observation") or {}).get("results") or []) if isinstance(r, dict)}
        for tc in s.get("tool_calls") or []:
            r = by_id.get(tc.get("tool_call_id"))
            if r is not None:
                results.setdefault(_args_key(tc.get("function_name"), tc.get("arguments")), _result_text(r.get("content")))

    t0 = mcalls[0]["ts"] if mcalls and mcalls[0].get("ts") else None
    calls = []
    for i, m in enumerate(mcalls):
        req = rec.get(m.get("rseq"), {}) if m.get("rseq") is not None else {}
        resp = rec.get(m.get("rseq") + 1, {}) if m.get("rseq") is not None else {}
        if resp.get("kind") != "resp":
            resp = {}
        said = (resp.get("new") or [{}])[0] if resp.get("new") else {}
        nxt = rec.get(mcalls[i + 1].get("rseq"), {}) if i + 1 < len(mcalls) and mcalls[i + 1].get("rseq") is not None else {}
        back = [m2 for m2 in (nxt.get("new") or []) if m2.get("role") == "tool"]
        tools = []
        for c in _calls_of(said):
            full = results.get(_args_key(c["name"], c["args"]))
            tools.append({"name": c["name"], "kind": tool_kind(c["name"]), "args": _cap(c["args"], 2000),
                          "result": _cap(full) if full is not None else None,
                          "result_from": "agent/trajectory.json" if full is not None else None,
                          "flag": result_flag(full) if full is not None else None})
        # the record writes a tool call only the first time it sees that name with those arguments: a call that answers
        # with tool calls the record doesn't hold again is a repeat of an earlier one
        repeat = not tools and (m.get("finish_reason") == "tool_calls" or bool(back))
        calls.append({
            "call": m["call"], "rseq": m.get("rseq"),
            "t": round(m["ts"] - t0, 3) if t0 is not None and m.get("ts") else None,
            "input": m.get("input"), "cached": m.get("cached"), "output": m.get("output"), "reasoning_tokens": m.get("reasoning"),
            "ttfb_s": m.get("ttfb_s"), "latency_s": m.get("latency_s"), "finish": m.get("finish_reason"), "status": m.get("status"),
            "n": req.get("n"),
            "wrote": _cap(said.get("text")), "reasoning_chars": len(str(said.get("reasoning") or "")),
            "tools": tools, "repeat": repeat,
            # what came back to the model for this call's tools: the next request's tool messages, as the record has them
            "back": [_cap(b.get("text")) for b in back],
            "back_flags": [result_flag(b.get("text")) for b in back],
        })

    ctrf = {}
    try:
        with open(f("verifier/ctrf.json"), encoding="utf-8") as fh:
            ctrf = (json.load(fh) or {}).get("results") or {}
    except (OSError, ValueError):
        pass
    tests = [{"name": str(x.get("name", "")), "status": str(x.get("status", "")), "why": _cap(_last_line(x), 400)}
             for x in ctrf.get("tests") or [] if isinstance(x, dict)]
    reward = None
    try:
        with open(f("result.json"), encoding="utf-8") as fh:
            reward = ((json.load(fh).get("verifier_result") or {}).get("rewards") or {}).get("reward")
    except (OSError, ValueError, AttributeError):
        pass

    agent = traj.get("agent") or {}
    return {
        "pack": name, "release": p["release"], "benchmark": p["benchmark"], "task": p["task"], "model": p["model"], "effort": p["effort"],
        "harness": t["harness"], "version": t["version"], "attempt": t["attempt"], "verdict": t["verdict"], "trial_id": t["trial_id"],
        "path": t["path"], "board": BOARD, "source": BUCKET + t["path"] + "/",
        "atif": traj.get("schema_version"), "agent": {"name": agent.get("name"), "version": agent.get("version")},
        "window": (start.get("reply_limits") or {}).get("context_window"),
        "system": _cap(system, SYS_CAP), "task_text": _cap(task),
        "calls": calls, "cuts": cuts_kept(find_cuts(calls), calls, rec), "chain": chain,
        "tests": tests, "tests_summary": {k: ctrf.get("summary", {}).get(k) for k in ("tests", "passed", "failed")} if ctrf.get("summary") else None,
        "reward": reward,
    }


# ---------------------------------------------------------------- what a cut kept

KEPT_CAP = 4000                        # characters of each message sent after a cut


def cuts_kept(cuts, calls, rec):
    """Each cut, with what the harness sent the model instead of the history it dropped: the messages of the first
    request after the cut that the record had not seen before (a summary, the task again, a note), in order, each with its
    role. The record writes a message once, so what it repeats from before the cut (the system prompt) is not in here:
    the count says how many messages the request carried in all (n_to)."""
    by_call = {c["call"]: c for c in calls}
    for cut in cuts:
        c = by_call.get(cut["call"]) or {}
        req = rec.get(c.get("rseq"), {}) if c.get("rseq") is not None else {}
        cut["kept"] = [{"role": str(m.get("role", "")), **_cap(m.get("text"), KEPT_CAP)}
                       for m in (req.get("new") or []) if isinstance(m, dict)]
    return cuts
