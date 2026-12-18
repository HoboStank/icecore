"""The helper's JSON API, used by the pages. Every answer is read from a file, measured on this machine, or worked
out by llama.cpp's own tools; anything the machine can't give comes back as not available.
"""
import hashlib
import json
import os
import sys
import threading
import time
import uuid

from . import diff, fit, live, netlog, probe, replay, runner, shelf
from .gguf import read_gguf, value_to_json

BIG = 64


def model_id(path):
    return hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()[:12]


def header_json(gf):
    """The same shape as tools/extract_header.py: metadata (long arrays summarised) and the tensor table."""
    meta = {}
    for k, v in gf.kv.items():
        if k.startswith("GGUF."):
            continue
        n = gf.array_lengths.get(k)
        if n is not None and (n > BIG or not isinstance(v, list)):
            first = v[:8] if isinstance(v, list) else []
            meta[k] = {"array_len": n, "first": value_to_json(first)}
        elif isinstance(v, str) and len(v) > 2000:
            meta[k] = {"string_len": len(v)}
        else:
            meta[k] = value_to_json(v)
    tensors = [[t.name, list(t.shape), t.type_name, t.n_elements, t.n_bytes, t.offset] for t in gf.tensors]
    return {"file_name": os.path.basename(gf.path), "file_bytes": gf.file_size, "gguf_version": gf.version,
            "metadata": meta, "tensor_fields": ["name", "shape", "type", "n_elements", "n_bytes", "offset"],
            "tensors": tensors}


class Jobs:
    """Long tasks (compare, trace, fit, load) run in a thread; the page polls /api/job?id=."""

    def __init__(self):
        self.jobs = {}
        self.lock = threading.Lock()

    def start(self, kind, fn):
        jid = uuid.uuid4().hex[:10]
        job = {"id": jid, "kind": kind, "state": "running", "started": time.strftime("%H:%M:%S"), "progress": None,
               "result": None, "error": None}
        with self.lock:
            self.jobs[jid] = job

        def run():
            try:
                job["result"] = fn(lambda done, total=None: job.__setitem__("progress", [done, total]))
                job["state"] = "done"
            except (live.LiveError, probe.ProbeError, replay.ReplayError, shelf.ShelfError) as e:      # written for the page: no code name in front
                job["error"] = str(e)
                job["state"] = "failed"
            except Exception as e:  # shown on the page in plain words
                job["error"] = f"{type(e).__name__}: {e}"
                job["state"] = "failed"
        threading.Thread(target=run, daemon=True).start()
        return job

    def get(self, jid):
        return self.jobs.get(jid)


TRACE_CTX = 2048       # a trace's room for words (probe.trace's own default)
TRACE_CHAT = 512       # room for what a chat template adds


def trace_settings(home, model_path, prompt, live_on=False):
    """Where a trace puts the model: the same plan as Live's (live.plan), for the trace's own context."""
    # a word piece is at least one byte, so this is never too small (the probe counts the pieces only after loading)
    ctx = max(TRACE_CTX, len(prompt.encode("utf-8")) + TRACE_CHAT)
    lib = probe.find_llama_dir(home, probe.find_probe(home))
    if not lib:
        return {}          # probe.trace says what is missing
    try:
        args, _ = live.plan(home, lib, model_path, ctx)
    except live.NoPlan as e:
        if not e.card:     # no calculator, or no card: nothing to plan
            return {}
        raise live.LiveError("%s%s" % (e, " Live is on and uses the card too: switch it off and try again." if live_on else "")) from None
    return {"ctx": int(args.get("-c", ctx)), "ngl": args.get("-ngl", 99), "n_cpu_moe": int(args.get("--n-cpu-moe", 0)),
            "override_tensor": args.get("-ot", ""), "flash_attn": args.get("-fa", "auto")}


def register(app):
    home = app.home
    data_dir = os.path.join(home, "data")
    logs = os.path.join(home, "logs")
    netlog.install(os.path.join(logs, "connections.log"))
    jobs = Jobs()
    live_engine = live.Session(home)
    app.live = live_engine
    paths_file = os.path.join(data_dir, "added-paths.json")
    state = {"models": None, "paths": {}, "headers": {}}

    def llama_dir():
        d = os.environ.get("ICECORE_LLAMA_DIR") or os.path.join(home, "llama")
        return d

    def added_paths():
        try:
            with open(paths_file, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return []

    def scan(force=False):
        if state["models"] is not None and not force:
            return state["models"]
        from . import finder
        res = finder.find_models(extra_paths=added_paths())
        for group in ("models", "helpers", "unmatched_helpers"):
            for m in res.get(group, []):
                m["id"] = model_id(m["path"])
                state["paths"][m["id"]] = m["path"]
                for h in m.get("helpers", []) or []:
                    h["id"] = model_id(h["path"])
                    state["paths"][h["id"]] = h["path"]
        state["models"] = res
        return res

    def path_of(q):
        mid = q.get("id")
        if mid not in state["paths"]:
            scan()
        if mid not in state["paths"]:
            raise KeyError("unknown model id (refresh the Start page)")
        return state["paths"][mid]

    def gf_of(q, big=False):
        p = path_of(q)
        key = (p, big)
        if key not in state["headers"]:
            state["headers"][key] = read_gguf(p, load_big_arrays=big)
        return state["headers"][key]

    # ---- the machine and the models ----
    app.route("GET", "/api/models", lambda q, b: scan(force=q.get("refresh") == "1"))

    def add_path(q, b):
        p = os.path.abspath(os.path.expanduser(b["path"]))
        if not os.path.exists(p):
            return 400, {"error": "no such file or folder: " + p}
        ps = [x for x in added_paths() or [] if isinstance(x, str)]   # a null or broken entry is dropped (#62)
        if p not in ps:
            ps.append(p)
            with open(paths_file, "w", encoding="utf-8") as fh:
                json.dump(ps, fh, indent=1)
        return scan(force=True)
    app.route("POST", "/api/models/add", add_path)

    def model(q, b):
        gf = gf_of(q)
        h = header_json(gf)
        from . import classify
        h["icecore"] = {"id": q["id"], "classify": classify.classify(gf), "path": gf.path}
        return h
    app.route("GET", "/api/model", model)

    def machine_read(q, b):
        from . import machine
        m = machine.read_machine(llama_dir())
        m["llama_dir_found"] = os.path.isdir(llama_dir())
        return m
    app.route("GET", "/api/machine", machine_read)
    app.route("GET", "/api/netlog", lambda q, b: netlog.summary())

    # ---- real weights ----
    def rows(q, b):
        from . import dequant
        gf = gf_of(q)
        t = gf.by_name[q["t"]]
        if "column" in q:   # one column of a table (a neuron's down weights): decode only the block that holds it
            k = int(q["column"])
            e = int(q["expert"]) if "expert" in q else None
            n_rows = t.shape[1] if len(t.shape) > 1 else 1
            first = e * n_rows if e is not None else 0
            rb = dequant.row_bytes(t)
            bpr = t.shape[0] // t.block_size
            blk = k // t.block_size
            vals = []
            with open(gf.path, "rb") as fh:
                for r in range(first, first + n_rows):
                    fh.seek(t.offset + r * rb + blk * t.type_size)
                    vals.append(dequant.decode_bytes(t.type_name, fh.read(t.type_size))[k % t.block_size])
            return {"tensor": t.name, "type": t.type_name, "column_index": k, "expert": e, "n_values": len(vals),
                    "column": vals, "blocks_per_row": bpr}
        want = [int(x) for x in q["rows"].split(",")][:16]
        return {"tensor": t.name, "type": t.type_name, "rows": dequant.read_rows(gf, t.name, want), "row_index": want}
    app.route("GET", "/api/rows", rows)

    def block(q, b):
        from . import dequant
        gf = gf_of(q)
        return dequant.read_block(gf, q["t"], int(q.get("i", 0)))
    app.route("GET", "/api/block", block)

    # ---- llama.cpp's fit calculator ----
    def fit_job(q, b):
        p = path_of(b)
        return jobs.start("fit", lambda prog: fit.fit(llama_dir(), p))
    app.route("POST", "/api/fit", fit_job)

    # (The old Live page's chat server routes, /api/live/start|stop|status|chat|metrics, went with that page in Live
    # step 5: Live is the switch on Explore now. runner.py stays for floor 2's shelf and tools/check_fit_load.py.)

    # ---- Live mode: the Live switch on Explore (icecore-probe live; see live.py) ----
    def live_on(q, b):
        p = path_of(b)
        args = b.get("args") if isinstance(b.get("args"), dict) else None

        def go(prog):
            # one model on the card at a time: switch() closes the shelf first, and keeps it closed while Live loads
            return shelf_engine.switch(lambda: live_engine.on(p, llama_dir(), args=args))
        return jobs.start("live-on", go)
    app.route("POST", "/api/live/on", live_on)
    app.route("POST", "/api/live/off", lambda q, b: live_engine.off())
    app.route("GET", "/api/live/state", lambda q, b: live_engine.state())

    def live_ask(q, b):
        try:
            return live_engine.ask(b)
        except live.LiveError as e:
            return 409, {"error": str(e), "state": live_engine.state()}
    app.route("POST", "/api/live/ask", live_ask)

    def live_dice(q, b):
        try:
            return live_engine.dice(b)
        except live.LiveError as e:
            return 409, {"error": str(e), "state": live_engine.state()}
    app.route("POST", "/api/live/dice", live_dice)

    def live_attn(q, b):
        try:
            return live_engine.attn(b)
        except live.LiveError as e:
            return 409, {"error": str(e), "state": live_engine.state()}
    app.route("POST", "/api/live/attn", live_attn)

    def live_speed(q, b):
        try:
            return live_engine.speed(b)
        except live.LiveError as e:
            return 409, {"error": str(e), "state": live_engine.state()}
    app.route("POST", "/api/live/speed", live_speed)

    def live_stream(q, headers):
        aid = q.get("answer")
        if not live_engine.exists(aid):
            raise KeyError("no such answer")
        if q.get("from"):
            start = int(q["from"])
        elif headers.get("Last-Event-ID"):    # the browser reconnected: carry on after the last event it saw
            start = int(headers["Last-Event-ID"]) + 1
        else:
            start = 0
        return live_engine.follow(aid, start=start)
    app.stream("/api/live/stream", live_stream)

    def live_answer(q, b):
        try:
            return live_engine.answer(q.get("id"), start=int(q.get("from", 0)))
        except KeyError:
            return 404, {"error": "no such answer"}
    app.route("GET", "/api/live/answer", live_answer)
    app.route("GET", "/api/live/answers", lambda q, b: {"answers": live_engine.answers()})

    # ---- traces (icecore-probe) ----
    def trace(q, b):
        p = path_of(b)
        prompt = b.get("prompt", "")

        def go(prog):
            os.environ.setdefault("ICECORE_LLAMA_DIR", llama_dir())
            # one at a time with Live's loading: else both count the same free card memory
            with live_engine.on_lock:
                where = trace_settings(home, p, prompt, live_on=live_engine.state()["on"])
                return probe.trace(p, prompt, home=home, top=int(b.get("top", 10)), chat=bool(b.get("chat")), **where)
        return jobs.start("trace", go)
    app.route("POST", "/api/trace", trace)

    # ---- the envelope and the bricks (floors 3 and 4): the vocabulary only, no weights are loaded ----
    def chat(q, b):
        p = path_of(b)
        msgs = b.get("messages") or [{"role": "user", "content": str(b.get("text", ""))}]
        r = probe.chat(p, msgs, home=home)
        t = gf_of(b).kv.get("tokenizer.chat_template")
        r["file_template"] = t if isinstance(t, str) else None   # the file's own text, to show next to what llama.cpp used
        return r
    app.route("POST", "/api/chat", chat)

    def tokenize(q, b):
        p = path_of(b)
        texts = [str(t) for t in (b.get("texts") or [])][:8]
        if texts:
            return probe.tokenize(p, texts=texts, home=home, parse_special=bool(b.get("parse_special", True)), escapes=False)
        return probe.tokenize(p, text=str(b.get("text", "")), home=home, parse_special=bool(b.get("parse_special", True)), escapes=False)
    app.route("POST", "/api/tokenize", tokenize)

    # ---- the inspector (floor 11): the same fixed text and question set on one or two files ----
    def eval_job(q, b):
        ids = [i for i in [b.get("id"), b.get("id2")] if i]
        paths = [path_of({"id": i}) for i in ids]
        text = str(b.get("text", ""))[:20000]
        qs = [{"id": str(x.get("id", i + 1)), "ask": str(x["ask"]), "answer": str(x.get("answer", ""))}
              for i, x in enumerate((b.get("questions") or [])[:20])]
        job = {"text": text, "questions": qs, "max": max(1, min(int(b.get("max", 32)), 128)), "think": False, "top": 3}
        sizing = text + "".join(x["ask"] + x["answer"] for x in qs) + " " * (job["max"] * 8)

        def go(prog):
            os.environ.setdefault("ICECORE_LLAMA_DIR", llama_dir())
            runs = []
            for p in paths:
                with live_engine.on_lock:   # one at a time with Live's loading: else both count the same free card memory
                    where = trace_settings(home, p, sizing, live_on=live_engine.state()["on"])
                    where.pop("threads", None)
                    r = probe.eval_run(p, job, home=home, **where)
                for x in r.get("questions") or []:
                    known = next((k["answer"] for k in qs if k["id"] == x["id"]), "")
                    x["passed"], x["grade_how"] = probe.grade(x.get("answer"), known)
                runs.append(r)
            return {"runs": runs, "ids": ids}
        return jobs.start("eval", go)
    app.route("POST", "/api/eval", eval_job)

    # ---- the memory roads (floor 0): no model is loaded; one at a time with Live's loading (both use the card) ----
    def roads(q, b):
        kind = str(b.get("type") or "q4_K")
        if not kind.replace("_", "").isalnum():
            raise ValueError("type: a ggml type name such as q4_K")

        def go(prog):
            os.environ.setdefault("ICECORE_LLAMA_DIR", llama_dir())
            with live_engine.on_lock:
                return probe.roads(kind, mib=int(b.get("mib", 512)), home=home)
        return jobs.start("roads", go)
    app.route("POST", "/api/roads", roads)

    # ---- the renovation (floor 10): a LoRA adapter's words, against the base model's ----
    def lora_job(q, b):
        p, lp = path_of({"id": b.get("id")}), path_of({"id": b.get("lora")})
        prompt = str(b.get("prompt", ""))[:2000]
        scales = [max(0.0, min(float(x), 2.0)) for x in (b.get("scales") or [0, 0.5, 1])][:4]
        job = {"lora": lp, "prompt": prompt, "scales": scales, "max": max(1, min(int(b.get("max", 40)), 128)), "top": 3}

        def go(prog):
            os.environ.setdefault("ICECORE_LLAMA_DIR", llama_dir())
            with live_engine.on_lock:   # one at a time with Live's loading (see eval_job)
                where = trace_settings(home, p, prompt + " " * (job["max"] * 8), live_on=live_engine.state()["on"])
                where.pop("threads", None)
                r = probe.lora_run(p, job, home=home, **where)
            r["targets"] = diff.lora_targets(p, lp)   # the tables the adapter papers over, from both headers
            return r
        return jobs.start("lora", go)
    app.route("POST", "/api/lora", lora_job)

    # ---- your project ----
    def compare(q, b):
        pa, pb = path_of({"id": b["a"]}), path_of({"id": b["b"]})
        return jobs.start("compare", lambda prog: diff.compare(pa, pb, prog))
    app.route("POST", "/api/project/compare", compare)

    notes_file = os.path.join(data_dir, "project-notes.json")

    def notes_get(q, b):
        try:
            with open(notes_file, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {"notes": "", "log": []}

    def notes_post(q, b):
        cur = notes_get(q, None)
        if "notes" in b:
            cur["notes"] = str(b["notes"])[:100000]
        if b.get("log"):
            cur.setdefault("log", []).append({"time": time.strftime("%Y-%m-%d %H:%M"), "text": str(b["log"])[:2000]})
        with open(notes_file, "w", encoding="utf-8") as fh:
            json.dump(cur, fh, ensure_ascii=False, indent=1)
        return cur
    app.route("GET", "/api/project/notes", notes_get)
    app.route("POST", "/api/project/notes", notes_post)

    # ---- the tapes (floor 9): coding-agent runs from the Harness Leaderboard, downloaded on a click ----
    def replay_guard(fn):
        def go(q, b):
            try:
                return fn(q, b)
            except replay.ReplayError as e:
                return 404, {"error": str(e)}
        return go
    app.route("GET", "/api/replay/packs", lambda q, b: {"packs": replay.packs(home)})

    def replay_fetch(q, b):
        name = str(b.get("pack", ""))
        replay.check_pack(name)               # an unknown pack is refused here, before a job starts
        return jobs.start("replay-fetch", lambda prog: replay.fetch(home, name, prog))
    app.route("POST", "/api/replay/fetch", replay_guard(replay_fetch))
    app.route("POST", "/api/replay/remove", replay_guard(lambda q, b: replay.remove(home, str(b.get("pack", "")))))
    app.route("GET", "/api/replay/run", replay_guard(lambda q, b: replay.read_run(home, q.get("pack", ""), q.get("trial", ""))))

    def job(q, b):
        j = jobs.get(q.get("id"))
        return j if j else (404, {"error": "no such job"})
    app.route("GET", "/api/job", job)
    app.route("GET", "/api/about", lambda q, b: {"home": home, "llama_dir": llama_dir(), "python": sys.version.split()[0],
                                                  "platform": sys.platform})

    # ---- floor 6, look inside (at the end: other floors cite this file's lines by number) ----
    # the notepad the running model holds (read, with its check), and one part's stored numbers as raw bytes
    def live_kv(q, b):
        try:
            return live_engine.kv(b or {})
        except live.LiveError as e:
            return 409, {"error": str(e), "state": live_engine.state()}
    app.route("POST", "/api/live/kv", live_kv)

    def live_kv_part(q, b):
        try:
            data, p = live_engine.kv_part(q.get("i", -1), q.get("from", 0), q.get("rows"))
        except KeyError as e:
            return 404, {"error": str(e.args[0]) if e.args else "not found"}
        except ValueError as e:
            return 400, {"error": str(e)}
        return 200, data, "application/octet-stream"
    app.route("GET", "/api/live/kv/part", live_kv_part)

    # the last notepad read, with its words: for a page opened later, or the notepad in its own window
    def live_kv_last(q, b):
        try:
            return live_engine.kv_last()
        except KeyError as e:
            return 404, {"error": str(e.args[0]) if e.args else "not found"}
    app.route("GET", "/api/live/kv", live_kv_last)

    # ---- floor 2's shelf: icecore-engine's expert cache, watched while it writes (see shelf.py; at the end, like floor 6) ----
    shelf_engine = shelf.Shelf(home)
    app.shelf = shelf_engine

    def shelf_on(q, b):
        p = path_of(b)

        def go(prog):
            live_engine.off()     # also stops a Live that is still loading, so the locks below come free
            with shelf_engine.card, live_engine.on_lock:   # no Live, trace or eval starts while the shelf loads
                live_engine.off()
                return shelf_engine.on(p, b.get("engine_dir") or None, b.get("slots", shelf.SLOTS_DEFAULT))
        return jobs.start("shelf-on", go)
    app.route("POST", "/api/shelf/on", shelf_on)
    app.route("POST", "/api/shelf/off", lambda q, b: shelf_engine.off())
    app.route("GET", "/api/shelf/state", lambda q, b: shelf_engine.state())

    def shelf_write(q, b):
        try:
            return shelf_engine.write(b.get("prompt", ""), b.get("n_predict", 64))
        except shelf.ShelfError as e:
            return 409, {"error": str(e)}
    app.route("POST", "/api/shelf/write", shelf_write)
