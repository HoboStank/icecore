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

from . import diff, fit, live, netlog, runner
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
            except Exception as e:  # shown on the page in plain words
                job["error"] = f"{type(e).__name__}: {e}"
                job["state"] = "failed"
        threading.Thread(target=run, daemon=True).start()
        return job

    def get(self, jid):
        return self.jobs.get(jid)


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
        ps = added_paths()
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

    # ---- llama.cpp's fit calculator, chat server ----
    def fit_job(q, b):
        p = path_of(b)
        return jobs.start("fit", lambda prog: fit.fit(llama_dir(), p))
    app.route("POST", "/api/fit", fit_job)

    def live_start(q, b):
        p = path_of(b)
        args = b.get("args")

        def go(prog):
            live_engine.off()     # one model on the card at a time
            a = args
            f = None
            if a is None:
                f = fit.fit(llama_dir(), p)
                if not f["ok"]:
                    raise RuntimeError("llama.cpp's fit calculator found no settings that fit: " + " ".join(f.get("notes", [])[-2:]))
                a = f["argv"]
            st = runner.start(llama_dir(), p, a, logs)
            st["fit"] = f
            return st
        return jobs.start("load", go)
    app.route("POST", "/api/live/start", live_start)
    app.route("POST", "/api/live/stop", lambda q, b: runner.stop())
    app.route("GET", "/api/live/status", lambda q, b: runner.status())

    CHAT_MAX_TOKENS = 2048    # a thinking model can spend hundreds of tokens before it answers

    def chat(q, b):
        msgs = [{"role": m["role"], "content": m["content"]} for m in b["messages"]]
        body = {"messages": msgs, "max_tokens": int(b.get("max_tokens", CHAT_MAX_TOKENS)), "temperature": b.get("temperature", 0.7),
                "stream": False}
        if not b.get("think", False):
            # Models that think before answering (Qwen3 and others) answer straight away. Templates without this
            # switch ignore it. With think on, llama-server returns the thinking in reasoning_content.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        r = runner.call("/v1/chat/completions", body)
        r["icecore_wall_seconds"] = round(time.time() - t0, 3)
        return r
    app.route("POST", "/api/live/chat", chat)

    def live_metrics(q, b):
        from . import machine
        out = {"time": time.strftime("%H:%M:%S"), "server": runner.status(), "gpu": machine.gpu_live() if hasattr(machine, "gpu_live") else None}
        return out
    app.route("GET", "/api/live/metrics", live_metrics)

    # ---- Live mode: the Live switch on Explore (icecore-probe live; see live.py) ----
    def live_on(q, b):
        p = path_of(b)
        args = b.get("args") if isinstance(b.get("args"), dict) else None

        def go(prog):
            runner.stop()         # one model on the card at a time
            return live_engine.on(p, llama_dir(), args=args)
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
        from . import probe

        def go(prog):
            os.environ.setdefault("ICECORE_LLAMA_DIR", llama_dir())
            return probe.trace(p, b.get("prompt", ""), home=home, top=int(b.get("top", 10)), chat=bool(b.get("chat")))
        return jobs.start("trace", go)
    app.route("POST", "/api/trace", trace)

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

    def job(q, b):
        j = jobs.get(q.get("id"))
        return j if j else (404, {"error": "no such job"})
    app.route("GET", "/api/job", job)
    app.route("GET", "/api/about", lambda q, b: {"home": home, "llama_dir": llama_dir(), "python": sys.version.split()[0],
                                                  "platform": sys.platform})
