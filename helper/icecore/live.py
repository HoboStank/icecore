"""Live mode's engine: one `icecore-probe live` process, started when Live is switched on, stopped when it is off.

    s = live.Session(home)
    s.on(model_path, llama_dir)        # loads the model, then measures the writing speed with Live off and on
    a = s.ask({"messages": [...]})     # starts an answer; its events arrive as the engine sends them
    for item in s.follow(a["id"]):     # (index, event), or None while waiting (a keep-alive)
        ...
    s.answer(a["id"])                  # the whole answer, kept for replay (also on disk, after a restart)
    s.off()                            # the process ends; no model in memory, nothing on the graphics card

Every event is the probe's own JSON line, kept exactly as it was sent (`probe/README.md`, command `live`). Answers
are kept in <home>/data/live/<id>.jsonl: a header line, then the events. A replay is that run's real picks.
Speeds are the probe's own decode timings, measured on this machine; nothing here estimates anything.
"""
import atexit
import json
import os
import subprocess
import sys
import threading
import time
import uuid

from . import probe as probe_mod
from . import cardcheck, winrt

CTX = 8192                    # Live's context: room for a thinking answer; the fit calculator picks the rest
MAX_DEFAULT = 1024            # new tokens per answer unless the page asks otherwise (a thinking model needs room)
MAX_LIMIT = 4096
TOP = 5                       # next-word scores per step
SPEED_PROMPT = "Once upon a time, in a small village by the sea,"
SPEED_TOKENS = 64
MIN_SPEED_TOKENS = 16         # fewer written tokens than this: the speed is not given (too short to mean much)
KEEP_IN_MEMORY = 4            # recent answers whose events stay in memory; older ones are read from disk
TERMINAL = ("done", "error")
DICE_ROLLS_MAX = 2000         # throws of the die per dice-tray request
DICE_TIMEOUT = 120
ATTN_TIMEOUT = 120
# floor 8, the counter (probe request `speed`): the text read again and again in pieces of different sizes
COUNTER_TEXT = ("Ice floats because it is less dense than the water under it. When water freezes, its molecules lock into an "
                "open lattice held apart by hydrogen bonds, so the same mass takes up more room. ")
COUNTER_TOKENS = (16, 2048, 256)  # the sweep's length: least, most, usual
COUNTER_MAX = 256                 # tokens written in the serve part, at most
COUNTER_TIMEOUT = 600

# llama-fit-params' arguments that Live understands, and the probe's name for each
_FIT_FLAGS = {"-c": "-c", "--ctx-size": "-c", "-ngl": "-ngl", "--n-gpu-layers": "-ngl", "--gpu-layers": "-ngl",
              "--n-cpu-moe": "--n-cpu-moe", "-ncmoe": "--n-cpu-moe", "-fa": "-fa", "--flash-attn": "-fa",
              "-ot": "-ot", "--override-tensor": "-ot"}      # which tables stay in normal memory: passed on unchanged
_SEVERAL_CARDS = ("-ts", "--tensor-split")


class LiveError(RuntimeError):
    """Shown on the page in plain words."""


class NoPlan(LiveError):
    """The fit calculator gave no settings. card: it had found a graphics card to plan for."""

    def __init__(self, said, card):
        super().__init__(said)
        self.card = card


def _stop_on_several_cards(argv, devices=()):
    """A plan that spreads the model over several cards: say so, and how to give icecore one card (by name: #30)."""
    for i, a in enumerate(argv):
        if a in _SEVERAL_CARDS:
            raise LiveError("llama.cpp's fit calculator spread this model over several graphics cards (%s), and icecore "
                            "can't follow such a plan yet. Let it use one card: close icecore, set CUDA_VISIBLE_DEVICES=0 "
                            "(NVIDIA build) or GGML_VK_VISIBLE_DEVICES=0 (Vulkan build), and start it again. %s. What "
                            "doesn't fit on that card then stays in normal memory." % (" ".join(argv[i:i + 2]),
                            _which_number(devices) or "0 is the first card, 1 the second"))


def settings_from_fit(argv, devices=()):
    """The probe's arguments from llama.cpp's fit calculator's choice (llama-server arguments, its device lines)."""
    _stop_on_several_cards(argv, devices)
    out, i, unknown = {}, 0, []
    while i < len(argv):
        a = argv[i]
        if a in _FIT_FLAGS and i + 1 < len(argv):
            out[_FIT_FLAGS[a]] = argv[i + 1]
            i += 2
        else:
            unknown.append(a)
            i += 1
    if unknown:
        raise LiveError("llama.cpp's fit calculator chose settings icecore can't use yet: " + " ".join(unknown) + ". Use the "
                        "llama.cpp that icecore installs (not another one through ICECORE_LLAMA_DIR), or try a smaller "
                        "file of this model.")
    if out.get("-ngl") in ("-1", "all", "auto"):
        out["-ngl"] = "999"   # every layer on the card
    return out


def plan(home, lib, model_path, ctx):
    """Where this model goes on this machine right now: the one way to decide it, for Live and for Follow one word.
    -> (the probe's arguments, what the fit calculator said). Stops in plain words when there is no plan to follow."""
    from . import fit
    f = fit.fit_now(lib, model_path, extra_args=("-c", str(ctx)))
    if not f["ok"]:
        if f.get("why"):
            raise LiveError(f["why"]) if f.get("devices") else NoPlan(f["why"], card=False)      # not about room on the card
        said = " ".join(f.get("notes", [])[-2:])
        raise NoPlan("llama.cpp's fit calculator found no settings that fit on this PC right now%s. Close other programs "
                     "that use the graphics card, or try a smaller file of this model." % (" (%s)" % said if said else ""),
                     card=bool(f.get("devices")))
    args = settings_from_fit(f["argv"], f.get("devices"))
    if "-ot" in args and not probe_mod.knows_plans(home, lib):
        raise LiveError("this model is bigger than the free memory of the graphics card, and this icecore-probe is older than "
                        "this icecore: it can't split a model yet. Close icecore and start it again with its start file, "
                        "which fetches the right icecore-probe.")
    return args, {"argv": f["argv"], "notes": f.get("notes", [])[-3:]}


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


class _Run:
    """One request to the engine: an answer the page asked for, or a speed run."""

    def __init__(self, kind, request, meta=None):
        self.kind = kind
        self.request = request
        self.meta = meta or {}
        self.events = []
        self.state = "waiting"
        self.file = None
        self.fh = None            # open while the answer is written: the engine never waits on the disk


class Session:
    def __init__(self, home):
        self.home = os.path.abspath(home)
        self.dir = os.path.join(self.home, "data", "live")
        self.index = os.path.join(self.dir, "index.jsonl")
        self.log = os.path.join(self.home, "logs", "live-engine.log")
        self.cv = threading.Condition()
        self.proc = None
        self.phase = "off"        # off, loading, measuring, ready, writing, stopped, crashed
        self.ready = None         # the probe's ready event
        self.model = None
        self.args = None
        self.speeds = None
        self.error = None
        self.lib = None           # the llama.cpp folder this engine runs on
        self.gave_up = None       # llama.cpp's last words, when the probe could still pass them on
        self.since = None
        self.cur = None           # the run the engine is working on
        self.recent = {}          # answer id -> _Run, the last few
        self.order = []
        self.stopping = False
        self.on_lock = threading.Lock()
        atexit.register(self.off)

    # ---- switching on and off ----
    def on(self, model_path, llama_dir, args=None, progress=None):
        """Start the engine on this model and measure both speeds. args: probe arguments (else from the fit calculator)."""
        with self.on_lock:
            self.off()
            exe = probe_mod.find_probe(self.home)
            if not exe:
                raise LiveError("icecore-probe was not found, so Live can't run on this machine")
            lib = probe_mod.find_llama_dir(self.home, exe) if not llama_dir or not os.path.isdir(llama_dir) else llama_dir
            if not lib:
                raise LiveError("llama.cpp's libraries were not found")
            try:
                winrt.check(os.path.dirname(exe), lib)
            except RuntimeError as e:
                raise LiveError(str(e)) from None
            fit_used = None
            if args is None:
                args, fit_used = plan(self.home, lib, model_path, CTX)
            args = dict(args)
            args.setdefault("-c", str(CTX))
            cmd = [exe, "live", "-m", os.path.abspath(model_path), "--llama-dir", lib] + probe_mod.load_mode_args()
            for k, v in args.items():
                cmd += [k, str(v)]
            env = dict(os.environ)
            env["PATH"] = lib + os.pathsep + env.get("PATH", "")
            if sys.platform != "win32":
                env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [lib, env.get("LD_LIBRARY_PATH")]))  # an empty entry is "here"
            os.makedirs(os.path.dirname(self.log), exist_ok=True)
            logf = open(self.log, "w", encoding="utf-8", errors="replace")
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            with self.cv:
                self.phase, self.error, self.ready, self.speeds = "loading", None, None, None
                self.model = {"path": os.path.abspath(model_path), "file": os.path.basename(model_path)}
                self.args = {"probe": args, "fit": fit_used}
                self.since = _now()
                self.stopping = False
                self.lib, self.gave_up = lib, None
                # stdin is a pipe: if the helper itself ever dies, the engine reads the end of it and stops too
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logf,
                                             creationflags=flags, env=env)
                proc = self.proc
            logf.close()
            reader = threading.Thread(target=self._read, args=(proc,), daemon=True)
            reader.start()
            with self.cv:
                while self.ready is None and self.proc is proc and proc.poll() is None:
                    self.cv.wait(1.0)
            if proc.poll() is not None:
                reader.join(10)            # its last line says why it stopped
            with self.cv:
                if self.ready is None:
                    if self.stopping:
                        raise LiveError("Live was switched off while the model was loading")
                    raise LiveError(self.gave_up or "the Live engine stopped while loading the model" + self._log_hint())
                self.phase = "measuring"
            try:
                self.speeds = self._measure()
            except LiveError as e:
                self.speeds = {"error": str(e)}
            with self.cv:
                if self.gave_up:           # it loaded, then could not write a word: that is not "on"
                    raise LiveError(self.gave_up)
                if self.proc is proc and proc.poll() is None:
                    self.phase = "ready"
                    self.cv.notify_all()
            return self.state()

    def off(self):
        """Stop the engine. Waits until the process is gone."""
        with self.cv:
            proc, self.proc = self.proc, None
            busy = self.cur is not None
            self.stopping = True
            if self.phase != "off":
                self.phase = "off"
            self.cv.notify_all()
        out = {"was_running": bool(proc and proc.poll() is None)}
        if proc is not None:
            if proc.poll() is None:
                try:
                    if busy:
                        raise OSError("busy")        # it would finish the answer first: don't wait for that
                    proc.stdin.write(b'{"quit": true}\n')
                    proc.stdin.flush()
                    proc.wait(10)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    proc.terminate()
                    try:
                        proc.wait(10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(10)
            try:
                proc.stdin.close()
            except OSError:
                pass
            out.update(pid=proc.pid, exit_code=proc.returncode)
        out["process_gone"] = proc is None or proc.poll() is not None
        with self.cv:
            if self.cur is not None:
                self._finish(self.cur, {"event": "error", "error": "Live was switched off"})
            self.ready = None
        out["state"] = self.state()
        return out

    # ---- answers ----
    def ask(self, body):
        """Send one request. Returns the answer's meta at once; its events follow (follow(), answer())."""
        req = {"max": max(1, min(int(body.get("max", MAX_DEFAULT)), MAX_LIMIT)), "top": int(body.get("top", TOP)),
               "think": bool(body.get("think", False)), "read_picks": bool(body.get("read_picks", True))}
        if body.get("temp"):
            req["temp"] = float(body["temp"])
            req["seed"] = int(body.get("seed", 1))
            for k, conv in (("top_k", int), ("top_p", float)):    # the chain's cuts (the probe's own default: 40, 0.95)
                if body.get(k) is not None:
                    req[k] = conv(body[k])
        if body.get("messages"):
            req["messages"] = [{"role": str(m["role"]), "content": str(m["content"])} for m in body["messages"]]
            question = next((m["content"] for m in reversed(req["messages"]) if m["role"] == "user"), "")
        elif body.get("prompt") is not None:
            req["prompt"] = str(body["prompt"])
            question = req["prompt"]
        else:
            raise LiveError("an answer needs messages or a prompt")
        aid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        meta = {"id": aid, "started": _now(), "model": dict(self.model or {}), "question": question[:300],
                "settings": dict((self.args or {}).get("probe") or {}), "picks_are": "this run's picks"}
        run = _Run("answer", req, meta)
        with self.cv:
            if self.phase != "ready":
                raise LiveError({"off": "Live is off", "loading": "the model is still loading",
                                 "measuring": "Live is still measuring its speed",
                                 "writing": "the model is still writing the last answer"}.get(self.phase,
                                                                                              "Live is not running"))
            # where it ran and both speeds, so a replay with Live off can still say so (kept in the answer's own file)
            r = self.ready or {}
            meta["engine"] = {"probe": r.get("probe"), "devices": r.get("devices"),
                              "n_expert": (r.get("model") or {}).get("n_expert"),
                              "weights_on": {"places": (r.get("weights_on") or {}).get("places")}}
            meta["speeds"] = self.speeds
            os.makedirs(self.dir, exist_ok=True)
            run.file = os.path.join(self.dir, aid + ".jsonl")
            run.fh = open(run.file, "w", encoding="utf-8", newline="\n")
            run.fh.write(json.dumps({"icecore_live_answer": 1, "meta": meta, "request": req}, ensure_ascii=False) + "\n")
            self.recent[aid] = run
            self.order.append(aid)
            while len(self.order) > KEEP_IN_MEMORY:
                self.recent.pop(self.order.pop(0), None)
            self.phase = "writing"
            self._send(run)
        return {"answer": aid, "meta": meta}

    def attn(self, body, timeout=ATTN_TIMEOUT):
        """The look-back table: one word's share of attention to every word before it, in every attention layer and
        head (probe request `attn`, see probe/icecore-probe.cpp attn_request). It runs on a second, small context with
        flash attention off; Live's own context and memory are not touched. Waits for the answer; nothing is kept on disk."""
        d = {"think": bool(body.get("think", False)), "word": int(body.get("word", -1))}
        if body.get("messages"):
            d["messages"] = [{"role": str(m["role"]), "content": str(m["content"])} for m in body["messages"]]
        elif body.get("prompt") is not None:
            d["prompt"] = str(body["prompt"])
        else:
            raise LiveError("the look-back table needs messages or a prompt")
        run = _Run("attn", {"attn": d})
        with self.cv:
            if self.phase != "ready":
                raise LiveError({"off": "Live is off", "loading": "the model is still loading",
                                 "measuring": "Live is still measuring its speed",
                                 "writing": "the model is still busy with the last request"}.get(self.phase,
                                                                                                "Live is not running"))
            probe_info = (self.ready or {}).get("probe") or {}
            if "attn" not in (probe_info.get("features") or []):
                raise LiveError("this icecore-probe (%s) is older than the look-back table; rebuild icecore-probe"
                                % (probe_info.get("version") or "unknown version"))
            self.phase = "writing"
            self._send(run)
            t0 = time.time()
            while run.state not in TERMINAL:
                if time.time() - t0 > timeout:
                    raise LiveError("the look-back table took longer than %d s" % timeout)
                self.cv.wait(1.0)
            events = list(run.events)
        last = events[-1]
        if last["event"] != "done":
            raise LiveError(last.get("error") or "the look-back table failed")
        attn = next((e for e in events if e.get("event") == "attn"), None)
        if attn is None:
            raise LiveError("the engine sent no look-back table")
        return {"attn": attn, "done": last, "model": dict(self.model or {}), "probe": probe_info}

    def speed(self, body, timeout=COUNTER_TIMEOUT):
        """Floor 8, the counter: reading speed and writing speed measured apart (probe request `speed`, see
        probe/README.md). sweep: one text of `tokens` tokens read from an empty memory in pieces of 1, 2, 4 ... n_ubatch
        tokens per llama_decode. serve: the prompt (or messages) read as Live reads it, then up to `max` tokens written,
        each llama_decode timed on its own. Waits for the probe and returns its event; nothing is kept on disk. The
        engine's memory is emptied, so the next answer reads its whole prompt again."""
        lo, hi, usual = COUNTER_TOKENS
        d = {"think": bool(body.get("think", False)), "max": max(1, min(int(body.get("max", 64)), COUNTER_MAX))}
        if body.get("sweep", True):
            sw = {"text": COUNTER_TEXT, "tokens": max(lo, min(int(body.get("tokens", usual)), hi)),
                  "repeat": max(1, min(int(body.get("repeat", 2)), 3))}
            if isinstance(body.get("sizes"), list):
                sw["sizes"] = [max(1, int(x)) for x in body["sizes"][:16]]
            d["sweep"] = sw
        if body.get("messages"):
            d["messages"] = [{"role": str(m["role"]), "content": str(m["content"])} for m in body["messages"]]
        elif body.get("prompt") is not None:
            d["prompt"] = str(body["prompt"])
        elif "sweep" not in d:
            raise LiveError("the counter needs messages, a prompt or the sweep")
        run = _Run("speed", {"speed": d})
        with self.cv:
            if self.phase != "ready":
                raise LiveError({"off": "Live is off", "loading": "the model is still loading",
                                 "measuring": "Live is still measuring its speed",
                                 "writing": "the model is still busy with the last request"}.get(self.phase,
                                                                                                "Live is not running"))
            r = self.ready or {}
            probe_info = r.get("probe") or {}
            if "speed" not in (probe_info.get("features") or []):
                raise LiveError("this icecore-probe (%s) is older than the counter, which needs icecore-probe 1.2 or newer"
                                % (probe_info.get("version") or "unknown version"))
            self.phase = "writing"
            self._send(run)
            t0 = time.time()
            while run.state not in TERMINAL:
                if time.time() - t0 > timeout:
                    raise LiveError("the speed run took longer than %d s" % timeout)
                self.cv.wait(1.0)
            events = list(run.events)
        last = events[-1]
        if last["event"] != "done":
            raise LiveError(last.get("error") or "the speed run failed")
        sp = next((e for e in events if e.get("event") == "speed"), None)
        if sp is None:
            raise LiveError("the engine sent no speeds")
        return {"speed": sp, "model": dict(self.model or {}), "probe": probe_info, "settings": r.get("settings"),
                "devices": r.get("devices"), "weights_on": {"places": (r.get("weights_on") or {}).get("places")},
                "measured_at": _now(), "speeds": self.speeds}

    def dice(self, body, timeout=DICE_TIMEOUT):
        """The dice tray: llama.cpp's sampler chain, one sampler at a time, on the model's scores for the word after this
        prompt (probe request `dice`, see probe/README.md). Waits for the probe's answer and returns it; nothing is kept
        on disk. The prompt stays in the engine's memory, so the next dice or answer on the same words reads only the
        last one again."""
        d = {"think": bool(body.get("think", False)), "top_k": int(body.get("top_k", 40)),
             "top_p": float(body.get("top_p", 0.95)), "temp": float(body.get("temp", 0.8)), "seed": int(body.get("seed", 1)),
             "rolls": max(0, min(int(body.get("rolls", 1)), DICE_ROLLS_MAX)), "show": max(1, min(int(body.get("show", 200)), 2000)),
             "beyond": max(0, min(int(body.get("beyond", 12)), 200))}
        if body.get("messages"):
            d["messages"] = [{"role": str(m["role"]), "content": str(m["content"])} for m in body["messages"]]
        elif body.get("prompt") is not None:
            d["prompt"] = str(body["prompt"])
        else:
            raise LiveError("the dice tray needs messages or a prompt")
        run = _Run("dice", {"dice": d})
        with self.cv:
            if self.phase != "ready":
                raise LiveError({"off": "Live is off", "loading": "the model is still loading",
                                 "measuring": "Live is still measuring its speed",
                                 "writing": "the model is still busy with the last request"}.get(self.phase,
                                                                                                "Live is not running"))
            probe_info = (self.ready or {}).get("probe") or {}
            if "dice" not in (probe_info.get("features") or []):
                raise LiveError("this icecore-probe (%s) is older than the dice tray, which needs icecore-probe 1.2 or newer"
                                % (probe_info.get("version") or "unknown version"))
            self.phase = "writing"
            self._send(run)
            t0 = time.time()
            while run.state not in TERMINAL:
                if time.time() - t0 > timeout:
                    raise LiveError("the dice tray took longer than %d s" % timeout)
                self.cv.wait(1.0)
            events = list(run.events)
        last = events[-1]
        if last["event"] != "done":
            raise LiveError(last.get("error") or "the dice tray failed")
        dice = next((e for e in events if e.get("event") == "dice"), None)
        if dice is None:
            raise LiveError("the engine sent no dice")
        return {"dice": dice, "done": last, "model": dict(self.model or {}), "probe": probe_info}

    def follow(self, aid, start=0, wait=15.0):
        """Yield (index, event) from `start` as the events arrive, None every `wait` seconds while there are none,
        and stop after the answer's last event. A finished answer on disk is sent from its file."""
        run = self.recent.get(aid)
        if run is None:
            for i, ev in enumerate(self.answer(aid)["events"]):
                if i >= start:
                    yield i, ev
            return
        i = start
        while True:
            with self.cv:
                while i >= len(run.events) and run.state not in TERMINAL:
                    if not self.cv.wait(wait):
                        break
                batch = run.events[i:]
                ended = run.state in TERMINAL
            if not batch and not ended:
                yield None
                continue
            for ev in batch:
                yield i, ev
                i += 1
            if ended and i >= len(run.events):
                return

    def answer(self, aid, start=0):
        """A whole answer (meta, request, events from `start`), from memory or from its file."""
        run = self.recent.get(aid)
        if run is not None:
            with self.cv:
                return {"meta": run.meta, "request": run.request, "state": run.state, "events": run.events[start:],
                        "n_events": len(run.events)}
        path = self._path(aid)
        with open(path, encoding="utf-8") as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        head = json.loads(lines[0])
        events = [json.loads(ln) for ln in lines[1:]]
        last = events[-1]["event"] if events else None
        return {"meta": head["meta"], "request": head.get("request"), "events": events[start:], "n_events": len(events),
                "state": last if last in TERMINAL else "stopped"}

    def exists(self, aid):
        try:
            self._path(aid)
            return True
        except KeyError:
            return False

    def _path(self, aid):
        """An answer's file. Ids are made here (date-time-hex): anything else is refused, so no path can sneak in."""
        if not isinstance(aid, str) or not aid or not all(c.isascii() and (c.isalnum() or c == "-") for c in aid):
            raise KeyError("no such answer")
        path = os.path.join(self.dir, aid + ".jsonl")
        if aid not in self.recent and not os.path.isfile(path):
            raise KeyError("no such answer")
        return path

    def answers(self):
        """Finished answers kept on disk, newest first."""
        out = []
        try:
            with open(self.index, encoding="utf-8") as fh:
                for ln in fh:
                    if ln.strip():
                        out.append(json.loads(ln))
        except (OSError, ValueError):
            pass
        return list(reversed(out))

    def state(self):
        with self.cv:
            proc = self.proc
            st = {"on": proc is not None and proc.poll() is None, "phase": self.phase, "since": self.since,
                  "model": self.model, "settings": self.args, "speeds": self.speeds, "error": self.error,
                  "pid": proc.pid if proc is not None and proc.poll() is None else None,
                  "answer": self.cur.meta.get("id") if self.cur is not None and self.cur.kind == "answer" else None}
            if self.ready:
                st["engine"] = {k: self.ready.get(k) for k in ("probe", "model", "settings", "devices", "weights_on", "tables_on", "load_ms")}
        if self.phase in ("crashed",):
            st["log_tail"] = self._tail(8)
        return st

    # ---- inside ----
    def _send(self, run):
        """Hand a run to the engine (the caller holds self.cv)."""
        self.cur = run
        run.state = "writing"
        line = json.dumps(run.request, ensure_ascii=False) + "\n"
        try:
            self.proc.stdin.write(line.encode("utf-8"))
            self.proc.stdin.flush()
        except (OSError, ValueError, AttributeError):
            self._finish(run, {"event": "error", "error": "the Live engine is not running"})
            raise LiveError("the Live engine is not running") from None

    def _finish(self, run, ev):
        """The run's last event (the caller holds self.cv)."""
        self._add(run, ev)

    def _add(self, run, ev, raw=None):
        run.events.append(ev)
        if run.fh:
            run.fh.write((raw if raw is not None else json.dumps(ev, ensure_ascii=False)) + "\n")
        if ev.get("event") in TERMINAL:
            run.state = ev["event"]
            if run.fh:
                run.fh.close()
                run.fh = None
            if self.cur is run:
                self.cur = None
                if self.phase == "writing":
                    self.phase = "ready"
            if run.kind == "answer" and run.file:
                m = {k: v for k, v in run.meta.items() if k not in ("engine", "speeds")}   # the list stays short
                m.update(state=run.state, events=len(run.events), finished=_now())
                if ev["event"] == "done":
                    m.update(reason=ev.get("reason"), text=(ev.get("text") or "")[:300],
                             prompt_tokens=ev.get("prompt_tokens"), read=ev.get("read"), write=ev.get("write"))
                else:
                    m["error"] = ev.get("error")
                run.meta.update(m)
                with open(self.index, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(m, ensure_ascii=False) + "\n")
        self.cv.notify_all()

    def _read(self, proc):
        """The engine's stdout, one JSON event per line, routed to the run it belongs to."""
        for raw in proc.stdout:
            text = raw.decode("utf-8", "replace").rstrip("\r\n")
            if not text.strip():
                continue
            try:
                ev = json.loads(text)
            except ValueError:
                ev, text = {"event": "error", "error": "the engine sent a line that is not JSON: " + text[:200]}, None
            if ev.get("fatal") or (ev.get("ok") is False and not self._log_hint()):   # its last line, and the log has no reason
                if ev.get("crash") == "card":
                    ev = dict(ev, error=cardcheck.failed(self.lib, ev.get("why")))
                    text = None
                self.gave_up = probe_mod.in_plain_words(ev.get("error"))
            with self.cv:
                if ev.get("event") == "ready" and self.ready is None:
                    self.ready = ev
                    self.cv.notify_all()
                elif self.cur is not None:
                    self._add(self.cur, ev, text)
        proc.wait()
        with self.cv:
            if self.cur is not None:
                self._finish(self.cur, {"event": "error", "error": "the Live engine stopped (exit code %s)" % proc.returncode})
            if self.proc is proc:      # it stopped by itself, not by off()
                self.proc = None
                self.phase = "crashed" if not self.stopping else "off"
                self.error = self.gave_up or "the Live engine stopped (exit code %s)%s" % (proc.returncode, self._log_hint())
            self.cv.notify_all()

    def _run_sync(self, request, timeout=600):
        run = _Run("speed", request)
        with self.cv:
            self._send(run)
            t0 = time.time()
            while run.state not in TERMINAL:
                if time.time() - t0 > timeout:
                    raise LiveError("the speed run took longer than %d s" % timeout)
                self.cv.wait(1.0)
        last = run.events[-1]
        if last["event"] != "done":
            raise LiveError(last.get("error") or "the speed run failed")
        return last

    def _measure(self):
        """The writing speed on this machine with Live off (the engine never stops at a router) and on (it stops at
        every router for every word), the same prompt and length, greedy: the two answers must be the same words."""
        base = {"prompt": SPEED_PROMPT, "top": TOP, "read_picks": False}
        self._run_sync(dict(base, max=32, watch=False))              # warm-up: the first decodes set up the kernels
        runs = {"live_off": [], "live_on": []}
        for _ in range(2):                                           # off, on, off, on: neither gets the warmer card
            runs["live_off"].append(self._run_sync(dict(base, max=SPEED_TOKENS, watch=False)))
            runs["live_on"].append(self._run_sync(dict(base, max=SPEED_TOKENS, watch=True)))
        how = ("measured on this machine when Live was switched on: the same %d-token answer written 4 times, greedy, "
               "2 with Live off and 2 with Live on, alternating; the mean of each pair; decode time only "
               "(llama_decode), as icecore-probe reports it" % SPEED_TOKENS)
        texts = {d["text"] for pair in runs.values() for d in pair}
        out = {"measured_at": _now(), "prompt": SPEED_PROMPT, "how": how, "same_answer": len(texts) == 1,
               "tokens": [d["write"]["tokens"] for pair in runs.values() for d in pair],
               "runs": {k: [round(d["write"]["tok_s"], 1) for d in v] for k, v in runs.items()}}
        for name, pair in runs.items():
            n = min(d["write"]["tokens"] for d in pair)
            if n < MIN_SPEED_TOKENS:
                out[name] = {"value": None, "kind": "not-available",
                             "why": "the model stopped after %d tokens, too few to time" % n}
            else:
                out[name] = {"value": round(sum(d["write"]["tok_s"] for d in pair) / len(pair), 1), "kind": "measured",
                             "unit": "tokens/s", "how": how}
        if out["live_off"]["value"] and out["live_on"]["value"]:
            out["slowdown"] = {"value": round(out["live_off"]["value"] / out["live_on"]["value"], 2), "kind": "worked",
                               "how": "live_off / live_on"}
        return out

    def _tail(self, n):
        try:
            with open(self.log, encoding="utf-8", errors="replace") as fh:
                return fh.read().splitlines()[-n:]
        except OSError:
            return []

    def _log_hint(self):
        t = self._tail(3)
        return (": " + " | ".join(t)) if t else ""

    # ---- floor 6, look inside (at the end of the file: other floors cite this file's lines by number) ----
    KV_TIMEOUT = 300                  # reading the notepad, with its check
    KV_PART_MAX = 64 * 1024 * 1024    # bytes of one notepad part per request

    def kv(self, body, timeout=None):
        """Floor 6, look inside: the memory the running model holds for the conversation, read by the probe from
        llama.cpp's own saved bytes (probe request `kv`, see probe/README.md). The rows go to one file,
        <home>/data/live/kv/notepad.bin (replaced each time), and the layout to notepad.json next to it.
        check: also prove the bytes are the live memory (a second way, a reload, planted zeros and planted layout
        mistakes); the probe puts the memory back byte for byte afterwards."""
        timeout = self.KV_TIMEOUT if timeout is None else timeout
        folder = os.path.join(self.dir, "kv")
        os.makedirs(folder, exist_ok=True)
        rows = os.path.join(folder, "notepad.bin")
        fresh = os.path.join(folder, "notepad.new.bin")   # becomes notepad.bin only with its own layout, after a good read
        if os.path.exists(fresh):
            os.remove(fresh)
        run = _Run("kv", {"kv": {"file": fresh, "check": bool(body.get("check", True))}})
        with self.cv:
            if self.phase != "ready":
                raise LiveError({"off": "Live is off", "loading": "the model is still loading",
                                 "measuring": "Live is still measuring its speed",
                                 "writing": "the model is still busy with the last request"}.get(self.phase,
                                                                                                "Live is not running"))
            probe_info = (self.ready or {}).get("probe") or {}
            if "kv" not in (probe_info.get("features") or []):
                raise LiveError("this icecore-probe (%s) can't read the notepad yet; it needs the icecore-probe from "
                                "this version of icecore" % (probe_info.get("version") or "unknown version"))
            self.phase = "writing"
            self._send(run)
            t0 = time.time()
            while run.state not in TERMINAL:
                if time.time() - t0 > timeout:
                    raise LiveError("reading the notepad took longer than %d s" % timeout)
                self.cv.wait(1.0)
            events = list(run.events)
        last = events[-1]
        if last["event"] != "done":
            raise LiveError(last.get("error") or "reading the notepad failed")
        ev = next((e for e in events if e.get("event") == "kv"), None)
        if ev is None:
            raise LiveError("the engine sent no notepad")
        out = {"kv": ev, "model": dict(self.model or {}), "probe": probe_info, "read_at": _now()}
        out.update(self.kv_words(ev, out["model"].get("path"), out["read_at"]))
        # the rows and their layout change together: a failed read above leaves the last good pair as it was
        with open(os.path.join(folder, "notepad.json.new"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False)
        os.replace(fresh, rows)
        os.replace(os.path.join(folder, "notepad.json.new"), os.path.join(folder, "notepad.json"))
        return out

    def kv_part(self, i, row0=0, nrows=None):
        """The stored numbers of one part of the last notepad read, rows row0 .. row0+nrows, exactly as llama.cpp
        stores them (F16, BF16 or F32, little-endian, row after row). Returns (bytes, part)."""
        folder = os.path.join(self.dir, "kv")
        try:
            with open(os.path.join(folder, "notepad.json"), encoding="utf-8") as fh:
                parts = json.load(fh)["kv"]["parts"]
        except (OSError, ValueError, KeyError):
            raise KeyError("no notepad has been read yet") from None
        i = int(i)
        if not 0 <= i < len(parts):
            raise KeyError("no such part")
        p = parts[i]
        row0 = max(0, min(int(row0), p["rows"]))
        n = p["rows"] - row0 if nrows is None else max(0, min(int(nrows), p["rows"] - row0))
        size = n * p["row_bytes"]
        if size > self.KV_PART_MAX:
            raise ValueError("ask for at most %d bytes at a time" % self.KV_PART_MAX)
        with open(os.path.join(folder, "notepad.bin"), "rb") as fh:
            fh.seek(p["offset"] + row0 * p["row_bytes"])
            data = fh.read(size)
        if len(data) != size:
            raise ValueError("the notepad file is shorter than its layout says")
        return data, p

    def kv_last(self):
        """The last notepad read (notepad.json), for a page opened later or a second window. A read kept by an older
        icecore has no words: they are found the same way now (kv_words)."""
        try:
            with open(os.path.join(self.dir, "kv", "notepad.json"), encoding="utf-8") as fh:
                out = json.load(fh)
        except (OSError, ValueError):
            raise KeyError("no notepad has been read yet") from None
        if "words" not in out:
            out.update(self.kv_words(out.get("kv") or {}, (out.get("model") or {}).get("path"), out.get("read_at")))
        return out

    KV_WORDS_ANSWERS = 30   # answers looked through, newest first, for the words on the notepad

    def kv_words(self, kv, model_path, before=None):
        """The word at each row of the notepad (the first `kv` section's positions): Live's own steps, newest answer
        first, so a position written again by a later answer gets the later word. Each word is [piece, kind]: "tpl"
        (the chat template), "you" (the question) or "ans" (the answer), the same rule as the page's dock
        (web/src/live_explore.js, lxReadDone); None where no answer of this model says. Also the answer the notepad
        was read after ({id, question}): the newest of this model before the read."""
        notes = next((s for s in (kv.get("sections") or []) if s.get("kind") == "kv"), None)
        pos = list((notes or {}).get("pos") or [])
        want, got, after = set(pos), {}, None
        for k, meta in enumerate(m for m in self.answers() if (m.get("model") or {}).get("path") == model_path
                                 and m.get("state") in TERMINAL and not (before and (m.get("finished") or "") > before)):
            if k >= self.KV_WORDS_ANSWERS or len(got) >= len(want):
                break
            try:
                a = self.answer(meta["id"])
            except (KeyError, OSError, ValueError):
                continue
            if after is None:
                after = {"id": meta["id"], "question": meta.get("question") or ""}
            for p, w in _answer_words(a).items():
                if p in want and p not in got:
                    got[p] = w
        return {"words": [got.get(p) for p in pos], "after": after}


def _tag(piece):
    return piece in ("<think>", "</think>") or (piece.startswith("<|") and piece.endswith("|>") and "|" not in piece[2:-2])


def _answer_words(a):
    """position -> [piece, kind] for one answer's steps (see Session.kv_words)."""
    req = a.get("request") or {}
    users = [m.get("content") or "" for m in (req.get("messages") or []) if m.get("role") == "user"]
    q = (users[-1] if users else req.get("prompt") or (a.get("meta") or {}).get("question") or "").strip()
    steps = [e for e in a.get("events") or [] if e.get("event") == "step" and e.get("phase") in ("read", "write")]
    reads = [e for e in steps if e["phase"] == "read"]
    text = "".join(e["token"]["piece"] for e in reads)
    k = text.rfind(q) if q else -1
    out, at = {}, 0
    for e in steps:
        piece = e["token"]["piece"]
        if e["phase"] == "read":
            b, at = at, at + len(piece)
            tpl = _tag(piece) if k < 0 else not (at > k and b < k + len(q))
            out[e["pos"]] = [piece, "tpl" if tpl else "you"]
        else:
            out[e["pos"]] = [piece, "tpl" if _tag(piece) else "ans"]
    return out


# At the end of the file, so the lines the pages cite above stay where they are.
# llama.cpp's "using device" line: Vulkan1 (NVIDIA GeForce RTX 2070) (0000:01:00.0) - 8021 MiB free
def _which_number(devices):
    """'On this PC 0 is Intel(R) UHD Graphics (CML GT2), 1 is NVIDIA GeForce RTX 2070' from the fit calculator's device
    lines, or "" with fewer than two. On a laptop 0 is often the chip in the processor, so a number alone can mislead."""
    import re
    seen = {}
    for m in (re.match(r"^\D*(?P<n>\d+) \((?P<card>.+)\) \([^()]*\) - \d+ MiB free", d) for d in devices or []):
        if m and m["n"] not in seen:
            seen[m["n"]] = m["card"]
    return "On this PC " + ", ".join("%s is %s" % kv for kv in seen.items()) if len(seen) > 1 else ""
