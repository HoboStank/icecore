"""Floor 2's shelf: icecore-engine's expert cache, watched while it writes.

icecore-engine (a changed llama.cpp, github.com/HoboStank/icecore-engine) keeps the experts of a big expert model in
RAM and a few of each layer on the card: the shelf. Its llama-server hands the shelf out as JSON at GET /moe-cache
(tools/server/README.md there): the hit and miss counters, and which expert sits in each slot, with its age.

    s = shelf.Shelf(home)
    s.on(model_path, engine_dir, slots)   # starts icecore-engine's llama-server with the command its start.cmd runs
    s.write("Why does ice float?", 64)    # writes in the background; the shelf changes while it does
    s.state()                             # the server, the writing so far, and the shelf as the engine reported it
    s.off()

Nothing here estimates anything: every number on the shelf is the engine's own (/moe-cache), read when it is asked.
One server at a time (runner.py), so switching Live on closes the shelf and the other way round.
"""
import json
import os
import subprocess
import sys
import threading
import time

from . import runner

SLOTS_DEFAULT = 64          # experts of each layer on the card: start.cmd's choice for a 16 GB card, MORE.md
SLOTS_MIN, SLOTS_MAX = 1, 512
CTX = 4096
WRITE_MAX = 512
EXE = runner.EXE


class ShelfError(RuntimeError):
    """Shown on the page in plain words."""


def engine_dir(home, given=None):
    """The folder of icecore-engine's llama-server: the page's choice, else ICECORE_ENGINE_DIR, else <home>/engine."""
    return os.path.abspath(given or os.environ.get("ICECORE_ENGINE_DIR") or os.path.join(home, "engine"))


def is_engine(folder):
    """True if the llama-server in `folder` is icecore-engine's: only it knows --moe-cache-nopause (common/arg.cpp)."""
    exe = os.path.join(folder, EXE)
    if not os.path.isfile(exe):
        return False
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        r = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=60, cwd=folder, creationflags=flags,
                           encoding="utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "--moe-cache-nopause" in (r.stdout or "") + (r.stderr or "")


def engine_args(slots):
    """The command of icecore-engine's start.cmd (experimental/package/start.cmd:40, MORE.md "The command by hand"),
    with icecore's context: every expert stays in RAM (--n-cpu-moe 99), the card keeps `slots` of each layer and looks
    them up by itself (--moe-cache-nopause), which needs the experts locked in RAM (--load-mode none)."""
    return ["-ngl", "99", "--n-cpu-moe", "99", "--load-mode", "none", "--moe-cache-nopause", str(int(slots)),
            "-c", str(CTX), "-np", "1"]


class Shelf:
    def __init__(self, home):
        self.home = home
        self.lock = threading.Lock()
        self.cfg = None            # {"model", "engine_dir", "slots", "args"} while on
        self.writing = None        # {"prompt", "text", "tokens", "done", "error", "started"}

    def on(self, model_path, folder=None, slots=SLOTS_DEFAULT, args=None):
        folder = engine_dir(self.home, folder)
        slots = int(slots)
        if not SLOTS_MIN <= slots <= SLOTS_MAX:
            raise ShelfError(f"slots per layer must be {SLOTS_MIN} to {SLOTS_MAX}")
        if not os.path.isfile(os.path.join(folder, EXE)):
            raise ShelfError(f"There is no {EXE} in {folder}. Unpack icecore-engine's zip there (its Releases page), "
                             "or type the folder you unpacked it to.")
        if not is_engine(folder):
            raise ShelfError(f"The {EXE} in {folder} is not icecore-engine's: it does not know --moe-cache-nopause. "
                             "The shelf needs icecore-engine, not the official llama.cpp.")
        a = list(args) if args is not None else engine_args(slots)
        logs = os.path.join(self.home, "logs")
        os.makedirs(logs, exist_ok=True)
        st = runner.start(folder, model_path, a, logs)
        with self.lock:
            self.cfg = {"model": os.path.abspath(model_path), "engine_dir": folder, "slots": slots, "args": a}
            self.writing = None
        return self.state() | {"server": st}

    def off(self):
        runner.stop()
        with self.lock:
            self.cfg = None
        return {"on": False}

    def cache(self):
        """The shelf, exactly as the engine reported it (GET /moe-cache), or None if the server can't say."""
        try:
            return runner.call("/moe-cache", timeout=30)
        except Exception as e:
            return {"error": str(e)}

    def state(self):
        srv = runner.status()
        with self.lock:
            cfg, w = self.cfg, dict(self.writing) if self.writing else None
        on = bool(cfg) and srv.get("running") and srv.get("ready")
        out = {"on": bool(on), "config": cfg, "writing": w, "server": srv,
               "engine_dir_default": engine_dir(self.home)}
        if on:
            out["cache"] = self.cache()
        return out

    def write(self, prompt, n_predict=64):
        with self.lock:
            if not self.cfg:
                raise ShelfError("Open the shelf first: it loads the model with icecore-engine.")
            if self.writing and not self.writing["done"]:
                raise ShelfError("It is still writing.")
            n = max(1, min(int(n_predict), WRITE_MAX))
            w = self.writing = {"prompt": str(prompt), "text": "", "tokens": 0, "done": False, "error": None,
                                "started": time.time(), "n_predict": n}

        def go():
            try:
                for ev in runner.stream("/completion", {"prompt": w["prompt"], "n_predict": n, "stream": True}):
                    with self.lock:
                        w["text"] += ev.get("content", "")
                        w["tokens"] += 1 if ev.get("content") or not ev.get("stop") else 0
                    if ev.get("stop"):
                        break
            except Exception as e:  # shown on the page in plain words
                with self.lock:
                    w["error"] = str(e)
            with self.lock:
                w["done"] = True
                w["seconds"] = round(time.time() - w["started"], 2)
        threading.Thread(target=go, daemon=True).start()
        return {"started": True, "n_predict": n}

