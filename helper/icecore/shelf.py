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
One server at a time (runner.py), so switching Live on closes the shelf and the other way round (card, switch()).
The shelf holds a whole model in RAM, so it closes by itself IDLE_CLOSE seconds after the room was last looked at.
"""
import glob
import json
import mmap
import os
import subprocess
import sys
import threading
import time
import urllib.error

from . import runner

SLOTS_DEFAULT = 64          # experts of each layer on the card: what start.cmd picks for a 12 GB card
SLOTS_MIN, SLOTS_MAX = 1, 512
CTX = 4096
WRITE_MAX = 512
IDLE_CLOSE = 600            # a browser asks a hidden tab's questions only once a minute, so this is well above that
EXE = runner.EXE
SCHEMA = b"moe_cache_state/"   # the name of the shelf's JSON, in every build that can hand it out


class ShelfError(RuntimeError):
    """Shown on the page in plain words."""


def engine_args(slots):
    """The command of icecore-engine's start.cmd (experimental/package/start.cmd:40, MORE.md "The command by hand"),
    with icecore's context: every expert stays in RAM (--n-cpu-moe 99), the card keeps `slots` of each layer and looks
    them up by itself (--moe-cache-nopause), which needs the experts locked in RAM (--load-mode none)."""
    return ["-ngl", "99", "--n-cpu-moe", "99", "--load-mode", "none", "--moe-cache-nopause", str(int(slots)),
            "-c", str(CTX), "-np", "1"]


def engine_dir(home, given=None):
    """The folder of icecore-engine's llama-server: the page's choice, else ICECORE_ENGINE_DIR, else <home>/engine."""
    given = str(given or "").strip().strip('"')     # Windows copies a path with quotes around it
    folder = os.path.expanduser(given or os.environ.get("ICECORE_ENGINE_DIR") or os.path.join(home, "engine"))
    # the program in this folder is started, so it has to be one on this PC, named in full
    if folder.startswith(("\\\\", "//")):
        raise ShelfError("The engine's folder has to be on this PC, not on the network.")
    if not os.path.isabs(folder):
        raise ShelfError(f"Type the engine's folder in full, from the drive on: {folder} is only a part of one.")
    return os.path.abspath(folder)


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


def hands_out_shelf(folder):
    """True if this build can hand out its shelf: the name of the JSON is in its llama library or program. Looked up in
    the files, because the server itself can only say so after it has loaded the whole model."""
    for path in glob.glob(os.path.join(glob.escape(folder), "*llama*")):
        try:
            with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as m:
                if m.find(SCHEMA) >= 0:
                    return True
        except (OSError, ValueError):   # a folder, or an empty file
            continue
    return False


NO_SHELF = ("The icecore-engine in {} can't hand out its shelf: it has no GET /moe-cache. Versions 0.1.0 to 0.1.2 don't "
            "have it. It needs a newer build (github.com/HoboStank/icecore-engine).")


class Shelf:
    def __init__(self, home):
        self.home = home
        self.lock = threading.Lock()
        self.card = threading.Lock()   # held while a model loads: Live and the shelf never load at the same time
        self.cfg = None            # {"model", "engine_dir", "slots", "args"} while on
        self.writing = None        # {"prompt", "text", "tokens", "done", "error", "started"}
        self.opening = False
        self.offs = 0              # how often off() was called: on() sees that it was told to stop
        self.seen = 0.0            # when the room last asked (time.monotonic)
        self.note = None           # why the shelf is closed, if nobody closed it

    def on(self, model_path, folder=None, slots=SLOTS_DEFAULT, args=None):
        folder = engine_dir(self.home, folder)
        slots = int(slots)
        if not SLOTS_MIN <= slots <= SLOTS_MAX:
            raise ShelfError(f"slots per layer must be {SLOTS_MIN} to {SLOTS_MAX}")
        if not os.path.isfile(os.path.join(folder, EXE)):
            raise ShelfError(f"There is no {EXE} in {folder}. Put icecore-engine there, or type the folder it is in.")
        with self.lock:
            offs, self.opening, self.note = self.offs, True, None
        try:
            if not is_engine(folder):
                raise ShelfError(f"The {EXE} in {folder} is not icecore-engine's: it does not know --moe-cache-nopause. "
                                 "The shelf needs icecore-engine, not the official llama.cpp.")
            if not hands_out_shelf(folder):
                raise ShelfError(NO_SHELF.format(folder))
            a = list(args) if args is not None else engine_args(slots)
            logs = os.path.join(self.home, "logs")
            os.makedirs(logs, exist_ok=True)
            self._still_wanted(offs)
            try:
                st = runner.start(folder, model_path, a, logs)
            except RuntimeError as e:
                self._still_wanted(offs)
                raise ShelfError(str(e)) from None
            self._still_wanted(offs)
            first = self.cache()
            if "error" in first:
                runner.stop()
                raise ShelfError(NO_SHELF.format(folder) if first.get("code") == 404 else
                                 "The engine loaded this model, but has no shelf for it: " + first["error"])
            with self.lock:
                self.cfg = {"model": os.path.abspath(model_path), "engine_dir": folder, "slots": slots, "args": a}
                self.writing = None
                self.seen = time.monotonic()
        finally:
            self.opening = False
        threading.Thread(target=self._close_when_left, args=(offs,), daemon=True).start()
        return self.state() | {"server": st}

    def _still_wanted(self, offs):
        if self.offs != offs:
            runner.stop()
            raise ShelfError("The shelf was closed while the model was loading.")

    def off(self):
        with self.lock:
            self.offs += 1
            self.cfg = None
        runner.stop()
        return {"on": False}

    def switch(self, start_live):
        """Close the shelf, then start Live, with nothing able to open the shelf again in between."""
        self.off()                 # also stops a shelf that is still loading, so the lock comes free
        with self.card:
            self.off()
            return start_live()

    def _close_when_left(self, offs):
        while True:
            time.sleep(min(5.0, IDLE_CLOSE / 4))
            with self.lock:
                if self.offs != offs or self.cfg is None:
                    return
                busy = self.writing and not self.writing["done"]
                left = not busy and time.monotonic() - self.seen > IDLE_CLOSE
                if left:
                    self.note = f"The shelf closed by itself: nobody looked at this room for {IDLE_CLOSE // 60} minutes."
            if left:
                self.off()
                return

    def cache(self):
        """The shelf, exactly as the engine reported it (GET /moe-cache), or {"error"} in the engine's own words."""
        try:
            return runner.call("/moe-cache", timeout=30)
        except urllib.error.HTTPError as e:
            try:
                said = json.loads(e.read().decode("utf-8", "replace"))["error"]["message"]
            except (ValueError, KeyError, TypeError, OSError):
                said = str(e)
            return {"error": said, "code": e.code}
        except Exception as e:
            return {"error": str(e)}

    def state(self):
        srv = runner.status()
        with self.lock:
            self.seen = time.monotonic()
            cfg, w, note = self.cfg, dict(self.writing) if self.writing else None, self.note
        on = bool(cfg) and srv.get("running") and srv.get("ready")
        if cfg and not srv.get("running"):
            note = "The engine stopped by itself. Its last lines: " + " | ".join(srv.get("log_tail") or ["(none)"])
        try:
            default = engine_dir(self.home)
        except ShelfError as e:    # ICECORE_ENGINE_DIR names a folder that can't be used
            default, note = "", note or str(e)
        out = {"on": bool(on), "opening": self.opening, "config": cfg, "writing": w, "server": srv, "note": note,
               "engine_dir_default": default, "idle_close": IDLE_CLOSE}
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
            w = self.writing = {"prompt": str(prompt), "text": "", "tokens": None, "done": False, "error": None,
                                "started": time.time(), "n_predict": n}

        def go():
            try:
                for ev in runner.stream("/completion", {"prompt": w["prompt"], "n_predict": n, "stream": True}):
                    with self.lock:
                        w["text"] += ev.get("content", "")
                        if ev.get("stop"):
                            w["tokens"] = ev.get("tokens_predicted")   # the engine's own count
                    if ev.get("stop"):
                        break
            except Exception as e:  # shown on the page in plain words
                with self.lock:
                    w["error"] = str(e)
            with self.lock:
                w["seconds"] = round(time.time() - w["started"], 2)
                w["done"] = True
        threading.Thread(target=go, daemon=True).start()
        return {"started": True, "n_predict": n}
