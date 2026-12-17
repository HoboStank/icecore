"""Runs llama.cpp's own `llama-server` for chat and the Live page, on 127.0.0.1 only.

One server at a time. Speeds come from the server's own per-reply timings; nothing here estimates anything.
"""
import atexit
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request

from . import probe, winrt

EXE = "llama-server" + (".exe" if sys.platform == "win32" else "")
FIRST_PORT = 18200          # icecore's servers use 18200-18299; never a port another program owns
_lock = threading.Lock()
_srv = None                 # the running server: dict(proc, port, model, args, log, started)


def _free_port():
    for p in range(FIRST_PORT, FIRST_PORT + 100):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("no free port for llama-server between 18200 and 18299")


def status():
    with _lock:
        s = _srv
    if not s:
        return {"running": False}
    alive = s["proc"].poll() is None
    return {"running": alive, "port": s["port"], "model": s["model"], "args": s["args"], "started": s["started"],
            "ready": s.get("ready", False), "exit_code": None if alive else s["proc"].returncode,
            "log_tail": tail(s["log"], 8) if not alive or not s.get("ready") else []}


def tail(path, n):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read().splitlines()[-n:]
    except OSError:
        return []


def start(llama_dir, model_path, args, log_dir, wait=600):
    """Start llama-server with `args` (a list, e.g. from the fit calculator). Returns status once it answers."""
    stop()
    exe = os.path.join(llama_dir, EXE)
    if not os.path.isfile(exe):
        raise RuntimeError(f"{EXE} is not installed in the llama.cpp folder")
    winrt.check(llama_dir)
    port = _free_port()
    log = os.path.join(log_dir, "llama-server.log")
    model_path = os.path.abspath(model_path)   # the tools run inside the llama.cpp folder
    cmd = [exe, "-m", model_path, "--host", "127.0.0.1", "--port", str(port), "--metrics", *args, *probe.load_mode_args()]
    fh = open(log, "w", encoding="utf-8", errors="replace")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    # llama-server lets any web page in the browser call it (CORS is open), so every start gets its own random key,
    # passed in the environment (not on the command line) and known only to this helper.
    key = secrets.token_hex(24)
    env = dict(os.environ, LLAMA_API_KEY=key)
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=llama_dir, creationflags=flags, env=env)
    _tie(proc)
    global _srv
    with _lock:
        _srv = {"proc": proc, "port": port, "model": model_path, "args": list(args), "log": log,
                "started": time.strftime("%Y-%m-%d %H:%M:%S"), "cmd": cmd, "key": key}
    t0 = time.time()
    while time.time() - t0 < wait:
        if proc.poll() is not None:
            raise RuntimeError(winrt.explain(proc.returncode, llama_dir) or
                               "llama-server stopped while loading: " + " | ".join(tail(log, 6)))
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    _srv["ready"] = True
                    _srv["load_seconds"] = round(time.time() - t0, 1)
                    return status()
        except Exception:
            pass
        time.sleep(0.5)
    stop()
    raise RuntimeError(f"llama-server did not answer within {wait} s")


def stop():
    global _srv
    with _lock:
        s, _srv = _srv, None
    if s and s["proc"].poll() is None:
        s["proc"].terminate()
        try:
            s["proc"].wait(15)
        except subprocess.TimeoutExpired:
            s["proc"].kill()
            s["proc"].wait(15)   # its memory is free only once it is gone
    return {"running": False}


atexit.register(stop)


def stream(path, body, timeout=600):
    """Forward one streaming request to the running llama-server: yields each server-sent event's JSON."""
    with _lock:
        s = _srv
    if not s or not s.get("ready"):
        raise RuntimeError("no model is loaded")
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{s['port']}{path}", data=data,
                                 headers={"Authorization": "Bearer " + s["key"], "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                yield json.loads(line[5:].strip())


def call(path, body=None, timeout=600):
    """Forward one request to the running llama-server (127.0.0.1)."""
    with _lock:
        s = _srv
    if not s or not s.get("ready"):
        raise RuntimeError("no model is loaded: load one on the Live page first")
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{s['port']}{path}", data=data,
                                 headers={"Authorization": "Bearer " + s["key"], **({"Content-Type": "application/json"} if data else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8")
    return json.loads(raw) if raw.strip().startswith(("{", "[")) else raw


_job = None                 # Windows: the job that holds the servers; it ends with the helper


def _tie(proc):
    """Windows: the server stops when the helper does, however that ends. Closing the helper's window ends Python without
    its exit handlers, and llama-server has no window of its own, so it would keep the model in memory. A job with
    "kill on close" is closed by Windows itself when the helper's process is gone."""
    global _job
    if sys.platform != "win32":
        return False        # a closed terminal reaches the server too, and __main__ turns a stop signal into a clean exit
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    if _job is None:
        job, info = k.CreateJobObjectW(None, None), Extended()
        info.Basic.LimitFlags = 0x2000                      # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not job or not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):   # 9: extended limits
            return False
        _job = job
    return bool(k.AssignProcessToJobObject(_job, int(proc._handle)))
