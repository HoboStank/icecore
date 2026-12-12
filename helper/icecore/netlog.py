"""The helper's own connection log: every outgoing connection this process makes, with time, address and why.

icecore never goes online except for downloads the user clicks for, and it sends no telemetry. This log is how
that promise is checked (M7-2): `install()` wraps the socket layer, so no code path can connect without a line.
The log lives in <home>/logs/connections.log (one JSON object per line) and is shown on the Start page.
"""
import json
import os
import socket
import threading
import time
import traceback

_LOCK = threading.Lock()
_PATH = None
_ORIG_CONNECT = socket.socket.connect
_ORIG_CONNECT_EX = socket.socket.connect_ex
_ORIG_GETADDRINFO = socket.getaddrinfo
_RECENT = []


_OWN = os.path.dirname(os.path.abspath(__file__))


def _where(fr):
    return f"{fr.filename.replace(chr(92), '/').rsplit('/', 1)[-1]}:{fr.lineno} {fr.name}"


def _caller(stack=None):
    """The line of icecore's own code that asked for the connection (not urllib's or http.client's, which say nothing)."""
    frames = [fr for fr in reversed(stack if stack is not None else traceback.extract_stack()[:-3])
              if "netlog.py" not in fr.filename and "socket.py" not in fr.filename]
    for fr in frames:
        if os.path.abspath(fr.filename).startswith(_OWN + os.sep):
            return _where(fr)
    return _where(frames[0]) if frames else "?"


def record(host, port, why=None):
    local = str(host) in ("127.0.0.1", "localhost", "::1")
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "host": str(host), "port": port, "local": local,
             "why": why or _caller()}
    with _LOCK:
        _RECENT.append(entry)
        del _RECENT[:-200]
        if _PATH:
            with open(_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
    return entry


def _addr(address):
    if isinstance(address, tuple) and len(address) >= 2:
        return address[0], address[1]
    return str(address), None


def _connect(self, address):
    record(*_addr(address))
    return _ORIG_CONNECT(self, address)


def _connect_ex(self, address):
    record(*_addr(address))
    return _ORIG_CONNECT_EX(self, address)


def _getaddrinfo(host, *a, **k):
    # a name lookup already tells the network where you're going, so lookups of other computers' names are logged too
    if host not in (None, "", "127.0.0.1", "localhost", "::1"):
        record(host, a[0] if a else k.get("port"), why="name lookup: " + _caller())
    return _ORIG_GETADDRINFO(host, *a, **k)


def install(path):
    """Start logging every outgoing connection of this process to `path`."""
    global _PATH
    _PATH = path
    socket.socket.connect = _connect
    socket.socket.connect_ex = _connect_ex
    socket.getaddrinfo = _getaddrinfo


def summary():
    with _LOCK:
        items = list(_RECENT)
    outside = [e for e in items if not e["local"]]
    return {"count": len(items), "outside_this_pc": len(outside), "recent": items[-30:], "log": _PATH}
