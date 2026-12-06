"""The helper's HTTP server: the pages plus a small JSON API. Binds to 127.0.0.1 only."""
import json
import sys
import socket
import os
import platform
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__

PKG = os.path.dirname(os.path.abspath(__file__))


def find_pages():
    """web/dist/index.html: next to the package in a checkout, or packaged inside it."""
    for cand in (os.path.join(PKG, "web", "index.html"),
                 os.path.join(PKG, "..", "..", "web", "dist", "index.html")):
        if os.path.isfile(cand):
            return os.path.normpath(cand)
    return None


class App:
    def __init__(self, home):
        self.home = os.path.abspath(home)
        for sub in ("logs", "data"):
            os.makedirs(os.path.join(self.home, sub), exist_ok=True)
        self.lock = threading.Lock()
        self.routes = {"GET": {}, "POST": {}}
        self.route("GET", "/api/health", lambda q, b: {"ok": True, "version": __version__,
                                                        "python": platform.python_version(), "home": self.home})

    def route(self, method, path, fn):
        self.routes[method][path] = fn


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "icecore/" + __version__

        def log_message(self, fmt, *args):  # quiet console; errors still go to the helper log
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _dispatch(self, method):
            # only this PC's own address: a web page that points its own name at 127.0.0.1 (DNS rebinding) is refused
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            if host not in ("127.0.0.1", "localhost"):
                return self._send(403, {"error": "this helper only answers at 127.0.0.1"})
            u = urlparse(self.path)
            if method == "GET" and u.path in ("/", "/index.html"):
                pages = find_pages()
                if not pages:
                    return self._send(500, b"pages not built: run python tools/build.py", "text/plain")
                with open(pages, "rb") as fh:
                    return self._send(200, fh.read(), "text/html; charset=utf-8")
            fn = app.routes[method].get(u.path)
            if not fn:
                return self._send(404, {"error": "not found", "path": u.path})
            body = None
            if method == "POST":
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
            try:
                out = fn({k: v[0] for k, v in parse_qs(u.query).items()}, body)
            except Exception as e:  # report, don't crash the helper
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            if isinstance(out, tuple):
                return self._send(*out)
            return self._send(200, out)

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            # pages only: refuse cross-site posts (a web page elsewhere can't drive the helper)
            origin = self.headers.get("Origin")
            if origin and not origin.startswith(("http://127.0.0.1:", "http://localhost:")):
                return self._send(403, {"error": "cross-site request refused"})
            self._dispatch("POST")

    return Handler


class _Server(ThreadingHTTPServer):
    # Python's HTTP server sets SO_REUSEADDR; on Windows that lets a second program bind a port already in use, so
    # "use the next free port" would never happen. There, ask for the port exclusively instead.
    allow_reuse_address = sys.platform != "win32"

    def server_bind(self):
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def serve(home, port=8710):
    app = App(home)
    import importlib.util
    if importlib.util.find_spec(__package__ + ".api"):  # the full API (added as the milestones land)
        from . import api
        api.register(app)
    httpd, last = None, None
    for p in range(port, port + 11):  # the next free port if this one is taken
        try:
            httpd = _Server(("127.0.0.1", p), make_handler(app))
            break
        except OSError as e:
            last = e
    if httpd is None:
        raise SystemExit(f"no free port between {port} and {port + 10}: {last}")
    httpd.daemon_threads = True
    httpd.app = app
    return httpd
