"""The helper's HTTP server: the pages plus a small JSON API. Binds to 127.0.0.1 only."""
import itertools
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
        self.streams = {}
        self.route("GET", "/api/health", lambda q, b: {"ok": True, "version": __version__,
                                                        "python": platform.python_version(), "home": self.home})

    def route(self, method, path, fn):
        self.routes[method][path] = fn

    def stream(self, path, fn):
        """A GET that streams server-sent events. fn(query, headers) returns an iterator of (id, dict) or None
        (None: nothing new yet, a keep-alive is sent), or raises KeyError (404) before anything is sent."""
        self.streams[path] = fn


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

        def _drain(self):
            # read (and drop) a refused request's body first: closing with it unread makes Windows reset the
            # connection, and the caller sees "aborted" instead of the 403 answer
            try:
                n = min(int(self.headers.get("Content-Length") or 0), 1 << 20)
            except ValueError:
                n = 0
            if n > 0:
                self.rfile.read(n)

        def _dispatch(self, method):
            # only this PC's own address: a web page that points its own name at 127.0.0.1 (DNS rebinding) is refused
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            if host not in ("127.0.0.1", "localhost"):
                self._drain()
                return self._send(403, {"error": "this helper only answers at 127.0.0.1"})
            u = urlparse(self.path)
            if method == "GET" and u.path in ("/", "/index.html"):
                pages = find_pages()
                if not pages:
                    return self._send(500, b"pages not built: run python tools/build.py", "text/plain")
                with open(pages, "rb") as fh:
                    return self._send(200, fh.read(), "text/html; charset=utf-8")
            if method == "GET" and u.path in app.streams:
                return self._stream(app.streams[u.path], {k: v[0] for k, v in parse_qs(u.query).items()})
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

        def _stream(self, fn, query):
            # Server-sent events: each item goes out the moment it exists. The browser's EventSource reconnects by
            # itself with Last-Event-ID, so a dropped connection carries on where it stopped.
            end = object()
            try:
                it = iter(fn(query, self.headers))
                first = next(it, end)   # a generator only runs (and raises) when asked for its first item
            except KeyError as e:
                return self._send(404, {"error": str(e).strip("'\"")})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for item in itertools.chain(() if first is end else (first,), it):
                    if item is None:
                        self.wfile.write(b": still here\n\n")
                    else:
                        eid, ev = item
                        self.wfile.write(b"id: %d\ndata: " % eid + json.dumps(ev, ensure_ascii=False).encode("utf-8")
                                         + b"\n\n")
                    self.wfile.flush()
                self.wfile.write(b"event: end\ndata: {}\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass   # the page went away
            except Exception as e:  # report on the stream, don't crash the helper
                try:
                    self.wfile.write(b"event: failed\ndata: " + json.dumps({"error": f"{type(e).__name__}: {e}"}).encode()
                                     + b"\n\n")
                except OSError:
                    pass
            finally:
                close = getattr(it, "close", None)
                if close:
                    close()

        def do_GET(self):
            self._dispatch("GET")

        def do_POST(self):
            # the helper's own pages only: refuse posts from any other page, also one that another program on this PC
            # serves. The port is the one the helper really got (serve() takes the next free one if it has to).
            origin = self.headers.get("Origin")
            port = self.server.server_address[1]
            if origin and origin not in (f"http://127.0.0.1:{port}", f"http://localhost:{port}"):
                self._drain()
                return self._send(403, {"error": "cross-site request refused"})
            self._dispatch("POST")

    return Handler


class _Server(ThreadingHTTPServer):
    # Python's HTTP server sets SO_REUSEADDR; on Windows that lets a second program bind a port already in use, so
    # "use the next free port" would never happen. There, ask for the port exclusively instead.
    allow_reuse_address = sys.platform != "win32"
    # Connections that may wait until the helper takes them. Python's own number is 5: a page that asks more at the same
    # moment then waits half a second for another try, or gets no answer at all.
    request_queue_size = 128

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
