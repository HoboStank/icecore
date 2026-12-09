"""The helper answers only at this PC's own address, and refuses posts from other web sites."""
import http.client
import json
import socket
import threading

from icecore.server import serve


def _req(port, method, path, headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=b"{}" if method == "POST" else None, headers=headers)
    r = c.getresponse()
    return r.status, json.loads(r.read() or b"{}")


def test_host_and_origin_guards(tmp_path):
    httpd = serve(str(tmp_path), port=18700)
    httpd.app.route("GET", "/api/ping", lambda q, b: {"ok": True})
    httpd.app.route("POST", "/api/ping", lambda q, b: {"ok": True})
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        assert _req(port, "GET", "/api/ping", {"Host": f"127.0.0.1:{port}"}) == (200, {"ok": True})
        assert _req(port, "GET", "/api/ping", {"Host": f"localhost:{port}"})[0] == 200
        # DNS rebinding: a page at another name that resolves to 127.0.0.1
        assert _req(port, "GET", "/api/ping", {"Host": f"evil.example:{port}"})[0] == 403
        # a post from another web site
        assert _req(port, "POST", "/api/ping", {"Host": f"127.0.0.1:{port}", "Origin": "https://evil.example",
                                                 "Content-Type": "application/json"})[0] == 403
        assert _req(port, "POST", "/api/ping", {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}",
                                                 "Content-Type": "application/json"})[0] == 200
    finally:
        httpd.shutdown()


def test_posts_only_from_the_helpers_own_port(tmp_path):
    """A page served by another program on this PC (another port) can't drive the helper, also when the helper had to
    move to the next free port: then the port it was asked for is another program's."""
    first = serve(str(tmp_path / "a"), port=18740)
    httpd = serve(str(tmp_path / "b"), port=18740)
    httpd.app.route("POST", "/api/ping", lambda q, b: {"ok": True})
    asked, port = first.server_address[1], httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def post(origin):
        h = {"Host": f"127.0.0.1:{port}", "Content-Type": "application/json"}
        return _req(port, "POST", "/api/ping", dict(h, Origin=origin) if origin else h)[0]
    try:
        assert port != asked
        got = {o: post(o) for name in ("127.0.0.1", "localhost")
               for o in (f"http://{name}:{port}", f"http://{name}:{asked}", f"http://{name}:3000", f"http://{name}:{port}0",
                         f"http://{name}", f"https://{name}:{port}")}
        assert got == {o: 200 if o in (f"http://127.0.0.1:{port}", f"http://localhost:{port}") else 403 for o in got}
        assert post("null") == 403      # a sandboxed frame or a file opened from disk
        assert post(None) == 200        # not a web page (a script, curl): as before
    finally:
        httpd.shutdown()
        httpd.server_close()
        first.server_close()


def test_second_helper_takes_the_next_port(tmp_path):
    a = serve(str(tmp_path), port=18720)
    b = serve(str(tmp_path), port=18720)
    try:
        assert a.server_address[1] == 18720
        assert b.server_address[1] == 18721
    finally:
        a.server_close()
        b.server_close()


def test_many_connections_may_wait(tmp_path):
    """40 connections while the helper is too busy to take any: all of them wait their turn and get an answer, also a
    refused one. With Python's own queue of 5 the rest are turned away."""
    httpd = serve(str(tmp_path), port=18760)        # it listens, but nobody takes connections yet
    httpd.app.route("GET", "/api/ping", lambda q, b: {"ok": True})
    port, waiting = httpd.server_address[1], []
    host = f"Host: 127.0.0.1:{port}\r\n"
    try:
        for _ in range(40):
            try:
                waiting.append(socket.create_connection(("127.0.0.1", port), timeout=2))
            except OSError:
                break
        assert len(waiting) == 40, f"only {len(waiting)} connections may wait"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        for i, s in enumerate(waiting):
            s.settimeout(10)
            s.sendall((f"GET /api/ping HTTP/1.1\r\n{host}\r\n" if i % 2 else
                       f"POST /api/ping HTTP/1.1\r\n{host}Origin: https://evil.example\r\nContent-Length: 2\r\n\r\n{{}}").encode())
        assert [s.makefile("rb").readline().split()[1] for s in waiting] == [b"403", b"200"] * 20
        httpd.shutdown()
    finally:
        for s in waiting:
            s.close()
        httpd.server_close()
