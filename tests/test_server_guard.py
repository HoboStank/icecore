"""The helper answers only at this PC's own address, and refuses posts from other web sites."""
import http.client
import json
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


def test_second_helper_takes_the_next_port(tmp_path):
    a = serve(str(tmp_path), port=18720)
    b = serve(str(tmp_path), port=18720)
    try:
        assert a.server_address[1] == 18720
        assert b.server_address[1] == 18721
    finally:
        a.server_close()
        b.server_close()
