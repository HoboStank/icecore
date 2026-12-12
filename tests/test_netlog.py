"""The connection log says which line of icecore asked for a connection, not which line of Python's http library."""
import os
import traceback

from icecore import netlog

OWN = os.path.dirname(os.path.abspath(netlog.__file__))


def _fr(path, line, name):
    return traceback.FrameSummary(path, line, name)


def test_caller_names_icecore_code_not_http_client():
    stack = [
        _fr(os.path.join(OWN, "replay.py"), 139, "_download_replay_file"),
        _fr(os.path.join(os.path.dirname(os.__file__), "urllib", "request.py"), 1344, "do_open"),
        _fr(os.path.join(os.path.dirname(os.__file__), "http", "client.py"), 1003, "connect"),
        _fr(os.path.join(os.path.dirname(os.__file__), "socket.py"), 840, "create_connection"),
    ]
    assert netlog._caller(stack) == "replay.py:139 _download_replay_file"


def test_caller_falls_back_to_innermost_outside_frame():
    stack = [_fr("/elsewhere/tool.py", 5, "main"), _fr("/elsewhere/lib.py", 9, "go")]
    assert netlog._caller(stack) == "lib.py:9 go"
    assert netlog._caller([]) == "?"
