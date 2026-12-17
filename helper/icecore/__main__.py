"""Start the icecore helper: python -m icecore [--home DIR] [--port N] [--no-browser]

Serves the pages and a JSON API on 127.0.0.1 only (never on the network), then opens the browser.
"""
import argparse
import os
import signal
import sys
import webbrowser

from . import __version__


def default_home():
    if os.environ.get("ICECORE_HOME"):
        return os.environ["ICECORE_HOME"]
    if sys.platform == "win32":
        return os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "icecore")
    return os.path.join(os.path.expanduser("~"), ".local", "share", "icecore")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="icecore", description="icecore helper (serves on 127.0.0.1 only)")
    ap.add_argument("--home", default=default_home(), help="icecore's own folder (default: %(default)s)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("ICECORE_PORT", "8710")))
    ap.add_argument("--no-browser", action="store_true", help="don't open the browser")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    from .server import serve
    httpd = serve(home=a.home, port=a.port)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"icecore {__version__} is running at {url}  (close this window to stop it)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))   # a clean exit, so a loaded model stops too
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
