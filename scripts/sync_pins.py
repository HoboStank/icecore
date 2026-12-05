"""Copy the pinned downloads from pins.json into the two start scripts.

The start scripts are downloaded on their own (one file each), so they carry the pinned urls and sha256 values
inside them, between the lines "--- pins" and "--- end pins". This tool writes that block from pins.json.

Run: python scripts/sync_pins.py          (rewrite the blocks)
     python scripts/sync_pins.py --check  (exit 1 if a script differs from pins.json; the tests run this)
"""
import json
import os
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SCRIPTS = {"windows": "icecore-windows.bat", "linux": "icecore-linux.sh"}
BEGIN = "--- pins (written by scripts/sync_pins.py from pins.json; do not edit by hand) ---"
END = "--- end pins ---"


def load_pins(path=None):
    with open(path or os.path.join(ROOT, "pins.json"), encoding="utf-8") as fh:
        return json.load(fh)


def pin_values(pins, system):
    """The variables a script needs, as an ordered list of (NAME, value or '')."""
    out = [("PIN_UV_VERSION", pins["uv"]["version"]), ("PIN_LLAMA_BUILD", pins["llama.cpp"]["build"])]

    def asset(prefix, a):
        out.extend([(f"PIN_{prefix}_NAME", a.get("name") or ""), (f"PIN_{prefix}_URL", a.get("url") or ""),
                    (f"PIN_{prefix}_SHA", a.get("sha256") or "")])

    asset("UV", pins["uv"][system])
    for kind in ("cuda", "cudart", "vulkan", "cpu"):
        asset(kind.upper(), pins["llama.cpp"][system][kind])
    asset("APP", pins["icecore"])
    asset("PROBE", pins["icecore-probe"][system])
    return out


def render(pins, system):
    vals = pin_values(pins, system)
    if system == "windows":
        lines = [f"rem {BEGIN}"] + [f'set "{k}={v}"' for k, v in vals] + [f"rem {END}"]
    else:
        lines = [f"# {BEGIN}"] + [f"{k}='{v}'" for k, v in vals] + [f"# {END}"]
    return lines


def apply(text, pins, system):
    nl = "\r\n" if system == "windows" else "\n"
    lines = text.split(nl)
    try:
        b = next(i for i, ln in enumerate(lines) if ln.endswith(BEGIN))
        e = next(i for i, ln in enumerate(lines) if i > b and ln.endswith(END))
    except StopIteration:
        raise SystemExit(f"{SCRIPTS[system]}: pins block markers not found")
    return nl.join(lines[:b] + render(pins, system) + lines[e + 1:])


def main(argv):
    check = "--check" in argv
    pins = load_pins()
    bad = 0
    for system, name in SCRIPTS.items():
        path = os.path.join(ROOT, name)
        with open(path, "rb") as fh:
            text = fh.read().decode("utf-8")
        new = apply(text, pins, system)
        if new == text:
            print(f"{name}: pins up to date")
            continue
        if check:
            bad += 1
            print(f"{name}: pins DIFFER from pins.json (run python scripts/sync_pins.py)")
        else:
            with open(path, "wb") as fh:
                fh.write(new.encode("utf-8"))
            print(f"{name}: pins written")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
