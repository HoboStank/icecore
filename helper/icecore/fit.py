"""What fits on this machine, from llama.cpp's own fit calculator (`llama-fit-params`), never from a guess.

`fit(llama_dir, model_path)` runs the calculator from the pinned llama.cpp build and returns the settings it chose
(the exact command-line arguments it prints), its memory breakdown per device, and its notes.
`fit_now(...)` is the same for a model that is loaded right after: it also counts what other programs hold on the card.
"""
import os
import re
import subprocess
import sys

EXE = "llama-fit-params" + (".exe" if sys.platform == "win32" else "")

_BREAK = re.compile(r"common_memory_breakdown_print: \|\s+-\s+(?P<dev>.+?)\s+\|\s+(?P<rest>.+)\|")
_NUMS = re.compile(r"-?\d+")
_DEVICE = re.compile(r"^(?P<name>\S+) .*\((?P<bus>[0-9a-f]+:[0-9a-f]+:[0-9a-f]+\.[0-9a-f]+)\) - (?P<free>\d+) MiB free", re.I)

MARGIN = 1024        # MiB of each card that llama.cpp's calculator leaves free (its own default for -fitt)
DESKTOP = 512        # the part of that margin that is for what the desktop holds: up to here nothing changes


def split_args(line):
    """The calculator's line as a list of arguments. It puts quote marks around an -ot plan, for a shell to take off;
    nothing here is a shell, so they come off here. A backslash is an ordinary character (the plan's patterns have them)."""
    out, cur, quoted, started = [], "", False, False
    for ch in line:
        if ch == '"':
            quoted, started = not quoted, True
        elif ch.isspace() and not quoted:
            if started:
                out.append(cur)
            cur, started = "", False
        else:
            cur, started = cur + ch, True
    return out + [cur] if started else out


def _parse_breakdown(lines):
    """Rows of llama.cpp's memory breakdown table: device, total, free, self (model + context + compute)."""
    out = []
    for ln in lines:
        m = _BREAK.search(ln)
        if not m:
            continue
        dev, rest = m.group("dev").strip(), m.group("rest")
        nums = [int(x) for x in _NUMS.findall(rest)]
        row = {"device": dev, "raw": rest.strip()}
        if "=" in rest and rest.strip().startswith(tuple("0123456789")) and len(nums) >= 7:
            row.update(total_mib=nums[0], free_mib=nums[1], self_mib=nums[2], model_mib=nums[3], context_mib=nums[4],
                       compute_mib=nums[5], unaccounted_mib=nums[6])
        elif len(nums) >= 4:   # host row: self = model + context + compute
            row.update(self_mib=nums[0], model_mib=nums[1], context_mib=nums[2], compute_mib=nums[3])
        out.append(row)
    return out


def fit(llama_dir, model_path, extra_args=(), timeout=600):
    exe = os.path.join(llama_dir, EXE)
    if not os.path.isfile(exe):
        return {"ok": False, "why": f"llama.cpp's fit calculator is not installed ({EXE} missing)"}
    model_path = os.path.abspath(model_path)   # the tools run inside the llama.cpp folder
    cmd = [exe, "-m", model_path, "-v", *extra_args]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                       cwd=llama_dir)
    err = p.stderr.splitlines()
    out = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    args = out[-1] if out else ""
    notes = [ln.split(": ", 2)[-1] for ln in err if "common_params_fit_impl" in ln or "common_fit_params" in ln]
    devices = [ln.split("using device ", 1)[1] for ln in err if "using device " in ln]
    return {"ok": p.returncode == 0 and bool(args), "args": args, "argv": split_args(args), "breakdown": _parse_breakdown(err),
            "notes": notes, "devices": devices, "returncode": p.returncode, "command": " ".join([EXE, "-m", "<model>", *extra_args]),
            "tail": err[-6:] if p.returncode else []}


def _margins(f):
    """What the calculator should leave free per card (MiB) so that the model fits beside other programs, or None: its answer is fine.

    On Windows, CUDA and Vulkan tell a program what it may ask for, not what is empty: with 20 GB in use by another program (or by
    Live) the calculator still sees the whole card. NVIDIA's driver does know. Other cards, or no bus id: None, as before."""
    from . import machine
    cards = []
    for m in map(_DEVICE.match, f.get("devices") or []):      # the same cards again for every plan it tries
        if not m or any(m["name"] == c["name"] for c in cards):
            break
        cards.append(m)
    if not cards:
        return None
    try:
        free = {n["bus"]: n["free_mib"] for n in machine.read_nvml() if n["bus"] and "free_mib" in n}
    except OSError:
        return None
    asked = [int(x) for x in os.environ.get("LLAMA_ARG_FIT_TARGET", str(MARGIN)).split(",")]
    asked = asked * len(cards) if len(asked) == 1 else asked + [MARGIN] * (len(cards) - len(asked))
    hidden = [max(0, int(c["free"]) - free.get(machine.bus_key(c["bus"]), int(c["free"])) - DESKTOP) for c in cards]
    if not any(hidden):
        return None
    want = [a + h for a, h in zip(asked, hidden)]
    whole = [r for r in f["breakdown"] if "free_mib" in r][:len(cards)]      # its first table: the whole model on the cards
    if len(whole) == len(cards) and all(r["self_mib"] <= r["free_mib"] - w for r, w in zip(whole, want)):
        return None          # it fits beside the others anyway
    return want


def fit_now(llama_dir, model_path, extra_args=()):
    """fit() for a model that is loaded right after this, beside whatever else is on the card now."""
    f = fit(llama_dir, model_path, extra_args)
    want = _margins(f) if f["ok"] else None
    return fit(llama_dir, model_path, (*extra_args, "-fitt", ",".join(map(str, want)))) if want else f
