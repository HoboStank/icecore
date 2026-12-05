"""M2-4 check: for each model, ask llama.cpp's fit calculator for settings, load the model with exactly those settings
in llama-server, get one reply, unload. Waits while another llama-server or icecore-probe is using the card.

    python tools/check_fit_load.py OUT_DIR MODEL.gguf [MODEL.gguf ...]

Writes OUT_DIR/fit-load.json and prints one line per model. Load times and speeds are reported, never pass marks.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "helper"))
from icecore import fit, runner  # noqa: E402

LLAMA = os.environ.get("ICECORE_LLAMA_DIR") or os.path.join(HERE, "..", "local", "llama", "cuda")
OTHERS = ("llama-server", "icecore-probe", "llama-cli", "llama-mtmd")


def others_running():
    if sys.platform != "win32":
        return []
    out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout
    return [ln.split(",")[0].strip('"') for ln in out.splitlines() if any(o in ln.lower() for o in OTHERS)]


def card_used_mib():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        return int(r.stdout.split()[0])
    except Exception:
        return None


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out_dir, models = sys.argv[1], sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for m in map(os.path.abspath, models):
        t0 = time.time()
        while others_running() and time.time() - t0 < 1800:
            print(f"  waiting: {others_running()} on the card", flush=True)
            time.sleep(20)
        rec = {"model": os.path.basename(m), "card_used_before_mib": card_used_mib(),
               "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        f = fit.fit(LLAMA, m)
        rec["fit_ok"] = f.get("ok")
        rec["fit_args"] = f.get("args")
        rec["fit_breakdown"] = f.get("breakdown")
        if not f.get("ok"):
            rec["error"] = "fit: " + str(f.get("why") or f.get("notes", [])[-3:])
            results.append(rec)
            print(f"FAIL {rec['model']}: {rec['error']}", flush=True)
            continue
        try:
            st = runner.start(LLAMA, m, f["argv"], out_dir)
            rec["loaded_with"] = st["args"]
            rec["load_seconds"] = runner._srv.get("load_seconds")
            rec["card_used_loaded_mib"] = card_used_mib()
            r = runner.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hello in five words."}],
                                                     "max_tokens": 200, "temperature": 0})
            msg = r["choices"][0]["message"]
            rec["reply"] = msg.get("content")
            rec["thinking"] = msg.get("reasoning_content")   # thinking models write here first
            rec["timings"] = r.get("timings")
            rec["ok"] = bool((rec["reply"] or rec["thinking"]) and st["args"] == f["argv"])
        except Exception as e:
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"
        finally:
            runner.stop()
            try:
                os.replace(os.path.join(out_dir, "llama-server.log"),
                           os.path.join(out_dir, "llama-server-" + os.path.basename(m) + ".log"))
            except OSError:
                pass
        results.append(rec)
        sp = (rec.get("timings") or {}).get("predicted_per_second")
        print(f"{'PASS' if rec['ok'] else 'FAIL'} {rec['model']}: fit `{rec['fit_args']}` -> loaded in "
              f"{rec.get('load_seconds')} s, reply {(rec.get('reply') or '')[:60]!r}" + (f" (thinking {len(rec.get('thinking') or '')} chars)" if rec.get('thinking') else "")
              + (f", writing {sp:.1f} tokens/s (reported, not a mark)" if sp else "") + (f" {rec.get('error')}" if rec.get("error") else ""),
              flush=True)
        with open(os.path.join(out_dir, "fit-load.json"), "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1)
    n = sum(1 for r in results if r.get("ok"))
    print(f"M2-4 {'PASS' if n == len(models) else 'FAIL'}: {n} of {len(models)} loaded with the fit calculator's settings")
    return 0 if n == len(models) else 1


if __name__ == "__main__":
    sys.exit(main())
