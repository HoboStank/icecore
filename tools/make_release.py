"""Build the release files the start scripts download: the helper with its pages, and icecore-probe.

    python tools/make_release.py OUT_DIR                     build the archives, write SHA256SUMS
    python tools/make_release.py OUT_DIR --rehearse URL      also write rehearsal start scripts whose helper and
                                                             probe pins point at URL (a local stand-in for the
                                                             GitHub release); the real scripts are not changed
    python tools/make_release.py OUT_DIR --allow-dev         build from a development version anyway (checks only)
    python tools/make_release.py OUT_DIR --ci-run RUN        pack both probes from the probe workflow's run RUN instead
                                                             of probe/build (downloads its artifacts with gh)

A real release needs the release version (not .dev) in pyproject.toml and helper/icecore/__init__.py.

The archives are the same byte for byte on every build of the same files: sorted names, fixed times, no owner, gzip
without a time stamp. That way a sha256 published at release time can be checked again from the source.

What goes in:
  icecore-app.tar.gz             icecore-app/helper/ (no caches), web/dist/, pyproject.toml, pins.json, LICENSE,
                                 THIRD-PARTY-NOTICES.md, README.md: the same files the start script copies from a checkout
  icecore-probe-windows-x64.zip  icecore-probe.exe (from probe/build), LICENSE and THIRD-PARTY-NOTICES.md; it uses llama.cpp's own
                                 libraries from the install folder
  icecore-probe-linux-x64.tar.gz icecore-probe (0755), LICENSE and THIRD-PARTY-NOTICES.md: only with --ci-run, as the
                                 Linux probe is built by CI on Linux
With --ci-run, before anything is written: the run must be a successful run of the probe workflow, built from a commit
whose probe source (probe/ and the workflow) is this checkout's; each artifact's own SHA256SUMS must hold, and its
LICENSE and THIRD-PARTY-NOTICES.md must equal this checkout's (line endings aside). The archives take this checkout's copies.
"""
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import sync_pins  # noqa: E402

FIXED = 1767225600  # 2026-01-01 00:00 UTC: a fixed time for every archive entry
APP_TOP = "icecore-app"


def _app_files():
    out = []
    for base in ("helper", os.path.join("web", "dist")):
        for dp, dns, fns in os.walk(os.path.join(ROOT, base)):
            dns[:] = sorted(d for d in dns if d != "__pycache__")
            for fn in sorted(fns):
                if fn.endswith((".pyc", ".pyo")):
                    continue
                full = os.path.join(dp, fn)
                out.append((os.path.relpath(full, ROOT).replace("\\", "/"), full))
    for fn in ("pyproject.toml", "pins.json", "LICENSE", "THIRD-PARTY-NOTICES.md", "README.md"):
        out.append((fn, os.path.join(ROOT, fn)))
    return sorted(out)


def build_app(out_dir):
    if not os.path.isfile(os.path.join(ROOT, "web", "dist", "index.html")):
        raise SystemExit("web/dist/index.html is missing: run python tools/build.py first")
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tf:
        dirs = set()
        for rel, full in _app_files():
            parts = rel.split("/")[:-1]
            for i in range(1, len(parts) + 1):
                d = "/".join(parts[:i])
                if d not in dirs:
                    dirs.add(d)
                    ti = tarfile.TarInfo(f"{APP_TOP}/{d}")
                    ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, 0o755, FIXED
                    tf.addfile(ti)
            with open(full, "rb") as fh:
                data = fh.read()
            ti = tarfile.TarInfo(f"{APP_TOP}/{rel}")
            ti.size, ti.mode, ti.mtime = len(data), 0o644, FIXED
            tf.addfile(ti, io.BytesIO(data))
    path = os.path.join(out_dir, "icecore-app.tar.gz")
    with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0, compresslevel=9) as gz:
        gz.write(raw.getvalue())
    return path


CI_WINDOWS, CI_LINUX = "icecore-probe-windows-x64", "icecore-probe-linux-x64"   # the probe workflow's artifact names
CI_REPO = "HoboStank/icecore"
PROBE_SOURCE = ("probe", ".github/workflows/probe.yml")   # what the probe workflow builds from


def _run(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")


def fetch_ci_probes(run, dest, repo=CI_REPO):
    """Download a probe-workflow run's two artifacts into dest, after checking the run built this checkout's probe:
    an older run's probes would otherwise pass every file check (their sums and notices hold) and ship stale."""
    r = _run(["gh", "run", "view", str(run), "-R", repo, "--json", "headSha,conclusion,workflowName"])
    if r.returncode:
        raise SystemExit(f"gh could not read run {run} of {repo}: {r.stderr.strip()}")
    info = json.loads(r.stdout)
    if info.get("workflowName") != "probe" or info.get("conclusion") != "success":
        raise SystemExit(f"run {run} is a '{info.get('workflowName')}' run that ended '{info.get('conclusion')}': "
                         "a successful run of the probe workflow is needed")
    sha = info["headSha"]
    d = _run(["git", "diff", "--quiet", sha, "--", *PROBE_SOURCE])
    if d.returncode == 1:
        raise SystemExit(f"run {run} built the probe from {sha[:7]}, and this checkout's probe source differs from it "
                         f"(git diff {sha[:7]} -- {' '.join(PROBE_SOURCE)}): use a run of this commit")
    if d.returncode:
        raise SystemExit(f"run {run} built {sha[:7]}, which this checkout doesn't have (git fetch first): {d.stderr.strip()}")
    r = _run(["gh", "run", "download", str(run), "-R", repo, "-n", CI_WINDOWS, "-n", CI_LINUX, "-D", dest])
    if r.returncode:
        raise SystemExit(f"gh could not download run {run}'s artifacts: {r.stderr.strip()}")
    for name in (CI_WINDOWS, CI_LINUX):
        check_ci_artifact(os.path.join(dest, name))
    print(f"probe run {run} ({sha[:7]}): same probe source as this checkout, artifacts checked")
    return sha


def check_ci_artifact(d):
    """An unpacked probe-workflow artifact: its SHA256SUMS holds, and its notices are this checkout's."""
    if not os.path.isfile(os.path.join(d, "SHA256SUMS")):
        raise SystemExit(f"{d}: no SHA256SUMS (is this a `gh run download` of the probe workflow?)")
    with open(os.path.join(d, "SHA256SUMS"), encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            want, name = line.split(None, 1)
            got = sha256(os.path.join(d, name.strip().lstrip("*")))
            if got != want:
                raise SystemExit(f"{d}/{name.strip()}: sha256 {got}, its SHA256SUMS says {want}")
    for n in ("LICENSE", "THIRD-PARTY-NOTICES.md"):
        with open(os.path.join(d, n), "rb") as a, open(os.path.join(ROOT, n), "rb") as b:
            if a.read().replace(b"\r\n", b"\n") != b.read().replace(b"\r\n", b"\n"):
                raise SystemExit(f"{d}/{n} is not this checkout's {n}: was the run built from another commit?")


def build_probe_linux(out_dir, binary):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, full, mode in (("icecore-probe", binary, 0o755), ("LICENSE", os.path.join(ROOT, "LICENSE"), 0o644),
                                 ("THIRD-PARTY-NOTICES.md", os.path.join(ROOT, "THIRD-PARTY-NOTICES.md"), 0o644)):
            with open(full, "rb") as fh:
                data = fh.read()
            ti = tarfile.TarInfo(name)
            ti.size, ti.mode, ti.mtime = len(data), mode, FIXED
            tf.addfile(ti, io.BytesIO(data))
    path = os.path.join(out_dir, CI_LINUX + ".tar.gz")
    with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0, compresslevel=9) as gz:
        gz.write(raw.getvalue())
    return path


def build_probe_windows(out_dir, exe=None):
    exe = exe or os.path.join(ROOT, "probe", "build", "icecore-probe.exe")
    if not os.path.isfile(exe):
        print("icecore-probe.exe is not built (probe\\build-windows.cmd): no Windows probe archive")
        return None
    path = os.path.join(out_dir, "icecore-probe-windows-x64.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, full in (("icecore-probe.exe", exe), ("LICENSE", os.path.join(ROOT, "LICENSE")),
                           ("THIRD-PARTY-NOTICES.md", os.path.join(ROOT, "THIRD-PARTY-NOTICES.md"))):
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            with open(full, "rb") as fh:
                zf.writestr(zi, fh.read())
    return path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rehearsal_scripts(out_dir, base_url, built):
    """Copies of the start scripts with the helper and probe pins pointing at base_url."""
    pins = sync_pins.load_pins()
    base_url = base_url.rstrip("/")
    for key, path in built.items():
        if key == "app":
            a = pins["icecore"]
        else:
            a = pins["icecore-probe"][key.split("-", 1)[1]]
        a["url"] = f"{base_url}/{os.path.basename(path)}"
        a["sha256"] = sha256(path)
    for system, name in sync_pins.SCRIPTS.items():
        with open(os.path.join(ROOT, name), "rb") as fh:
            text = fh.read().decode("utf-8")
        new = sync_pins.apply(text, pins, system)
        out = os.path.join(out_dir, "rehearse-" + name)
        with open(out, "wb") as fh:
            fh.write(new.encode("utf-8"))
        print(f"rehearsal script: {out}")


def versions():
    """The version in pyproject.toml and in the helper (the start script prints the helper's)."""
    import re
    with open(os.path.join(ROOT, "pyproject.toml"), encoding="utf-8") as fh:
        py = re.search(r'^version\s*=\s*"([^"]+)"', fh.read(), re.M).group(1)
    with open(os.path.join(ROOT, "helper", "icecore", "__init__.py"), encoding="utf-8") as fh:
        hp = re.search(r'__version__\s*=\s*"([^"]+)"', fh.read()).group(1)
    return {"pyproject.toml": py, "helper/icecore/__init__.py": hp}


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    v = versions()
    if len(set(v.values())) != 1:
        print("The version numbers disagree:", v, "- set the same one in both places.")
        return 2
    ver = next(iter(v.values()))
    if ".dev" in ver and "--rehearse" not in argv and "--allow-dev" not in argv:
        print(f"This is still a development version ({ver}). Before a real release, set the release version (for "
              "example 1.0.0) in pyproject.toml and helper/icecore/__init__.py. (--allow-dev builds it anyway, for checks.)")
        return 2
    out_dir = os.path.abspath(argv[0])
    os.makedirs(out_dir, exist_ok=True)
    if "--ci-run" in argv:   # everything is checked before anything is written
        with tempfile.TemporaryDirectory() as ci:
            fetch_ci_probes(argv[argv.index("--ci-run") + 1], ci)
            return _build(out_dir, argv, ci)
    return _build(out_dir, argv, None)


def _build(out_dir, argv, ci):
    built = {"app": build_app(out_dir)}
    p = build_probe_windows(out_dir, os.path.join(ci, CI_WINDOWS, "icecore-probe.exe") if ci else None)
    if p:
        built["probe-windows"] = p
    if ci:
        built["probe-linux"] = build_probe_linux(out_dir, os.path.join(ci, CI_LINUX, "icecore-probe"))
    else:
        print("icecore-probe-linux-x64.tar.gz is built by CI on Linux (not here; --ci-run packs it)")
    sums = {os.path.basename(v): sha256(v) for v in built.values()}
    with open(os.path.join(out_dir, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as fh:
        for n, s in sorted(sums.items()):
            fh.write(f"{s}  {n}\n")
    for n, s in sorted(sums.items()):
        print(f"{s}  {n}  {os.path.getsize(os.path.join(out_dir, n)):,} bytes")
    if "--rehearse" in argv:
        rehearsal_scripts(out_dir, argv[argv.index("--rehearse") + 1], built)
    with open(os.path.join(out_dir, "release.json"), "w", encoding="utf-8") as fh:
        json.dump({"files": sums}, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
