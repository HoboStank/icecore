"""Read this machine: OS, CPU, RAM, free disk, graphics cards. Standard library only.

Every value is {"value": v, "kind": "measured" or "worked", "how": "..."} (with "unit" where it has one), or
{"value": None, "kind": "not-available", "why": "..."} when this machine does not report it. Nothing is guessed.

Graphics cards and their total / free memory come from llama.cpp's own `llama-server --list-devices`; busy %,
temperature and memory in use come from NVML (NVIDIA's own library, loaded with ctypes), so only on NVIDIA cards.
The two are matched by name; when a name fits more than one NVML card, by PCI bus id (`icecore-probe devices`).
"""
import ctypes
import datetime
import os
import platform
import re
import shutil
import subprocess
import sys

from . import probe, winrt

IS_WIN = os.name == "nt"


def measured(value, how, unit=None):
    d = {"value": value, "kind": "measured", "how": how}
    if unit:
        d["unit"] = unit
    return d


def not_available(why):
    return {"value": None, "kind": "not-available", "why": why}


# ---- OS / CPU --------------------------------------------------------------------------------------------------

def read_os():
    out = {"name": measured(platform.system(), "Python platform.system()")}
    if IS_WIN:
        try:
            v = sys.getwindowsversion()
            build = v.build
            name = "Windows 11" if (v.major == 10 and build >= 22000) else f"Windows {platform.release()}"
            out["name"] = measured(name, "Windows version call (GetVersionEx via sys.getwindowsversion; build 22000 "
                                         "and up is Windows 11)")
            out["version"] = measured(f"{v.major}.{v.minor}.{build}", "sys.getwindowsversion()")
            out["edition"] = measured(platform.win32_edition() or None, "platform.win32_edition() (registry)") \
                if platform.win32_edition() else not_available("Windows did not report its edition")
        except Exception as e:  # noqa: BLE001
            out["version"] = not_available(f"Windows version call failed: {e}")
    elif sys.platform.startswith("linux"):
        try:
            rel = {}
            with open("/etc/os-release", encoding="utf-8") as fh:
                for line in fh:
                    if "=" in line:
                        k, v = line.rstrip("\n").split("=", 1)
                        rel[k] = v.strip('"')
            out["name"] = measured(rel.get("PRETTY_NAME") or "Linux", "/etc/os-release PRETTY_NAME")
        except OSError:
            out["name"] = measured("Linux", "Python platform.system()")
        out["version"] = measured(platform.release(), "kernel release (uname -r via platform.release())")
    else:
        out["version"] = measured(platform.release(), "platform.release()")
    out["machine"] = measured(platform.machine(), "platform.machine()")
    return out


def _cpu_name():
    if IS_WIN:
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name = winreg.QueryValueEx(k, "ProcessorNameString")[0]
            return measured(name.strip(), r"registry HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0 "
                                          "ProcessorNameString")
        except OSError as e:
            return not_available(f"registry read failed: {e}")
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.lower().startswith(("model name", "hardware", "cpu model")):
                        return measured(line.split(":", 1)[1].strip(), "/proc/cpuinfo model name")
        except OSError:
            pass
        return not_available("/proc/cpuinfo has no model name")
    if sys.platform == "darwin":
        try:
            r = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                return measured(r.stdout.strip(), "sysctl machdep.cpu.brand_string")
        except (OSError, subprocess.SubprocessError):
            pass
    return not_available("this OS does not report the CPU name to icecore")


def _physical_cores():
    if IS_WIN:
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            size = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))   # RelationProcessorCore = 0
            buf = ctypes.create_string_buffer(size.value)
            if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
                raise OSError(ctypes.get_last_error())
            n, off = 0, 0
            while off < size.value:
                rel, sz = ctypes.c_uint.from_buffer(buf, off).value, ctypes.c_uint.from_buffer(buf, off + 4).value
                if rel == 0:
                    n += 1
                off += sz
            return measured(n, "Windows GetLogicalProcessorInformationEx (processor cores)")
        except Exception as e:  # noqa: BLE001
            return not_available(f"Windows core count call failed: {e}")
    if sys.platform.startswith("linux"):
        try:
            cores, phys, core = set(), None, None
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith("physical id"):
                        phys = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core = line.split(":", 1)[1].strip()
                    elif not line.strip():
                        if core is not None:
                            cores.add((phys, core))
                        phys = core = None
            if core is not None:
                cores.add((phys, core))
            if cores:
                return measured(len(cores), "/proc/cpuinfo (distinct physical id + core id)")
        except OSError:
            pass
    return not_available("this OS does not report physical cores to icecore")


def read_cpu():
    n = os.cpu_count()
    return {"name": _cpu_name(),
            "logical_cores": measured(n, "os.cpu_count()") if n else not_available("os.cpu_count() gave nothing"),
            "physical_cores": _physical_cores()}


# ---- RAM / disk ------------------------------------------------------------------------------------------------

class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def read_ram():
    if IS_WIN:
        st = _MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(st)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            how = "Windows GlobalMemoryStatusEx"
            return {"total_bytes": measured(st.ullTotalPhys, how + " ullTotalPhys", "bytes"),
                    "free_bytes": measured(st.ullAvailPhys, how + " ullAvailPhys (available)", "bytes")}
        return {"total_bytes": not_available("GlobalMemoryStatusEx failed"),
                "free_bytes": not_available("GlobalMemoryStatusEx failed")}
    if sys.platform.startswith("linux"):
        try:
            info = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    k, v = line.split(":", 1)
                    info[k] = int(v.split()[0]) * 1024
            free = measured(info["MemAvailable"], "/proc/meminfo MemAvailable", "bytes") if "MemAvailable" in info \
                else not_available("/proc/meminfo has no MemAvailable")
            return {"total_bytes": measured(info["MemTotal"], "/proc/meminfo MemTotal", "bytes"), "free_bytes": free}
        except (OSError, KeyError, ValueError) as e:
            return {"total_bytes": not_available(f"/proc/meminfo: {e}"), "free_bytes": not_available(str(e))}
    if sys.platform == "darwin":
        try:
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10)
            return {"total_bytes": measured(int(r.stdout.strip()), "sysctl hw.memsize", "bytes"),
                    "free_bytes": not_available("macOS has no single 'available memory' number icecore reads")}
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            return {"total_bytes": not_available(str(e)), "free_bytes": not_available(str(e))}
    return {"total_bytes": not_available("this OS is not supported"), "free_bytes": not_available("not supported")}


def read_disk(path=None):
    path = path or os.path.expanduser("~")
    try:
        u = shutil.disk_usage(path)
        how = "shutil.disk_usage of the home folder"
        return {"free_bytes": measured(u.free, how, "bytes"), "total_bytes": measured(u.total, how, "bytes")}
    except OSError as e:
        return {"free_bytes": not_available(f"disk_usage failed: {e}"), "total_bytes": not_available(str(e))}


# ---- graphics cards --------------------------------------------------------------------------------------------

_DEV = re.compile(r"^\s*([A-Za-z]+\d+):\s+(.+?)\s+\((\d+)\s+MiB,\s+(\d+)\s+MiB free\)\s*$")


def server_path(llama_dir):
    exe = "llama-server.exe" if IS_WIN else "llama-server"
    p = os.path.join(llama_dir, exe)
    return p if os.path.isfile(p) else None


def default_llama_dir():
    home = os.environ.get("ICECORE_HOME")
    if not home:
        home = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "icecore") if IS_WIN \
            else os.path.join(os.path.expanduser("~"), ".local", "share", "icecore")
    return os.path.join(home, "llama")


def parse_list_devices(text):
    """Lines like '  CUDA0: NVIDIA GeForce RTX 5090 (32606 MiB, 30991 MiB free)' -> list of dicts."""
    out = []
    for line in text.splitlines():
        m = _DEV.match(line)
        if m:
            out.append({"id": m.group(1), "name": m.group(2), "total_mib": int(m.group(3)),
                        "free_mib": int(m.group(4))})
    return out


def list_devices(llama_dir, timeout=60):
    """Run `llama-server --list-devices` -> (devices, command, raw output) or raise RuntimeError."""
    exe = server_path(llama_dir)
    if not exe:
        raise RuntimeError(f"no llama-server in {llama_dir}")
    winrt.check(llama_dir)
    kw = {"creationflags": 0x08000000} if IS_WIN else {}   # CREATE_NO_WINDOW
    r = subprocess.run([exe, "--list-devices"], capture_output=True, text=True, timeout=timeout,
                       cwd=llama_dir, errors="replace", **kw)
    text = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode != 0:
        raise RuntimeError(winrt.explain(r.returncode, llama_dir) or
                           f"llama-server --list-devices exited with {r.returncode}")
    return parse_list_devices(text), "llama-server --list-devices", text


class _NvMem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvMem2(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _NvPci(ctypes.Structure):      # nvmlPciInfo_t
    _fields_ = [("busIdLegacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                ("device", ctypes.c_uint), ("pciDeviceId", ctypes.c_uint), ("pciSubSystemId", ctypes.c_uint),
                ("busId", ctypes.c_char * 32)]


class _NvUtil(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def _load_nvml():
    if os.environ.get("ICECORE_NO_NVML"):   # test switch: behave like a PC without NVIDIA's driver (the CPU path)
        raise OSError("NVML switched off by ICECORE_NO_NVML")
    names = []
    if IS_WIN:
        names = ["nvml.dll", os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvml.dll"),
                 os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "NVIDIA Corporation", "NVSMI",
                              "nvml.dll")]
    else:
        names = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
    last = None
    for n in names:
        try:
            return (ctypes.WinDLL(n) if IS_WIN else ctypes.CDLL(n)), n
        except OSError as e:
            last = e
    raise OSError(f"NVML library not found ({last})")


def read_nvml():
    """NVIDIA cards through NVML -> list of dicts (name, busy %, temperature, memory), or raise OSError."""
    lib, libname = _load_nvml()
    if lib.nvmlInit_v2() != 0:
        raise OSError("nvmlInit failed")
    try:
        count = ctypes.c_uint(0)
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(count)) != 0:
            raise OSError("nvmlDeviceGetCount failed")
        out = []
        for i in range(count.value):
            h = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) != 0:
                continue
            name = ctypes.create_string_buffer(96)
            lib.nvmlDeviceGetName(h, name, 96)
            how = f"NVML ({os.path.basename(libname)}) "
            d = {"index": i, "name": name.value.decode("utf-8", "replace"), "bus": None}
            pci = _NvPci()
            if hasattr(lib, "nvmlDeviceGetPciInfo_v3") and lib.nvmlDeviceGetPciInfo_v3(h, ctypes.byref(pci)) == 0:
                d["bus"] = bus_key(pci.busId.decode("ascii", "replace"))
            mem, fn = None, None
            if hasattr(lib, "nvmlDeviceGetMemoryInfo_v2"):   # v2 keeps the driver's reserved part out of "used",
                m2 = _NvMem2()                                # as nvidia-smi does
                m2.version = ctypes.sizeof(_NvMem2) | (2 << 24)
                if lib.nvmlDeviceGetMemoryInfo_v2(h, ctypes.byref(m2)) == 0:
                    mem, fn = m2, "nvmlDeviceGetMemoryInfo_v2"
            if mem is None:
                m1 = _NvMem()
                if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m1)) == 0:
                    mem, fn = m1, "nvmlDeviceGetMemoryInfo"
            if mem is not None:
                d["used_mib"] = measured(round(mem.used / 1048576), f"{how}{fn} used", "MiB")
                d["total_mib"] = measured(round(mem.total / 1048576), f"{how}{fn} total", "MiB")
                d["free_mib"] = mem.free // 1048576          # for fit.py: what no program holds
            else:
                d["used_mib"] = not_available("NVML gave no memory reading")
            util = _NvUtil()
            d["busy_pct"] = measured(util.gpu, how + "nvmlDeviceGetUtilizationRates gpu", "%") \
                if lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util)) == 0 \
                else not_available("NVML gave no busy reading for this card")
            temp = ctypes.c_uint(0)
            d["temp_c"] = measured(temp.value, how + "nvmlDeviceGetTemperature (GPU sensor)", "C") \
                if lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(temp)) == 0 \
                else not_available("NVML gave no temperature for this card")
            out.append(d)
        return out
    finally:
        lib.nvmlShutdown()


def gpu_live():
    """NVIDIA cards right now, through NVML only (no subprocess; quick enough to call every second).
    -> [{"name", "used_mib", "total_mib", "busy_pct", "temp_c"}], or [] when NVML is not there."""
    try:
        cards = read_nvml()
    except OSError:
        return []
    out = []
    for c in cards:
        out.append({"name": measured(c["name"], "NVML nvmlDeviceGetName"),
                    "used_mib": c["used_mib"],
                    "total_mib": c.get("total_mib") or not_available("NVML gave no memory reading"),
                    "busy_pct": c["busy_pct"], "temp_c": c["temp_c"]})
    return out


def _is_nvidia(d):
    """An NVIDIA card, judged by its backend and not only by its name:
    llama.cpp calls a Quadro just "Quadro RTX 4000", with no "NVIDIA" in the
    name, so testing the name alone misses every Quadro."""
    return d["id"].startswith("CUDA") or "nvidia" in d["name"].lower()


_BUS = re.compile(r"^([0-9a-f]+):([0-9a-f]+):([0-9a-f]+)\.[0-9a-f]+", re.I)


def bus_key(bus_id):
    """(domain, bus, device) from a PCI bus id, or None. NVML writes "00000000:01:00.0", llama.cpp "0000:01:00.0"."""
    m = _BUS.match(bus_id or "")
    return tuple(int(x, 16) for x in m.groups()) if m else None


def _bus_ids(llama_dir):
    """llama.cpp's device name ("CUDA0") -> bus_key, from icecore-probe; {} when it can't say (an older probe, none)."""
    try:
        found = probe.devices(home=os.path.dirname(os.path.abspath(llama_dir)), llama_dir=llama_dir)
    except (probe.ProbeError, OSError):
        return {}
    return {d["name"]: bus_key(d.get("bus_id")) for d in found}


def _same_name(d, n):
    return n["name"] in d["name"] or d["name"] in n["name"]


def match_nvml(devs, nv, bus_ids):
    """Which NVML card each llama.cpp device is -> {device id: (NVML card, how it was matched)}.

    By name, as long as every name fits one NVML card at most. Otherwise bus_ids() is asked and the PCI bus id decides.
    Where one side has no bus id, the name does, in index order; two different bus ids are never matched."""
    ids = bus_ids() if any(sum(_same_name(d, n) for n in nv) > 1 for d in devs) else {}
    out, used = {}, set()
    for how, fits in (("bus id", lambda d, n: ids.get(d["id"]) is not None and ids[d["id"]] == n.get("bus")),
                      ("name", lambda d, n: _same_name(d, n) and (ids.get(d["id"]) is None or n.get("bus") is None))):
        for d in devs:
            n = next((n for n in nv if n["index"] not in used and d["id"] not in out and fits(d, n)), None)
            if n:
                out[d["id"]] = (n, how)
                used.add(n["index"])
    return out


def read_gpus(llama_dir=None):
    llama_dir = llama_dir or default_llama_dir()
    gpus, note = [], None
    try:
        devs, cmd, _ = list_devices(llama_dir)
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        return [], not_available(f"llama.cpp could not list the cards: {e}")
    if not devs:
        note = not_available("llama.cpp found no graphics card it can use (this build runs on the CPU)")
    nv, nv_err = [], None
    if devs:
        try:
            nv = read_nvml()
        except OSError as e:
            nv_err = str(e)
    matched = match_nvml(devs, nv, lambda: _bus_ids(llama_dir))
    for d in devs:
        how = f"{cmd} ({os.path.basename(os.path.normpath(llama_dir))} build)"
        g = {"id": d["id"], "name": measured(d["name"], how),
             "total_mib": measured(d["total_mib"], how, "MiB"), "free_mib": measured(d["free_mib"], how, "MiB")}
        match, by = matched.get(d["id"], (None, None))
        if match:
            for k in ("busy_pct", "temp_c", "used_mib"):
                g[k] = match[k]
            g["nvml_index"], g["nvml_matched_by"] = match["index"], by
        else:
            why = (f"NVML did not answer: {nv_err or 'card not found'}"
                   if _is_nvidia(d) else
                   "NVML is NVIDIA's library, so busy and temperature are only read on NVIDIA cards")
            for k in ("busy_pct", "temp_c", "used_mib"):
                g[k] = not_available(why)
        gpus.append(g)
    return gpus, note


def read_machine(llama_dir=None):
    gpus, note = read_gpus(llama_dir)
    out = {"when": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "os": read_os(), "cpu": read_cpu(), "ram": read_ram(), "disk": read_disk(), "gpus": gpus}
    add_container_limits(out["cpu"], out["ram"])
    if note:
        out["gpus_note"] = note
    return out


# ---- limits of a container (Docker and the like) ---------------------------------------------------------------

CGROUP = "/sys/fs/cgroup"     # in a container this is the container's own group (cgroup v2)


def worked(value, how, unit=None):
    return {**measured(value, how, unit), "kind": "worked"}


def _cgroup(name, folder):
    """The words in one cgroup file, or [] when it isn't there. On a PC outside a container the top group has no
    memory.max and no cpu.max, so nothing is found and nothing is shown."""
    try:
        with open(os.path.join(folder, name), encoding="ascii") as fh:
            return fh.read().split()
    except (OSError, ValueError):
        return []


def add_container_limits(cpu, ram, folder=None):
    """Add what this container may use to read_cpu()'s and read_ram()'s answers, when it is less than the whole PC.

    /proc/meminfo and os.cpu_count() show the whole PC, also inside a container. No limit ("max"), no file, or a limit
    at or above what the PC has: nothing is added. Only cgroup v2 is read."""
    if folder is None:
        if not sys.platform.startswith("linux"):
            return
        folder = CGROUP
    total, free, cores = ram["total_bytes"]["value"], ram["free_bytes"]["value"], cpu["logical_cores"]["value"]
    try:
        quota, period = map(int, _cgroup("cpu.max", folder))
        if cores and 0 < quota < cores * period:
            cpu["container_cores"] = worked(round(quota / period, 3), f"{CGROUP}/cpu.max: {quota} / {period} (processor "
                                            "time per period, in microseconds), as a number of logical cores", "cores")
    except ValueError:        # "max", no such file, or not two numbers
        pass
    try:
        limit, = map(int, _cgroup("memory.max", folder))
    except ValueError:
        return
    if not total or not 0 < limit < total:
        return
    ram["container_limit_bytes"] = measured(limit, f"{CGROUP}/memory.max", "bytes")
    try:
        used, = map(int, _cgroup("memory.current", folder))
        words = _cgroup("memory.stat", folder)
        cache = int(dict(zip(words[::2], words[1::2]))["inactive_file"])
    except (ValueError, KeyError):
        return
    left = max(0, limit - used + cache)
    ram["container_free_bytes"] = worked(left if free is None else min(left, free), f"the smaller of the PC's free memory "
                                         f"and {CGROUP}/memory.max - memory.current + inactive_file in memory.stat: "
                                         f"{limit} - {used} + {cache} (file cache Linux can drop)", "bytes")


if __name__ == "__main__":
    import json
    print(json.dumps(read_machine(sys.argv[1] if len(sys.argv) > 1 else None), indent=1))
