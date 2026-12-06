"""Windows only: Microsoft's Visual C++ runtime, which llama.cpp and icecore-probe need.

llama.cpp's official Windows builds (and icecore-probe, built the same way) load three Microsoft files at start:
msvcp140.dll, vcruntime140.dll and vcruntime140_1.dll. llama.cpp's zips don't include them and neither does icecore,
because most PCs already have them (games and many apps install them). A fresh Windows may not. Without them Windows
refuses to start the program and gives only an exit code, so icecore looks first and says what to get instead.
"""
import os
import sys

DLLS = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
URL = "https://aka.ms/vc14/vc_redist.x64.exe"            # Microsoft's own link to the newest x64 installer
PAGE = "https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist"
# STATUS_DLL_NOT_FOUND: what Windows returns when a program's DLL is missing (Python shows it either way)
DLL_NOT_FOUND = (0xC0000135, -1073741515)


def missing(*dirs, system_dir=None):
    """The runtime files found neither in Windows' own folder nor in `dirs` (a program's folder counts too)."""
    if sys.platform != "win32" and system_dir is None:
        return []
    sysdir = system_dir or os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    places = [sysdir] + [d for d in dirs if d]
    return [n for n in DLLS if not any(os.path.isfile(os.path.join(p, n)) for p in places)]


def message(names=None):
    names = names or list(DLLS)
    return ("Microsoft's Visual C++ runtime is missing on this PC (%s), and llama.cpp needs it to run. "
            "Get it from Microsoft: %s (more: %s), install it, then try again."
            % (", ".join(names), URL, PAGE))


def check(*dirs):
    """Raise RuntimeError with the message above if a runtime file is missing (Windows only)."""
    m = missing(*dirs)
    if m:
        raise RuntimeError(message(m))


def explain(returncode, *dirs):
    """The message, if this exit code is Windows' "a DLL is missing" and a runtime file is missing; else None."""
    if returncode in DLL_NOT_FOUND:
        m = missing(*dirs)
        if m:
            return message(m)
    return None
