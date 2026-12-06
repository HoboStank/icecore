"""A desktop shortcut that starts icecore, made once by the start script on the first run.

    python -m icecore.shortcut --home HOME --script SCRIPT [--icon ICON] [--desktop DIR]

Windows: an "icecore.lnk" on the desktop, pointing at the copy of the start script in HOME. Windows' own ShellLink
object writes it (COM, called through ctypes), so no PowerShell or script host is needed.
Linux: an "icecore.desktop" launcher, in the applications menu (~/.local/share/applications) and on the desktop if
there is one.

The start script makes it once and leaves a note (HOME/data/shortcut.txt), so a shortcut you delete stays deleted.
ICECORE_NO_SHORTCUT=1 skips it (the tests use that). ICECORE_DESKTOP picks another folder (tests).
Standard library only.
"""
import argparse
import ctypes
import os
import sys
import uuid

NAME = "icecore"
COMMENT = "See inside the AI models on your PC"


# ---------------------------------------------------------------- where the desktop is
def desktop_dir():
    """The user's real desktop folder (it may be moved, for example into OneDrive), or None."""
    override = os.environ.get("ICECORE_DESKTOP")
    if override:
        return override
    if sys.platform == "win32":
        try:
            path = ctypes.c_wchar_p()
            # FOLDERID_Desktop
            fid = uuid.UUID("{B4BFCC3A-DB2C-424C-B029-7FE99A87C641}")
            guid = (ctypes.c_byte * 16).from_buffer_copy(fid.bytes_le)
            if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(guid), 0, None, ctypes.byref(path)) == 0:
                out = path.value
                ctypes.windll.ole32.CoTaskMemFree(path)
                return out
        except (AttributeError, OSError):
            pass
        d = os.path.join(os.environ.get("USERPROFILE", os.path.expanduser("~")), "Desktop")
        return d if os.path.isdir(d) else None
    # Linux: XDG_DESKTOP_DIR from user-dirs.dirs, else ~/Desktop
    home = os.path.expanduser("~")
    cfg = os.path.join(os.environ.get("XDG_CONFIG_HOME", os.path.join(home, ".config")), "user-dirs.dirs")
    try:
        with open(cfg, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("XDG_DESKTOP_DIR="):
                    d = line.split("=", 1)[1].strip().strip('"').replace("$HOME", home)
                    if os.path.isdir(d):
                        return d
    except OSError:
        pass
    d = os.path.join(home, "Desktop")
    return d if os.path.isdir(d) else None


# ---------------------------------------------------------------- Windows .lnk
def write_lnk(path, target, workdir, icon=None, description=COMMENT):
    """Ask Windows' own ShellLink object to write the shortcut (COM through ctypes, no PowerShell)."""
    from ctypes import POINTER, WINFUNCTYPE, byref, c_int, c_void_p, c_wchar_p, windll
    HRESULT = ctypes.c_long

    def guid(s):
        return (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(s).bytes_le)

    def method(obj, index, *argtypes):
        vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        return WINFUNCTYPE(HRESULT, c_void_p, *argtypes)(vtbl[index])

    def check(hr, what):
        if hr < 0:
            raise OSError(f"{what} failed (HRESULT 0x{hr & 0xFFFFFFFF:08X})")

    ole32 = windll.ole32
    ole32.CoInitialize(None)
    link, pf = c_void_p(), c_void_p()
    try:
        check(ole32.CoCreateInstance(byref(guid("00021401-0000-0000-C000-000000000046")), None, 1,
                                     byref(guid("000214F9-0000-0000-C000-000000000046")), byref(link)),
              "creating a shortcut")
        check(method(link, 20, c_wchar_p)(link, target), "SetPath")                       # IShellLinkW::SetPath
        check(method(link, 9, c_wchar_p)(link, workdir), "SetWorkingDirectory")
        check(method(link, 7, c_wchar_p)(link, description), "SetDescription")
        if icon:
            check(method(link, 17, c_wchar_p, c_int)(link, icon, 0), "SetIconLocation")
        check(method(link, 0, c_void_p, c_void_p)(link, byref(guid("0000010B-0000-0000-C000-000000000046")),
                                                   byref(pf)), "IPersistFile")
        check(method(pf, 6, c_wchar_p, c_int)(pf, path, 1), "saving the shortcut")       # IPersistFile::Save
    finally:
        for obj in (pf, link):
            if obj.value:
                method(obj, 2)(obj)                                                        # Release
        ole32.CoUninitialize()


# ---------------------------------------------------------------- Linux .desktop
def desktop_entry(script, home, icon=None):
    lines = ["[Desktop Entry]", "Type=Application", f"Name={NAME}", f"Comment={COMMENT}",
             f'Exec=bash "{script}"', f"Path={home}", "Terminal=true", "Categories=Development;Education;"]
    if icon:
        lines.append(f"Icon={icon}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- make it
def make(home, script, icon=None, desktop=None):
    """Make the shortcut(s). Returns the list of files written."""
    home, script = os.path.abspath(home), os.path.abspath(script)
    icon = os.path.abspath(icon) if icon and os.path.isfile(icon) else None
    desktop = desktop or desktop_dir()
    desktop = os.path.abspath(desktop) if desktop else None     # Windows' ShellLink only saves to a full path
    written = []
    if sys.platform == "win32":
        if not desktop:
            return written
        path = os.path.join(desktop, NAME + ".lnk")
        write_lnk(path, script, home, icon)
        written.append(path)
    else:
        text = desktop_entry(script, home, icon)
        apps = os.path.join(os.environ.get("XDG_DATA_HOME", os.path.join(os.path.expanduser("~"), ".local", "share")),
                            "applications")
        for d in [apps] + ([desktop] if desktop else []):
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, NAME + ".desktop")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.chmod(path, 0o755)
            written.append(path)
    os.makedirs(os.path.join(home, "data"), exist_ok=True)
    with open(os.path.join(home, "data", "shortcut.txt"), "w", encoding="utf-8") as fh:
        fh.write("Made by the start script on the first run. Delete the shortcut if you don't want it: it isn't "
                 "made again while this file is here.\n" + "\n".join(written) + "\n")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m icecore.shortcut")
    ap.add_argument("--home", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--icon")
    ap.add_argument("--desktop")
    a = ap.parse_args(argv)
    if os.environ.get("ICECORE_NO_SHORTCUT") == "1":
        print("  No desktop shortcut (ICECORE_NO_SHORTCUT=1).")
        return 0
    if os.path.isfile(os.path.join(a.home, "data", "shortcut.txt")):
        return 0
    try:
        written = make(a.home, a.script, a.icon, a.desktop)
    except OSError as e:
        print(f"  Could not make a desktop shortcut ({e}); start icecore with the start script instead.")
        return 0
    for w in written:
        print(f"  Shortcut: {w}")
    if not written:
        print("  No desktop folder found, so no desktop shortcut.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
