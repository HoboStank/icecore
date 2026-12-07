"""When llama.cpp's build can't run on this card: say so in plain words, and how to switch.

The start script tests the CUDA build on the card before using it (`icecore-probe check`) and remembers a pass in
<llama.cpp folder>/icecore-card-check.txt. If the build fails on the card later anyway (another card, another
driver), `failed()` forgets that pass, so the next start tests the card again and switches by itself.
"""
import os
import sys

PASSED = "icecore-card-check.txt"
BUILD = "icecore-build.txt"

# NVIDIA's own words for "this code can't run on this card", for answers that didn't come from icecore-probe itself
_CARD = ("unsupported toolchain", "no kernel image is available", "device kernel image is invalid", "PTX JIT comp")


def is_card_failure(text):
    return any(t in text for t in _CARD)


def build_name(llama_dir):
    """cuda, vulkan or cpu, as the start script wrote it down; None if it didn't (a source checkout, for example)."""
    try:
        with open(os.path.join(llama_dir or "", BUILD), encoding="utf-8") as fh:
            return fh.read().split()[1].lower()
    except (OSError, IndexError):
        return None


def failed(llama_dir, why=None):
    """Forget the remembered pass, and return the message for the page."""
    try:
        os.remove(os.path.join(llama_dir or "", PASSED))
    except OSError:
        pass
    script = "icecore-windows.bat" if sys.platform == "win32" else "icecore-linux.sh"
    name = {"vulkan": "Vulkan", "cpu": "CPU"}.get(build_name(llama_dir), "CUDA")
    msg = "llama.cpp's %s build could not run on this card%s." % (name, (": " + why) if why else "")
    if name == "CUDA":
        msg += (" To switch to the Vulkan build, close icecore and start it again: it tests the card and switches by "
                "itself. (To choose it yourself, set ICECORE_BACKEND=vulkan before you start %s.)" % script)
    return msg
