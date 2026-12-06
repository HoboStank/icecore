#!/usr/bin/env bash
# icecore start script for Linux. Run it with:  bash icecore-linux.sh
# First run: sets up one folder (~/.local/share/icecore, or ICECORE_HOME) with uv, the icecore helper and the
# official llama.cpp build for your card, then starts icecore and opens it in your browser (or prints the address
# when there is no screen). Later runs only start it. No root needed. To uninstall, delete that folder.
# Needs: curl or wget, sha256sum, tar (all standard).
#
# Options (for testing):  --no-browser               don't open the browser (or ICECORE_NO_BROWSER=1)
#                         --check-file FILE SHA256   only run the sha256 check on FILE (wrong = file deleted)
# Environment:  ICECORE_HOME     the folder to use
#               ICECORE_SOURCE   a local icecore checkout to copy the helper from (until the release exists)
#               ICECORE_BACKEND  cuda, vulkan or cpu: skip the card check and use that llama.cpp build
#               ICECORE_NO_SHORTCUT=1 don't add the menu and desktop shortcut on the first run
#               ICECORE_TEST_BAD_SHA  tests only: treat this download (UV, CUDA, ... or its file name) as having a
#                                     wrong sha256, to prove it is refused
set -u

# --- pins (written by scripts/sync_pins.py from pins.json; do not edit by hand) ---
PIN_UV_VERSION='0.13.13'
PIN_LLAMA_BUILD='b13019'
PIN_UV_NAME='uv-x86_64-unknown-linux-gnu.tar.gz'
PIN_UV_URL='https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-unknown-linux-gnu.tar.gz'
PIN_UV_SHA='f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9'
PIN_CUDA_NAME='llama-b13019-bin-ubuntu-cuda-13.5-x64.tar.gz'
PIN_CUDA_URL='https://github.com/ggml-org/llama.cpp/releases/download/b13019/llama-b13019-bin-ubuntu-cuda-13.5-x64.tar.gz'
PIN_CUDA_SHA='a9056dde4f79168beb8f41c891ea01d4414c4483444dfe95c27690d59e50572c'
PIN_CUDART_NAME='cudart-llama-b13019-bin-ubuntu-cuda-13.5-x64.tar.gz'
PIN_CUDART_URL='https://github.com/ggml-org/llama.cpp/releases/download/b13019/cudart-llama-b13019-bin-ubuntu-cuda-13.5-x64.tar.gz'
PIN_CUDART_SHA='93f3ff5bf61a6c7a9e40e607c23625bf308bb7ca99c8c3fdfa4ae5f6f08b376a'
PIN_VULKAN_NAME='llama-b13019-bin-ubuntu-vulkan-x64.tar.gz'
PIN_VULKAN_URL='https://github.com/ggml-org/llama.cpp/releases/download/b13019/llama-b13019-bin-ubuntu-vulkan-x64.tar.gz'
PIN_VULKAN_SHA='6608880bec3d7405e69e3e4836568dde659ffc8b9f78b2445c13f3a97a1ce045'
PIN_CPU_NAME='llama-b13019-bin-ubuntu-x64.tar.gz'
PIN_CPU_URL='https://github.com/ggml-org/llama.cpp/releases/download/b13019/llama-b13019-bin-ubuntu-x64.tar.gz'
PIN_CPU_SHA='f9f088c9ec75e5a6efbd601edaabba8007d047ceba416d02200c9d02c5812c16'
PIN_APP_NAME='icecore-app.tar.gz'
PIN_APP_URL='https://github.com/HoboStank/icecore/releases/download/v1.0.0/icecore-app.tar.gz'
PIN_APP_SHA='c36aa092f7bae2abb9be8196c47562d5ba062f9f53b7efd017612449d903f32a'
PIN_PROBE_NAME='icecore-probe-linux-x64.tar.gz'
PIN_PROBE_URL='https://github.com/HoboStank/icecore/releases/download/v1.0.0/icecore-probe-linux-x64.tar.gz'
PIN_PROBE_SHA='47eb7ce9391d6cb61df245cfe2723f1eeae11edd6a6d2ca2a6dde5402978c431'
# --- end pins ---

BAD_SHA=0000000000000000000000000000000000000000000000000000000000000000
LOG=/dev/null
FAIL_HINT=""

say() {
    printf '%s\n' "$*"
    printf '%s %s\n' "$(date +%H:%M:%S)" "$*" >>"$LOG" 2>/dev/null
}

failed() {
    [ -n "${1:-}" ] && FAIL_HINT="$1"
    say ""
    say "icecore could not finish."
    [ -n "$FAIL_HINT" ] && say "What to try: $FAIL_HINT"
    say "The full log is $LOG"
    say "Nothing was changed outside $IC_HOME. Running this script again carries on where it stopped."
    exit 1
}

sha_of() {  # prints the sha256 of a file, or "none"
    local s
    s=$(sha256sum "$1" 2>/dev/null | cut -d' ' -f1)
    printf '%s' "${s:-none}"
}

check_sha() {  # check_sha FILE EXPECTED NAME: 0 = matches; 1 = refused (the file is deleted)
    local got
    got=$(sha_of "$1")
    if [ -n "$2" ] && [ "$got" = "$(printf '%s' "$2" | tr 'A-F' 'a-f')" ]; then
        say "  sha256 OK: $3 matches the published $2"
        return 0
    fi
    say "  REFUSED: $3 does not match its published sha256."
    say "    expected $2"
    say "    got      $got"
    rm -f -- "$1"
    if [ -e "$1" ]; then
        say "  It could not be deleted: delete $1 yourself and do not use it."
    else
        say "  The file was deleted and nothing from it was used."
    fi
    return 1
}

if [ "${1:-}" = "--check-file" ]; then
    IC_HOME="(not used)"
    if [ $# -lt 3 ]; then echo "Usage: bash icecore-linux.sh --check-file FILE SHA256"; exit 2; fi
    if [ ! -f "$2" ]; then echo "No such file: $2"; exit 2; fi
    check_sha "$2" "$3" "$(basename -- "$2")"
    exit $?
fi

NOBROWSER=""
[ "${1:-}" = "--no-browser" ] && NOBROWSER="--no-browser"
[ "${ICECORE_NO_BROWSER:-}" = "1" ] && NOBROWSER="--no-browser"
if [ -z "$NOBROWSER" ] && [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
    NOBROWSER="--no-browser"   # no screen (a server, ssh, CI): print the address instead
    NOSCREEN=1
fi

# ---------- the folder ----------
IC_HOME="${ICECORE_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/icecore}"
mkdir -p -- "$IC_HOME/logs" "$IC_HOME/data" 2>/dev/null || {
    echo "icecore could not create its folder: $IC_HOME"
    echo "What to try: set ICECORE_HOME to a folder you can write to and run this again."
    exit 1
}
IC_HOME=$(cd -- "$IC_HOME" && pwd)
UVDIR="$IC_HOME/uv"; UVEXE="$IC_HOME/uv/uv"; APP="$IC_HOME/app"; LLAMA="$IC_HOME/llama"; PROBE="$IC_HOME/probe"
LOGS="$IC_HOME/logs"; DL="$IC_HOME/downloads"; LOG="$IC_HOME/logs/start.log"
printf '\n===== icecore start script, %s =====\n' "$(date)" >>"$LOG"
say "icecore: everything lives in $IC_HOME"
say "(the full log is $LOG)"

# uv keeps its Python and its cache inside the icecore folder, and never touches the rest of the system
export UV_PYTHON_INSTALL_DIR="$IC_HOME/python" UV_CACHE_DIR="$IC_HOME/cache" UV_MANAGED_PYTHON=1 UV_NO_CONFIG=1
export UV_PYTHON_INSTALL_BIN=0 UV_NO_PROGRESS=1

if command -v curl >/dev/null 2>&1; then
    download() { curl -fL --retry 3 --retry-delay 3 --connect-timeout 30 --progress-bar -o "$1" "$2"; }
elif command -v wget >/dev/null 2>&1; then
    download() { wget -nv -O "$1" "$2"; }
else
    failed "Neither curl nor wget is installed. Install one (for example: sudo apt install curl) and run this again."
fi
for tool in sha256sum tar; do
    command -v "$tool" >/dev/null 2>&1 || failed "The '$tool' command is missing. Install it (coreutils / tar) and run this again."
done

fetch() {  # fetch KEY DEST: download PIN_<KEY>_URL, check PIN_<KEY>_SHA, unpack into DEST
    local key=$1 dest=$2 name url sha file x src
    eval "name=\${PIN_${key}_NAME}; url=\${PIN_${key}_URL}; sha=\${PIN_${key}_SHA}"
    file="$DL/$name"; x="$DL/x-$key"
    if [ "${ICECORE_TEST_BAD_SHA:-}" = "$key" ] || [ "${ICECORE_TEST_BAD_SHA:-}" = "$name" ]; then
        sha=$BAD_SHA
        say "  TEST: expecting a wrong sha256 for $name on purpose (ICECORE_TEST_BAD_SHA)."
    fi
    mkdir -p -- "$DL"
    if [ -f "$file" ] && [ "$(sha_of "$file")" = "$sha" ]; then
        say "  $name was already downloaded."
    else
        say "  Downloading $name ..."
        echo "$(date +%H:%M:%S) from $url" >>"$LOG"
        if ! download "$file" "$url"; then
            rm -f -- "$file"
            FAIL_HINT="Downloading $name failed. Check the internet connection (and any proxy or firewall) and run this again."
            return 1
        fi
        if ! check_sha "$file" "$sha" "$name"; then
            FAIL_HINT="A download did not match its published sha256 and was refused. Run this again; if it happens again, the download was changed somewhere on the way: do not use it, and report it."
            return 1
        fi
    fi
    say "  Unpacking $name ..."
    rm -rf -- "$x"; mkdir -p -- "$x"
    if ! tar -xzf "$file" -C "$x" >>"$LOG" 2>&1; then
        FAIL_HINT="Unpacking a download failed (is the disk full?)."
        return 1
    fi
    src="$x"
    # an archive with one top folder: take what is inside it
    if [ "$(ls -A "$x" | wc -l)" = "1" ] && [ -d "$x/$(ls -A "$x")" ]; then src="$x/$(ls -A "$x")"; fi
    mkdir -p -- "$dest"
    if ! cp -a "$src/." "$dest/" >>"$LOG" 2>&1; then
        FAIL_HINT="Moving the unpacked files into place failed (is the disk full?)."
        return 1
    fi
    rm -rf -- "$x" "$file"
    return 0
}

devices() {  # devices KIND: 0 when llama-server --list-devices shows a KIND0 device
    "$LLAMA/llama-server" --list-devices >"$LOGS/devices.txt" 2>&1
    cat "$LOGS/devices.txt" >>"$LOG"
    grep -q "${1}[0-9]" "$LOGS/devices.txt"
}

# ---------- step 1: uv ----------
say ""
say "Step 1 of 4: uv, which runs the icecore helper with its own Python"
if [ -x "$UVEXE" ]; then
    say "  uv is already set up."
else
    fetch UV "$UVDIR" || failed
    [ -x "$UVEXE" ] || failed "uv was not in the uv download."
fi
if "$UVEXE" python find 3.12 >/dev/null 2>&1; then
    say "  Python 3.12 for icecore is already set up."
else
    say "  uv is fetching its own Python 3.12 into the icecore folder ..."
    "$UVEXE" python install 3.12 --no-bin >>"$LOG" 2>&1 \
        || failed "uv could not fetch Python 3.12. Check the internet connection and try again."
    say "  Python 3.12 is ready."
fi

# ---------- step 2: the icecore helper and pages ----------
say ""
say "Step 2 of 4: the icecore helper and pages"
if [ -n "${ICECORE_SOURCE:-}" ]; then
    SRC=$(cd -- "$ICECORE_SOURCE" 2>/dev/null && pwd) || failed "ICECORE_SOURCE is not a folder: $ICECORE_SOURCE"
    [ -f "$SRC/helper/icecore/__main__.py" ] \
        || failed "ICECORE_SOURCE does not point to an icecore checkout (no helper/icecore/__main__.py in it)."
    say "  Copying the helper from the local checkout $SRC"
    if [ ! -f "$SRC/web/dist/index.html" ]; then
        if [ -f "$SRC/tools/build.py" ]; then
            say "  Building the pages first (tools/build.py) ..."
            (cd -- "$SRC" && "$UVEXE" run --no-project --python 3.12 python tools/build.py) >>"$LOG" 2>&1 \
                || say "  Note: building the pages failed (see the log); the helper will say the pages are missing."
        else
            say "  Note: the pages are not built yet and tools/build.py is missing; the helper will say so."
        fi
    fi
    rm -rf -- "$APP/helper" "$APP/web/dist"
    mkdir -p -- "$APP/helper" "$APP/web"
    cp -a "$SRC/helper/." "$APP/helper/" || failed "Copying the helper failed."
    find "$APP/helper" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
    if [ -d "$SRC/web/dist" ]; then cp -a "$SRC/web/dist" "$APP/web/dist" || failed "Copying the pages failed."; fi
    cp -f "$SRC/pyproject.toml" "$APP/pyproject.toml"
    [ -f "$SRC/pins.json" ] && cp -f "$SRC/pins.json" "$APP/pins.json"
    say "  The helper is in place."
elif [ -f "$APP/helper/icecore/__main__.py" ]; then
    say "  The helper is already set up."
elif [ -z "$PIN_APP_URL" ]; then
    say "  The icecore helper is not released yet, so there is nothing to download."
    failed "Until the release exists, set ICECORE_SOURCE to a local copy of the icecore-dev repository and run this again."
else
    fetch APP "$APP" || failed
fi

# ---------- step 3: llama.cpp ----------
say ""
say "Step 3 of 4: llama.cpp build $PIN_LLAMA_BUILD (the official build that runs the models)"
if [ -f "$LLAMA/icecore-build.txt" ] && [ -x "$LLAMA/llama-server" ]; then
    say "  llama.cpp is already set up."
else
    rm -rf -- "$LLAMA"
    BACKEND="${ICECORE_BACKEND:-}"
    if [ -z "$BACKEND" ]; then
        if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
            say "  An NVIDIA card answered (nvidia-smi), so this is the CUDA build plus its runtime."
            BACKEND=cuda
        else
            say "  No NVIDIA card answered (nvidia-smi), so trying the Vulkan build."
            BACKEND=vulkan
        fi
    fi
    if [ "$BACKEND" = "cuda" ]; then
        fetch CUDA "$LLAMA" || failed
        fetch CUDART "$LLAMA" || failed
        if ! devices CUDA; then
            say "  The CUDA build found no card (the NVIDIA driver may be too old for it), so trying the Vulkan build."
            rm -rf -- "$LLAMA"; BACKEND=vulkan
        fi
    fi
    if [ "$BACKEND" = "vulkan" ]; then
        fetch VULKAN "$LLAMA" || failed
        if ! devices Vulkan; then
            say "  The Vulkan build found no card, so using the CPU build."
            rm -rf -- "$LLAMA"; BACKEND=cpu
        fi
    fi
    if [ "$BACKEND" = "cpu" ]; then
        fetch CPU "$LLAMA" || failed
    fi
    [ -x "$LLAMA/llama-server" ] || failed "llama-server was not in the llama.cpp download."
    echo "$PIN_LLAMA_BUILD $BACKEND" >"$LLAMA/icecore-build.txt"
    say "  llama.cpp $PIN_LLAMA_BUILD ($BACKEND) is ready."
fi
if [ ! -x "$PROBE/icecore-probe" ]; then
    if [ -z "$PIN_PROBE_URL" ]; then
        say "  icecore-probe is not released yet; the pages that need it will say so."
    else
        fetch PROBE "$PROBE" || failed
    fi
fi

# ---------- step 4: start ----------
rm -rf -- "$DL"
# a copy of this script in the icecore folder, for the menu and desktop shortcut (and to start icecore again later)
SELF=$(readlink -f -- "$0" 2>/dev/null || echo "$0")
if [ "$SELF" != "$IC_HOME/icecore-linux.sh" ] && [ -f "$SELF" ]; then cp -f -- "$SELF" "$IC_HOME/icecore-linux.sh"; fi
if [ "${ICECORE_NO_SHORTCUT:-}" != "1" ] && [ ! -f "$IC_HOME/data/shortcut.txt" ]; then
    PYTHONPATH="$APP/helper" "$UVEXE" run --offline --no-project --python 3.12 python -m icecore.shortcut \n        --home "$IC_HOME" --script "$IC_HOME/icecore-linux.sh" --icon "$APP/helper/icecore/icons/icecore.png" >>"$LOG" 2>&1
    if [ -f "$IC_HOME/data/shortcut.txt" ]; then
        say "  Added icecore to your applications menu (and your desktop, if you have one)."
    else
        say "  No shortcut was made (see the log). Start icecore again with: bash $IC_HOME/icecore-linux.sh"
    fi
fi
say ""
say "Step 4 of 4: starting icecore (it serves on 127.0.0.1 only: nothing on the network can reach it)"
if [ -n "${NOSCREEN:-}" ]; then
    say "  No screen found, so no browser opens: open the address it prints below in a browser on this machine"
    say "  (from another machine: first run ssh -L PORT:127.0.0.1:PORT to this one, with the port it prints)."
elif [ -n "$NOBROWSER" ]; then
    say "  It prints its address below. Open that address in your browser."
else
    say "  It prints its address below and opens it in your browser."
fi
say "  To stop icecore, press Ctrl+C here."
cd -- "$IC_HOME" || failed "Could not enter $IC_HOME."
export PYTHONPATH="$APP/helper" ICECORE_HOME="$IC_HOME" UV_OFFLINE=1
echo "$(date +%H:%M:%S) helper: uv run --no-project --python 3.12 python -m icecore --home $IC_HOME $NOBROWSER" >>"$LOG"
"$UVEXE" run --no-project --python 3.12 python -m icecore --home "$IC_HOME" $NOBROWSER
RC=$?
echo "$(date +%H:%M:%S) helper stopped, exit code $RC" >>"$LOG"
[ "$RC" = "0" ] || [ "$RC" = "130" ] || failed "The helper stopped with an error (exit code $RC); its message is above."
exit 0
