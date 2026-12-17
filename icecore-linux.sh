#!/usr/bin/env bash
# icecore start script for Linux. Run it with:  bash icecore-linux.sh
# First run: sets up one folder (~/.local/share/icecore, or ICECORE_HOME) with uv, the icecore helper and the
# official llama.cpp build for your card, then starts icecore and opens it in your browser (or prints the address
# when there is no screen). Later runs only start it. No root needed. To uninstall, delete that folder.
# Needs: curl or wget, sha256sum, tar (all standard), and libgomp for llama.cpp (the script says so if it's missing).
#
# Options (for testing):  --no-browser               don't open the browser (or ICECORE_NO_BROWSER=1)
#                         --check-file FILE SHA256   only run the sha256 check on FILE (wrong = file deleted)
# Environment:  ICECORE_HOME     the folder to use
#               ICECORE_SOURCE   a local icecore checkout to copy the helper from (until the release exists)
#               ICECORE_BACKEND  cuda, vulkan or cpu: use that llama.cpp build (also switches an existing install)
#               ICECORE_CHECK_SECONDS  how long the card may take to answer the test of the CUDA build (120)
#               ICECORE_NO_SHORTCUT=1 don't add the menu and desktop shortcut on the first run
#               ICECORE_TEST_BAD_SHA  tests only: treat this download (UV, CUDA, ... or its file name) as having a
#                                     wrong sha256, to prove it is refused
#               ICECORE_TEST_CARD_CHECK  tests only: fail, crash, hang or memory: make the card test end that way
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
PIN_APP_URL='https://github.com/HoboStank/icecore/releases/download/v1.3.0/icecore-app.tar.gz'
PIN_APP_SHA='4cd79be6dab69a66c1cad51a56c5bda86e6539c761631fcbf5ad04965d7af8cb'
PIN_PROBE_NAME='icecore-probe-linux-x64.tar.gz'
PIN_PROBE_URL='https://github.com/HoboStank/icecore/releases/download/v1.3.0/icecore-probe-linux-x64.tar.gz'
PIN_PROBE_SHA='bba633cc3255c9d22ae63886e495dc48669a3a0cc0642916f81913480fdc797f'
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

starts() {  # 0 = the llama.cpp build in $LLAMA starts here; 1 = it doesn't, and FAIL_HINT says what to do (#45)
    local rc first                      # MISSING is the library this Linux lacks, or empty when that isn't the reason
    MISSING=""
    ("$LLAMA/llama-server" --version; exit $?) >"$LOGS/starts.txt" 2>&1
    rc=$?
    [ "$rc" = "0" ] && return 0
    echo "$(date +%H:%M:%S) llama-server --version: exit code $rc" >>"$LOG"
    cat "$LOGS/starts.txt" >>"$LOG"
    MISSING=$(sed -n 's/.*error while loading shared libraries: \([^:]*\): cannot open.*/\1/p' "$LOGS/starts.txt" | head -n 1)
    case "$MISSING" in libggml*|libllama*|libmtmd*) MISSING="" ;; esac   # llama.cpp's own: the build is damaged
    if [ -n "$MISSING" ]; then
        FAIL_HINT="$(library_hint "$MISSING")"$'\n'
    else
        first=$(grep -m 1 . "$LOGS/starts.txt")
        FAIL_HINT="llama.cpp itself does not start on this PC (${first:-it said nothing, exit code $rc}). Please report it with the log: https://github.com/HoboStank/icecore/issues"
    fi
    return 1
}

library_hint() {  # library_hint LIBRARY: what to type to get it. Package names checked on each distribution's own site
    local get="" root="sudo "
    [ "$(id -u)" = "0" ] && root=""     # in a container you often are root, and there is no sudo
    if [ "$1" = "libgomp.so.1" ]; then
        if command -v apt-get >/dev/null 2>&1; then get="${root}apt update && ${root}apt install libgomp1"   # Debian, Ubuntu, Mint
        elif command -v zypper >/dev/null 2>&1; then get="${root}zypper install libgomp1"                    # openSUSE
        elif command -v dnf >/dev/null 2>&1; then get="${root}dnf install libgomp"                           # Fedora
        elif command -v pacman >/dev/null 2>&1; then get="${root}pacman -S libgomp"                          # Arch
        fi
    fi
    if [ -n "$get" ]; then
        printf 'install the missing library. Type this line and press Enter:\n\n    %s\n\nThen start icecore again:\n\n    bash %q\n' "$get" "$0"
    else
        printf 'install the package of your Linux that has %s in it, then start icecore again:\n\n    bash %q\n' "$1" "$0"
    fi
}

say_missing() {
    say "  llama.cpp can't start: the library $MISSING is not installed on this Linux, and every llama.cpp build needs it."
    say "  This says nothing about your graphics card or its driver: they have not been tested yet."
}

unpack() {  # unpack BACKEND: get that build into $LLAMA, unless an earlier start already did, and start it once
    if [ "$(cat "$LLAMA/icecore-unpacked.txt" 2>/dev/null)" = "$PIN_LLAMA_BUILD $1" ]; then
        say "  The $1 build was already downloaded."
    else
        rm -rf -- "$LLAMA"
        case "$1" in
            cuda) fetch CUDA "$LLAMA" && fetch CUDART "$LLAMA" || return 1 ;;
            vulkan) fetch VULKAN "$LLAMA" || return 1 ;;
            cpu) fetch CPU "$LLAMA" || return 1 ;;
        esac
        if [ ! -x "$LLAMA/llama-server" ]; then FAIL_HINT="llama-server was not in the llama.cpp download."; return 1; fi
        echo "$PIN_LLAMA_BUILD $1" >"$LLAMA/icecore-unpacked.txt"
    fi
    starts && return 0
    # every build starts the same way, so another one would not help
    if [ -n "$MISSING" ]; then say_missing; else rm -f -- "$LLAMA/icecore-unpacked.txt"; fi
    return 1
}

devices() {  # devices KIND: 0 when llama-server --list-devices shows a KIND0 device
    "$LLAMA/llama-server" --list-devices >"$LOGS/devices.txt" 2>&1
    cat "$LOGS/devices.txt" >>"$LOG"
    grep -q "${1}[0-9]" "$LOGS/devices.txt"
}

is_current() {  # is_current KEY DIR: 0 when DIR holds the pinned download (or a copy from ICECORE_SOURCE)
    local have want
    have=$(cat "$2/icecore-pin.txt" 2>/dev/null)
    eval "want=\${PIN_${1}_SHA}"
    [ "$have" = "source" ] || { [ -n "$have" ] && [ "$have" = "$want" ]; }
}

update() {  # update KEY DIR: replace DIR with the pinned download, or leave DIR as it is and return 1
    local sha
    eval "sha=\${PIN_${1}_SHA}"
    rm -rf -- "$2.new" "$2.old"
    if fetch "$1" "$2.new" && echo "$sha" >"$2.new/icecore-pin.txt"; then
        if [ ! -e "$2" ] || mv -- "$2" "$2.old"; then
            if mv -- "$2.new" "$2"; then rm -rf -- "$2.old"; return 0; fi
            [ -e "$2.old" ] && mv -- "$2.old" "$2"
        fi
        FAIL_HINT="Moving the unpacked files into place failed."
    fi
    rm -rf -- "$2.new"
    return 1
}

# A card being listed only means the driver knows its name. This makes the build compute something on it.
check_card() {  # 0 = the CUDA build computes on the card; 1 = it can't; 2 = the test can't tell. WHY says why.
    local limit=${ICECORE_CHECK_SECONDS:-120} libs="$LLAMA${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" rc
    case "$limit" in [1-9]|[1-9][0-9]|[1-9][0-9][0-9]) ;; *) limit=120 ;; esac   # not a number of seconds
    WHY=""
    rm -f -- "$LOGS/card-check.json" "$LOGS/card-check-why.txt"
    # first without the card: a probe that can't start, or is too old for this test, says nothing about the card
    if ! LD_LIBRARY_PATH="$libs" "$PROBE/icecore-probe" help 2>>"$LOG" | grep -q '"check"'; then
        WHY="this icecore-probe can't run the test"
        return 2
    fi
    say "  Testing that the CUDA build can really compute on the card (usually a second or two, $limit at most) ..."
    (LD_LIBRARY_PATH="$libs" timeout -k 5 $((limit + 10)) "$PROBE/icecore-probe" check --backend CUDA \
        --seconds "$limit" --llama-dir "$LLAMA" --out "$LOGS/card-check.json" --why "$LOGS/card-check-why.txt"
     exit $?) >>"$LOG" 2>&1   # the "exit" keeps bash's own words about a crash in the log, off the screen
    rc=$?
    echo "$(date +%H:%M:%S) card test: exit code $rc" >>"$LOG"
    cat "$LOGS/card-check.json" >>"$LOG" 2>/dev/null
    if [ "$rc" = "0" ] && grep -q '"ok": true' "$LOGS/card-check.json" 2>/dev/null; then
        say "  The CUDA build works on the card."
        date >"$LLAMA/icecore-card-check.txt"   # remembered: later starts don't test again
        return 0
    fi
    WHY=$(head -n 1 "$LOGS/card-check-why.txt" 2>/dev/null)
    [ "$rc" = "3" ] && return 2
    case "$rc" in 124|137) WHY="${WHY:-it gave no answer within $limit seconds}" ;; esac
    WHY="${WHY:-the test crashed}"
    return 1
}

driver_hint() {  # the card test says the driver is too old for this build: say which driver would do (#30)
    case "$WHY" in *"driver is too old"*) ;; *) return 0 ;; esac
    local have need
    # nvidia-smi shows "CUDA Version: 13.2", newer ones "CUDA UMD Version: 13.3" (seen with driver 610.88). Unless both
    # numbers are clear and the driver's is the lower one, this says nothing: no hint is better than a wrong one.
    have=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9][0-9]*\.[0-9][0-9]*\)[ |.].*/\2/p' | head -n 1)
    need=$(printf '%s' "$PIN_CUDA_NAME" | sed -n 's/.*-cuda-\([0-9][0-9]*\.[0-9][0-9]*\)[-.].*/\1/p')
    [ -n "$have" ] && [ -n "$need" ] || return 0
    [ "${have%.*}" -lt "${need%.*}" ] || { [ "${have%.*}" -eq "${need%.*}" ] && [ "${have#*.}" -lt "${need#*.}" ]; } || return 0
    say "  Your NVIDIA driver goes up to CUDA $have, and this build is made with CUDA $need. With a driver whose"
    say "  nvidia-smi shows CUDA Version (or CUDA UMD Version) $need or higher, the CUDA build can work here."
}

check_cuda() {  # 0 = use the CUDA build; 1 = it can't compute on the card, so use another one
    check_card
    case $? in
        0) return 0 ;;
        2) say "  The CUDA build could not be tested on the card ($WHY). Using it; the next start tests it again."
           return 0 ;;
    esac
    if [ "$ASKED" = "cuda" ]; then
        say "  Warning: the CUDA build can't compute on your card ($WHY), so models won't run on it."
        say "  It stays because you asked for it (ICECORE_BACKEND=cuda). To switch, start icecore with ICECORE_BACKEND=vulkan."
        driver_hint
        return 0
    fi
    say "  The CUDA build sees your card but can't compute on it ($WHY), so trying the Vulkan build."
    driver_hint
    return 1
}

install_llama() {  # install_llama BACKEND: set up that build in $LLAMA, or the next one that works here
    BACKEND=$1
    if [ "$BACKEND" = "cuda" ]; then
        unpack cuda || return 1
        if devices CUDA; then
            check_cuda || BACKEND=vulkan
        elif [ "$ASKED" = "cuda" ]; then
            say "  Warning: the CUDA build found no card. It stays because you asked for it (ICECORE_BACKEND=cuda)."
        else
            say "  The CUDA build found no card (the NVIDIA driver may be too old for it), so trying the Vulkan build."
            BACKEND=vulkan
        fi
        [ "$BACKEND" = "cuda" ] || rm -rf -- "$LLAMA"
    fi
    if [ "$BACKEND" = "vulkan" ]; then
        unpack vulkan || return 1
        if ! devices Vulkan; then
            say "  The Vulkan build found no card, so using the CPU build."
            rm -rf -- "$LLAMA"; BACKEND=cpu
        fi
    fi
    if [ "$BACKEND" = "cpu" ]; then
        unpack cpu || return 1
    fi
    [ -n "$ASKED" ] && echo "$ASKED" >"$LLAMA/icecore-asked.txt"
    date >"$LLAMA/icecore-started.txt"   # remembered: this build was chosen by programs that really ran
    echo "$PIN_LLAMA_BUILD $BACKEND" >"$LLAMA/icecore-build.txt"
    say "  llama.cpp $PIN_LLAMA_BUILD ($BACKEND) is ready."
}

switch_llama() {  # switch_llama BACKEND: replace a working folder; if that fails, the old build comes back
    if ! mv -- "$LLAMA" "$LLAMA.old"; then
        say "  The $INSTALLED build could not be moved aside, so it stays for now."
        return
    fi
    if install_llama "$1"; then
        rm -rf -- "$LLAMA.old"
    else
        rm -rf -- "$LLAMA"; mv -- "$LLAMA.old" "$LLAMA"
        say "  That did not work: $FAIL_HINT"
        say "  The $INSTALLED build is back in place, and icecore starts with it. The next start tries again."
        FAIL_HINT=""
    fi
}

choose() {  # WANT = the build to try first on this PC
    WANT=$ASKED
    [ -n "$WANT" ] && return
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        say "  An NVIDIA card answered (nvidia-smi), so this is the CUDA build plus its runtime."
        WANT=cuda
    else
        say "  No NVIDIA card answered (nvidia-smi), so trying the Vulkan build."
        WANT=vulkan
    fi
}

chosen_blind() {  # 1.3.0 and older took a build that could not start for "no card" and ended on the CPU build (#45)
    [ ! -f "$LLAMA/icecore-started.txt" ] && [ "$INSTALLED" != "cuda" ] && [ -z "$ASKED" ] \
        && [ ! -f "$LLAMA/icecore-asked.txt" ] && grep -q "llama-server: error while loading shared libraries" "$LOG"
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
    echo source >"$APP/icecore-pin.txt"
    say "  The helper is in place."
elif [ -f "$APP/helper/icecore/__main__.py" ] && { [ -z "$PIN_APP_URL" ] || is_current APP "$APP"; }; then
    say "  The helper is already set up."
elif [ -f "$APP/helper/icecore/__main__.py" ]; then
    say "  This script brings another version of the helper, so updating it."
    if ! update APP "$APP"; then say "  The helper could not be updated, so the one already here stays. $FAIL_HINT"; FAIL_HINT=""; fi
elif [ -z "$PIN_APP_URL" ]; then
    say "  The icecore helper is not released yet, so there is nothing to download."
    failed "Until the release exists, set ICECORE_SOURCE to a local copy of the icecore-dev repository and run this again."
else
    update APP "$APP" || failed
fi

# ---------- step 3: llama.cpp ----------
say ""
say "Step 3 of 4: llama.cpp build $PIN_LLAMA_BUILD (the official build that runs the models)"
# icecore-probe first: it tests whether the CUDA build can compute on the card
if [ -z "$PIN_PROBE_URL" ]; then
    [ -x "$PROBE/icecore-probe" ] || say "  icecore-probe is not released yet; the pages that need it will say so."
elif [ ! -x "$PROBE/icecore-probe" ]; then
    update PROBE "$PROBE" || failed
elif ! is_current PROBE "$PROBE"; then
    say "  This script brings another version of icecore-probe, so updating it."
    if ! update PROBE "$PROBE"; then say "  icecore-probe could not be updated, so the one already here stays. $FAIL_HINT"; FAIL_HINT=""; fi
fi
ASKED=$(printf '%s' "${ICECORE_BACKEND:-}" | tr 'A-Z' 'a-z')
case "$ASKED" in
    ""|cuda|vulkan|cpu) ;;
    *) say "  ICECORE_BACKEND is '$ASKED', which is not cuda, vulkan or cpu, so icecore chooses by itself."; ASKED="" ;;
esac
# a switch that was interrupted (the window was closed): the old build comes back
if [ -d "$LLAMA.old" ]; then
    if [ -f "$LLAMA/icecore-build.txt" ]; then rm -rf -- "$LLAMA.old"; else rm -rf -- "$LLAMA"; mv -- "$LLAMA.old" "$LLAMA"; fi
fi
if [ -f "$LLAMA/icecore-build.txt" ] && [ -x "$LLAMA/llama-server" ]; then
    INSTALLED=$(cut -d' ' -f2 "$LLAMA/icecore-build.txt")
    if ! starts; then
        if [ -n "$MISSING" ]; then say_missing; failed; fi
        say "  The $INSTALLED build that is set up does not start any more, so setting up llama.cpp again."
        FAIL_HINT=""
        rm -rf -- "$LLAMA"
        choose
        install_llama "$WANT" || failed
    elif [ -n "$ASKED" ] && [ "$ASKED" != "$INSTALLED" ] && [ "$ASKED" != "$(cat "$LLAMA/icecore-asked.txt" 2>/dev/null)" ]; then
        say "  The $INSTALLED build is set up, but you asked for $ASKED (ICECORE_BACKEND), so switching."
        switch_llama "$ASKED"
    elif chosen_blind; then
        say "  The $INSTALLED build was chosen when llama.cpp could not start on this PC. Now it can, so choosing again."
        choose
        switch_llama "$WANT"
    elif [ "$INSTALLED" = "cuda" ] && [ ! -f "$LLAMA/icecore-card-check.txt" ] && ! check_cuda; then
        switch_llama vulkan
    else
        [ -f "$LLAMA/icecore-started.txt" ] || date >"$LLAMA/icecore-started.txt"
        say "  llama.cpp is already set up."
    fi
else
    choose
    install_llama "$WANT" || failed
fi

# ---------- step 4: start ----------
rm -rf -- "$DL"
# a copy of this script in the icecore folder, for the menu and desktop shortcut (and to start icecore again later)
SELF=$(readlink -f -- "$0" 2>/dev/null || echo "$0")
if [ "$SELF" != "$IC_HOME/icecore-linux.sh" ] && [ -f "$SELF" ]; then cp -f -- "$SELF" "$IC_HOME/icecore-linux.sh"; fi
if [ "${ICECORE_NO_SHORTCUT:-}" != "1" ] && [ ! -f "$IC_HOME/data/shortcut.txt" ]; then
    PYTHONPATH="$APP/helper" "$UVEXE" run --offline --no-project --python 3.12 python -m icecore.shortcut \
        --home "$IC_HOME" --script "$IC_HOME/icecore-linux.sh" --icon "$APP/helper/icecore/icons/icecore.png" >>"$LOG" 2>&1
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
