@echo off
rem icecore start script for Windows. Double-click it.
rem First run: sets up one folder (%LOCALAPPDATA%\icecore, or ICECORE_HOME) with uv, the icecore helper and the
rem official llama.cpp build for your card, then starts icecore and opens it in your browser.
rem Later runs only start it. No admin rights. To uninstall, delete that folder.
rem It uses only tools Windows already has: curl.exe, tar.exe, certutil, robocopy.
rem
rem Options (for testing):  --no-browser               don't open the browser (or set ICECORE_NO_BROWSER=1)
rem                         --check-file FILE SHA256   only run the sha256 check on FILE (wrong = file deleted)
rem Environment:  ICECORE_HOME     the folder to use
rem               ICECORE_SOURCE   a local icecore checkout to copy the helper from (until the release exists)
rem               ICECORE_BACKEND  cuda, vulkan or cpu: use that llama.cpp build (also switches an existing install)
rem               ICECORE_CHECK_SECONDS  how long the card may take to answer the test of the CUDA build (120)
rem               ICECORE_TEST_BAD_SHA  tests only: treat this download (UV, CUDA, ... or its file name) as
rem                                     having a wrong sha256, to prove it is refused
rem               ICECORE_TEST_CARD_CHECK  tests only: fail, crash, hang or memory: make the card test end that way
rem               ICECORE_NO_PAUSE=1    don't wait for a key after an error
rem               ICECORE_TEST_NO_VCRUNTIME=1  tests only: act as if Microsoft's C++ runtime were missing
rem               ICECORE_NO_SHORTCUT=1 don't make the desktop shortcut on the first run
setlocal EnableExtensions DisableDelayedExpansion
title icecore

rem --- pins (written by scripts/sync_pins.py from pins.json; do not edit by hand) ---
set "PIN_UV_VERSION=0.13.13"
set "PIN_LLAMA_BUILD=b13019"
set "PIN_UV_NAME=uv-x86_64-pc-windows-msvc.zip"
set "PIN_UV_URL=https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-pc-windows-msvc.zip"
set "PIN_UV_SHA=b656d0fee47bfac6d2656743c74131b248aaadcfa7359fa0b0c05b07d8ed576a"
set "PIN_CUDA_NAME=llama-b13019-bin-win-cuda-13.5-x64.zip"
set "PIN_CUDA_URL=https://github.com/ggml-org/llama.cpp/releases/download/b13019/llama-b13019-bin-win-cuda-13.5-x64.zip"
set "PIN_CUDA_SHA=18cc9e58f912cc0fe21f2524b5585ffb9666d04904289b5e4c4cc6929c2d1d9e"
set "PIN_CUDART_NAME=cudart-llama-bin-win-cuda-13.5-x64.zip"
set "PIN_CUDART_URL=https://github.com/ggml-org/llama.cpp/releases/download/b13019/cudart-llama-bin-win-cuda-13.5-x64.zip"
set "PIN_CUDART_SHA=c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"
set "PIN_VULKAN_NAME=llama-b13019-bin-win-vulkan-x64.zip"
set "PIN_VULKAN_URL=https://github.com/ggml-org/llama.cpp/releases/download/b13019/llama-b13019-bin-win-vulkan-x64.zip"
set "PIN_VULKAN_SHA=3acafdd9467e7f0e5bac41274ea1da85245a3e5535c728d406988f75d3f2daef"
set "PIN_CPU_NAME=llama-b13019-bin-win-cpu-x64.zip"
set "PIN_CPU_URL=https://github.com/ggml-org/llama.cpp/releases/download/b13019/llama-b13019-bin-win-cpu-x64.zip"
set "PIN_CPU_SHA=f28f04c9b7f127ac0ab0c2cb2cc0fc602fc8bd395a3876192c81bacc98fbc6f4"
set "PIN_APP_NAME=icecore-app.tar.gz"
set "PIN_APP_URL=https://github.com/HoboStank/icecore/releases/download/v1.3.0/icecore-app.tar.gz"
set "PIN_APP_SHA=4cd79be6dab69a66c1cad51a56c5bda86e6539c761631fcbf5ad04965d7af8cb"
set "PIN_PROBE_NAME=icecore-probe-windows-x64.zip"
set "PIN_PROBE_URL=https://github.com/HoboStank/icecore/releases/download/v1.3.0/icecore-probe-windows-x64.zip"
set "PIN_PROBE_SHA=269085e738ee95be5b78b74a5168fd216d067f76b486173c2353885e5d85d9e1"
rem --- end pins ---

if /i "%~1"=="--check-file" goto :mode_check_file

set "NOBROWSER="
if /i "%~1"=="--no-browser" set "NOBROWSER=--no-browser"
if "%ICECORE_NO_BROWSER%"=="1" set "NOBROWSER=--no-browser"

rem ---------- the folder ----------
if not defined LOCALAPPDATA set "LOCALAPPDATA=%USERPROFILE%\AppData\Local"
set "IC_HOME=%LOCALAPPDATA%\icecore"
if defined ICECORE_HOME set "IC_HOME=%ICECORE_HOME%"
if "%IC_HOME:~-1%"=="\" set "IC_HOME=%IC_HOME:~0,-1%"
for %%I in ("%IC_HOME%") do set "IC_HOME=%%~fI"
set "UVDIR=%IC_HOME%\uv"
set "UVEXE=%IC_HOME%\uv\uv.exe"
set "APP=%IC_HOME%\app"
set "LLAMA=%IC_HOME%\llama"
set "PROBE=%IC_HOME%\probe"
set "LOGS=%IC_HOME%\logs"
set "DL=%IC_HOME%\downloads"
set "LOG=%IC_HOME%\logs\start.log"
set "FAIL_HINT="

if not exist "%LOGS%" mkdir "%LOGS%" 2>nul
if not exist "%LOGS%" goto :fail_folder
if not exist "%IC_HOME%\data" mkdir "%IC_HOME%\data"
>>"%LOG%" echo(
>>"%LOG%" echo(===== icecore start script, %DATE% %TIME% =====
call :say "icecore: everything lives in %IC_HOME%"
call :say "(the full log is %LOG%)"

rem ---------- Microsoft's Visual C++ runtime ----------
rem llama.cpp's Windows builds (and icecore-probe) need it, and their zips don't include it. Most PCs have it
rem (games and many apps install it); a fresh Windows may not. Without it every llama.cpp build would fail its card
rem check below and icecore would wrongly settle for the CPU build, so look first and say what to get.
set "VC_MISSING="
for %%D in (msvcp140.dll vcruntime140.dll vcruntime140_1.dll) do if not exist "%SystemRoot%\System32\%%D" set "VC_MISSING=%%D"
if "%ICECORE_TEST_NO_VCRUNTIME%"=="1" set "VC_MISSING=msvcp140.dll (TEST: ICECORE_TEST_NO_VCRUNTIME)"
if defined VC_MISSING (
  call :say ""
  call :say "Microsoft's Visual C++ runtime is missing on this PC (%VC_MISSING% was not found), and llama.cpp needs it."
  set "FAIL_HINT=get it from Microsoft at https://aka.ms/vc14/vc_redist.x64.exe , install it, then start icecore again."
  goto :failed
)

rem uv keeps its Python and its cache inside the icecore folder, and never touches the rest of the PC
set "UV_PYTHON_INSTALL_DIR=%IC_HOME%\python"
set "UV_CACHE_DIR=%IC_HOME%\cache"
set "UV_MANAGED_PYTHON=1"
set "UV_NO_CONFIG=1"
set "UV_PYTHON_INSTALL_BIN=0"
set "UV_PYTHON_INSTALL_REGISTRY=0"
set "UV_NO_PROGRESS=1"

set "CURL=%SystemRoot%\System32\curl.exe"
if not exist "%CURL%" set "CURL=curl.exe"
set "TAR=%SystemRoot%\System32\tar.exe"
if not exist "%TAR%" set "TAR=tar.exe"
"%CURL%" --version >nul 2>&1
if errorlevel 1 (
  set "FAIL_HINT=Windows' own curl.exe was not found. It comes with Windows 10 (1803) and later; update Windows and try again."
  goto :failed
)

rem ---------- step 1: uv ----------
call :say ""
call :say "Step 1 of 4: uv, which runs the icecore helper with its own Python"
if exist "%UVEXE%" (
  call :say "  uv is already set up."
  goto :uv_python
)
call :fetch UV "%UVDIR%"
if errorlevel 1 goto :failed
if not exist "%UVEXE%" (
  set "FAIL_HINT=uv.exe was not in the uv download."
  goto :failed
)
:uv_python
"%UVEXE%" python find 3.12 >nul 2>&1
if not errorlevel 1 (
  call :say "  Python 3.12 for icecore is already set up."
  goto :step2
)
call :say "  uv is fetching its own Python 3.12 into the icecore folder ..."
"%UVEXE%" python install 3.12 --no-bin --no-registry >>"%LOG%" 2>&1
if errorlevel 1 (
  set "FAIL_HINT=uv could not fetch Python 3.12. Check the internet connection and try again."
  goto :failed
)
call :say "  Python 3.12 is ready."

rem ---------- step 2: the icecore helper and pages ----------
:step2
call :say ""
call :say "Step 2 of 4: the icecore helper and pages"
if defined ICECORE_SOURCE goto :app_from_source
if not exist "%APP%\helper\icecore\__main__.py" goto :app_first
if not defined PIN_APP_URL goto :app_keep
call :is_current APP "%APP%"
if not errorlevel 1 goto :app_keep
call :say "  This script brings another version of the helper, so updating it."
call :update APP "%APP%"
if errorlevel 1 call :say "  The helper could not be updated, so the one already here stays. %%FAIL_HINT%%"
set "FAIL_HINT="
goto :step3
:app_keep
call :say "  The helper is already set up."
goto :step3
:app_first
if not defined PIN_APP_URL (
  call :say "  The icecore helper is not released yet, so there is nothing to download."
  set "FAIL_HINT=Until the release exists, set ICECORE_SOURCE to a local copy of the icecore-dev repository and run this again."
  goto :failed
)
call :update APP "%APP%"
if errorlevel 1 goto :failed
goto :step3

:app_from_source
set "SRC=%ICECORE_SOURCE%"
if "%SRC:~-1%"=="\" set "SRC=%SRC:~0,-1%"
for %%I in ("%SRC%") do set "SRC=%%~fI"
if not exist "%SRC%\helper\icecore\__main__.py" (
  set "FAIL_HINT=ICECORE_SOURCE does not point to an icecore checkout (no helper\icecore\__main__.py in it)."
  goto :failed
)
call :say "  Copying the helper from the local checkout %SRC%"
if exist "%SRC%\web\dist\index.html" goto :app_copy
if not exist "%SRC%\tools\build.py" (
  call :say "  Note: the pages are not built yet and tools\build.py is missing; the helper will say so."
  goto :app_copy
)
call :say "  Building the pages first (tools\build.py) ..."
pushd "%SRC%"
"%UVEXE%" run --no-project --python 3.12 python tools\build.py >>"%LOG%" 2>&1
set "BUILD_RC=%ERRORLEVEL%"
popd
if not "%BUILD_RC%"=="0" call :say "  Note: building the pages failed (see the log); the helper will say the pages are missing."
:app_copy
robocopy "%SRC%\helper" "%APP%\helper" /MIR /XD __pycache__ /XF *.pyc /NFL /NDL /NJH /NJS /NP >>"%LOG%" 2>&1
if errorlevel 8 (
  set "FAIL_HINT=Copying the helper failed."
  goto :failed
)
if exist "%SRC%\web\dist" robocopy "%SRC%\web\dist" "%APP%\web\dist" /MIR /NFL /NDL /NJH /NJS /NP >>"%LOG%" 2>&1
if errorlevel 8 (
  set "FAIL_HINT=Copying the pages failed."
  goto :failed
)
copy /y "%SRC%\pyproject.toml" "%APP%\pyproject.toml" >nul
if exist "%SRC%\pins.json" copy /y "%SRC%\pins.json" "%APP%\pins.json" >nul
>"%APP%\icecore-pin.txt" echo source
call :say "  The helper is in place."

rem ---------- step 3: llama.cpp ----------
:step3
call :say ""
call :say "Step 3 of 4: llama.cpp build %PIN_LLAMA_BUILD% (the official build that runs the models)"
rem icecore-probe first: it tests whether the CUDA build can compute on the card
if not defined PIN_PROBE_URL (
  if not exist "%PROBE%\icecore-probe.exe" call :say "  icecore-probe is not released yet; the pages that need it will say so."
  goto :llama
)
if exist "%PROBE%\icecore-probe.exe" goto :probe_there
call :update PROBE "%PROBE%"
if errorlevel 1 goto :failed
goto :llama
:probe_there
call :is_current PROBE "%PROBE%"
if not errorlevel 1 goto :llama
call :say "  This script brings another version of icecore-probe, so updating it."
call :update PROBE "%PROBE%"
if errorlevel 1 call :say "  icecore-probe could not be updated, so the one already here stays. %%FAIL_HINT%%"
set "FAIL_HINT="

:llama
set "ASKED="
for %%B in (cuda vulkan cpu) do if /i "%ICECORE_BACKEND%"=="%%B" set "ASKED=%%B"
if defined ICECORE_BACKEND if not defined ASKED call :say "  ICECORE_BACKEND is '%ICECORE_BACKEND%', which is not cuda, vulkan or cpu, so icecore chooses by itself."
rem a switch that was interrupted (the window was closed): the old build comes back
if not exist "%LLAMA%.old" goto :llama_look
if exist "%LLAMA%\icecore-build.txt" (
  rmdir /s /q "%LLAMA%.old"
  goto :llama_look
)
if exist "%LLAMA%" rmdir /s /q "%LLAMA%"
move "%LLAMA%.old" "%LLAMA%" >nul 2>&1
:llama_look
if not exist "%LLAMA%\icecore-build.txt" goto :llama_first
if not exist "%LLAMA%\llama-server.exe" goto :llama_first
set "INSTALLED="
for /f "usebackq tokens=2" %%b in ("%LLAMA%\icecore-build.txt") do set "INSTALLED=%%b"
set "ASKED_BEFORE="
if exist "%LLAMA%\icecore-asked.txt" set /p "ASKED_BEFORE=" <"%LLAMA%\icecore-asked.txt"
if not defined ASKED goto :llama_test
if "%ASKED%"=="%INSTALLED%" goto :llama_test
if "%ASKED%"=="%ASKED_BEFORE%" goto :llama_test
call :say "  The %INSTALLED% build is set up, but you asked for %ASKED% (ICECORE_BACKEND), so switching."
call :switch_llama %ASKED%
goto :step4
:llama_test
if not "%INSTALLED%"=="cuda" goto :llama_keep
if exist "%LLAMA%\icecore-card-check.txt" goto :llama_keep
call :check_cuda
if not errorlevel 1 goto :llama_keep
call :switch_llama vulkan
goto :step4
:llama_keep
call :say "  llama.cpp is already set up."
goto :step4

:llama_first
set "WANT=%ASKED%"
if defined WANT goto :llama_install
set "WANT=cuda"
nvidia-smi -L >nul 2>&1
if errorlevel 1 set "WANT=vulkan"
if "%WANT%"=="cuda" call :say "  An NVIDIA card answered (nvidia-smi), so this is the CUDA build plus its runtime."
if "%WANT%"=="vulkan" call :say "  No NVIDIA card answered (nvidia-smi), so trying the Vulkan build."
:llama_install
call :install_llama %WANT%
if errorlevel 1 goto :failed

rem ---------- step 4: start ----------
:step4
if exist "%DL%" rmdir /s /q "%DL%" 2>nul
rem a copy of this script in the icecore folder, for the desktop shortcut (and to start icecore again later)
if /i not "%~f0"=="%IC_HOME%\icecore-windows.bat" copy /y "%~f0" "%IC_HOME%\icecore-windows.bat" >nul 2>&1
if "%ICECORE_NO_SHORTCUT%"=="1" goto :step4_start
if exist "%IC_HOME%\data\shortcut.txt" goto :step4_start
set "PYTHONPATH=%APP%\helper"
"%UVEXE%" run --offline --no-project --python 3.12 python -m icecore.shortcut --home "%IC_HOME%" --script "%IC_HOME%\icecore-windows.bat" --icon "%APP%\helper\icecore\icons\icecore.ico" >>"%LOG%" 2>&1
if exist "%IC_HOME%\data\shortcut.txt" (
  call :say "  Made an icecore shortcut on your desktop: double-click it to start icecore next time."
) else (
  call :say "  No desktop shortcut was made (see the log). Start icecore again with %IC_HOME%\icecore-windows.bat"
)
:step4_start
call :say ""
call :say "Step 4 of 4: starting icecore (it serves on 127.0.0.1 only: nothing on the network can reach it)"
if defined NOBROWSER (
  call :say "  It prints its address below. Open that address in your browser."
) else (
  call :say "  It prints its address below and opens it in your browser."
)
call :say "  To stop icecore, close this window."
cd /d "%IC_HOME%"
set "PYTHONPATH=%APP%\helper"
set "ICECORE_HOME=%IC_HOME%"
set "UV_OFFLINE=1"
>>"%LOG%" echo(%TIME% helper: uv run --no-project --python 3.12 python -m icecore --home "%IC_HOME%" %NOBROWSER%
"%UVEXE%" run --no-project --python 3.12 python -m icecore --home "%IC_HOME%" %NOBROWSER%
set "RC=%ERRORLEVEL%"
>>"%LOG%" echo(%TIME% helper stopped, exit code %RC%
if "%RC%"=="0" exit /b 0
set "FAIL_HINT=The helper stopped with an error (exit code %RC%); its message is above."
goto :failed

rem ============================================================================================
rem :fetch KEY DEST   download PIN_<KEY>_URL, check PIN_<KEY>_SHA, unpack it into DEST
:fetch
setlocal
call set "F_NAME=%%PIN_%~1_NAME%%"
call set "F_URL=%%PIN_%~1_URL%%"
call set "F_SHA=%%PIN_%~1_SHA%%"
set "F_DEST=%~2"
set "F_FILE=%DL%\%F_NAME%"
set "F_X=%DL%\x-%~1"
if /i "%ICECORE_TEST_BAD_SHA%"=="%~1" set "F_SHA=0000000000000000000000000000000000000000000000000000000000000000"
if /i "%ICECORE_TEST_BAD_SHA%"=="%F_NAME%" set "F_SHA=0000000000000000000000000000000000000000000000000000000000000000"
if /i "%F_SHA%"=="0000000000000000000000000000000000000000000000000000000000000000" call :say "  TEST: expecting a wrong sha256 for %F_NAME% on purpose (ICECORE_TEST_BAD_SHA)."
if not exist "%DL%" mkdir "%DL%"
if exist "%F_FILE%" (
  call :sha_of "%F_FILE%"
  call :same_sha "%F_SHA%"
  if not errorlevel 1 (
    call :say "  %F_NAME% was already downloaded."
    goto :fetch_unpack
  )
)
call :say "  Downloading %F_NAME% ..."
>>"%LOG%" echo(%TIME% from %F_URL%
"%CURL%" -fL --retry 3 --retry-delay 3 --connect-timeout 30 --progress-bar -o "%F_FILE%" "%F_URL%"
if errorlevel 1 (
  >>"%LOG%" echo(%TIME% curl failed with exit code %ERRORLEVEL%
  if exist "%F_FILE%" del /f /q "%F_FILE%"
  endlocal & set "FAIL_HINT=Downloading %F_NAME% failed. Check the internet connection (and any proxy or firewall) and run this again."
  exit /b 1
)
call :check_sha "%F_FILE%" "%F_SHA%" "%F_NAME%"
if errorlevel 1 (
  endlocal & set "FAIL_HINT=A download did not match its published sha256 and was refused. Run this again; if it happens again, the download was changed somewhere on the way: do not use it, and report it."
  exit /b 1
)
:fetch_unpack
call :say "  Unpacking %F_NAME% ..."
if exist "%F_X%" rmdir /s /q "%F_X%"
mkdir "%F_X%"
"%TAR%" -xf "%F_FILE%" -C "%F_X%" >>"%LOG%" 2>&1
if errorlevel 1 (
  endlocal & set "FAIL_HINT=Unpacking a download failed (is the disk full?)."
  exit /b 1
)
rem an archive with one top folder: take what is inside it
set "F_SRC=%F_X%"
set "F_N=0"
set "F_ONE="
for /f "delims=" %%e in ('dir /b "%F_X%" 2^>nul') do (
  set /a F_N+=1
  set "F_ONE=%%e"
)
if "%F_N%"=="1" if exist "%F_X%\%F_ONE%\*" set "F_SRC=%F_X%\%F_ONE%"
robocopy "%F_SRC%" "%F_DEST%" /E /MOVE /NFL /NDL /NJH /NJS /NP >>"%LOG%" 2>&1
if errorlevel 8 (
  endlocal & set "FAIL_HINT=Moving the unpacked files into place failed (is the disk full?)."
  exit /b 1
)
if exist "%F_X%" rmdir /s /q "%F_X%"
del /f /q "%F_FILE%"
endlocal
exit /b 0

rem :is_current KEY DIR   errorlevel 0 when DIR holds the pinned download (or a copy from ICECORE_SOURCE)
:is_current
setlocal
set "P_HAVE="
if exist "%~2\icecore-pin.txt" set /p "P_HAVE=" <"%~2\icecore-pin.txt"
call set "P_WANT=%%PIN_%~1_SHA%%"
if not defined P_HAVE exit /b 1
if "%P_HAVE%"=="source" exit /b 0
if /i "%P_HAVE%"=="%P_WANT%" exit /b 0
exit /b 1

rem :update KEY DIR   replace DIR with the pinned download, or leave DIR as it is and give errorlevel 1
:update
if exist "%~2.new" rmdir /s /q "%~2.new"
if exist "%~2.old" rmdir /s /q "%~2.old"
call :fetch %~1 "%~2.new"
if errorlevel 1 goto :update_failed
call >"%~2.new\icecore-pin.txt" echo %%PIN_%~1_SHA%%
if not exist "%~2" goto :update_in
move "%~2" "%~2.old" >nul 2>&1
if exist "%~2" goto :update_busy
:update_in
move "%~2.new" "%~2" >nul 2>&1
if exist "%~2" (
  if exist "%~2.old" rmdir /s /q "%~2.old"
  exit /b 0
)
if exist "%~2.old" move "%~2.old" "%~2" >nul 2>&1
:update_busy
set "FAIL_HINT=Its files could not be replaced. If icecore is open in another window, close it and start again."
:update_failed
if exist "%~2.new" rmdir /s /q "%~2.new"
exit /b 1

rem :install_llama BACKEND   set up that build in LLAMA, or the next one that works here; errorlevel 1 = see FAIL_HINT
:install_llama
set "BACKEND=%~1"
if exist "%LLAMA%" rmdir /s /q "%LLAMA%"
if "%BACKEND%"=="vulkan" goto :install_vulkan
if "%BACKEND%"=="cpu" goto :install_cpu
call :fetch CUDA "%LLAMA%"
if errorlevel 1 exit /b 1
call :fetch CUDART "%LLAMA%"
if errorlevel 1 exit /b 1
call :devices CUDA
if errorlevel 1 goto :install_no_cuda
call :check_cuda
if not errorlevel 1 goto :install_done
goto :install_not_cuda
:install_no_cuda
if "%ASKED%"=="cuda" (
  call :say "  Warning: the CUDA build found no card. It stays because you asked for it (ICECORE_BACKEND=cuda)."
  goto :install_done
)
call :say "  The CUDA build found no card (the NVIDIA driver may be too old for it), so trying the Vulkan build."
:install_not_cuda
rmdir /s /q "%LLAMA%"
set "BACKEND=vulkan"
:install_vulkan
call :fetch VULKAN "%LLAMA%"
if errorlevel 1 exit /b 1
call :devices Vulkan
if not errorlevel 1 goto :install_done
call :say "  The Vulkan build found no card, so using the CPU build."
rmdir /s /q "%LLAMA%"
set "BACKEND=cpu"
:install_cpu
call :fetch CPU "%LLAMA%"
if errorlevel 1 exit /b 1
:install_done
if not exist "%LLAMA%\llama-server.exe" (
  set "FAIL_HINT=llama-server.exe was not in the llama.cpp download."
  exit /b 1
)
if defined ASKED >"%LLAMA%\icecore-asked.txt" echo %ASKED%
>"%LLAMA%\icecore-build.txt" echo %PIN_LLAMA_BUILD% %BACKEND%
call :say "  llama.cpp %PIN_LLAMA_BUILD% (%BACKEND%) is ready."
exit /b 0

rem :switch_llama BACKEND   replace a working folder; if that fails, the old build comes back
:switch_llama
move "%LLAMA%" "%LLAMA%.old" >nul 2>&1
if exist "%LLAMA%" (
  call :say "  The %INSTALLED% build is in use, so it stays for now. Close icecore's other window and start it again."
  exit /b 0
)
call :install_llama %~1
if not errorlevel 1 (
  rmdir /s /q "%LLAMA%.old"
  exit /b 0
)
if exist "%LLAMA%" rmdir /s /q "%LLAMA%"
move "%LLAMA%.old" "%LLAMA%" >nul 2>&1
call :say "  That did not work: %FAIL_HINT%"
call :say "  The %INSTALLED% build is back in place, and icecore starts with it. The next start tries again."
set "FAIL_HINT="
exit /b 0

rem :check_cuda   errorlevel 0 = use the CUDA build; 1 = it can't compute on the card, so use another one
:check_cuda
call :check_card
if "%CARD%"=="works" exit /b 0
if "%CARD%"=="unknown" (
  call :say "  The CUDA build could not be tested on the card (%%WHY%%). Using it; the next start tests it again."
  exit /b 0
)
if "%ASKED%"=="cuda" (
  call :say "  Warning: the CUDA build can't compute on your card (%%WHY%%), so models won't run on it."
  call :say "  It stays because you asked for it (ICECORE_BACKEND=cuda). To switch, start icecore with ICECORE_BACKEND=vulkan."
  call :driver_hint
  exit /b 0
)
call :say "  The CUDA build sees your card but can't compute on it (%%WHY%%), so trying the Vulkan build."
call :driver_hint
exit /b 1

rem :driver_hint   the card test says the driver is too old for this build: say which driver would do (#30)
rem nvidia-smi shows "CUDA Version: 13.2", newer ones "CUDA UMD Version: 13.3" (seen with driver 610.88). Unless both
rem numbers are clear and the driver's is the lower one, this says nothing: no hint is better than a wrong one.
:driver_hint
findstr /c:"driver is too old" "%LOGS%\card-check-why.txt" >nul 2>&1
if errorlevel 1 exit /b 0
setlocal EnableDelayedExpansion
for %%v in (HAVE H1 H2 N1 N2) do set "%%v="
for /f "delims=" %%l in ('nvidia-smi 2^>nul ^| findstr /r /c:"CUDA Version: *[0-9]" /c:"CUDA UMD Version: *[0-9]"') do if not defined HAVE set "HAVE=%%l"
if not defined HAVE exit /b 0
set "HAVE=!HAVE:*CUDA =!"
set "HAVE=!HAVE:*Version:=!"
for /f "tokens=1 delims=| " %%v in ("!HAVE!") do set "HAVE=%%v"
for /f "tokens=1,2 delims=." %%a in ("!HAVE!") do set "H1=%%a" & set "H2=%%b"
rem the build's number comes from the pinned name: llama-<build>-bin-win-cuda-<number>-x64.zip
set "NEED=!PIN_CUDA_NAME:*-cuda-=!"
for /f "delims=-" %%v in ("!NEED!") do set "NEED=%%v"
for /f "tokens=1,2 delims=." %%a in ("!NEED!") do set "N1=%%a" & set "N2=%%b"
for %%v in (H1 H2 N1 N2) do if not defined %%v exit /b 0
for /f "delims=0123456789" %%x in ("!H1!!H2!!N1!!N2!") do exit /b 0
if !H1! GTR !N1! exit /b 0
if !H1! EQU !N1! if !H2! GEQ !N2! exit /b 0
call :say "  Your NVIDIA driver goes up to CUDA !H1!.!H2!, and this build is made with CUDA !N1!.!N2!. With a driver whose"
call :say "  nvidia-smi shows CUDA Version (or CUDA UMD Version) !N1!.!N2! or higher, the CUDA build can work here."
exit /b 0

rem :check_card   sets CARD (works, fails, unknown) and WHY
rem A card being listed only means the driver knows its name. This makes the build compute something on it.
:check_card
set "CARD=unknown"
set "WHY=this icecore-probe can't run the test"
set "LIMIT=120"
rem only a number of seconds counts (1 to 999)
set "SECS="
for /f "delims=0123456789" %%x in ("%ICECORE_CHECK_SECONDS%x") do if "%%x"=="x" set "SECS=%ICECORE_CHECK_SECONDS%"
if not defined SECS set "SECS=0"
if %SECS% GEQ 1 if %SECS% LEQ 999 set "LIMIT=%SECS%"
if exist "%LOGS%\card-check.json" del /f /q "%LOGS%\card-check.json"
if exist "%LOGS%\card-check-why.txt" del /f /q "%LOGS%\card-check-why.txt"
setlocal
set "PATH=%LLAMA%;%PATH%"
rem from llama.cpp's folder: Windows looks for libraries in the current folder first (endlocal goes back)
cd /d "%LLAMA%"
rem first without the card: a probe that can't start, or is too old for this test, says nothing about the card
"%PROBE%\icecore-probe.exe" help 2>nul | findstr /c:"\"check\"" >nul 2>&1
if errorlevel 1 (
  endlocal
  exit /b 0
)
call :say "  Testing that the CUDA build can really compute on the card (usually a second or two, %LIMIT% at most) ..."
"%PROBE%\icecore-probe.exe" check --backend CUDA --seconds %LIMIT% --llama-dir "%LLAMA%" --out "%LOGS%\card-check.json" --why "%LOGS%\card-check-why.txt" >>"%LOG%" 2>&1
rem compare the number itself: Windows' crash codes are negative, and "if errorlevel 1" would call them a success
endlocal & set "CARD_RC=%ERRORLEVEL%"
>>"%LOG%" echo(%TIME% card test: exit code %CARD_RC%
if exist "%LOGS%\card-check.json" type "%LOGS%\card-check.json" >>"%LOG%"
if not "%CARD_RC%"=="0" goto :check_card_no
findstr /c:"\"ok\": true" "%LOGS%\card-check.json" >nul 2>&1
if errorlevel 1 goto :check_card_no
set "CARD=works"
call :say "  The CUDA build works on the card."
rem remembered: later starts don't test again
>"%LLAMA%\icecore-card-check.txt" echo %DATE% %TIME%
exit /b 0
:check_card_no
set "WHY=the test crashed"
if exist "%LOGS%\card-check-why.txt" set /p "WHY=" <"%LOGS%\card-check-why.txt"
if not "%CARD_RC%"=="3" set "CARD=fails"
exit /b 0

rem :check_sha FILE EXPECTED NAME   errorlevel 0 = matches; 1 = refused (the file is deleted)
:check_sha
call :sha_of "%~1"
call :same_sha "%~2"
if not errorlevel 1 (
  call :say "  sha256 OK: %~3 matches the published %~2"
  exit /b 0
)
call :say "  REFUSED: %~3 does not match its published sha256."
call :say "    expected %~2"
call :say "    got      %SHA_GOT%"
del /f /q "%~1" 2>nul
if exist "%~1" (
  call :say "  It could not be deleted: delete %~1 yourself and do not use it."
) else (
  call :say "  The file was deleted and nothing from it was used."
)
exit /b 1

rem :sha_of FILE   sets SHA_GOT (lower case hex, or "none")
:sha_of
set "SHA_GOT="
for /f "skip=1 delims=" %%h in ('certutil -hashfile "%~1" SHA256 2^>nul') do if not defined SHA_GOT set "SHA_GOT=%%h"
if not defined SHA_GOT set "SHA_GOT=none"
set "SHA_GOT=%SHA_GOT: =%"
exit /b 0

rem :same_sha EXPECTED   errorlevel 0 when SHA_GOT equals EXPECTED (64 hex digits)
:same_sha
if "%~1"=="" exit /b 1
if /i "%SHA_GOT%"=="%~1" exit /b 0
exit /b 1

rem :devices KIND   errorlevel 0 when llama-server --list-devices shows a KIND0 device
:devices
"%LLAMA%\llama-server.exe" --list-devices >"%LOGS%\devices.txt" 2>&1
type "%LOGS%\devices.txt" >>"%LOG%"
findstr /r /c:"%~1[0-9]" "%LOGS%\devices.txt" >nul 2>&1
exit /b %ERRORLEVEL%

rem :say TEXT   print a line and add it to the log
:say
set "SAY_MSG=%~1"
setlocal EnableDelayedExpansion
echo(!SAY_MSG!
>>"!LOG!" echo(!TIME! !SAY_MSG!
endlocal
exit /b 0

rem ============================================================================================
:mode_check_file
set "LOG=NUL"
if "%~2"=="" goto :check_file_usage
if "%~3"=="" goto :check_file_usage
if not exist "%~2" (
  echo No such file: %~2
  exit /b 2
)
call :check_sha "%~f2" "%~3" "%~nx2"
exit /b %ERRORLEVEL%
:check_file_usage
echo Usage: icecore-windows.bat --check-file FILE SHA256
exit /b 2

:fail_folder
echo.
echo icecore could not create its folder: %IC_HOME%
echo What to try: set ICECORE_HOME to a folder you can write to, for example on another drive, and run this again.
if not "%ICECORE_NO_PAUSE%"=="1" pause
exit /b 1

:failed
call :say ""
call :say "icecore could not finish."
if defined FAIL_HINT call :say "What to try: %FAIL_HINT%"
call :say "The full log is %LOG%"
call :say "Nothing was changed outside %IC_HOME%. Running this script again carries on where it stopped."
if not "%ICECORE_NO_PAUSE%"=="1" pause
exit /b 1
