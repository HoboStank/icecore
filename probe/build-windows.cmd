@echo off
rem Builds icecore-probe on Windows x64 against an official llama.cpp release (see README.md).
rem   probe\build-windows.cmd [LLAMA_SRC] [LLAMA_LIB_DIR] [test-rpc]
rem test-rpc: the test build with the stand-in card, in build\probe-rpc (README.md); never for a release.
rem Defaults: LLAMA_SRC=local\llama.cpp-src, LLAMA_LIB_DIR=local\llama\cpu (both relative to the repo).
rem Needs Visual Studio 2022 (or Build Tools) with the C++ workload; uses its bundled CMake and Ninja.
setlocal
set "PROBE=%~dp0"
set "REPO=%PROBE%.."
set "SRC=%~1"
if "%SRC%"=="" set "SRC=%REPO%\local\llama.cpp-src"
set "LIBDIR=%~2"
if "%LIBDIR%"=="" set "LIBDIR=%REPO%\local\llama\cpu"
set "OUT=%PROBE%build"
set "RPC=OFF"
if "%~3"=="test-rpc" (
  set "OUT=%REPO%\build\probe-rpc"
  set "RPC=ON"
)

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
  echo vswhere.exe not found: install Visual Studio 2022 or its Build Tools with the C++ workload
  exit /b 1
)
set "VS="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if "%VS%"=="" (
  echo no Visual Studio with the C++ tools found
  exit /b 1
)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"

cmake -S "%PROBE%." -B "%OUT%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl ^
  "-DLLAMA_SRC=%SRC%" "-DLLAMA_LIB_DIR=%LIBDIR%" -DICECORE_TEST_RPC=%RPC% || exit /b 1
cmake --build "%OUT%" || exit /b 1
echo built %OUT%\icecore-probe.exe
