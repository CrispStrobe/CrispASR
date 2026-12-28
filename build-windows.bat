@echo off
setlocal enabledelayedexpansion

:: Find vswhere.exe
set "vswhere=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "!vswhere!" (
    echo [ERROR] vswhere.exe not found. Please install Visual Studio Build Tools.
    exit /b 1
)

:: Accept both the current MSVC component and versioned MSVC components.
set "vs_path="
for /f "usebackq tokens=*" %%i in (`"!vswhere!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.*.x86.x64 -property installationPath`) do (
    set "vs_path=%%i"
)

if not defined vs_path (
    echo [ERROR] Visual Studio C++ build tools not found.
    exit /b 1
)

:: Initialize MSVC Environment
set "vcvars=!vs_path!\VC\Auxiliary\Build\vcvars64.bat"
if not exist "!vcvars!" (
    echo [ERROR] vcvars64.bat not found at !vcvars!
    exit /b 1
)

set "vc_config=!vs_path!\VC\Auxiliary\Build"
set "vc_root=!vs_path!\VC\Tools\MSVC"
set "vc_version="
set "best_major=-1"
set "best_minor=-1"
set "best_build=-1"

:: Prefer the global default, then platform defaults, then installed versions.
if exist "!vc_config!\Microsoft.VCToolsVersion.default.txt" (
    for /f "usebackq delims=" %%V in ("!vc_config!\Microsoft.VCToolsVersion.default.txt") do call :consider_version "%%V"
)
if not defined vc_version (
    for %%F in ("!vc_config!\Microsoft.VCToolsVersion.v*.default.txt") do (
        if exist "%%~fF" for /f "usebackq delims=" %%V in ("%%~fF") do call :consider_version "%%V"
    )
)
if not defined vc_version (
    for /d %%D in ("!vc_root!\*") do call :consider_version "%%~nxD"
)
if not defined vc_version (
    echo [ERROR] No usable MSVC toolset found.
    exit /b 1
)

echo [INFO] Initializing MSVC !vc_version!...
call "!vcvars!" -vcvars_ver=!vc_version!
if errorlevel 1 exit /b 1

:: Run CMake
echo [INFO] Configuring project with Ninja...
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release %*
if errorlevel 1 (
    echo [ERROR] CMake configuration failed.
    exit /b 1
)

:: Build
echo [INFO] Building crispasr...
cmake --build build --target crispasr-cli
if errorlevel 1 (
    echo [ERROR] Build failed.
    exit /b 1
)

if not exist "build\bin\crispasr.exe" (
    echo [ERROR] Build succeeded but build\bin\crispasr.exe not found.
    exit /b 1
)

echo [SUCCESS] Build complete. Binary is at build\bin\crispasr.exe
exit /b 0

:consider_version
:: Only consider installed x64 toolsets; compare version components numerically.
if not exist "!vc_root!\%~1\bin\HostX64\x64\cl.exe" exit /b 0
for /f "tokens=1-3 delims=." %%a in ("%~1") do (
    if not "%~1"=="%%a.%%b.%%c" exit /b 0
    for /f "delims=0123456789" %%n in ("%%a%%b%%c") do exit /b 0
    if %%a LSS !best_major! exit /b 0
    if %%a EQU !best_major! if %%b LSS !best_minor! exit /b 0
    if %%a EQU !best_major! if %%b EQU !best_minor! if %%c LEQ !best_build! exit /b 0
    set "vc_version=%~1"
    set "best_major=%%a"
    set "best_minor=%%b"
    set "best_build=%%c"
)
exit /b 0
