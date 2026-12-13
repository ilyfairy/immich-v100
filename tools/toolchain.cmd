@echo off
rem Toolchain environment for build.cmd and the tools: MSVC v143 14.44 (CUDA 12.9 does not support the VS 2026
rem v145 toolset) and CUDA 12.9. Overrides: IV100_VCVARS (path of vcvars64.bat), IV100_VCVARS_VER (default 14.44),
rem IV100_CUDA_PATH (CUDA toolkit root; default CUDA_PATH_V12_9, then CUDA_PATH).
if not defined IV100_VCVARS_VER set "IV100_VCVARS_VER=14.44"
if defined IV100_VCVARS goto have_vcvars
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "IV100_VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
:have_vcvars
if not exist "%IV100_VCVARS%" goto no_vcvars
call "%IV100_VCVARS%" -vcvars_ver=%IV100_VCVARS_VER% >nul || exit /b 1
if not defined IV100_CUDA_PATH if defined CUDA_PATH_V12_9 set "IV100_CUDA_PATH=%CUDA_PATH_V12_9%"
if not defined IV100_CUDA_PATH set "IV100_CUDA_PATH=%CUDA_PATH%"
if not exist "%IV100_CUDA_PATH%\bin\nvcc.exe" goto no_cuda
set "CUDA_PATH=%IV100_CUDA_PATH%"
set "CUDACXX=%IV100_CUDA_PATH%\bin\nvcc.exe"
set "PATH=%IV100_CUDA_PATH%\bin;%PATH%"
exit /b 0
:no_vcvars
echo toolchain.cmd: vcvars64.bat not found - set IV100_VCVARS
exit /b 1
:no_cuda
echo toolchain.cmd: CUDA 12.9 not found - set IV100_CUDA_PATH
exit /b 1
