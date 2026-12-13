@echo off
rem Configure + build (Release, Ninja). Toolchain: tools\toolchain.cmd.
setlocal
set "ROOT=%~dp0"
call "%ROOT%tools\toolchain.cmd" || exit /b 1
set "PATH=%ROOT%.venv\Scripts;%PATH%"
if not exist "%ROOT%build\build.ninja" (
  cmake -S "%ROOT%." -B "%ROOT%build" -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
)
cmake --build "%ROOT%build" %* || exit /b 1
