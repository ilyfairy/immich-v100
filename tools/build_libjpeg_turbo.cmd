@echo off
rem libjpeg-turbo 3.1.2 static (SIMD via NASM, dynamic CRT) into third_party\libjpeg-turbo
rem Sources: the third_party\libjpeg-turbo-src submodule (tag 3.1.2); NASM 2.16.03 unpacked into third_party\nasm-2.16.03\.
setlocal
call "%~dp0toolchain.cmd" || exit /b 1
set "TP=%~dp0..\third_party"
set "PATH=%TP%\nasm-2.16.03;%~dp0..\.venv\Scripts;%PATH%"
cmake -S "%TP%\libjpeg-turbo-src" -B "%TP%\libjpeg-turbo-build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DWITH_TURBOJPEG=ON -DWITH_CRT_DLL=ON -DREQUIRE_SIMD=ON -DCMAKE_ASM_NASM_COMPILER="%TP%\nasm-2.16.03\nasm.exe" -DCMAKE_INSTALL_PREFIX="%TP%\libjpeg-turbo" > "%TP%\ljt-configure.log" 2>&1 || (type "%TP%\ljt-configure.log" & exit /b 1)
findstr /i "SIMD NASM" "%TP%\ljt-configure.log"
cmake --build "%TP%\libjpeg-turbo-build" > "%TP%\ljt-build.log" 2>&1 || (findstr /i "error" "%TP%\ljt-build.log" & exit /b 1)
cmake --install "%TP%\libjpeg-turbo-build" > nul 2>&1
dir /b "%TP%\libjpeg-turbo\lib" "%TP%\libjpeg-turbo\include"
