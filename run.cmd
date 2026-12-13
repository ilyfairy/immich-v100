@echo off
rem Run a built binary with the CUDA / cuDNN / OpenCV DLLs on PATH: run.cmd ocr [args]
setlocal
set "ROOT=%~dp0"
if not defined IV100_CUDA_PATH if defined CUDA_PATH_V12_9 set "IV100_CUDA_PATH=%CUDA_PATH_V12_9%"
if not defined IV100_CUDA_PATH set "IV100_CUDA_PATH=%CUDA_PATH%"
set "PATH=%ROOT%third_party\cudnn\bin;%ROOT%third_party\opencv\build\x64\vc16\bin;%IV100_CUDA_PATH%\bin;%PATH%"
rem numpy's OpenBLAS from the Immich ML venv: bit-exact crop perspective coefficients (see solve8 in src\ocr.cpp)
if not defined IV100_LAPACK_DLL if defined IV100_IMMICH_ML set "IV100_LAPACK_DLL=%IV100_IMMICH_ML%\machine-learning\.venv\Lib\site-packages\numpy.libs"
"%ROOT%build\%1.exe" %2 %3 %4 %5 %6 %7 %8 %9
