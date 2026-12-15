@echo off
setlocal
cd /d "%~dp0.."
call src\build-env.cmd || exit /b 1
set "TEST_FLAGS="
set "TEST_TARGET=bin\numeric.exe"
if /i "%~1"=="--software" (
    set "TEST_FLAGS=-DQALT_FORCE_SW_FP4_FP8"
    set "TEST_TARGET=bin\numeric-sw.exe"
)
nvcc %TEST_FLAGS% -arch=sm_120 -std=c++17 -O2 -DTWIN_BUILD -DNOMINMAX -Xcompiler=/utf-8 -Xcompiler=/MT -DTWIN_BLAS -Xlinker=/DELAYLOAD:cublas64_13.dll tests\numeric.cu cublas.lib delayimp.lib src\out\CMakeFiles\v5090_core.dir\worker.cpp.obj -o %TEST_TARGET%
exit /b %errorlevel%