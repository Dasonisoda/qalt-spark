@echo off
setlocal
cd /d "%~dp0.."
call src\build-env.cmd || exit /b 1
if "%1"=="replay" (
  nvcc -arch=sm_120 -std=c++17 -O2 -DTWIN_BUILD -DNOMINMAX -Xcompiler=/utf-8 -Xcompiler=/MT tests\eagle_replay.cu src\out\CMakeFiles\v5090_core.dir\worker.cpp.obj -o bin\eagle_replay.exe
  exit /b
)
if "%1"=="head" (
  nvcc -arch=sm_120 -std=c++17 -O3 -DNOMINMAX -Xcompiler=/utf-8 -Xcompiler=/MT -shared eagle\head.cu -o eagle\head.dll
  exit /b
)
nvcc -arch=sm_120 -std=c++17 -O2 -DTWIN_BUILD -DNOMINMAX -Xcompiler=/utf-8 -Xcompiler=/MT eagle\prefill.cu src\out\CMakeFiles\v5090_core.dir\worker.cpp.obj -o eagle\prefill.exe
exit /b %errorlevel%
