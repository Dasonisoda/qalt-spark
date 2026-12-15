@echo off
setlocal
cd /d "%~dp0"
call build-env.cmd || exit /b 1
set "ARCHS=120"
set "GEN=-arch=sm_120"
if /i "%~1"=="--universal" (
    set "ARCHS=86-real;89-real;120-real;120-virtual"
    set "GEN=-gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120"
)
where ninja.exe >nul 2>&1 || goto direct
where cmake.exe >nul 2>&1 || goto direct
cmake -S . -B out -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=%ARCHS%" || exit /b 1
cmake --build out -j 3 --verbose
exit /b %errorlevel%

:direct
rem Some Windows environments have CUDA and MSVC but no CMake/Ninja.
set "OBJ=out\CMakeFiles\v5090_core.dir"
if not exist "%OBJ%" mkdir "%OBJ%" || exit /b 1
if not exist "..\bin" mkdir "..\bin" || exit /b 1
cl /nologo /c /EHsc /O2 /Ob2 /DNDEBUG /DNOMINMAX /DTWIN_BUILD /DTWIN_BLAS /std:c++17 /MT /arch:AVX2 /fp:precise /utf-8 worker.cpp /Fo"%OBJ%\worker.cpp.obj" || exit /b 1
echo nvcc %GEN%
nvcc -shared %GEN% -std=c++17 -O2 -DNDEBUG -DTWIN_BUILD -DTWIN_BLAS -DNOMINMAX -Xcompiler=/utf-8,/MT -Xlinker=/DELAYLOAD:cublas64_13.dll core.cu "%OBJ%\worker.cpp.obj" cublas.lib delayimp.lib -o ..\bin\v5090_core.dll
exit /b %errorlevel%
