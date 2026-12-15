@echo off
rem Inherit an existing VS developer prompt or use the optional local bundle.
set "QALT_PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%QALT_PY%" set "QALT_PY=%~dp0..\eagle\.venv\Scripts\python.exe"
if not exist "%QALT_PY%" set "QALT_PY=python"
if not defined TOOLCHAIN if exist "%~dp0..\qalt.json" for /f "delims=" %%T in ('""%QALT_PY%" "%~dp0qalt_config.py" toolchain"') do set "TOOLCHAIN=%%T"
if defined TOOLCHAIN (
    call "%TOOLCHAIN%\msvc\setup_x64.bat" || exit /b 1
    if not defined CUDA_PATH set "CUDA_PATH=%TOOLCHAIN%\cuda"
)
if defined TOOLCHAIN set "PATH=%TOOLCHAIN%\python-tools\cmake\data\bin;%TOOLCHAIN%\python-tools\bin;%PATH%"
if defined CUDA_PATH set "PATH=%CUDA_PATH%\bin;%PATH%"
where cl.exe >nul 2>&1 || (echo Run in an x64 MSVC prompt or set TOOLCHAIN. & exit /b 1)
where nvcc.exe >nul 2>&1 || (echo CUDA 13 nvcc not found. & exit /b 1)
exit /b 0
