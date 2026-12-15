@echo off
setlocal
cd /d "%~dp0.."
call src\build-env.cmd || exit /b 1
cl /nologo /std:c++17 /O2 /EHsc /DNOMINMAX /Fo:bin\ssd.obj /Fe:bin\ssd.exe tests\ssd.cpp
exit /b %errorlevel%
