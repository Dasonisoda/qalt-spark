@echo off
setlocal
cd /d "%~dp0"
call src\build.cmd %* || exit /b 1
cd /d "%~dp0"
call src\build-env.cmd || exit /b 1
if exist qalt.json for /f "delims=" %%R in ('""%QALT_PY%" "src\qalt_config.py" rust_bin"') do set "PATH=%%R;%PATH%"
if not exist "src\qalt.ico" "%QALT_PY%" src\make_icon.py || exit /b 1
if not exist build mkdir build || exit /b 1
rc.exe /nologo /I src /fo build\qalt_host.res src\qalt_host.rc || exit /b 1
cl.exe /nologo /O2 /EHsc /std:c++17 /utf-8 /DUNICODE /D_UNICODE src\qalt_host.cpp build\qalt_host.res /Fo:build\qalt_host.obj /Fe:bin\QALT.exe || exit /b 1
rustc --edition=2021 -O src\generate.rs -L native=bin -o bin\5090v24.exe
exit /b %errorlevel%
