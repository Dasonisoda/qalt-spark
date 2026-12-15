@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist "%~dp0bin\QALT.exe" goto native
set "QALT_PY=python"
if exist ".venv\Scripts\python.exe" set "QALT_PY=.venv\Scripts\python.exe"
if exist "eagle\.venv\Scripts\python.exe" set "QALT_PY=eagle\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" if exist ".venv\Lib\site-packages\numpy\" set "QALT_PY=.venv\Scripts\python.exe"
"%QALT_PY%" -u src\server.py --auto-snapshot %*
exit /b %ERRORLEVEL%

:native
"%~dp0bin\QALT.exe" -u src\server.py --auto-snapshot %*
exit /b %ERRORLEVEL%
