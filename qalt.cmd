@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "QALT_PY=python"
if exist ".venv\Scripts\python.exe" set "QALT_PY=.venv\Scripts\python.exe"
if exist "eagle\.venv\Scripts\python.exe" set "QALT_PY=eagle\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" if exist ".venv\Lib\site-packages\numpy\" set "QALT_PY=.venv\Scripts\python.exe"
if /i "%~1"=="doctor" goto doctor
if /i "%~1"=="probe" goto planner
if /i "%~1"=="pack" goto planner
"%QALT_PY%" -u src\text.py %*
set "RET=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %RET%

:planner
"%QALT_PY%" -u src\qalt_pack.py %*
exit /b %ERRORLEVEL%

:doctor
"%QALT_PY%" -u src\doctor.py %2 %3 %4 %5 %6 %7 %8 %9
exit /b %ERRORLEVEL%
