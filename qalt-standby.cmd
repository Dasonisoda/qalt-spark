@echo off
call "%~dp0qalt-server.cmd" --standby %*
exit /b %ERRORLEVEL%
