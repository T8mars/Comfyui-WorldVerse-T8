@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0runtime\pythonw.exe" (
    set "PY=%~dp0runtime\pythonw.exe"
) else (
    set "PY=%~dp0.venv\Scripts\pythonw.exe"
)
if not exist "%PY%" (
    echo Extract the complete archive, install Python 3.12 x64 and run Setup.cmd.
    pause
    exit /b 1
)
start "" "%PY%" -B -I -X utf8 "%~dp0app\main.py" gui %*
exit /b %errorlevel%
