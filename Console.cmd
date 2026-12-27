@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if exist "%~dp0runtime\python.exe" (
    set "PY=%~dp0runtime\python.exe"
) else (
    set "PY=%~dp0.venv\Scripts\python.exe"
)
if not exist "%PY%" (
    echo Missing local runtime. Run Setup.cmd first.
    exit /b 1
)
"%PY%" -B -I -u -X utf8 "%~dp0app\main.py" %*
exit /b %errorlevel%
