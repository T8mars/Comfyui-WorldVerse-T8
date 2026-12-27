@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
echo [1/3] Offline self-test
call "%~dp0Console.cmd" self-test
echo [2/3] Device
call "%~dp0Console.cmd" devices
echo [3/3] Weights
call "%~dp0Console.cmd" check
pause
