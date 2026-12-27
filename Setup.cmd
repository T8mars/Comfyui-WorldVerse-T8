@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
if not exist "app\main.py" goto :incomplete
if not exist "requirements-runtime.txt" goto :incomplete
if exist "runtime\python.exe" (
    echo The portable runtime is already installed. Use the Studio launcher.
    exit /b 0
)
if exist ".venv\Scripts\python.exe" goto :install
echo [1/4] Creating a local Python 3.12 environment...
py -3.12 -I -c "import sys,struct;sys.exit(int(sys.version_info[:2] != (3,12) or struct.calcsize('P') != 8))" >nul 2>&1
if not errorlevel 1 (
    py -3.12 -I -m venv ".venv"
    if errorlevel 1 goto :failed
    goto :install
)
python -I -c "import sys,struct;sys.exit(int(sys.version_info[:2] != (3,12) or struct.calcsize('P') != 8))" >nul 2>&1
if errorlevel 1 (
    echo Install Python 3.12 x64 from https://www.python.org/downloads/windows/ and run Setup.cmd again.
    goto :failed
)
python -I -m venv ".venv"
if errorlevel 1 goto :failed
:install
set "PY=%~dp0.venv\Scripts\python.exe"
"%PY%" -I -c "import sys,struct;sys.exit(int(sys.version_info[:2] != (3,12) or struct.calcsize('P') != 8 or sys.prefix == sys.base_prefix))"
if errorlevel 1 goto :failed
echo [2/4] Installing PyTorch with CUDA 12.8. The download may take some time.
"%PY%" -I -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128 torchvision==0.24.1+cu128
if errorlevel 1 goto :failed
echo [3/4] Installing Studio dependencies...
"%PY%" -I -m pip install --disable-pip-version-check -r "requirements-runtime.txt"
if errorlevel 1 goto :failed
echo [4/4] Checking the local environment...
"%PY%" -I -m pip check
if errorlevel 1 goto :failed
"%PY%" -I -B -X utf8 -c "import torch,torchvision,cv2,av,transformers; from PySide6 import QtWidgets; print('PyTorch',torch.__version__,'CUDA',torch.version.cuda)"
if errorlevel 1 goto :failed
echo Setup complete. Run the Studio launcher to select a model directory.
exit /b 0
:incomplete
echo Extract all files from the Windows-App ZIP first.
:failed
echo Setup failed. No system Python packages were changed.
if not defined WV_SETUP_UNATTENDED pause
exit /b 1
