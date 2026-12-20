@echo off
setlocal
title Setup - Zack AI Video Translator Studio v2.0
cd /d "%~dp0"

echo ============================================================================
echo  Zack AI Video Translator Studio v2.0 - Automated Environment Setup
echo ============================================================================
echo.

REM Prefer Python 3.11 (recommended for PyTorch CUDA + VoxCPM2)
set "PY_CMD="
py -3.11 --version >nul 2>&1 && set "PY_CMD=py -3.11"
if "%PY_CMD%"=="" (
    if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
        set "PY_CMD=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    ) else (
        set "PY_CMD=python"
    )
)

echo [1/4] Creating virtual environment (venv_studio) using: %PY_CMD%
%PY_CMD% -m venv venv_studio
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment. Install Python 3.11 from python.org.
    pause
    exit /b 1
)

echo [2/4] Upgrading pip and installing core Studio dependencies...
venv_studio\Scripts\python.exe -m pip install --upgrade pip
venv_studio\Scripts\pip.exe install -r requirements.txt

echo [3/4] Installing PyTorch (checking for NVIDIA GPU)...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo     No NVIDIA GPU detected - installing CPU PyTorch...
    venv_studio\Scripts\pip.exe install torch torchaudio
) else (
    echo     NVIDIA GPU detected - installing PyTorch CUDA 12.4 + CUDA runtime libs...
    venv_studio\Scripts\pip.exe install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
    venv_studio\Scripts\pip.exe install nvidia-cublas-cu12 nvidia-cudnn-cu12
)

echo [4/4] Installing VoxCPM2 primary voice cloning engine...
venv_studio\Scripts\pip.exe install voxcpm

echo.
echo ============================================================================
echo  Setup Complete! Launch the app by double-clicking run_studio.bat
echo ============================================================================
pause
