@echo off
title Zack AI Video Translator Studio v2.0
cd /d "%~dp0"

if exist "venv_studio\Scripts\python.exe" (
    "venv_studio\Scripts\python.exe" video_translator.py %*
) else if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" video_translator.py %*
) else (
    echo [ERROR] Virtual environment not found. Run setup_studio.bat first.
    pause
)
