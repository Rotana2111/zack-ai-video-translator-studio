@echo off
setlocal
title Build Standalone EXE ^& Installer - Zack AI Video Translator Studio V3.0 Professional Edition
cd /d "%~dp0"

if not exist "venv_studio\Scripts\pyinstaller.exe" (
    echo [ERROR] PyInstaller not found in venv_studio. Run setup_studio.bat first.
    pause
    exit /b 1
)

echo [1/4] Building standalone Windows desktop executable (AI models kept external)...
venv_studio\Scripts\pyinstaller.exe --noconfirm --clean VideoTranslatorStudio.spec
if errorlevel 1 (
    echo [ERROR] PyInstaller build failed.
    pause
    exit /b 1
)

echo [2/4] Bundling FFmpeg and FFprobe into standalone app folder...
for /f "delims=" %%F in ('where ffmpeg 2^>nul') do (
    copy /Y "%%F" "dist\ZackAIVideoTranslatorStudio\" >nul
    echo     Bundled: %%F
    goto :copied_ffmpeg
)
:copied_ffmpeg
for /f "delims=" %%F in ('where ffprobe 2^>nul') do (
    copy /Y "%%F" "dist\ZackAIVideoTranslatorStudio\" >nul
    echo     Bundled: %%F
    goto :copied_ffprobe
)
:copied_ffprobe

echo [3/4] Writing release README.txt and VERSION.txt into standalone folder...
> "dist\ZackAIVideoTranslatorStudio\VERSION.txt" echo Zack AI Video Translator Studio V3.0.0 Professional Edition
(
echo Zack AI Video Translator Studio V3.0 Professional Edition - Standalone Windows Release
echo ======================================================================================
echo 1. Double-click ZackAIVideoTranslatorStudio.exe to launch the Desktop Studio.
echo    Or run: ZackAIVideoTranslatorStudio.exe --web  ^(browser mode^)
echo 2. User data, projects, checkpoints, and logs are saved in:
echo    %%LOCALAPPDATA%%\ZackAIVideoTranslatorStudio\studio_data
echo    ^(Create an empty portable.flag file beside the EXE for portable mode.^)
echo 3. Multi-GB AI models ^(Whisper, Khmer Whisper, MIT AST, ECAPA-TDNN, Wav2Vec2,
echo    VoxCPM2^) are stored externally in %%USERPROFILE%%\.cache\huggingface\hub
echo    ^(configurable in Settings -^> Model Storage Directory^).
echo 4. FFmpeg and FFprobe are bundled in this folder.
) > "dist\ZackAIVideoTranslatorStudio\README.txt"

echo [3.5/4] Compiling Windows Setup Installer if Inno Setup 6 is available...
set "ISCC_EXE="
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC_EXE=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if exist "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" set "ISCC_EXE=C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
if exist "C:\Program Files\Inno Setup 6\ISCC.exe" set "ISCC_EXE=C:\Program Files\Inno Setup 6\ISCC.exe"

if defined ISCC_EXE (
    "%ISCC_EXE%" installer.iss
    if errorlevel 1 (
        echo [WARN] Inno Setup compilation failed. Portable standalone EXE is still ready in dist\.
    ) else (
        echo     Installer ready: dist_installer\ZackAIVideoTranslatorStudio_Setup_v3.0.exe
    )
) else (
    echo [INFO] Inno Setup 6 not found. Install via: winget install JRSoftware.InnoSetup
    echo        Portable standalone folder ready: dist\ZackAIVideoTranslatorStudio\
)

echo [4/4] Done!
echo Standalone EXE: dist\ZackAIVideoTranslatorStudio\ZackAIVideoTranslatorStudio.exe
if /I NOT "%~1"=="--nopause" pause
