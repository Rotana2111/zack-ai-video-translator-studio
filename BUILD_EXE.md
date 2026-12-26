# Building the Standalone Windows EXE & Installer — V3 Professional Edition

This guide explains how to reproduce the standalone Windows 10/11 desktop package (`ZackAIVideoTranslatorStudio.exe`) and Windows Setup Installer (`ZackAIVideoTranslatorStudio_Setup_v3.0.exe`).

---

## Prerequisites

1. Working Python 3.11 virtual environment at `venv_studio\` (`setup_studio.bat` completed).
2. **PyInstaller 6.x** installed in `venv_studio\` (`pip install pyinstaller`).
3. **FFmpeg & FFprobe** available on system `PATH` (`where ffmpeg` and `where ffprobe`).
4. *(Optional, for Setup Installer)* **Inno Setup 6**: `winget install JRSoftware.InnoSetup`.

---

## 1-Command Build

```bat
build_exe.bat
```

For non-interactive / CI builds without waiting for a keypress:
```bat
cmd /c build_exe.bat --nopause
```

---

## What `build_exe.bat` Performs

1. **PyInstaller Compilation (`VideoTranslatorStudio.spec`)**:
   - Entry point: `video_translator.py` (windowed native desktop shell via `pywebview` / Edge WebView2, `console=False`).
   - Bundles the entire `studio/web/` UI (`index.html`, `css/studio.css`, `js/app.js`, `js/workspace.js`, `js/views.js`, `js/compositing.js`, `assets/app.ico`).
   - Bundles all core Python modules (including `studio.compositing_engine`, `faster_whisper`, `ctranslate2`, `onnxruntime`, `edge_tts`, `speechbrain`, `voxcpm`, `pyrubberband`, `soxr`, `soundfile`, `librosa`, `transformers` audio/speech submodules, and NVIDIA CUDA cuBLAS/cuDNN/cuNVRTC DLLs).
   - Keeps multi-GB HuggingFace AI model weights **external** so the EXE remains compact, updatable, and never breaks Windows PE limits.
2. **FFmpeg Bundling**: Copies `ffmpeg.exe` and `ffprobe.exe` directly into `dist\ZackAIVideoTranslatorStudio\`.
3. **Release Metadata**: Generates `VERSION.txt` (`V3.0.0 Professional Edition`) and `README.txt` inside the standalone folder.
4. **Inno Setup 6 Installer (`installer.iss`)**: Compiles a modern per-user Windows installer using LZMA2 disk-spanning into `dist_installer\ZackAIVideoTranslatorStudio_Setup_v3.0.exe` (+ `.bin` payload).

---

## Build Outputs

| Artifact | Location | Notes |
|---|---|---|
| Portable Standalone EXE | `dist\ZackAIVideoTranslatorStudio\ZackAIVideoTranslatorStudio.exe` | Ready to run directly or copy to any Windows 10/11 PC |
| Bundled Media Tools | `dist\ZackAIVideoTranslatorStudio\ffmpeg.exe`, `ffprobe.exe` | Auto-resolved ahead of system PATH |
| Windows Setup Installer | `dist_installer\ZackAIVideoTranslatorStudio_Setup_v3.0.exe` (+ `-1.bin`) | Start Menu + Desktop shortcut + Clean Uninstaller |

---

## Clean-Environment Verification Checklist

Before distributing a build, verify the EXE with `venv_studio` and `PYTHONPATH` stripped from `PATH`/environment:
1. Boot `ZackAIVideoTranslatorStudio.exe --web --no-browser --port 7895` and verify `GET /api/system/metrics` responds HTTP `200` within 10s.
2. Verify `/` and `/static/js/compositing.js` load cleanly.
3. Verify `GET /api/models/status` and `GET /api/performance` return valid telemetry.
4. Run a full real project inside `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\studio_data`: Import → Transcribe → Translate → Voice → Compositing Masks & Video Enhance → Preview Frame → 8-Track Timeline → Asset Audit → Final MP4 Export.
5. Verify `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\startup_error.log` does NOT exist.
