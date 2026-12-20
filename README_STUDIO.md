# Zack AI Video Translator Studio v2.0

A standalone, GPU-accelerated Windows 10/11 desktop application for professional AI video translation, multi-speaker gender-matched dubbing, and voice cloning powered by **VoxCPM2** and **Faster-Whisper**.

---

## Key Capabilities

- **Primary AI Voice Engine — VoxCPM2 (`openbmb/VoxCPM2`)**:
  - Zero-shot voice cloning directly from original video speakers, Ultimate Continuation Cloning (reference WAV + transcript), and Voice Design (text style prompts).
  - Native multilingual generation across 30 languages including **Khmer, English, Chinese, Thai, Vietnamese, Japanese, Korean**, and more.
  - Long-form speech chunking with smooth 30ms raised-cosine crossfading and reusable **Voice Templates**.
  - 6GB VRAM-safe lifecycle (automatically unloads Whisper from GPU VRAM before loading VoxCPM2, disables Windows Triton compile spikes, falls back to CPU on OOM).
  - Explicit compatible fallback engine (**Edge-TTS**) strictly gender-matched when VoxCPM2 is unavailable or unselected—never silently replaces VoxCPM2.
- **Intelligent Speaker Diarization & Male/Female Matching**:
  - Automatically detects speakers via MFCC/spectral/pitch clustering, classifies Female vs Male vocal presentation (F0 + formant/spectral analysis), enforces **Female → Female** and **Male → Male**, and assigns distinguishable voices to multiple same-gender speakers.
  - Manual override for gender, speaker renaming, speaker merging, voice preview, and interactive Speaker Timeline.
- **Professional AI Transcription & Editor**:
  - Supports **Whisper `large-v3-turbo`, `large-v3`, `medium`, `small`, `base`, `tiny`** with Silero VAD, confidence scores, deduplication, and incomplete sentence flags.
  - Full editor: inline edits (protected from overwrite), split/merge segments, timestamp adjustment, speaker reassignment, original segment audio replay, single-segment voice regeneration, search & replace, undo/redo, and continuous auto-save.
- **Context-Aware AI Translation**:
  - 6 dubbing styles (*Natural Conversation, Movie Dubbing, Documentary, Educational, Professional, Casual*), character name/terminology **Glossary Lock**, persistent **Translation Memory**, optional local **Ollama / OpenAI-compatible LLM** full-story context translation, plus built-in free context batch translator.
  - Preserves the classic **1-to-1 Numbered Aligned Script Editor** alongside interactive cards.
- **Advanced Voice Synchronization & 5-Track Audio Mixer**:
  - Pitch-preserving time-stretch (`librubberband` / `atempo`) strictly bounded so voices never sound robotic or distorted, plus silence trimming and anti-overlap scheduling.
  - Separate ON/OFF and volume controls for Original Audio, Original Character Vocals, Background Music (BGM), Sound Effects (SFX), and Translated Voice, plus Audio Fade In/Out and live synchronized audio preview.
- **High-Performance GPU/CPU Rendering & Multi-Format Export**:
  - Auto-detects **NVIDIA NVENC (`h264_nvenc`, `hevc_nvenc`)** with automatic CPU (`libx264`, `libx265`) fallback and avoids re-encoding (`-c:v copy`) whenever possible.
  - 4 quality profiles (*Fast Preview, Balanced, High Quality, Maximum Quality*) and exports to **MP4, MKV, WAV, MP3, SRT, ASS, VTT** with real-time progress, speed, and ETA.
- **Clean Project Management & Live System Monitor**:
  - Links source videos directly (zero multi-GB file duplication), saves transcription & translation separately, auto-saves & recovers interrupted projects, and monitors live CPU, RAM, GPU, VRAM, Disk, Render Speed, and AI Model Status.

---

## Project Folder Structure

```
d:\Tools\ZACK_AI_VIDEO_STUDIO\
├── video_translator.py            # Main desktop app launcher (--web for browser mode)
├── run_studio.bat                 # 1-click Windows Studio launcher
├── setup_studio.bat               # Automated Python 3.11 + PyTorch CUDA + VoxCPM2 setup
├── build_exe.bat                  # Standalone Windows EXE builder (PyInstaller)
├── VideoTranslatorStudio.spec     # PyInstaller spec (keeps AI models external)
├── installer.iss                  # Inno Setup 6 Windows Installer script
├── requirements.txt               # Core Studio dependencies
├── requirements-ai.txt            # PyTorch CUDA + VoxCPM2 + optional Demucs
├── studio/
│   ├── config.py                  # Languages, models, voice pools, render profiles
│   ├── logging_utils.py           # Rotating file logger + live ring buffer
│   ├── models.py                  # Pydantic schemas (Project, Segment, Speaker, etc.)
│   ├── hardware.py                # CPU/RAM/GPU/VRAM monitor, NVENC probe, Diagnostics
│   ├── project_manager.py         # Clean 9-folder projects, autosave, resume, templates
│   ├── media_engine.py            # FFmpeg/FFprobe, stems, waveforms, NVENC renderer
│   ├── transcription_engine.py    # Faster-Whisper engine with model caching & VAD
│   ├── speaker_engine.py          # Diarization, Male/Female detection, ref extractor
│   ├── translation_engine.py      # Context translation, styles, glossary, TM
│   ├── voice_engine.py            # VoxCPM2 primary cloning engine + Edge-TTS fallback
│   ├── sync_engine.py             # Pitch-preserving sync & 5-track studio mixer
│   ├── subtitle_engine.py         # SRT, styled ASS (bilingual), and WebVTT generator
│   ├── pipeline.py                # Background job runner with live progress & cancel
│   ├── server.py                  # FastAPI API + HTTP 206 Range media streamer
│   ├── desktop.py                 # Native Windows desktop window (pywebview/WebView2)
│   └── web/                       # Modern 12-section Studio UI (Dark & Light themes)
├── studio_data/
│   ├── projects/<Project_Name>/
│   │   ├── source/
│   │   ├── transcription/
│   │   ├── translation/
│   │   ├── voices/
│   │   ├── audio/
│   │   ├── subtitles/
│   │   ├── preview/
│   │   ├── exports/
│   │   └── project_data/
│   ├── voice_templates/
│   ├── logs/
│   └── settings.json
└── tests/
    └── test_studio_e2e.py         # Full automated E2E verification suite
```

---

## Installation & Model Setup (Windows 10 / 11)

### 1. System Prerequisites
- **Python 3.11** (64-bit, recommended for PyTorch CUDA + VoxCPM2 compatibility).
- **FFmpeg** (with `ffprobe`):
  ```cmd
  winget install Gyan.FFmpeg
  ```
  Restart your terminal after installing FFmpeg.

### 2. Automated Environment Setup
Double-click `setup_studio.bat` (or run in Command Prompt):
```cmd
setup_studio.bat
```
This creates `venv_studio` using Python 3.11, installs all core packages, detects your NVIDIA GPU to install PyTorch CUDA 12.4 (or CPU PyTorch on non-NVIDIA PCs), and installs `voxcpm`.

### 3. Launching the Desktop Application
Double-click `run_studio.bat` or run:
```cmd
venv_studio\Scripts\python.exe video_translator.py
```
To launch in a browser instead of the native desktop window:
```cmd
venv_studio\Scripts\python.exe video_translator.py --web
```

### 4. AI Model Setup (External Cache)
Models are stored outside the executable in `%USERPROFILE%\.cache\huggingface\hub` (or your custom folder in **Settings → AI & VoxCPM2 → Model Storage Directory**):
- **VoxCPM2**: `openbmb/VoxCPM2` (~4 GB, downloads automatically or via **Settings → Model Manager**)
- **Whisper**: `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (recommended for 6GB+ GPUs) or `Systran/faster-whisper-small` (fast CPU/GPU balanced)

---

## Building the Standalone Windows EXE & Installer

1. Run `build_exe.bat`.
   - Produces `dist\ZackAIVideoTranslatorStudio\ZackAIVideoTranslatorStudio.exe` with FFmpeg/FFprobe bundled and multi-GB AI models kept external.
2. *(Optional)* Open `installer.iss` in **Inno Setup 6** and click **Build → Compile** to generate `dist_installer\ZackAIVideoTranslatorStudio_Setup_v2.0.exe` supporting clean Windows installation and uninstallation without requiring Python.

---

## Troubleshooting Guide

| Issue | Cause | Solution |
|---|---|---|
| **VoxCPM2 CUDA Out of Memory on 6GB GPU** | Whisper + VoxCPM2 loaded simultaneously or browser using VRAM | The Studio automatically unloads Whisper before VoxCPM2 and switches VoxCPM2 to CPU if CUDA OOM occurs. You can also click **Settings → Free GPU VRAM** or set VoxCPM2 Device to `CPU`. |
| **`torchcodec` / `torchaudio` DLL error on Windows** | Missing FFmpeg or torchcodec backend | Ensure FFmpeg is in PATH (`winget install Gyan.FFmpeg`). Studio forces `soundfile` backend automatically. |
| **NVENC unavailable** | Non-NVIDIA GPU or outdated GPU driver | Studio probes `h264_nvenc` before rendering and falls back automatically to CPU `libx264`. |
| **Khmer subtitles show boxes (□□□)** | Khmer font missing on PC | Install **Noto Sans Khmer** or set Subtitle Font Family to **Leelawadee UI** or **Khmer OS** in Subtitle Editor. |
| **Desktop window falls back to browser** | Microsoft Edge WebView2 runtime missing | Install Evergreen WebView2 Runtime from Microsoft, or run with `--web`. |
| **Diagnostics check** | Verify PC readiness | Open **Settings → System Diagnostics** inside the app to check all 10 hardware & AI components. |
