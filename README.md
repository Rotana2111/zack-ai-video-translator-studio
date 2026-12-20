# Zack AI Video Translator Studio v2.0

A professional, standalone, GPU-accelerated **Windows 10 / 11 Desktop AI Video Translation & Dubbing Studio** powered by **VoxCPM2**, **Faster-Whisper (`large-v3-turbo`)**, **Intelligent Character Diarization**, **Context-Aware Natural Dialogue Translation**, and **3-Stem Audio Separation**.

---

## Highlights

- **Single-Page Dynamic Studio Workspace**:
  - Complete end-to-end workflow on one screen: **Import → Transcribe → Translate → Voice → Subtitles → Export**.
  - **Easy Mode** & **Advanced Mode**, plus movable, resizable, dockable, floatable panels, 7 workspace presets, custom saved layouts, Dark/Light themes, and a **Safe Clear Workspace** button.
- **Primary AI Voice Engine — VoxCPM2 (`openbmb/VoxCPM2`)**:
  - High-speed CUDA inference (KV-cache & prompt-cache optimized for 6GB+ RTX GPUs) with zero-shot speaker cloning, Ultimate Continuation Cloning, Voice Design, and CPU fallback.
  - Reusable **Voice Character Library (SQLite)** with Grid/List/Compact views, favorites, collections, custom tags, live voice preview, A/B comparison, reference-audio quality checker, and drag-and-drop speaker assignment.
  - Strict Male/Female voice compatibility checking + optional Fast Neural Edge-TTS fallback.
- **Intelligent Character Detection & Auto/Hybrid/Manual Workflows**:
  - Automatic speaker diarization with vocal-tract embeddings, 3-class voice presentation (`Female` / `Male` / `Uncertain`), confidence levels, overlapping-speech detection, and **Auto Detect + Manual Review**, **Full Auto**, and **Manual** modes.
  - Maintains consistent speaker-to-character voice identity across the entire video.
- **Smart Two-Pass Fast-Speech Transcription**:
  - Powered by **Faster-Whisper `large-v3-turbo` / `large-v3` / `medium` / `small`** on CUDA with automatic CPU fallback.
  - Artifact-free adaptive audio preprocessing, anti-hallucination loop guard, word-level timestamp snapping, mid-sentence fragment consolidation, Green/Yellow/Red confidence indicators, and range re-transcription.
- **Natural Context-Aware Spoken Dialogue Translation**:
  - **Smart Free Natural v2** (zero API key required): idiom pre-normalization, utterance context grouping, bilingual code-switching support, speaker-gender-aware Khmer spoken dubbing naturalizer (natural family pronouns, `ចាស`/`បាទ` matching, zero textbook stiffness, zero `\u200b` artifacts), Glossary Lock, and Translation Memory.
  - **1-Click Cinema-Grade LLM Presets** in Settings: Google Gemini API, Groq Llama-3.3, DeepSeek, OpenAI, and Local Ollama.
- **3-Stem Audio Separation, 4-Track Pro Mixer & Fast NVENC Rendering**:
  - Separates Original Dialogue, Background Music (BGM), and Sound Effects (SFX) with per-track Enable/Mute/Solo/Volume, Auto-Ducking, Peak/Clipping meters, and live synchronized audio preview.
  - Exports **MP4, MKV, WAV, MP3, SRT, ASS, VTT** using NVIDIA NVENC hardware encoding with automatic CPU fallback.

---

## Install Standalone App (No Python or Source Code Required)

1. Build on your dev machine by running `build_exe.bat` (bundles the Python runtime, CUDA/CPU AI stack, UI, and `ffmpeg.exe`/`ffprobe.exe` into a standalone Windows application — AI model weights stay external and download on demand).
2. Copy or install on **any Windows 10/11 PC**:
   - **Installer**: Run `dist_installer\ZackAIVideoTranslatorStudio_Setup_v2.0.exe` (creates Start Menu + Desktop shortcut + clean Uninstaller).
   - **Portable**: Copy the `dist\ZackAIVideoTranslatorStudio\` folder to any Windows PC and double-click `ZackAIVideoTranslatorStudio.exe`.
3. User projects, Voice Character Library, settings, and logs are automatically saved in `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\studio_data` (or next to the EXE if a `portable.flag` file is present).

---

## Run From Source (Developers)

### Prerequisites
- **Windows 10 / 11 (64-bit)**
- **Python 3.11** (64-bit)
- **FFmpeg & FFprobe**: `winget install Gyan.FFmpeg`

### Quick Start
```bat
setup_studio.bat
run_studio.bat
```

Or launch directly:
```bat
venv_studio\Scripts\python.exe video_translator.py          :: Native Desktop Window (WebView2)
venv_studio\Scripts\python.exe video_translator.py --web    :: Browser Mode (http://127.0.0.1:7861)
```

### AI Models (Downloaded Automatically Externally)
Models are stored outside the app in `%USERPROFILE%\.cache\huggingface\hub` (configurable in **Settings → AI & VoxCPM2**):
- **Whisper**: `mobiuslabsgmbh/faster-whisper-large-v3-turbo` (~1.6 GB)
- **VoxCPM2**: `openbmb/VoxCPM2` (~4 GB)

---

## Project Structure

```text
ZACK_AI_VIDEO_STUDIO/
├── video_translator.py            # Main desktop app entry point
├── run_studio.bat                 # 1-click launcher (source mode)
├── setup_studio.bat               # Automated Python 3.11 + CUDA + VoxCPM2 setup
├── build_exe.bat                  # Standalone Windows EXE & Installer builder
├── VideoTranslatorStudio.spec     # PyInstaller packaging spec
├── installer.iss                  # Inno Setup 6 Windows Installer script
├── requirements.txt               # Core dependencies
├── requirements-ai.txt            # PyTorch CUDA + VoxCPM2 dependencies
├── studio/
│   ├── config.py                  # Frozen-EXE/dev paths, languages, voice catalog
│   ├── desktop.py                 # Native Windows desktop shell (pywebview/WebView2)
│   ├── server.py                  # FastAPI REST API + Range media streaming
│   ├── pipeline.py                # Background job orchestrator & Auto/Hybrid workflows
│   ├── transcription_engine.py    # Two-pass fast-speech Whisper engine
│   ├── translation_engine.py      # Context-aware natural spoken dialogue translator
│   ├── speaker_engine.py          # Speaker diarization, gender detection & voice matching
│   ├── voice_engine.py            # VoxCPM2 primary cloning engine + Edge-TTS fallback
│   ├── voice_library.py           # Persistent SQLite Voice Character Library
│   ├── media_engine.py            # FFmpeg/FFprobe, 3-stem separation & NVENC renderer
│   ├── sync_engine.py             # Pitch-preserving sync & 4-track studio audio mixer
│   ├── subtitle_engine.py         # SRT, styled ASS & WebVTT generator
│   ├── workspace_store.py         # Dynamic workspace layouts & persistence
│   ├── project_manager.py         # 9-folder project management & autosave
│   ├── hardware.py                # Live CPU/RAM/GPU/VRAM telemetry & Diagnostics
│   └── web/                       # Single-page Studio UI (HTML/CSS/JS + App Icon)
└── tests/                         # Automated verification & benchmark test suites
```
