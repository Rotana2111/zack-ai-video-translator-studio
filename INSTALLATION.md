# Installation Guide — Zack AI Video Translator Studio V3 Professional Edition

## System Requirements

| Component | Minimum (CPU Mode) | Recommended (GPU Accelerated) |
|---|---|---|
| **OS** | Windows 10 (64-bit) | Windows 10 / 11 (64-bit) |
| **CPU** | 4-core x64 processor | 8+ core modern Intel / AMD CPU |
| **RAM** | 8 GB | 16 GB or higher |
| **GPU** | Integrated / CPU fallback | NVIDIA RTX GPU with 6 GB+ VRAM (CUDA 12.x + NVENC) |
| **Storage** | 10 GB free (app + projects) | 25 GB+ SSD (app + external HuggingFace AI model cache) |
| **WebView2** | Microsoft Edge WebView2 Runtime (built into Windows 11) | Built-in |

---

## Option A — Standalone Windows Installer (Recommended for End Users)

No Python, Git, or source code required.

1. Run `dist_installer\ZackAIVideoTranslatorStudio_Setup_v3.0.exe` (keep the accompanying `ZackAIVideoTranslatorStudio_Setup_v3.0-1.bin` in the same folder).
2. Complete the installation wizard (installs per-user by default — no administrator privileges required).
3. Launch **Zack AI Video Translator Studio V3** from the Start Menu or Desktop shortcut.
4. User data, projects, checkpoints, Voice Character Library, and logs are stored in:
   `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\studio_data`

---

## Option B — Portable Standalone Distribution (USB / Any Windows PC)

1. Copy the entire `dist\ZackAIVideoTranslatorStudio\` folder to any Windows 10/11 PC.
2. *(Optional)* Create an empty file named `portable.flag` beside `ZackAIVideoTranslatorStudio.exe` to store projects and settings inside the same portable folder.
3. Double-click `ZackAIVideoTranslatorStudio.exe` (or run `ZackAIVideoTranslatorStudio.exe --web` to launch in your browser at `http://127.0.0.1:7861`).
4. `ffmpeg.exe` and `ffprobe.exe` are already bundled in the folder.

---

## Option C — Developer Source Installation

### 1. Prerequisites
- **Python 3.11 (64-bit)**
- **FFmpeg & FFprobe** (`winget install Gyan.FFmpeg`)
- **Git**

### 2. Automated Setup (Recommended)
```bat
git clone https://github.com/Rotana2111/zack-ai-video-translator-studio.git
cd zack-ai-video-translator-studio
setup_studio.bat
```

### 3. Manual Virtual Environment Setup
```bat
py -3.11 -m venv venv_studio
venv_studio\Scripts\python.exe -m pip install --upgrade pip
venv_studio\Scripts\pip.exe install -r requirements.txt
venv_studio\Scripts\pip.exe install -r requirements-ai.txt
```

### 4. Launch From Source
```bat
run_studio.bat
:: Or directly:
venv_studio\Scripts\python.exe video_translator.py          :: Native Desktop Window
venv_studio\Scripts\python.exe video_translator.py --web    :: Browser Mode
```

---

## AI Models Storage (External Cache)

Multi-GB AI models are stored **outside** the EXE folder in `%USERPROFILE%\.cache\huggingface\hub` (configurable in **⚙ Settings → Model Storage Directory**):
- Faster-Whisper (`mobiuslabsgmbh/faster-whisper-large-v3-turbo` / `Systran/faster-whisper-large-v3`)
- Khmer Whisper Specialist (`PhanithLIM/whisper-small-khmer-ct2`)
- MIT AST Audio Event Classifier (`MIT/ast-finetuned-audioset-10-10-0.4593`) + Silero VAD
- SpeechBrain ECAPA-TDNN (`speechbrain/spkrec-ecapa-voxceleb`)
- audEERING Wav2Vec2 Age/Gender (`audeering/wav2vec2-large-robust-24-ft-age-gender`)
- VoxCPM2 Secondary Voice Cloning (`openbmb/VoxCPM2`, optional)
