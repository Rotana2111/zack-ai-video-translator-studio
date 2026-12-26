# Build Instructions — Standalone Windows Executable (.exe)

This guide explains how to build, package, and verify **Zack AI Video Translator Studio** as a standalone Windows 10/11 application that runs **without requiring Python or source code** on the target PC.

---

## 1. Prerequisites (Build Machine)

- **OS**: Windows 10 / 11 (64-bit)
- **Python**: Python 3.11 (64-bit) installed in `venv_studio\` (via `setup_studio.bat`)
- **PyInstaller**: `6.10.0+` (installed in `venv_studio\Scripts\pyinstaller.exe`)
- **FFmpeg & FFprobe**: Installed on `PATH` (e.g., `winget install Gyan.FFmpeg`) so `build_exe.bat` bundles `ffmpeg.exe` and `ffprobe.exe` into the release folder.
- **Optional (Installer)**: Inno Setup 6 (`winget install JRSoftware.InnoSetup`) to compile `dist_installer\ZackAIVideoTranslatorStudio_Setup_v2.0.exe`.

---

## 2. Model Packaging Strategy (Important)

Multi-GB AI models are **intentionally NOT bundled inside the EXE**:

| Model | Purpose | Approx Size | Default External Cache Path |
|---|---|---:|---|
| `mobiuslabsgmbh/faster-whisper-large-v3-turbo` | Multilingual ASR (Required) | ~1.6 GB | `%USERPROFILE%\.cache\huggingface\hub` |
| `PhanithLIM/whisper-small-khmer-ct2` | Khmer Specialist ASR | ~480 MB | `%USERPROFILE%\.cache\huggingface\hub` |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | Speech vs Music/SFX Gate | ~340 MB | `studio_data\models\ast_audioset` |
| `speechbrain/spkrec-ecapa-voxceleb` | Speaker Diarization | ~90 MB | `studio_data\models\ecapa_voxceleb` |
| `audeering/wav2vec2-large-robust-24-ft-age-gender` | Voice Classifier | ~1.2 GB | `studio_data\models\wav2vec2_age_gender` |
| `openbmb/VoxCPM2` | Secondary Voice Cloning TTS | ~4.5 GB | `%USERPROFILE%\.cache\huggingface\hub` |

Users can select a custom local model directory inside **Settings → Model Storage Directory** or copy an existing HuggingFace cache folder for offline operation. At startup and in the **📊 Perf** modal, the app validates cached models and clearly displays any missing-model warnings without silently downloading huge weights unexpectedly.

---

## 3. Building the Standalone Windows One-Folder EXE

Run from the repository root:

```bat
build_exe.bat
```

For non-interactive / CI builds:

```bat
build_exe.bat --nopause
```

Or invoke PyInstaller directly:

```bat
venv_studio\Scripts\pyinstaller.exe --noconfirm --clean VideoTranslatorStudio.spec
```

### Build Output Layout

```text
dist/
└── ZackAIVideoTranslatorStudio/
    ├── ZackAIVideoTranslatorStudio.exe   # Standalone Windows desktop launcher
    ├── _internal/                         # Python 3.11 runtime, CUDA/CPU AI libs, studio/web UI
    ├── ffmpeg.exe                         # Bundled FFmpeg binary
    ├── ffprobe.exe                        # Bundled FFprobe binary
    ├── README.txt                         # Quick-start & model path guide
    └── VERSION.txt                        # Release version metadata
```

*(Note: One-folder distribution is the recommended default for PyTorch + CUDA + Transformers AI applications because startup is near-instant, DLL loading is deterministic, and troubleshooting is straightforward.)*

---

## 4. Writable User Data & Portable Mode

Never write temporary files or projects into `Program Files`:

- **Default Installed Mode**: Projects, checkpoints, Voice Library SQLite DB, settings, caches, and logs are automatically written to:
  `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\studio_data`
- **Portable Mode**: Create an empty file named `portable.flag` beside `ZackAIVideoTranslatorStudio.exe` to store `studio_data\` beside the executable.
- **Startup Crash Logs**: If any startup exception occurs when running windowed (`console=False`), full tracebacks are saved to `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\startup_error.log`.

---

## 5. Verifying the Built EXE

1. Launch in headless server verification mode:
   ```bat
   dist\ZackAIVideoTranslatorStudio\ZackAIVideoTranslatorStudio.exe --web --no-browser --port 7891
   ```
2. Verify HTTP UI (`GET http://127.0.0.1:7891/`), system metrics (`/api/system/metrics`), model status (`/api/models/status`), performance monitor (`/api/performance`), project creation, video import, transcription, Khmer translation, voice generation, mixing, save/reopen, and MP4 export.
3. Launch native desktop mode by double-clicking `dist\ZackAIVideoTranslatorStudio\ZackAIVideoTranslatorStudio.exe` (uses Windows Edge WebView2; automatically falls back to default browser if WebView2 is absent).
4. Inspect `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\studio_data\logs\` to confirm zero missing DLL or import errors.

---

## 6. Runtime Dependencies on Target Windows PCs

- **Windows 10 / 11 (64-bit)**
- **Microsoft Edge WebView2 Runtime** (pre-installed on Windows 11 and modern Windows 10; browser fallback built in)
- **Visual C++ Redistributable 2015–2022 (x64)** (standard on Windows)
- **Optional GPU**: NVIDIA Driver (CUDA 12.x compatible) for GPU acceleration; automatically falls back to CPU mode on non-NVIDIA systems.
