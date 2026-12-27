# Zack AI Video Translator Studio V3 Professional Edition

A professional, standalone, GPU-accelerated **Windows 10 / 11 Desktop AI Video Translation, Dubbing & Video Production Studio** built for accurate multilingual transcription (Khmer, English, German, Hindi & Indian languages, Chinese, Thai, and more), natural Cambodian Khmer dubbing translation, consistent multi-speaker voice generation, exact timeline synchronization, V3 Pro Audio Mastering, 12-stage Video Compositing & Quality Enhancement, and sequential multi-episode production.

---

## Core Architecture & Key Features

- **Single-Page Dynamic Studio Workspace**:
  - Complete end-to-end workflow on one screen: **Import → Transcribe → Translate → Voice → Subtitles → Export**.
  - **Easy Mode** & **Advanced Mode**, resizable/dockable/floatable panels, custom workspace layouts, Dark/Light themes, and **Safe Clear Workspace** / granular cache management.
- **Multi-Engine AI Voice Architecture (No Silent Engine Swapping)**:
  - **PRIMARY Engine — Standard Neural TTS (`edge_tts`)**: Fast, parallel, consistent multilingual speech generation with adaptive prosody, Khmer/English/Chinese script safety, and zero GPU VRAM overhead.
  - **SECONDARY Engine — VoxCPM2 (`openbmb/VoxCPM2`)**: Reference-based voice cloning, Ultimate Continuation Cloning, and Voice Design with CUDA KV-cache/prompt-cache optimization and CPU fallback.
  - **Packaged Voice Generation Workflow**: Per-segment **Preview Candidate Before Replacement** (compare Current vs New Candidate → Replace / Keep / Restore Previous), Smart Voice Cache reuse, **Clear Selected Voice Cache**, and **Retry Failed Segments**.
  - **Voice Character Library (SQLite)**: Unlimited profiles, Grid/List/Compact views, collections, tags, live preview, A/B comparison, and reference-audio quality validation.
- **Advanced Speech Recognition, Speech vs Music Filtering & Targeted Repair**:
  - Powered by **Faster-Whisper (`large-v3-turbo` / `large-v3`)** on CUDA + **Khmer Whisper Specialist (`PhanithLIM/whisper-small-khmer-ct2`)** for Khmer source audio.
  - **Speech vs Non-Speech Audio Event Gate**: Combines **Silero VAD** + **MIT AST (`MIT/ast-finetuned-audioset-10-10-0.4593`)** to reject instrumental music, sound effects, noise, and singing (unless enabled) from generating false subtitles.
  - **Targeted Transcription Scan & Repair**: Re-scan ONLY the problematic audio slice (`Selected Segment`, `All Unclear`, `Missing Speech Gaps Only`, or `Custom Time Range` with configurable context margin) — inspect word-level & timestamp diffs before choosing **Accept**, **Reject**, or **Restore Previous** while preserving verified text, speakers, and approved translations.
  - **Independent SRT / ASS / VTT Export**: Export standalone subtitle files at any time (`Subtitles OFF` by default for video render unless enabled manually).
- **Advanced Speaker Detection & Voice Classification**:
  - Combines **SpeechBrain ECAPA-TDNN** speaker embeddings + **Wav2Vec2 Age/Gender Classifier (`audeering/wav2vec2-large-robust-24-ft-age-gender`)** + acoustic formant/F0 analysis (`Female` / `Male` / `Uncertain`) + persistent speaker-to-character assignments.
- **Natural Khmer Translation, Verify → Repair → Fallback & Smart Dubbing Compression**:
  - **7 Khmer Translation Styles** (with Automatic Style Detection), contextual idiom normalization (English & Chinese spoken drama idioms), semantic **Khmer Number & Unit Localization** (`1,000 → ១ ពាន់`, `10,000 → ១ ម៉ឺន`, `100,000 → ១ សែន`, `1,000,000 → ១ លាន`, `1,000,000,000 → ១ ពាន់លាន`, currencies, percentages, years) while protecting phone numbers, IDs, account numbers, and model codes.
  - **Verify → Repair → 5-Level Fallback Engine**: 9-point Translation QA + expanded-context retry + alternate engine fallback + clause-split fallback + strict Quality-Score Guard (never replaces a valid translation with a lower-scoring candidate).
  - **Dual Full vs Shortened Dubbing Translation**: Keeps the full natural translation alongside a concise Khmer dubbing version (preserving all names, numbers, and meaning without ever altering the original transcript) with spoken-duration estimates and per-segment toggle.
  - Supports **Smart Free Natural v2** (no API key needed) plus 1-click OpenAI-compatible / Gemini / Groq / DeepSeek / Ollama LLM presets.
- **Auto-Fit Speech Duration, 5-Layer Audio Mixer & Smooth BGM/SFX Auto-Ducking**:
  - Measures actual generated audio duration on disk (never character-count guesses), performs Khmer grapheme-safe splitting, formant-preserving **Rubber Band** time-stretching, and strict timeline overlap validation.
  - **5-Layer Audio Control Center**: Original Dialogue, Translated AI Voice, Background Music (BGM), Sound Effects (SFX), and Ambient / Environmental Audio, with **asymmetric Attack / Release / Fade smooth auto-ducking** (independent BGM & SFX ducking strength, hold-bridging to prevent pumping, and Manual Volume Override).
- **Multi-Episode Sequential Processing Queue**:
  - Processes series episodes **strictly ONE episode at a time** (`Extract → Transcribe → Verify → Translate → Repair → Voice → Auto-Fit → Mix → Export`) with stage checkpoints, Pause / Resume / Stop / Retry from failed stage, isolated per-episode storage, and cross-episode consistent speaker voice mapping.
- **Intelligent 12-Stage Video Compositing, Overlays & Sponsor Mid-Rolls (`studio/compositing_engine.py`, `🎞 Overlays & Ads`)**:
  - **Multi-Box Blur / Pixel Mosaic / Solid Blackout**: Unlimited simultaneous masks drawn, dragged, and resized directly on the video preview with per-box timestamps, intensity/pixel controls, and linear motion keyframe tracking.
  - **Logo Overlay + Chroma Key**: Import PNG (transparent RGBA) / JPG logos with position presets, drag/resize, opacity, timestamps, and adjustable Chroma Key background removal.
  - **KOL Video Banners**: Import multiple green-screen or blue-screen presenter videos with automatic Chroma Key, green/blue Despill, alpha edge feathering, Loop Playback, timestamps, and independent KOL audio mixing.
  - **Sponsor Video Advertisements (Mid-Roll)**: Auto-insert 1×, 2×, or 3× (or manual timestamps) across multiple sponsor clips with aspect-ratio preservation, audio volume mixing, and **strict Stage B overlay exclusion** (zero masks/logos/subtitles/KOL overlays ever bleed onto sponsor frames, and normal overlays restore immediately after every ad).
  - **Live FFmpeg Preview & 8-Track Timeline**: Render exact single-frame composited previews in `< 1s`, inspect all 8 tracks (Video, Original Audio, Translated Audio, Subtitles, Logos, Masks, KOL, Sponsors) with automatic overlap conflict detection, and toggle **EN / ខ្មែរ (Khmer)** UI language live.
- **Expanded Multilingual Audio & Voice Support**:
  - Verified ASR, automatic language detection, acoustic/neural gender detection, translation, and native neural TTS voices for **Khmer (`km`)**, **English (`en`)**, **German (`de`)**, **Hindi (`hi`)**, **Tamil (`ta`)**, **Telugu (`te`)**, **Bengali (`bn`)**, plus Chinese, Thai, Vietnamese, Japanese, Korean, French, Spanish, and more.
- **V3 AI Video Quality Enhancement (`studio/compositing_engine.py`, `✨ Video Enhance`)**:
  - **Denoise** (`hqdn3d`), **Sharpen** (`unsharp`), **Color Correction** (Brightness, Contrast, Saturation via `eq`), **Lanczos Upscaling** (`1080p`, `1440p`, `2160p`), **Aspect Ratio Conversion** (`16:9`, `9:16`, `1:1`, `4:5` with Blurred Background Fit `pad_blur`, Clean Black Bars, or Center Crop), and single-pass **Video Stabilization** (`deshake`) — with zero overhead when disabled.
- **V3 Pro Audio Mastering DSP (`studio/sync_engine.py`)**:
  - **3-Band Parametric EQ + Sub-Rumble High-Pass Filter**, **Smooth RMS Dynamic Range Broadcast Compressor**, **Master Fade-In / Fade-Out**, and Soft Mastering Limiter integrated directly into the 5-layer audio mixer.
- **12-Metric Quality Control Dashboard, Asset Audit & Project Safety**:
  - Displays all 12 project health metrics with status badges and clickable segment navigation, **📦 Project Assets & Missing-File Detection (`GET /api/projects/{id}/assets/audit`)** with render history and disk usage, versioned **Checkpoints**, crash recovery, and portable **Project Backup ZIP** export.

---

## Install Standalone Windows App (No Python or Source Code Required)

1. Build on your development machine by running `build_exe.bat` (bundles the Python runtime, CUDA/CPU AI stack, UI, and `ffmpeg.exe`/`ffprobe.exe` into a standalone Windows application — AI model weights stay external and download on demand).
2. Install or run on **any Windows 10/11 (64-bit) PC**:
   - **Installer**: Run `dist_installer\ZackAIVideoTranslatorStudio_Setup_v3.0.exe` (Start Menu + Desktop shortcut + clean Uninstaller).
   - **Portable**: Copy the `dist\ZackAIVideoTranslatorStudio\` folder to any Windows PC and double-click `ZackAIVideoTranslatorStudio.exe`.
3. User projects, checkpoints, Voice Character Library, settings, and logs are saved in `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\studio_data` (or beside the EXE when `portable.flag` is present).

---

## Run From Source (Developers)

### Prerequisites
- **Windows 10 / 11 (64-bit)**
- **Python 3.11 (64-bit)** (virtual environment at `venv_studio\Scripts\python.exe`)
- **FFmpeg & FFprobe**: `winget install Gyan.FFmpeg`
- **Recommended GPU**: NVIDIA CUDA GPU (6 GB+ VRAM, e.g. RTX 4050 / 3060+); CPU fallback is built in.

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

### Verification Tests
```bat
venv_studio\Scripts\python.exe tests/test_asr_translation_v3_metrics.py
venv_studio\Scripts\python.exe tests/test_v3_professional_suite.py
venv_studio\Scripts\python.exe tests/test_video_compositing_master.py
venv_studio\Scripts\python.exe tests/test_full_studio_28.py
venv_studio\Scripts\python.exe tests/test_complete_master_studio.py
venv_studio\Scripts\python.exe tests/test_real_project_before_after.py
venv_studio\Scripts\python.exe tests/test_voice_timeline_sync.py
```

### Troubleshooting Common Issues
- **Missing AI Model Warning at Startup**: Open **📊 Perf** or **⚙ Settings** to inspect local model cache status, select a local model folder, or connect once to download on demand.
- **GPU Out of Memory (6 GB VRAM)**: Open **📊 Perf → 🧹 Free VRAM** or let the automatic VRAM Guard unload idle models between stages; use **Balanced** or **Fast** processing profile.
- **Desktop Window Fails to Open**: Run `ZackAIVideoTranslatorStudio.exe --web` to launch in your default browser; inspect `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\startup_error.log` for details.
- **Slow Video Export**: Keep Resolution & FPS on `original` with Subtitles OFF to engage lossless instant **Stream Copy** (`-c:v copy`).

### Documentation
- [ARCHITECTURE.md](ARCHITECTURE.md) — Phase 1 audit, system & V3 pipeline architecture
- [FEATURES.md](FEATURES.md) — Complete V3 Professional Edition feature catalog
- [WORKFLOW.md](WORKFLOW.md) — Step-by-step production workflow guide
- [INSTALLATION.md](INSTALLATION.md) — Windows Installer, Portable & Developer setup
- [BUILD_EXE.md](BUILD_EXE.md) — Standalone Windows EXE & Inno Setup V3 build guide
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — Diagnostics & common issue fixes
- [COMPOSITING_PIPELINE.md](COMPOSITING_PIPELINE.md) — 12-stage Video Compositing, Overlays, KOL, Sponsor Mid-Rolls & Multilingual Reference
- [TEST_REPORT.md](TEST_REPORT.md) — Functional, V3, compositing, multilingual, EXE & benchmark test report
- [CHANGELOG.md](CHANGELOG.md) — Version history & release notes

### AI Models (Stored Externally, Downloaded On Demand)
Models are cached outside the application directory in `%USERPROFILE%\.cache\huggingface\hub` (configurable in **Settings**):
- **ASR (Multilingual)**: `mobiuslabsgmbh/faster-whisper-large-v3-turbo` / `Systran/faster-whisper-large-v3`
- **ASR (Khmer Specialist)**: `PhanithLIM/whisper-small-khmer-ct2`
- **Audio Event Classifier**: `MIT/ast-finetuned-audioset-10-10-0.4593` + Silero VAD
- **Speaker Diarization & Voice Classifier**: `speechbrain/spkrec-ecapa-voxceleb` + `audeering/wav2vec2-large-robust-24-ft-age-gender`
- **Voice Cloning (Secondary TTS)**: `openbmb/VoxCPM2`
- **Stem Separation (Optional GPU)**: `HTDemucs`

---

## Project Structure

```text
ZACK_AI_VIDEO_STUDIO/
├── video_translator.py            # Main desktop app entry point
├── run_studio.bat                 # 1-click launcher (source mode)
├── setup_studio.bat               # Automated Python 3.11 + CUDA + AI dependencies setup
├── build_exe.bat                  # Standalone Windows EXE & Inno Setup installer builder
├── VideoTranslatorStudio.spec     # PyInstaller packaging spec
├── installer.iss                  # Inno Setup 6 Windows Installer script
├── requirements.txt               # Core dependencies
├── requirements-ai.txt            # PyTorch CUDA + VoxCPM2 + SpeechBrain dependencies
├── studio/
│   ├── config.py                  # Frozen-EXE/dev paths, languages, voice catalog
│   ├── desktop.py                 # Native Windows desktop shell (pywebview/WebView2)
│   ├── server.py                  # FastAPI REST API + 12-metric QC + Range streaming
│   ├── pipeline.py                # Background job orchestrator & Auto/Hybrid workflows
│   ├── episode_manager.py         # Sequential Multi-Episode queue & series voice map
│   ├── transcription_engine.py    # High-recall 2-pass ASR + Targeted Scan & Repair
│   ├── audio_event_engine.py      # Silero VAD + MIT AST Speech vs Music/SFX gate
│   ├── khmer_localizer.py         # Semantic Khmer numbers, idioms, 9-pt QA & compression
│   ├── translation_engine.py      # Context-aware translator + Verify->Repair->Fallback
│   ├── speaker_engine.py          # ECAPA-TDNN diarization + speaker management
│   ├── voice_classifier.py        # Wav2Vec2 + acoustic 3-class voice classifier
│   ├── voice_engine.py            # Primary Edge-TTS + Secondary VoxCPM2 + candidate preview
│   ├── voice_library.py           # Persistent SQLite Voice Character Library
│   ├── autofit_engine.py          # Measured Khmer duration fitting & sync validation
│   ├── sync_engine.py             # Asymmetric BGM/SFX auto-ducking & 5-layer mixer
│   ├── media_engine.py            # FFmpeg/FFprobe, stem separation & NVENC renderer
│   ├── compositing_engine.py      # 12-stage Masks, Logos, KOL, Sponsor Mid-Rolls & 8-Track Timeline
│   ├── subtitle_engine.py         # Independent SRT, styled ASS & WebVTT generator
│   ├── cache_manager.py           # Strict project-scoped cache isolation & controls
│   ├── project_manager.py         # Project persistence, checkpoints, recovery & backup ZIP
│   ├── workspace_store.py         # Dynamic workspace layouts & persistence
│   ├── hardware.py                # Live CPU/RAM/GPU/VRAM telemetry & Diagnostics
│   └── web/                       # Single-page Studio UI (HTML/CSS/JS + App Icon)
└── tests/                         # End-to-end & regression verification test suites
```
