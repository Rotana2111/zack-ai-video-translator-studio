# Troubleshooting Guide — Zack AI Video Translator Studio V3

## 1. Startup & Window Issues

- **Desktop window does not appear or closes immediately**:
  - Run `ZackAIVideoTranslatorStudio.exe --web` from Command Prompt to launch in your default browser (`http://127.0.0.1:7861`).
  - Inspect `%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\startup_error.log` for exact exception details.
  - Ensure **Microsoft Edge WebView2 Runtime** is installed on Windows 10.
- **Port 7861 already in use**:
  - Launch with a custom port: `ZackAIVideoTranslatorStudio.exe --port 7890`.

## 2. AI Models & GPU / VRAM Issues

- **Missing AI Model Warning on Startup**:
  - Open **📊 Perf → AI Models** or **⚙ Settings → Model Storage Directory** to verify which local models are cached.
  - Connect to the internet once to let models download on demand into `%USERPROFILE%\.cache\huggingface\hub`, or point Model Storage Directory to an existing offline HuggingFace cache.
- **CUDA Out of Memory on 6 GB–8 GB GPUs**:
  - The built-in **VRAM Guard** (`studio/model_manager.py`) automatically evicts idle models between stages.
  - You can also click **📊 Perf → 🧹 Free VRAM** or switch Processing Profile to **Balanced** or **Fast**.
  - Set `AI Device = cpu` in Settings if you do not have an NVIDIA GPU.

## 3. Transcription & Speaker Detection Issues

- **Background music or sound effects generating subtitles**:
  - Keep **Audio Event Gate (Silero VAD + MIT AST)** enabled and **Transcribe Singing = OFF**.
- **Missed words or unclear dialogue in fast conversations**:
  - Switch Transcription Mode to **High Accuracy** or run **Targeted Scan & Repair** (`Selected Segment`, `All Unclear`, `Missing Speech`, or `Custom Time Range`) without reprocessing the whole video.
- **Speaker gender marked Uncertain or incorrect**:
  - Speakers with low acoustic/neural probability are intentionally flagged **Uncertain** rather than guessed. Click the speaker's Gender dropdown to confirm `Female` or `Male`, or click **Lock** to preserve your assignment permanently.

## 4. Translation, Voice & Timeline Sync Issues

- **Long Khmer speech marked OVERFLOW**:
  - Enable **Shortened Dubbing Translation** (preserves meaning, numbers, and names cleanly) and click **Auto-Fit All**.
  - Avoid forcing excessive speed; inspect the **📊 Sync Report** modal for exact per-segment timing diagnostics.
- **Edge-TTS network error**:
  - Primary Standard TTS (`edge_tts`) requires an active internet connection. Verify outbound HTTPS access or switch a speaker to the local offline secondary **VoxCPM2** engine.
- **Old audio or translations appearing from a previous run**:
  - Click **🗄 Cache → Clear Current Project Data** (never deletes your original video, saved projects, or Voice Library), or **🔄 Refresh** to reload from disk.

## 5. Video Compositing, Overlays & Rendering Issues

- **Hardware encoder (NVENC / QSV / AMF) fails on older drivers**:
  - The compositing and render engines automatically fall back to CPU `libx264` / `libx265`. Updating NVIDIA/Intel/AMD drivers restores GPU acceleration.
- **Slow video export when no overlays are used**:
  - Ensure **✨ Video Enhance** is OFF, no masks/logos/KOL/sponsors are enabled, Subtitles burn-in is OFF, and Resolution/FPS are set to `original` to engage instant lossless **Stream Copy (`-c:v copy`)**.
- **Missing Logo, KOL, or Sponsor file after moving folders**:
  - Click **📦 Assets** in the left Project panel to run the **Missing-File Audit** and immediately identify which asset path moved or disappeared.
