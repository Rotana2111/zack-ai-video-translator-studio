# Architecture & Phase 1 Audit — Zack AI Video Translator Studio V3 Professional Edition

**Version**: `3.0.0`  
**Platform**: Windows 10 / 11 (64-bit), Python 3.11, PyTorch CUDA + CPU Fallback, FastAPI + WebView2 Desktop Shell, FFmpeg 9.1.

---

## 1. Phase 1 Full Codebase Audit Summary

Every module in `studio/` was inspected prior to V3 upgrades:

| Subsystem | Module(s) | Pre-V3 Status | V3 Upgrade / Finding |
|---|---|---|---|
| **Desktop Shell & API** | `video_translator.py`, `studio/desktop.py`, `studio/server.py` | Working | Added `GET /api/projects/{id}/assets/audit`, image picker, V3 branding (`3.0.0`) |
| **ASR & Audio Event Gate** | `studio/transcription_engine.py`, `studio/audio_event_engine.py` | Working (offline-first CUDA) | Verified Fast / Balanced / High Accuracy modes, Khmer specialist, MIT AST + Silero VAD, 4-mode targeted repair |
| **Speaker Diarization & Gender** | `studio/speaker_engine.py`, `studio/voice_classifier.py`, `studio/voice_analyzer.py` | Working | ECAPA-TDNN 192-d + Wav2Vec2 Age/Gender + Formant/F0 fusion, `MASCULINE`/`FEMININE`/`UNCERTAIN`, manual override |
| **Translation & Khmer Localizer** | `studio/translation_engine.py`, `studio/khmer_localizer.py` | Working | 7 styles, semantic Khmer numbers, 9-pt QA + 5-level fallback + dual full/shortened dubbing |
| **Multi-Engine Voice TTS** | `studio/voice_engine.py`, `studio/voice_library.py`, `studio/assignment_manager.py` | Working | Primary Edge-TTS (KM/EN/DE/HI/TA/TE/BN) + Secondary VoxCPM2, candidate preview, SQLite library |
| **Timeline Sync & Auto-Fit** | `studio/autofit_engine.py`, `studio/sync_engine.py` | Working (missing EQ/Comp) | **V3 Added**: 3-Band Parametric EQ + Sub-Rumble HPF + Smooth RMS Broadcast Compressor + Master Fades |
| **Video Compositing & Enhance** | `studio/compositing_engine.py`, `studio/media_engine.py` | Compositing done; Enhance missing | **V3 Added**: Denoise (`hqdn3d`), Sharpen (`unsharp`), Brightness/Contrast/Saturation (`eq`), Lanczos Upscale (`1080p`/`1440p`/`2160p`), Aspect Ratio (`16:9`/`9:16`/`1:1`/`4:5` + `pad_blur`), Stabilization (`deshake`) |
| **Project, Cache & Assets** | `studio/project_manager.py`, `studio/cache_manager.py` | Checkpoints/Cache done; Asset audit missing | **V3 Added**: `audit_project_assets()` with missing-file detection, disk usage & render history |
| **Performance & VRAM Guard** | `studio/model_manager.py`, `studio/perf_monitor.py`, `studio/hardware.py` | Working | LRU VRAM Guard (`1,462 MB` reclaimed), NVENC/QSV/AMF/CPU, 4 render profiles, live telemetry |
| **Packaging** | `VideoTranslatorStudio.spec`, `installer.iss`, `build_exe.bat` | Working (v2.0) | Upgraded to **V3.0.0** standalone EXE + Inno Setup `Setup_v3.0.exe` |

---

## 2. End-to-End V3 Processing Pipeline

```text
Import Video (FFprobe + Video Fingerprint)
  │
  ▼
1. Single-Pass Audio Extraction & 5-Layer Stem Separation (studio/media_engine.py)
   ├─ original_24k.wav & original_16k.wav
   └─ Original Dialogue, BGM, SFX, Ambient (Spectral HPSS / HTDemucs GPU)
  │
  ▼
2. Speech vs Music/SFX Gate + Two-Pass ASR (audio_event_engine.py, transcription_engine.py)
   ├─ Silero VAD + MIT AST 527-class filter (rejects music/SFX/singing hallucinations)
   ├─ Faster-Whisper large-v3-turbo / large-v3 + PhanithLIM Khmer Whisper Specialist
   └─ Pass-2 refinement + active-gap recovery + 4-mode Targeted Scan & Repair
  │
  ▼
3. Speaker Diarization & Voice Classification (speaker_engine.py, voice_classifier.py)
   ├─ SpeechBrain ECAPA-TDNN 192-d clustering + configurable similarity threshold + temporal continuity hysteresis smoother
   ├─ audEERING Wav2Vec2 Age/Gender + acoustic F0/Formant fusion -> Persistent Character Profiles (relationship, pronoun_preference)
   └─ Smart Sentence/Subtitle Re-Segmentation (merges same-speaker mid-sentence fragments, strictly respects speaker changes)
  │
  ▼
4. Gender-Aware & Context-Aware Translation + 9-Category QC Audit (translation_engine.py, khmer_localizer.py, review_panel.js)
   ├─ 8 Khmer styles (incl. subtitle_friendly) + Rolling Context Summary + Gender Pronoun Consistency Engine (គាត់ vs នាង)
   ├─ 9-Point Translation QA + 5-Level Fallback + 9-Category Project QC Audit + Dual Full/Shortened Dubbing
   └─ Dedicated 📝 Review & QA Panel (inline text/speaker/character/pronoun/gender editor)
  │
  ▼
5. Multi-Engine TTS & Candidate Preview (voice_engine.py)
   ├─ PRIMARY: Standard Neural TTS (Edge-TTS: KM, EN, DE, HI, TA, TE, BN, ZH, TH, etc.)
   └─ SECONDARY: VoxCPM2 reference-audio voice cloning (no silent engine switching!)
  │
  ▼
6. Measured Auto-Fit, 5-Layer Auto-Ducking & V3 Pro Audio Mastering (autofit_engine.py, sync_engine.py)
   ├─ Exact disk WAV duration probing + Khmer grapheme-safe split + Rubber Band formant-safe stretch
   ├─ Asymmetric Attack/Release + Hold-Bridge + Raised-Cosine BGM & SFX Ducking
   └─ V3 3-Band Parametric EQ + High-Pass + Smooth RMS Broadcast Compressor + Master Fade In/Out + Soft Limiter
  │
  ▼
7. Intelligent 12-Stage Video Enhancement, Compositing & Sponsor Mid-Rolls (compositing_engine.py)
   ├─ Zero-overhead Stream Copy (-c:v copy) when no overlays/enhance/sponsors are active
   ├─ Stage A: V3 Video Enhance (Deshake -> Denoise -> Sharpen -> Color Grade -> Upscale/Aspect)
   │           -> Multi-Box Masks (+ Keyframes) -> Subtitles -> Logos (+ Chroma Key) -> KOL Banners (+ Despill/Feather/Loop/Audio)
   ├─ Stage B: Clean Sponsor Mid-Roll Concatenation (1x/2x/3x/Manual — ZERO overlay bleed onto ads!)
   └─ Stage C: Hardware Encode (NVENC/QSV/AMF -> CPU fallback) + FFprobe Output Integrity Validation
```

---

## 3. Isolated Project Storage Layout

Every project writes strictly inside its own folder (`%LOCALAPPDATA%\ZackAIVideoTranslatorStudio\studio_data\projects\<name>_<id>\` in EXE mode or `studio_data\projects\` in source mode):
- `source/` (+ `overlay_assets/logo|kol|sponsor/`), `audio/`, `transcription/`, `translation/`, `voices/`, `subtitles/`, `preview/`, `exports/`, `project_data/checkpoints/`, `cache/`, `temp/`.
- External AI model weights remain in `%USERPROFILE%\.cache\huggingface\hub` (configurable in **Settings**).
