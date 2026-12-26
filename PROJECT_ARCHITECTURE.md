# Project Architecture — Zack AI Video Translator Studio v2.0

## 1. High-Level System Overview

Zack AI Video Translator Studio is a hybrid local desktop application:
- **Native Shell**: `video_translator.py` → `studio/desktop.py` embeds a local **FastAPI + Uvicorn** server inside a **pywebview (Windows Edge WebView2)** desktop window (with `--web` browser mode fallback).
- **Single-Page Studio UI**: `studio/web/` (`index.html`, `css/studio.css`, `js/app.js`, `js/workspace.js`, `js/views.js`, `js/compositing.js`) provides a dockable, resizable 5-zone studio workspace with interactive video overlay canvas (`#overlay-edit-canvas`), **🎞 Overlays & Ads** panel, and live **EN / ខ្មែរ** UI language switching.
- **Isolated Project Storage**: Each project owns a self-contained folder under `studio_data/projects/<name>_<id>/` with separate subfolders (`source/`, `transcription/`, `translation/`, `voices/`, `audio/`, `subtitles/`, `preview/`, `exports/`, `project_data/checkpoints/`, `cache/`, `temp/`).

---

## 2. End-to-End Processing Pipeline

```text
Import Video (FFprobe + Video Fingerprint)
  │
  ▼
1. Audio Extraction & Stem Separation (studio/media_engine.py)
   ├─ original_24k.wav & original_16k.wav (single FFmpeg pass)
   └─ 5-Layer Stems: Original Dialogue, BGM, SFX, Ambient (Spectral HPSS / HTDemucs)
  │
  ▼
2. Speech vs Music/SFX Gate + Two-Pass ASR (studio/audio_event_engine.py, studio/transcription_engine.py)
   ├─ Silero VAD + MIT AST 527-class AudioSet filter (rejects music/SFX/singing hallucinations)
   ├─ Faster-Whisper large-v3-turbo / large-v3 / PhanithLIM Khmer specialist (offline-first CUDA/CPU)
   ├─ Pass-2 refinement + active-gap missed-speech recovery + 6-category Completeness Timeline
   └─ Targeted Scan & Repair (4 modes, direct PCM slice seek, word-diff, undoable repair_history)
  │
  ▼
3. Speaker Diarization & Voice Classification (studio/speaker_engine.py, studio/voice_analyzer.py, studio/voice_classifier.py)
   ├─ SpeechBrain ECAPA-TDNN 192-d speaker embeddings + cosine clustering (incl. 2-segment exact guard)
   ├─ audEERING Wav2Vec2 Age/Gender neural classifier + acoustic F0/Formant/VTL fusion (M/F/Uncertain)
   └─ Central Speaker Assignment Manager (studio/assignment_manager.py) -> Voice Character Library (SQLite)
  │
  ▼
4. Natural Translation, Verify -> Repair -> Fallback & Khmer Compression (studio/translation_engine.py, studio/khmer_localizer.py)
   ├─ 7 Khmer styles + Auto-Style + Semantic Khmer Number/Unit Localization (protects phone/ID/model codes)
   ├─ 9-Point Translation QA + 5-Level Fallback Chain + Quality-Score Guard
   └─ Dual Full Translation vs Shortened Dubbing Translation (never modifies original_text)
  │
  ▼
5. Multi-Engine Voice Synthesis & Smart Cache (studio/voice_engine.py)
   ├─ PRIMARY: Standard Neural TTS (edge_tts) — profile-aware parallel batching + recovery sweeps
   ├─ SECONDARY: VoxCPM2 — reference audio cloning / voice design (no silent engine switching!)
   └─ Candidate Preview before replacement (Replace / Keep / Restore Previous) + Smart Cache Reuse
  │
  ▼
6. Measured Auto-Fit & Synchronized 5-Layer Auto-Ducking Mix (studio/autofit_engine.py, studio/sync_engine.py)
   ├─ Exact disk WAV duration probing + Khmer grapheme-safe splitting + formant-preserving Rubber Band
   ├─ Asymmetric 1-pole Attack/Release + Hold-Bridge + Raised-Cosine BGM & SFX Ducking Envelope
   └─ Soft mastering limiter + 7-point Timeline Sync Validation
  │
  ▼
7. Intelligent 12-Stage Video Compositing, Export & Multi-Episode Queue (studio/compositing_engine.py, studio/media_engine.py, studio/episode_manager.py)
   ├─ Stream Copy (-c:v copy) fast path when no overlays/ads are active
   ├─ Stage A Compositing: Multi-Box Blur/Mosaic/Blackout (+ Keyframes) -> Subtitles -> Logos (+ Chroma Key) -> KOL Banners (Chroma Key + Despill + Feather + Loop + Audio)
   ├─ Stage B Sponsor Mid-Rolls: Clean 1x/2x/3x/Manual concat (zero overlay bleed onto ads, auto-restore after ads!)
   ├─ Stage C Validation: FFprobe stream/duration integrity check + 8-Track Timeline & conflict detector
   ├─ Encoders: NVENC / QSV / AMF hardware acceleration + automatic CPU libx264/libx265 fallback across 4 profiles
   └─ Sequential 1-at-a-time Episode Queue with stage checkpoints, VRAM release, ETA & series_voice_map
```

---

## 3. Core Supporting Subsystems

| Module | Responsibility |
|---|---|
| `studio/model_manager.py` | VRAM-aware LRU model eviction (`prepare_vram_for`), 3 Processing Profiles (`fast`/`balanced`/`high_quality`), startup local-model validation |
| `studio/perf_monitor.py` | Real-time per-stage elapsed time, RTF, throughput, cache hit rate, CPU/RAM/GPU/VRAM telemetry, errors |
| `studio/cache_manager.py` | Strict project-scoped cache keys (project ID + video/audio fingerprints + text hash + voice/model version) & safe clearing |
| `studio/project_manager.py` | Atomic JSON persistence, versioned checkpoints, crash-recovery detection, rollback (`pre_restore` backup), Backup ZIP |
| `studio/voice_library.py` | Persistent SQLite Voice Character Library, reference audio validation, import/export, collections & favorites |
| `studio/compositing_engine.py` | 12-stage FFmpeg masking, logo Chroma Key, KOL green/blue-screen despill/loop, Stage B sponsor mid-rolls, live preview frames & 8-track timeline |
| `studio/hardware.py` | `nvidia-smi` telemetry, CPU/RAM/Disk metrics, multi-vendor FFmpeg encoder probing (NVENC/QSV/AMF), diagnostics |
