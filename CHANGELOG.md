# Changelog — Zack AI Video Translator Studio

All notable engineering upgrades, bug fixes, and verified releases for **Zack AI Video Translator Studio**.

## [2.1.0] — 2026-12-26

### Added
- **Intelligent 12-Stage Video Compositing Engine (`studio/compositing_engine.py`)**:
  - **Multi-Box Blur / Pixel Mosaic / Solid Blackout**: Unlimited simultaneous masks with interactive preview draw/drag/resize, Gaussian blur (`gblur`), pixel mosaic (`area` + `neighbor`), solid blackout (`drawbox`), per-box time ranges, and piecewise-linear motion keyframe tracking.
  - **Logo Overlay + Chroma Key**: Multiple transparent PNG / JPG overlays with position presets (`top_left`, `top_right`, `bottom_left`, `bottom_right`, `center`, `custom`), opacity, timestamps, and adjustable `colorkey` background removal.
  - **KOL Video Banners**: Green-screen and blue-screen presenter video overlays with `chromakey`, green/blue `despill`, alpha-channel `gblur` edge feathering, `-stream_loop -1` Loop Playback, timestamps, multiple concurrent overlays, and independent KOL audio mixing (`amix`).
  - **Sponsor Video Advertisements (Mid-Roll)**: Multiple sponsor clips with 1× / 2× / 3× auto-scheduling or manual timestamps, custom durations, aspect-ratio preservation (`decrease` + centered `pad`), independent audio volume, silent-track fallback (`anullsrc`), and **Stage B clean concatenation** guaranteeing zero overlay bleed onto sponsor frames and immediate restoration after every ad.
  - **Live FFmpeg Frame Preview & 8-Track Timeline**: Single-frame `< 1s` real FFmpeg composited preview (`POST /api/projects/{id}/compositing/preview-frame`) and unified 8-track timeline + spatial/temporal conflict detector (`GET /api/projects/{id}/compositing/timeline`).
  - **FFmpeg 9.1 Filter Compatibility & Hardware Acceleration**: Automatic NVENC / Intel QSV / AMD AMF selection with CPU `libx264`/`libx265` fallback across 4 render profiles (`fast_preview`, `balanced`, `high_quality`, `maximum_quality`) and automatic `-/filter_complex` script switching for ultra-large graphs.
- **Dedicated Overlays & Ads Workspace Panel + EN / ខ្មែរ UI Toggle (`studio/web/js/compositing.js`)**:
  - Dockable **🎞 Overlays & Ads** panel with interactive video preview canvas (`#overlay-edit-canvas`), native image file picker (`GET /api/dialogs/pick-image`), and live **EN / ខ្មែរ (Khmer)** interface toggle (`#hdr-lang`).
- **Expanded Multilingual Audio & Voice Roster (`studio/config.py`, `studio/voice_engine.py`)**:
  - Added verified German (`de`: Katja, Amala, Conrad, Killian), Hindi (`hi`: Swara, Ananya, Madhur, Arjun), and Indian language (`ta`, `te`, `bn`) voice characters and Devanagari script-safe TTS routing, verified end-to-end with Faster-Whisper auto-detection, Wav2Vec2 gender classification, translation, and Edge-TTS.
- **Verification & Documentation**:
  - Added `tests/test_video_compositing_master.py` (7/7 PASS with pixel-level Chroma Key, Blur/Blackout, Despill/Loop, and Sponsor Zero-Bleed checks) and `COMPOSITING_PIPELINE.md`.

## [2.0.0] — 2026-12-26

### Added
- **Intelligent AI Model Lifecycle Manager (`studio/model_manager.py`)**:
  - Automatic GPU VRAM Guard (`prepare_vram_for`) that evicts idle heavy models in LRU order before loading Whisper / ECAPA-TDNN / Wav2Vec2 / HTDemucs / VoxCPM2 on 6–8 GB GPUs (reclaimed 1,462 MB VRAM dynamically during multi-stage pipelines).
  - Three consistent **Processing Profiles** (`Fast Mode`, `Balanced Mode`, `High Quality Mode`) applied across ASR, translation verification, TTS concurrency, and video export.
  - Startup local-model availability validator (`GET /api/models/status`) with offline-readiness indicators and missing-model warnings (never silently downloads multi-GB weights).
- **Real-Time Performance Monitoring Dashboard (`studio/perf_monitor.py`)**:
  - Live per-stage wall-clock timing, Real-Time Factor (RTF), items/sec, real cache hit rate (`hits / (hits + misses)`), CPU/RAM/GPU/VRAM telemetry, active stage ETA, and recent errors (`GET /api/performance` + top-header `📊 Perf` dashboard modal).
- **Automatic BGM & SFX Ducking (`studio/sync_engine.py`)**:
  - Smooth asymmetric 1-pole Attack / Release + micro-pause Hold-Bridge + Raised-Cosine ducking envelope driven by BOTH dubbed-voice RMS (VAD) and segment timestamps.
  - Independent BGM ducking (`duck_strength`) and gentler SFX ducking (`duck_sfx_strength`), configurable Attack/Release/Fade ms, and `duck_manual_override`.
- **Targeted Transcription Scan & Repair (`studio/transcription_engine.py`)**:
  - 4 targeted scan modes (`selected_segment`, `all_unclear`, `missing_speech`, `custom_range`) via direct PCM seeking (`±context_margin_sec`) without reprocessing the full video.
  - Word-level & timestamp diff highlighting, Accept / Reject / Restore Previous (`repair_history`), and preservation of manually verified text, speaker IDs, and approved translations.
  - Independent standalone SRT / ASS / VTT download (`GET /api/projects/{id}/subtitles/download?fmt=srt`).
- **Translation Verify → Repair → 5-Level Fallback & Dual Khmer Dubbing Compression (`studio/translation_engine.py`, `studio/khmer_localizer.py`)**:
  - 9-point QA + deterministic Khmer repair + expanded-context retry + alternate engine fallback + clause-split fallback + strict Quality-Score Guard (never replaces valid translations with lower-scoring results).
  - Dual persistent **Full Translation** vs **Shortened Dubbing Translation** preserving all numbers, currencies, names, and original transcript untouched, integrated into TTS & Auto-Fit.
- **Packaged Voice Generation Workflow & Smart Cache (`studio/voice_engine.py`)**:
  - Per-segment **Preview Candidate Before Replacement** (compare Current vs New Candidate → Replace / Keep Current / Restore Previous), Smart Voice Cache reuse, Clear Selected Voice Cache, and Retry Failed Segments.
- **Multi-Episode Sequential Processing Queue (`studio/episode_manager.py`)**:
  - Processes episodes strictly one at a time (`audio → transcribe → verify → translate → repair → voice → autofit → mix → export → completed`) with stage checkpoints, Pause/Resume/Stop/Retry, inter-episode memory release, measured ETA, and cross-episode consistent speaker voice mapping (`series_voice_map`).
- **12-Metric Quality Control Dashboard & Project Safety (`studio/server.py`, `studio/project_manager.py`, `studio/web/js/views.js`)**:
  - All 12 QC metrics with standardized status badges and clickable warning navigation straight to the affected segment.
  - Versioned project checkpoints, crash-recovery detection (`GET /api/projects/interrupted`), one-click rollback (with automatic `pre_restore` safety backup), and portable Project Backup ZIP export.
- **Multi-Vendor Hardware Video Encoding (`studio/hardware.py`, `studio/media_engine.py`)**:
  - Auto-probes NVIDIA NVENC (`h264_nvenc`/`hevc_nvenc`), Intel QuickSync (`h264_qsv`), and AMD AMF (`h264_amf`) with automatic CPU fallback and lossless stream-copy fast path.

### Performance Improvements
- **Whisper Offline-First Loading**: Passes `local_files_only=True` when local HuggingFace snapshot is already verified cached — reduced 24s clip transcription time from **38.85s → 5.86s (6.63× faster)** and full pipeline time from **52.21s → 13.59s (3.84× faster)** with identical ASR confidence (`0.88`) and QA score (`100.0/100`).
- **Single-Pass Audio Extraction & Separation**: Avoided duplicate FFmpeg decode passes during episode processing.

### Fixed
- Fixed 2-segment speaker diarization bug (`studio/speaker_engine.py`) where clips containing exactly 2 dialogue segments skipped ECAPA-TDNN cosine-distance separation because silhouette scoring requires ≥ 3 samples.
- Fixed PyInstaller packaging spec (`VideoTranslatorStudio.spec`) to include `speechbrain`, `hyperpyyaml`, `pyrubberband`, `transformers.models.audio_spectrogram_transformer`, and `transformers.models.wav2vec2`.
- Fixed FastAPI route ordering so `GET /api/projects/interrupted` is never shadowed by `GET /api/projects/{project_id}`.
- Fixed `AudioMixSettings.duck_strength` UI binding in `studio/web/js/views.js` so the BGM Duck % slider persists and controls the real DSP envelope.
