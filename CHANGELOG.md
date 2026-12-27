# Changelog — Zack AI Video Translator Studio

All notable engineering upgrades, bug fixes, and verified releases for **Zack AI Video Translator Studio**.

## [3.1.0] — 2026-12-27 — Advanced ASR, Diarization Continuity & Gender/Context Translation Upgrade

### Added
- **Gender-Aware Khmer Pronoun & Referent Consistency Engine (`studio/khmer_localizer.py`, `studio/translation_engine.py`)**:
  - `enforce_khmer_pronoun_consistency()` & `check_khmer_pronoun_consistency()` distinguish the speaker from the person being discussed (preserving `នាង` when a man speaks about a woman, repairing erroneous `នាង → គាត់` for male characters/referents, handling Chinese `她/他` spoken homophones, defaulting uncertain/unknown gender to neutral `គាត់`, and enforcing `បាទ/ចាស`).
  - Expanded `CharacterProfile` with `relationship` and `pronoun_preference` (`auto | male | female | neutral`), persisted via `PUT /api/projects/{id}/characters/{cid}` and injected with rolling conversation summaries across long multi-scene videos.
  - Added `subtitle_friendly` Khmer style and Chinese-to-Khmer calque cleanup.
- **Speaker Diarization Stability & Temporal Continuity (`studio/speaker_engine.py`, `studio/models.py`)**:
  - Added configurable `speaker_similarity_threshold` and `speaker_temporal_smoothing`, outlier-resilient single-speaker homogeneity guard, acoustic-corroborated returning-speaker merge, and `_apply_temporal_speaker_continuity()` hysteresis smoother eliminating `A → B → A` speaker flicker across pauses, volume shifts, and BGM changes (`0.0%` DER on 10-sentence single-speaker and 4-speaker 2M+2F benchmarks).
- **Smart Sentence & Subtitle Segmentation + 9-Category QC Audit (`studio/transcription_engine.py`, `studio/translation_engine.py`)**:
  - Added `smart_resegment_subtitles()` (`POST /api/projects/{id}/segments/smart-resegment`) merging same-speaker mid-sentence fragments while strictly respecting speaker boundaries.
  - Added `run_project_quality_audit()` (`GET /api/projects/{id}/quality-audit`) detecting pronoun mismatches, speaker flipping, duplicates, missing speech, suspicious short transcripts, unnatural translations, inconsistent names, timing errors, and segmentation warnings.
- **Dedicated Transcription & Translation Review Panel (`studio/web/js/review_panel.js`, `📝 Review & QA`)**:
  - Inline review table displaying Original/Translated text, Speaker ID, Character Name, Gender, Confidence, QA score, timestamps, 9-category warning badges, persistent Character Profile editor, and 1-click Verify & Repair / Smart Re-Segment / Retranslate / Retranscribe actions.
- **Quantitative Metrics Benchmark Suite (`tests/test_asr_translation_v3_metrics.py`)**:
  - All 8 scenarios verified (`WER`, `CER`, `DER`, `Pronoun Consistency %`, `Timestamp Error`).

### Fixed
- Fixed Khmer Pass-2 gap-recovery bugs in `studio/transcription_engine.py` where contained micro-burst hallucinations (`0.16s`) and adjacent prefix echoes inflated fast Khmer CER from `0.0%` to `107.2%`; forced `float16` CUDA precision for `whisper-khmer`.
- Fixed Khmer spaceless regex lookahead in `_KH_FEMALE_PRON_RE` so spaceless Cambodian Khmer clauses (`នាងបានទៅទីនោះ។`) match and repair accurately while protecting compound nouns (`នាងរាំ`, `នាងល្ខោន`, `នាងដៃ`).
- Consolidated `PUT /api/projects/{id}/characters/{id}` in `studio/server.py` to support `relationship` and `pronoun_preference` cleanly without route shadowing.

## [3.0.0] — 2026-12-26 — V3 Professional Edition

### Added
- **V3 AI Video Quality Enhancement Engine (`studio/models.py`, `studio/compositing_engine.py`, `studio/web/js/compositing.js`)**:
  - Configurable **Denoise** (`hqdn3d`), **Sharpen** (`unsharp`), **Color Correction** (Brightness, Contrast, Saturation via `eq`), **Lanczos Upscaling** (`1080p`, `1440p`, `2160p`), **Aspect Ratio Conversion** (`16:9`, `9:16`, `1:1`, `4:5` with `pad_blur` Blurred Background Fit, `pad_black`, and `crop_fill`), and single-pass **Video Stabilization** (`deshake`).
  - Integrated into both full GPU/CPU renders and `< 1s` live FFmpeg Preview frames, with zero-overhead neutral skip so lossless Stream Copy remains untouched when disabled.
  - Added dedicated **✨ Video Enhance** tab inside the **🎞 Overlays & Ads** panel.
- **V3 Professional Audio Mastering DSP (`studio/models.py`, `studio/sync_engine.py`, `studio/web/js/views.js`)**:
  - **3-Band Broadcast Parametric EQ + Sub-Rumble High-Pass Filter** (`apply_professional_eq`: Butterworth HPF + Audio EQ Cookbook low-shelf 160 Hz, vocal presence peaking 2.8 kHz, high-shelf 6.8 kHz).
  - **Smooth RMS-Envelope Dynamic Range Broadcast Compressor** (`apply_dynamic_compressor`: 2 ms block RMS follower with asymmetric attack/release, configurable threshold, ratio, and makeup gain).
  - **Master Fade-In / Fade-Out** integrated directly into the 5-layer Audio Mixer UI & `build_synchronized_mix()`.
- **V3 Asset Management, Missing-File Detection & Render History (`studio/project_manager.py`, `studio/server.py`, `studio/web/js/views.js`)**:
  - Added `audit_project_assets()` & `GET /api/projects/{id}/assets/audit` inspecting source video, audio stems, speaker refs, logo images, KOL videos, sponsor clips, export history, and project disk usage, exposed via the **📦 Assets** modal.
- **V3 Automated Verification & Complete Documentation Suite**:
  - Added `tests/test_v3_professional_suite.py` (7/7 PASS with FFT spectral EQ proof, 4:1 compressor gain-reduction proof, `1080×1920` 9:16 `pad_blur` check, asset audit missing-file check, and 30s 15-segment 720p NVENC `18.4×–19.7×` realtime benchmark).
  - Added complete V3 documentation set: `ARCHITECTURE.md`, `FEATURES.md`, `WORKFLOW.md`, `INSTALLATION.md`, `BUILD_EXE.md`, `TROUBLESHOOTING.md`, updated `README.md`, `CHANGELOG.md`, `TEST_REPORT.md`, and `requirements.txt`.
- **V3.0.0 Standalone Windows EXE & Setup Installer**:
  - Upgraded `studio/__init__.py`, `installer.iss`, `build_exe.bat`, and UI branding to **V3.0.0 Professional Edition** (`ZackAIVideoTranslatorStudio_Setup_v3.0.exe`).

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
