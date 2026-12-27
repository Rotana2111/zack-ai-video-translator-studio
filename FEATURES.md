# Complete Feature Guide — Zack AI Video Translator Studio V3 Professional Edition

## 1. AI Transcription Engine
- **Multilingual High-Recall ASR**: Faster-Whisper (`large-v3-turbo`, `large-v3`, `medium`, `small`, `base`) on CUDA/CPU + dedicated **Khmer Whisper Specialist** (`PhanithLIM/whisper-small-khmer-ct2`).
- **3 Transcription Modes**: `Fast`, `Balanced`, and `High Accuracy` (two-pass refinement + active-gap missed-speech recovery).
- **Speech vs Music/SFX Filtering**: Silero VAD + MIT AST 527-class AudioSet classifier prevents background music, sound effects, and singing from generating fake subtitles.
- **4-Mode Targeted Scan & Repair**: Re-transcribe only the selected segment, all unclear segments, missing speech gaps, or a custom time range with word-level diff & undoable repair history.

## 2. Advanced Speaker Detection & Voice Classification
- **Multi-Feature Acoustic + Neural Pipeline**: SpeechBrain ECAPA-TDNN 192-d speaker embeddings + audEERING Wav2Vec2 Age/Gender neural classifier + F0/Formant/VTL analysis (never relies on pitch alone).
- **3-Class Honest Output**: `Masculine-Sounding`, `Feminine-Sounding`, or `Uncertain` with confidence score (0–100%) and manual override.
- **Persistent Speaker Mapping**: Stable `SPEAKER_0001`, `SPEAKER_0002`, ... IDs locked across transcription, translation, TTS, and export.

## 3. Multi-Engine AI Voice Studio & Character Library
- **PRIMARY Engine**: Standard Neural TTS (`edge_tts`) — fast, parallel, natural voices across **Khmer (`km`: 10)**, **English (`en`: 10)**, **German (`de`: 4)**, **Hindi (`hi`: 4)**, **Tamil/Telugu/Bengali**, Chinese, Thai, Japanese, Korean, French, Spanish, and more.
- **SECONDARY Engine**: **VoxCPM2** (`openbmb/VoxCPM2`) reference-based voice cloning and Voice Design (manually selectable, never silently swapped).
- **SQLite Voice Character Library**: Unlimited profiles, Grid/List/Compact views, custom collections, tags, live preview, A/B comparison, and reference audio quality validator.
- **Candidate Preview Before Replacement**: Preview regenerated audio side-by-side against the active clip before replacing or restoring.

## 4. Natural Contextual Translation, Gender-Aware Pronouns & Review Panel
- **8 Khmer Translation Styles** (`Natural`, `Formal`, `Conversational`, `Subtitle-Friendly`, `Movie Dubbing`, `Professional`, `Emotional`, `Documentary`) + Auto-Style Detection & Chinese-to-Khmer calque cleanup.
- **Gender-Aware Khmer Pronoun Engine (`enforce_khmer_pronoun_consistency`)**: Enforces `គាត់` for male characters/referents and unknown gender, preserves `នាង` for female characters or when a male speaker explicitly talks about a woman, handles spoken Chinese `她/他` homophones, and enforces polite particles `បាទ/ចាស`.
- **Persistent Character Profiles & Rolling Long-Video Context**: Stores `Character ID`, `Name`, `Speaker ID`, `Gender`, `Relationship`, `Pronoun Preference`, `Voice Profile`, `Confidence`, `Notes`, and `Lock` across scenes.
- **Dedicated 📝 Review & QA Panel + 9-Category Quality Audit**: Detects pronoun mismatches, speaker flipping, duplicates, missing speech, short transcripts, unnatural translations, inconsistent names, timing errors, and segmentation warnings with inline editing & 1-click **Smart Re-Segment**.
- **Semantic Khmer Number & Unit Localization**: `1,000 → ១ ពាន់`, `10,000 → ១ ម៉ឺន`, `100,000 → ១ សែន`, `1,000,000 → ១ លាន`, `1,000,000,000 → ១ ពាន់លាន` while protecting phone numbers, IDs, and model codes.
- **Verify → Repair → 5-Level Fallback** with strict Quality-Score Guard + **Dual Full vs Shortened Dubbing Translation**.

## 5. Exact Audio/Video Synchronization & V3 Pro Audio Mastering
- **Measured Auto-Fit Engine**: Probes actual generated WAV durations on disk, applies Khmer grapheme-safe splitting, natural speed adjustment, and formant-preserving Rubber Band time-stretching with 7-point sync validation.
- **5-Layer Audio Control Center**: Original Dialogue, Translated AI Voice, Background Music (BGM), Sound Effects (SFX), and Ambient — with asymmetric Attack/Release/Fade smooth auto-ducking & Manual Override.
- **V3 Pro Audio Mastering DSP**:
  - **3-Band Parametric EQ + Sub-Rumble High-Pass Filter** (Low Shelf 160 Hz, Vocal Presence Mid 2.8 kHz, High Shelf 6.8 kHz, HPF 25–250 Hz).
  - **Broadcast Dynamic Range Compressor** (smooth 2 ms RMS envelope, configurable threshold, ratio, makeup gain).
  - **Master Fade-In / Fade-Out** + Soft Mastering Limiter (zero clipping).

## 6. 12-Stage Video Editing, Overlays & Sponsor Mid-Rolls
- **Multi-Box Masking**: Unlimited simultaneous Blur (`gblur`), Pixel Mosaic, and Solid Blackout boxes drawn/dragged/resized directly on the video preview with per-box timestamps and linear motion keyframe tracking.
- **Logo Overlay + Chroma Key**: Multiple transparent PNG/JPG logos, presets, drag/resize, opacity, timestamps, and adjustable Chroma Key background removal.
- **KOL Video Banners**: Multiple green-screen / blue-screen presenter videos with Chroma Key, Despill, alpha edge feathering, Loop Playback, timestamps, and independent KOL audio mixing.
- **Sponsor Mid-Roll Ads**: Insert 1× / 2× / 3× auto or manual timestamps across multiple clips with aspect-ratio preservation and **strict Stage B overlay exclusion** (zero masks/logos/subtitles/KOL bleed onto sponsor frames).
- **8-Track Timeline & Live FFmpeg Preview**: Unified 8-track view with spatial/temporal conflict alerts and `< 1s` single-frame preview.

## 7. V3 AI Video Quality Enhancement
- **Denoise** (`hqdn3d`), **Sharpen** (`unsharp`), **Color Correction** (Brightness, Contrast, Saturation via `eq`), **Lanczos Upscaling** (`1080p`, `1440p`, `2160p`), **Aspect Ratio Conversion** (`16:9`, `9:16`, `1:1`, `4:5` with `Blurred Background Fit`, `Clean Black Bars`, or `Center Crop`), and **Video Stabilization** (`deshake`) — with zero overhead when turned OFF.

## 8. High Performance, Multi-Episode Queue & Project Safety
- **Hardware Acceleration**: NVIDIA NVENC, Intel QSV, AMD AMF, automatic CPU `libx264`/`libx265` fallback, and lossless Stream Copy fast path across 4 Render Profiles (`Fast Preview`, `Balanced`, `High Quality`, `Maximum Quality`).
- **VRAM Guard & Perf Dashboard (`📊 Perf`)**: Real-time RTF, cache hit rate, CPU/RAM/GPU/VRAM monitoring, and 3 Processing Profiles.
- **Multi-Episode Sequential Queue**: One episode at a time with checkpoints, inter-episode memory release, ETA, and consistent series speaker voice mapping.
- **Project Safety & Asset Audit (`📦 Assets`)**: Versioned checkpoints, crash recovery, Backup ZIP, missing-file detection, render history, project-scoped cache isolation, and **EN / ខ្មែរ (Khmer)** UI toggle.
