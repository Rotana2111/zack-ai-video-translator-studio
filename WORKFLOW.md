# Production Workflow Guide — Zack AI Video Translator Studio V3

Follow this streamlined single-page studio workflow to take any video from raw import to a professionally dubbed, enhanced, overlaid, and sponsor-ready final export.

---

## Step 1 — Import Video & Create Project
1. Click **＋ New** (or drag and drop a video onto the preview area) to create an isolated project.
2. Inspect automatic FFprobe metadata (resolution, FPS, duration, audio codec/sample rate) in the left **Project & Media** panel.
3. Click **📦 Assets** at any time to verify all linked media files and inspect disk usage & render history.

## Step 2 — Transcribe & Detect Speakers
1. Select **Source Language** (`Auto-Detect`, `Khmer`, `English`, `Chinese`, `German`, `Hindi`, etc.) and **Transcription Mode** (`Fast`, `Balanced`, or `High Accuracy`).
2. Click **Transcribe** (or **⚡ Auto Run** for one-click Hybrid/Auto execution).
3. The engine automatically extracts 5-layer audio stems, filters out background music/SFX via Silero VAD + MIT AST, runs two-pass Faster-Whisper ASR, and identifies speakers via ECAPA-TDNN + Wav2Vec2.
4. If any segment is marked **Unclear** or a gap was missed, use **Targeted Scan & Repair** (`Selected Segment`, `All Unclear`, `Missing Speech`, or `Custom Time Range`) to recheck only that slice without redoing the full video.

## Step 3 — Natural Contextual Translation
1. Choose **Target Language** (`Khmer`, `English`, `German`, `Hindi`, etc.) and **Translation Style** (e.g., `Movie Dubbing` or `Natural`).
2. Click **Translate All** — the engine translates with conversation context, localizes numbers/units semantically, runs 9-point QA verification + 5-level fallback repair, and can generate a concise **Shortened Dubbing** line for long sentences.
3. Review or edit any line inline; user edits are automatically protected.

## Step 4 — Voice Studio & Speaker Assignment
1. Review each detected speaker card (`Female`, `Male`, or `Uncertain` with confidence %). Confirm or override any `Uncertain` speaker manually.
2. Confirm assigned AI Voice Characters from the **Voice Character Library** (PRIMARY Standard Neural TTS for fast consistent dubbing, or SECONDARY **VoxCPM2** for reference voice cloning).
3. Click **Generate Voices**, or use **Preview Candidate** on individual segments to compare before replacing.

## Step 5 — Timeline Sync, Audio Ducking & V3 Pro Mastering
1. Run **Auto-Fit All** to measure actual WAV durations on disk and fit long Khmer/multilingual speech naturally within each dialogue window without overlaps.
2. Open the **Audio Mixer**:
   - Balance Original Dialogue (Removed vs Background), Translated AI Voice, BGM, SFX, and Ambient.
   - Tune **BGM & SFX Auto-Ducking** (strength, Attack/Release/Fade ms) or enable **Manual Override**.
   - Enable **🎛 V3 Pro Audio Mastering** (**3-Band Parametric EQ + High-Pass**, **Broadcast Compressor**, and **Master Fade In/Out**) for studio-polished vocal presence.
3. Click **🎧 Dub Mix** on the video player to preview the synchronized mix immediately.

## Step 6 — V3 Video Editing, Overlays, Quality Enhance & Sponsor Mid-Rolls
1. Open the **🎞 Overlays & Ads** panel:
   - **🔲 Masks**: Click **Draw Box on Video** (or quick presets) to cover original subtitles/logos with Blur, Pixel Mosaic, or Solid Blackout + optional motion keyframes.
   - **🖼 Logos**: Upload PNG/JPG logos, drag/resize directly on the preview, and enable Chroma Key if needed.
   - **🎥 KOL Banners**: Import green-screen or blue-screen presenter videos with Chroma Key, Despill, Edge Feathering, Loop Playback, and independent audio control.
   - **📢 Sponsors**: Add 1+ sponsor video clips and choose `1×`, `2×`, `3×` auto placement or manual timestamps. Overlays are automatically excluded during every sponsor break and restored immediately afterward.
   - **✨ Video Enhance**: Enable Denoise, Sharpen, Brightness/Contrast/Saturation, Lanczos Upscaling (`1080p`/`1440p`/`2160p`), Aspect Ratio conversion (`9:16` Blurred Background Fit, `16:9`, `1:1`, `4:5`), or Stabilization (`deshake`).
2. Click **👁 FFmpeg Preview** to inspect an exact rendered frame in `< 1s`, and **📊 8-Track Timeline** to check for any overlay conflicts.

## Step 7 — Subtitles & Export
1. Subtitles are **OFF by default** for video export; download standalone **SRT / ASS / VTT** anytime or enable burn-in manually if desired.
2. Choose a Render Profile (**Fast Preview**, **Balanced**, **High Quality**, **Maximum Quality**) and output format (`MP4`, `MKV`, `WAV`, `MP3`).
3. Click **Render & Export** — NVENC/QSV/AMF hardware encoding (with automatic CPU fallback) renders and validates the output with FFprobe automatically.
