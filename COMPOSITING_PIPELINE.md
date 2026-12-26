# Video Compositing, Overlays, Sponsor Mid-Rolls & Multilingual Engine — Technical Reference

**Zack AI Video Translator Studio v2.1** integrates a production FFmpeg 12-stage compositing engine (`studio/compositing_engine.py`), an interactive video preview overlay canvas (`studio/web/js/compositing.js`), an 8-track timeline conflict detector, and expanded multilingual speech & voice support (Khmer, English, German, Hindi & Indian languages).

---

## 1. Predictable 12-Stage Processing Order

When a project has zero active masks, logos, KOL banners, or sponsor ads, the export pipeline automatically preserves the instant lossless **Stream Copy (`-c:v copy`)** fast path. Whenever any compositing layer is enabled, `studio/pipeline.py` routes the export through `studio/compositing_engine.py` in a deterministic 12-stage order:

```text
Stage  1. Load original source video & probe exact streams (FFprobe)
Stage  2. Decode video + synchronized 5-layer translated audio mix
Stage  3. Multi-Box Masking (Blur / Pixel Mosaic / Solid Blackout + Motion Keyframes)
Stage  4. Translated Subtitles burn-in (only when burn_into_video is manually enabled)
Stage  5. Mix translated audio + optional independent KOL presenter audio (amix)
Stage  6. Logo Overlays (PNG/JPG transparency, position presets, opacity & Chroma Key)
Stage  7. KOL Video Banners (Green/Blue-screen Chroma Key + Despill + Edge Feathering + Loop)
Stage  8. Clean Stage B Sponsor Mid-Roll Insertion (1× / 2× / 3× auto OR manual timestamps)
Stage  9. Automatic Overlay Restoration immediately after every sponsor break (zero bleed!)
Stage 10. Strict A/V Synchronization & Aspect Ratio Preservation (letterbox/pillarbox pad)
Stage 11. Hardware-Accelerated Final Encode (NVENC / Intel QSV / AMD AMF -> CPU libx264/x265 fallback)
Stage 12. FFprobe Output Integrity Validation (video/audio streams, duration & file health)
```

---

## 2. Compositing Features & Exact FFmpeg Filter Architecture

### A. Multi-Box Blur / Pixel Mosaic / Solid Blackout + Motion Keyframes
- **Unlimited simultaneous masking boxes** stored in `Project.compositing.masks` (`MaskBox`).
- Interactive **Draw Box on Video**, drag-to-move, and corner resize handles directly over `#studio-video`.
- **Per-box modes**:
  - **Gaussian Blur (`blur`)**: Uses `crop` → `gblur=sigma=...` → `overlay` (avoids FFmpeg `boxblur` chroma-radius failures on narrow subtitle bars).
  - **Pixel Mosaic (`mosaic`)**: Uses `crop` → `scale=dw:dh:flags=area` → `scale=mw:mh:flags=neighbor` → `overlay` with adjustable pixel block size (`4–48 px`).
  - **Solid Blackout (`blackout`)**: Uses fast `drawbox=...:color=black@1.0:t=fill` (or keyframe-tracked solid black `color` overlay when motion keyframes are attached).
- **Motion Keyframe Tracking**: Piecewise-linear FFmpeg `if(lt(t,...))` expressions interpolate box X/Y coordinates smoothly across timestamps without extra passes.
- **Per-box time range**: Controlled cleanly via `:enable='between(t,start,end)'`.

### B. Logo Overlay + Chroma Key
- Supports **PNG (transparent RGBA)**, **JPG**, **WEBP**, and **BMP** via native file picker (`/api/dialogs/pick-image`) or upload (`/api/projects/{id}/compositing/upload-asset?kind=logo`).
- **Presets**: `top_left`, `top_right`, `bottom_left`, `bottom_right`, `center`, or `custom` interactive drag/resize coordinates.
- **Chroma Key**: `scale=W:H,format=rgba,colorkey=0xRRGGBB:similarity:blend,colorchannelmixer=aa=opacity`.

### C. KOL Video Banner (Green-Screen & Blue-Screen)
- Supports **multiple presenter overlays** simultaneously with independent start/end timestamps, scale, position, opacity, and **Loop Playback** (`-stream_loop -1`).
- **Chroma Key + Despill + Alpha Edge Feathering**:
  ```text
  [k:v]setpts=PTS-STARTPTS+{start}/TB,scale={W}:-2,format=rgba,
       chromakey=color={hex}:similarity={sim}:blend={blend},
       despill=type={green|blue}:mix=0.5:expand=0[kpre];
  [kpre]split=2[krgb][kalps];
  [kalps]alphaextract,gblur=sigma={feather}[kalpb];
  [krgb][kalpb]alphamerge[kfin]
  ```
- **Independent KOL Audio**: When `audio_enabled=True` and the KOL video has an audio stream, its audio is trimmed to the active window, volume-adjusted, time-aligned via `adelay`, and mixed cleanly into the translated program track via `amix`.

### D. Sponsor Video Advertisement (Mid-Roll) — Zero Overlay Bleed Guarantee
- Supports **multiple sponsor clips**, **1× / 2× / 3× automatic insertion** (`50%`; `33%/67%`; `25%/50%/75%`), or **manual timestamp lists**, custom ad duration, aspect-ratio preservation (`force_original_aspect_ratio=decrease` + centered `pad`), and independent audio volume.
- **Why overlays NEVER bleed onto sponsor frames**:
  - **Stage A** renders the full composited main program (Masks + Subtitles + Logos + KOL + Dubbed Audio) to an intermediate file.
  - **Stage B** (`_insert_sponsor_midrolls`) slices Stage A around each sponsor insertion timestamp (`trim`/`atrim`), normalizes each raw sponsor clip (generating stereo `anullsrc` if a sponsor clip has no audio stream), and concatenates:
    ```text
    [main_seg_0] + [sponsor_0] + [main_seg_1] + [sponsor_1] + ... + [main_seg_k]
    ```
  - Because sponsors are concatenated *after* Stage A, **zero masks, logos, subtitles, or KOL banners ever cover a sponsor frame**, and all normal overlays resume immediately when `main_seg_{i+1}` begins!

### E. Live Single-Frame FFmpeg Preview & 8-Track Timeline
- **Real-Time Frame Preview** (`POST /api/projects/{id}/compositing/preview-frame`): Renders an exact single PNG frame at the current playhead timestamp with all active masks, Chroma-Keyed logos, and despilled KOL banners in `< 1s`.
- **8-Track Timeline & Conflict Detector** (`GET /api/projects/{id}/compositing/timeline`): Reports all 8 synchronized tracks (`video`, `original_audio`, `translated_audio`, `subtitles`, `logos`, `masks`, `kols`, `sponsors`) and flags spatial/temporal overlaps (e.g., `logo_kol_overlap`, `kol_kol_overlap`, `mask_logo_overlap`).

---

## 3. Render Profiles & Hardware Acceleration

| Profile Key | Label | NVENC Preset / CQ | CPU Preset / CRF | Audio Bitrate |
|---|---|---|---|---|
| `fast_preview` | Fast Preview | `p2` / CQ `28` | `ultrafast` / CRF `27` | `128k` |
| `balanced` | Balanced (Default) | `p4` / CQ `22` | `veryfast` / CRF `22` | `192k` |
| `high_quality` | High Quality | `p6` / CQ `18` | `medium` / CRF `18` | `256k` |
| `maximum_quality` | Maximum Quality | `p7` / CQ `14` | `slow` / CRF `15` | `320k` |

- Auto-selects `h264_nvenc` → `h264_qsv` → `h264_amf` → `libx264` CPU fallback automatically if hardware encoding is unavailable.
- Automatically switches from `-filter_complex` to FFmpeg 9's `-/filter_complex <script_file>` for very large graphs (`>= 20,000` chars) to never hit Windows CLI length limits.

---

## 4. Expanded Multilingual Audio Support

All listed languages are backed by verified, installed ASR, translation, voice-characteristic classification, and neural TTS models:

| Language | Code | ASR Engine | Neural TTS Voices (PRIMARY Edge-TTS) | Voice Gender Detection |
|---|---|---|---|---|
| **Khmer (ខ្មែរ)** | `km` | Faster-Whisper + Khmer Whisper Specialist | 10 characters (`km-KH-SreymomNeural`, `km-KH-PisethNeural`) | Wav2Vec2 + ECAPA-TDNN + Formants |
| **English** | `en` | Faster-Whisper `large-v3-turbo` / `large-v3` | 10 characters (`en-US-JennyNeural`, `en-US-GuyNeural`, etc.) | Wav2Vec2 + ECAPA-TDNN + Formants |
| **German (Deutsch)** | `de` | Faster-Whisper `large-v3-turbo` / `large-v3` | 4 characters (`de-DE-KatjaNeural`, `de-DE-AmalaNeural`, `de-DE-ConradNeural`, `de-DE-KillianNeural`) | Wav2Vec2 + ECAPA-TDNN + Formants |
| **Hindi (हिन्दी)** | `hi` | Faster-Whisper `large-v3-turbo` / `large-v3` | 4 characters (`hi-IN-SwaraNeural`, `hi-IN-AnanyaNeural`, `hi-IN-MadhurNeural`, `hi-IN-ArjunNeural`) | Wav2Vec2 + ECAPA-TDNN + Formants |
| **Tamil / Telugu / Bengali** | `ta`, `te`, `bn` | Faster-Whisper `large-v3-turbo` / `large-v3` | `ta-IN-PallaviNeural` / `ValluvarNeural`, `te-IN-ShrutiNeural` / `MohanNeural`, `bn-IN-TanishaaNeural` / `BashkarNeural` | Wav2Vec2 + ECAPA-TDNN + Formants |

UI supports live **EN / ខ្មែរ (Khmer)** interface language switching via the top-header `🌐 EN` button (persisted in browser storage).

---

## 5. REST API Reference

- `GET /api/dialogs/pick-image` — Open native Windows image picker (PNG/JPG/WEBP/BMP).
- `GET /api/projects/{id}/compositing` — Read current `CompositingConfig`.
- `PUT /api/projects/{id}/compositing` — Save full `CompositingConfig` (`masks`, `logos`, `kols`, `sponsors`, `stage_order`).
- `POST /api/projects/{id}/compositing/upload-asset?kind=logo|kol|sponsor` — Import overlay/ad media into project storage.
- `POST /api/projects/{id}/compositing/preview-frame` — Render live single-frame FFmpeg composited preview PNG.
- `POST /api/projects/{id}/compositing/auto-sponsor-times` — Compute deterministic 1×/2×/3× mid-roll insertion schedule.
- `GET /api/projects/{id}/compositing/timeline` — Fetch unified 8-track timeline + spatial/temporal conflict warnings.
