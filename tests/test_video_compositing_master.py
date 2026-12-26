"""
Comprehensive end-to-end verification suite for the Master Video Compositing & Multilingual Upgrade:
  1. Multi-Box Blur, Pixel Mosaic, Solid Blackout + Motion Keyframe Tracking + Live Frame Preview
  2. Multiple Logos (Transparent PNG + Green-Screen JPG with Chroma Key)
  3. Green-Screen & Blue-Screen KOL Video Banners (Chroma Key, Despill, Edge Feathering, Loop, Audio)
  4. Sponsor Mid-Roll Insertion (1x, 2x, 3x Auto + Manual) + Pixel-Level Overlay Exclusion & Restoration
  5. 4 Render Profiles + Hardware Acceleration & CPU Fallback
  6. Multilingual Speech, Auto Language Detection, Speaker/Gender Detection, Translation & TTS (KM, EN, DE, HI)
  7. 8-Track Timeline, Overlay Conflict Detection, FastAPI Endpoints & Project Persistence
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from studio.compositing_engine import (
    build_8track_timeline,
    compute_sponsor_schedule,
    has_active_compositing,
    render_composited_preview_frame,
    render_composited_video,
)
from studio.config import LANGUAGES, RENDER_PROFILES, VOICE_CHARACTERS
from studio.media_engine import probe_video, run_ffmpeg_simple
from studio.models import (
    AppSettings,
    CompositingConfig,
    KolOverlay,
    LogoOverlay,
    MaskBox,
    Project,
    RenderSettings,
    Segment,
    SponsorAd,
)
from studio.project_manager import delete_project, load_project, load_settings, save_project
from studio.server import app
from studio import voice_library


def _extract_frame_rgb(video_path: Path, timestamp_sec: float, work_dir: Path, name: str) -> np.ndarray:
    out_png = work_dir / f"{name}.png"
    run_ffmpeg_simple(
        [
            "ffmpeg", "-y", "-hide_banner",
            "-ss", f"{timestamp_sec:.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            str(out_png),
        ],
        f"Extract frame {name} failed",
    )
    img = Image.open(out_png).convert("RGB")
    return np.array(img, dtype=np.float32)


def _gen_color_video(out_path: Path, color: str, dur: float, freq: int = 440, w: int = 640, h: int = 360) -> Path:
    run_ffmpeg_simple(
        [
            "ffmpeg", "-y", "-hide_banner",
            "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:r=30:d={dur:.2f}",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration={dur:.2f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", str(out_path),
        ],
        f"Generate color video {out_path.name} failed",
    )
    return out_path


def _gen_pattern_video(out_path: Path, dur: float = 6.0, w: int = 640, h: int = 360) -> Path:
    """High-contrast sharp checkerboard pattern so Gaussian blur & mosaic attenuation are rigorously measurable."""
    img = Image.new("RGB", (w, h), (30, 30, 30))
    dr = ImageDraw.Draw(img)
    cell = 10
    for yy in range(0, h, cell):
        for xx in range(0, w, cell):
            if ((xx // cell) + (yy // cell)) % 2 == 0:
                dr.rectangle((xx, yy, xx + cell - 1, yy + cell - 1), fill=(240, 240, 240))
    frame_p = out_path.with_suffix(".png")
    img.save(frame_p)
    run_ffmpeg_simple(
        [
            "ffmpeg", "-y", "-hide_banner",
            "-loop", "1", "-t", f"{dur:.2f}", "-i", str(frame_p),
            "-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=48000:duration={dur:.2f}",
            "-r", "30", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", str(out_path),
        ],
        "Generate pattern test video failed",
    )
    return out_path


def _gen_wav(out_path: Path, dur: float = 6.0, freq: int = 330) -> Path:
    run_ffmpeg_simple(
        [
            "ffmpeg", "-y", "-hide_banner",
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration={dur:.2f}",
            "-ac", "2", "-ar", "48000", str(out_path),
        ],
        "Generate test wav failed",
    )
    return out_path


def _gen_kol_video(out_path: Path, bg_rgb: tuple[int, int, int], fg_rgb: tuple[int, int, int], dur: float = 2.0, freq: int = 520) -> Path:
    """Create a 240x240 green-screen or blue-screen presenter clip with a crisp colored center emblem."""
    frame_png = out_path.with_suffix(".png")
    img = Image.new("RGB", (240, 240), bg_rgb)
    dr = ImageDraw.Draw(img)
    dr.ellipse((65, 65, 175, 175), fill=fg_rgb)
    img.save(frame_png)
    run_ffmpeg_simple(
        [
            "ffmpeg", "-y", "-hide_banner",
            "-loop", "1", "-t", f"{dur:.2f}", "-i", str(frame_png),
            "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration={dur:.2f}",
            "-r", "30", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_path),
        ],
        f"Generate KOL video {out_path.name} failed",
    )
    return out_path


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="zack_master_qa_"))
    results: list[tuple[str, bool, str]] = []
    created_project_ids: list[str] = []

    def record(name: str, ok: bool, detail: str):
        results.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}", flush=True)

    try:
        # Prepare base synthetic media
        pattern_vid = _gen_pattern_video(work / "pattern_6s.mp4", dur=6.0)
        pattern_meta = probe_video(str(pattern_vid))
        base_wav_6s = _gen_wav(work / "audio_6s.wav", dur=6.0)
        base_wav_4s = _gen_wav(work / "audio_4s.wav", dur=4.0)

        # ------------------------------------------------------------------
        # TEST 1: Multi-Box Blur + Pixel Mosaic + Solid Blackout + Keyframes + Live Preview
        # ------------------------------------------------------------------
        try:
            comp_masks = CompositingConfig(
                masks=[
                    MaskBox(
                        id="m_blur", label="Moving Blur", enabled=True, mode="blur",
                        x=0.05, y=0.05, w=0.25, h=0.25, blur_strength=26,
                        start_sec=0.0, end_sec=6.0,
                        keyframes=[{"t": 0.0, "x": 0.05, "y": 0.05}, {"t": 5.0, "x": 0.30, "y": 0.05}],
                    ),
                    MaskBox(
                        id="m_mosaic", label="Logo Mosaic", enabled=True, mode="mosaic",
                        x=0.70, y=0.05, w=0.25, h=0.25, mosaic_size=14,
                        start_sec=0.0, end_sec=6.0,
                    ),
                    MaskBox(
                        id="m_black", label="Subtitle Blackout", enabled=True, mode="blackout",
                        x=0.05, y=0.78, w=0.90, h=0.18,
                        start_sec=0.0, end_sec=6.0,
                    ),
                ]
            )
            out_masks = work / "out_masks.mp4"
            _, integ = render_composited_video(
                source_video=str(pattern_vid),
                mixed_audio_wav=str(base_wav_6s),
                output_path=out_masks,
                compositing=comp_masks,
                render_settings=RenderSettings(profile="fast_preview"),
                source_meta=pattern_meta,
            )
            orig_f = _extract_frame_rgb(pattern_vid, 2.0, work, "t1_orig")
            comp_f = _extract_frame_rgb(out_masks, 2.0, work, "t1_comp")

            # Check blackout region (y=0.80..0.94, x=0.10..0.90) is near pure black
            blk_mean = float(comp_f[292:336, 80:560].mean())
            orig_blk_mean = float(orig_f[292:336, 80:560].mean())
            # Check center unmasked region remains bright
            mid_mean = float(comp_f[140:220, 240:400].mean())
            # Check moving blur at t=2.0s (x interpolated ~0.15 -> px 96..256, y 18..108) has reduced edge variance
            orig_grad = float(np.abs(np.diff(orig_f[25:100, 110:240], axis=1)).mean())
            comp_grad = float(np.abs(np.diff(comp_f[25:100, 110:240], axis=1)).mean())

            # Test Live Single-Frame Preview
            tmp_proj = Project(id="tmp_prev", name="PreviewCheck", project_dir=str(work))
            tmp_proj.video = pattern_meta
            tmp_proj.compositing = comp_masks
            prev_png = render_composited_preview_frame(tmp_proj, 2.0, work / "t1_preview.png")

            ok = (
                integ["valid"]
                and blk_mean < 6.0
                and orig_blk_mean > 20.0
                and mid_mean > 25.0
                and comp_grad < orig_grad * 0.75
                and prev_png.exists()
                and prev_png.stat().st_size > 5000
            )
            record(
                "T1_MultiBox_Blur_Mosaic_Blackout_Keyframes",
                ok,
                f"blackout_mean={blk_mean:.1f} (orig {orig_blk_mean:.1f}), blur_grad={comp_grad:.1f} (orig {orig_grad:.1f}), preview={prev_png.stat().st_size}B, enc={integ['encoder_used']}",
            )
        except Exception as exc:
            record("T1_MultiBox_Blur_Mosaic_Blackout_Keyframes", False, str(exc))

        # ------------------------------------------------------------------
        # TEST 2: Multiple Logos (Transparent PNG + Green-Screen JPG Chroma Key)
        # ------------------------------------------------------------------
        try:
            navy_vid = _gen_color_video(work / "navy_4s.mp4", "0x102040", dur=4.0)
            navy_meta = probe_video(str(navy_vid))

            # Logo 1: Transparent PNG with bright blue disc
            logo_png = work / "logo_alpha.png"
            im1 = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
            ImageDraw.Draw(im1).ellipse((20, 20, 100, 100), fill=(30, 120, 255, 255))
            im1.save(logo_png)

            # Logo 2: Green-screen JPG (#00ff00) with bright red emblem in center
            logo_jpg = work / "logo_green.jpg"
            im2 = Image.new("RGB", (128, 128), (0, 255, 0))
            ImageDraw.Draw(im2).rectangle((36, 36, 92, 92), fill=(255, 20, 20))
            im2.save(logo_jpg, quality=95)

            comp_logos = CompositingConfig(
                logos=[
                    LogoOverlay(
                        id="lg_png", label="Transparent PNG", enabled=True,
                        image_path=str(logo_png), preset="top_left", w=0.18, h=0.0,
                        opacity=1.0, chroma_key_enabled=False,
                    ),
                    LogoOverlay(
                        id="lg_jpg", label="Chroma JPG", enabled=True,
                        image_path=str(logo_jpg), preset="custom", x=0.60, y=0.25, w=0.20, h=0.0,
                        opacity=1.0, chroma_key_enabled=True, chroma_color="#00ff00",
                        chroma_similarity=0.28, chroma_blend=0.08, chroma_smoothness=0.1,
                    ),
                ]
            )
            out_logos = work / "out_logos.mp4"
            _, integ = render_composited_video(
                source_video=str(navy_vid),
                mixed_audio_wav=str(base_wav_4s),
                output_path=out_logos,
                compositing=comp_logos,
                render_settings=RenderSettings(profile="fast_preview"),
                source_meta=navy_meta,
            )
            f2 = _extract_frame_rgb(out_logos, 1.5, work, "t2_logos")
            # Logo 2 is at x=0.60*640=384, y=0.25*360=90, w=128x128 -> center=(448,154), green-corner=(394,100)
            emblem_px = f2[146:162, 440:456].mean(axis=(0, 1))  # Should be bright RED
            keyed_corner_px = f2[94:106, 388:400].mean(axis=(0, 1))  # Should be dark NAVY (NOT bright green!)
            # Logo 1 top-left at pad=0.03 -> x=19, y=11, w=115 -> center~(76,68) should be BLUE
            png_center_px = f2[60:76, 68:84].mean(axis=(0, 1))

            ok = (
                integ["valid"]
                and emblem_px[0] > 180 and emblem_px[1] < 60
                and keyed_corner_px[1] < 70 and keyed_corner_px[2] > 35
                and png_center_px[2] > 180
            )
            record(
                "T2_MultiLogo_TransparentPNG_And_ChromaKeyJPG",
                ok,
                f"red_emblem={emblem_px.round(0).tolist()}, keyed_corner={keyed_corner_px.round(0).tolist()}, png_blue={png_center_px.round(0).tolist()}",
            )
        except Exception as exc:
            record("T2_MultiLogo_TransparentPNG_And_ChromaKeyJPG", False, str(exc))

        # ------------------------------------------------------------------
        # TEST 3: Green-Screen & Blue-Screen KOL Video Banners + Despill + Feather + Loop + Audio
        # ------------------------------------------------------------------
        try:
            purple_vid = _gen_color_video(work / "purple_6s.mp4", "0x301830", dur=6.0, freq=220)
            purple_meta = probe_video(str(purple_vid))
            kol_green = _gen_kol_video(work / "kol_green.mp4", (0, 255, 0), (255, 220, 20), dur=2.0, freq=660)
            kol_blue = _gen_kol_video(work / "kol_blue.mp4", (0, 0, 255), (255, 130, 20), dur=2.0, freq=770)

            comp_kol = CompositingConfig(
                kols=[
                    KolOverlay(
                        id="kol_g", label="Green Presenter", enabled=True,
                        video_path=str(kol_green), x=0.05, y=0.30, scale=0.30,
                        chroma_key_enabled=True, chroma_color="#00ff00",
                        chroma_similarity=0.28, chroma_blend=0.10,
                        despill_enabled=True, despill_type="green", edge_feather=1.5,
                        loop_enabled=True, start_sec=0.0, end_sec=6.0,
                        audio_enabled=True, audio_volume=0.5,
                    ),
                    KolOverlay(
                        id="kol_b", label="Blue Presenter", enabled=True,
                        video_path=str(kol_blue), x=0.60, y=0.30, scale=0.30,
                        chroma_key_enabled=True, chroma_color="#0000ff",
                        chroma_similarity=0.28, chroma_blend=0.10,
                        despill_enabled=True, despill_type="blue", edge_feather=1.5,
                        loop_enabled=True, start_sec=0.0, end_sec=6.0,
                        audio_enabled=False, audio_volume=0.0,
                    ),
                ]
            )
            out_kol = work / "out_kol.mp4"
            _, integ = render_composited_video(
                source_video=str(purple_vid),
                mixed_audio_wav=str(base_wav_6s),
                output_path=out_kol,
                compositing=comp_kol,
                render_settings=RenderSettings(profile="fast_preview"),
                source_meta=purple_meta,
            )
            # Sample at t=4.5s (well past 2.0s native KOL clip length -> proves Loop Playback!)
            f3 = _extract_frame_rgb(out_kol, 4.5, work, "t3_kol_loop")
            # Green KOL at x=32, y=108, w=192x192 -> center=(128,204), corner=(42,118)
            g_center = f3[194:214, 118:138].mean(axis=(0, 1))  # Yellow (~255,220,20)
            g_corner = f3[114:124, 38:48].mean(axis=(0, 1))    # Purple background (~48,24,48), NOT bright green!
            # Blue KOL at x=384, y=108, w=192x192 -> center=(480,204), corner=(394,118)
            b_center = f3[194:214, 470:490].mean(axis=(0, 1))  # Orange (~255,130,20)
            b_corner = f3[114:124, 390:400].mean(axis=(0, 1))  # Purple background, NOT bright blue!

            ok = (
                integ["valid"] and integ["has_audio"] and abs(integ["duration_sec"] - 6.0) < 0.6
                and g_center[0] > 180 and g_center[1] > 110
                and g_corner[1] < 70
                and b_center[0] > 180 and b_center[2] < 80
                and b_corner[2] < 90
            )
            record(
                "T3_KOL_GreenAndBlueScreen_Despill_Feather_Loop_Audio",
                ok,
                f"dur={integ['duration_sec']}s, g_center={g_center.round(0).tolist()}, g_bg={g_corner.round(0).tolist()}, b_center={b_center.round(0).tolist()}, b_bg={b_corner.round(0).tolist()}",
            )
        except Exception as exc:
            record("T3_KOL_GreenAndBlueScreen_Despill_Feather_Loop_Audio", False, str(exc))

        # ------------------------------------------------------------------
        # TEST 4: Sponsor Mid-Roll Insertion (1x, 2x, 3x Auto + Manual) & Strict Overlay Exclusion
        # ------------------------------------------------------------------
        try:
            red_vid = _gen_color_video(work / "main_red_6s.mp4", "0xcc2222", dur=6.0, freq=300)
            red_meta = probe_video(str(red_vid))
            sponsor_cyan = _gen_color_video(work / "sponsor_cyan_2s.mp4", "0x00e5ff", dur=2.0, freq=880)

            white_logo = work / "white_logo.png"
            Image.new("RGBA", (80, 80), (255, 255, 255, 255)).save(white_logo)

            def _run_sponsor_case(tag: str, mode: str, count: int, manual_ts: list[float], expected_dur: float) -> tuple[Path, dict]:
                cfg = CompositingConfig(
                    masks=[
                        MaskBox(id="mk_bot", label="Bottom Mask", enabled=True, mode="blackout", x=0.0, y=0.75, w=1.0, h=0.25)
                    ],
                    logos=[
                        LogoOverlay(id="lg_tr", label="White Logo", enabled=True, image_path=str(white_logo), preset="top_right", w=0.14)
                    ],
                    sponsors=[
                        SponsorAd(
                            id=f"sp_{tag}", label=f"Sponsor {tag}", enabled=True,
                            video_path=str(sponsor_cyan), insert_mode=mode,
                            insert_count=count, insert_timestamps=manual_ts,
                            duration_sec=2.0, audio_volume=1.0, preserve_aspect=True,
                        )
                    ],
                )
                out_p = work / f"out_sponsor_{tag}.mp4"
                _, info = render_composited_video(
                    source_video=str(red_vid),
                    mixed_audio_wav=str(base_wav_6s),
                    output_path=out_p,
                    compositing=cfg,
                    render_settings=RenderSettings(profile="fast_preview"),
                    source_meta=red_meta,
                )
                assert abs(info["duration_sec"] - expected_dur) < 0.7, f"{tag} dur {info['duration_sec']} != {expected_dur}"
                return out_p, info

            out_1x, info_1x = _run_sponsor_case("1x", "auto", 1, [], 8.0)
            _, info_2x = _run_sponsor_case("2x", "auto", 2, [], 10.0)
            _, info_3x = _run_sponsor_case("3x", "auto", 3, [], 12.0)
            _, info_man = _run_sponsor_case("manual", "manual", 2, [1.5, 4.5], 10.0)

            # Pixel-level proof on 1x (insert at 3.0s -> main 0..3, sponsor 3..5, main 5..8):
            f_before = _extract_frame_rgb(out_1x, 1.0, work, "t4_before")
            f_during = _extract_frame_rgb(out_1x, 4.0, work, "t4_during")
            f_after = _extract_frame_rgb(out_1x, 7.0, work, "t4_after")

            before_bot = f_before[290:345, 100:540].mean(axis=(0, 1))   # Must be BLACK (mask on!)
            during_bot = f_during[290:345, 100:540].mean(axis=(0, 1))   # Must be BRIGHT CYAN (ZERO mask!)
            during_tr = f_during[15:55, 550:610].mean(axis=(0, 1))      # Must be BRIGHT CYAN (ZERO white logo!)
            after_bot = f_after[290:345, 100:540].mean(axis=(0, 1))     # Must be BLACK again (mask restored!)

            ok = (
                before_bot.mean() < 12.0
                and during_bot[1] > 170 and during_bot[2] > 180 and during_bot[0] < 60
                and during_tr[1] > 170 and during_tr[2] > 180 and during_tr[0] < 60
                and after_bot.mean() < 12.0
            )
            record(
                "T4_Sponsors_1x_2x_3x_Manual_And_ZeroOverlayBleed",
                ok,
                f"durs=[1x:{info_1x['duration_sec']}s, 2x:{info_2x['duration_sec']}s, 3x:{info_3x['duration_sec']}s, man:{info_man['duration_sec']}s] | before_bot={before_bot.mean():.1f}, during_bot={during_bot.round(0).tolist()}, during_tr={during_tr.round(0).tolist()}, after_bot={after_bot.mean():.1f}",
            )
        except Exception as exc:
            record("T4_Sponsors_1x_2x_3x_Manual_And_ZeroOverlayBleed", False, str(exc))

        # ------------------------------------------------------------------
        # TEST 5: Render Profiles (All 4 Defined) + Hardware & Explicit CPU Fallback
        # ------------------------------------------------------------------
        try:
            assert all(p in RENDER_PROFILES for p in ("fast_preview", "balanced", "high_quality", "maximum_quality"))
            out_cpu = work / "out_cpu_fallback.mp4"
            _, cpu_info = render_composited_video(
                source_video=str(pattern_vid),
                mixed_audio_wav=str(base_wav_6s),
                output_path=out_cpu,
                compositing=CompositingConfig(
                    masks=[MaskBox(id="m_cpu", label="CPU Mask", enabled=True, mode="blur", x=0.1, y=0.1, w=0.2, h=0.2)]
                ),
                render_settings=RenderSettings(profile="balanced", video_codec="libx264"),
                source_meta=pattern_meta,
            )
            ok = cpu_info["valid"] and cpu_info["encoder_used"] == "libx264"
            record("T5_RenderProfiles_And_CPUFallback", ok, f"profiles={list(RENDER_PROFILES.keys())}, cpu_enc={cpu_info['encoder_used']}, dur={cpu_info['duration_sec']}s")
        except Exception as exc:
            record("T5_RenderProfiles_And_CPUFallback", False, str(exc))

        # ------------------------------------------------------------------
        # TEST 6: Advanced Multilingual Support (Khmer, English, German, Hindi)
        # ------------------------------------------------------------------
        try:
            import soundfile as sf
            from studio.voice_engine import synthesize_character_preview
            from studio.translation_engine import translate_segments
            from studio.transcription_engine import transcribe_audio
            from studio.speaker_engine import classify_speaker_audio_segments

            for req_lang in ("km", "en", "de", "hi", "ta", "te", "bn"):
                assert req_lang in LANGUAGES, f"Missing language {req_lang}"

            voice_library.init_voice_library_db()
            all_chars = voice_library.list_characters()
            de_chars = [c for c in all_chars if (c.get("language") if isinstance(c, dict) else c.language) == "de"]
            hi_chars = [c for c in all_chars if (c.get("language") if isinstance(c, dict) else c.language) == "hi"]
            assert len(de_chars) >= 4 and len(hi_chars) >= 4, f"Expected >=4 DE and >=4 HI voices, got de={len(de_chars)}, hi={len(hi_chars)}"

            settings = load_settings()

            # 6A. Synthesize real speech via PRIMARY Edge-TTS for KM, EN, DE (F+M), HI
            samples = [
                ("km", "សួស្តី! ថ្ងៃនេះអាកាសធាតុល្អណាស់។", "km_f_sreymom_natural"),
                ("en", "Hello everyone, welcome to Zack AI Video Studio.", "en_f_jenny"),
                ("de_f", "Guten Tag! Willkommen in unserem Videostudio heute.", "de_f_katja_natural"),
                ("de_m", "Hallo zusammen, das Wetter ist heute wirklich wunderbar.", "de_m_conrad_natural"),
                ("hi", "नमस्ते दोस्तों, हमारे वीडियो स्टूडियो में आपका स्वागत है।", "hi_f_swara_natural"),
            ]
            wavs_16k: dict[str, Path] = {}
            for key, text, char_id in samples:
                out_w, eng_used, _, _ = synthesize_character_preview(
                    char_id=char_id,
                    settings=settings,
                    engine="edge_tts",
                    custom_text=text,
                    force_regen=True,
                )
                assert out_w.exists() and out_w.stat().st_size > 4000, f"TTS output empty for {key}"
                dur_w = probe_video(str(out_w)).duration
                assert dur_w > 0.6, f"TTS duration too short for {key}: {dur_w}"
                # Convert to clean 16kHz mono WAV for ASR & acoustic speaker classification
                w16 = work / f"tts_{key}_16k.wav"
                run_ffmpeg_simple(
                    ["ffmpeg", "-y", "-hide_banner", "-i", str(out_w), "-ar", "16000", "-ac", "1", str(w16)],
                    f"Resample {key} to 16kHz failed",
                )
                wavs_16k[key] = w16

            # 6B. Auto-detect language & transcribe German, Hindi, and English with real Whisper
            segs_de, lang_de, _ = transcribe_audio(wavs_16k["de_f"], "auto", "base", settings, mode="fast")
            segs_hi, lang_hi, _ = transcribe_audio(wavs_16k["hi"], "auto", "base", settings, mode="fast")
            segs_en, lang_en, _ = transcribe_audio(wavs_16k["en"], "auto", "base", settings, mode="fast")

            # 6C. Acoustic voice gender classification with confidence on German Female vs Male
            yf, srf = sf.read(str(wavs_16k["de_f"]), dtype="float32")
            ym, srm = sf.read(str(wavs_16k["de_m"]), dtype="float32")
            g_f = classify_speaker_audio_segments(yf, srf, [Segment(id=1, start=0.0, end=len(yf) / float(srf), original_text="de_f")])
            g_m = classify_speaker_audio_segments(ym, srm, [Segment(id=1, start=0.0, end=len(ym) / float(srm), original_text="de_m")])

            # 6D. Translation into Khmer, German, Hindi via real translation engine
            def _tr_one(tgt: str) -> str:
                s = [Segment(id=1, start=0.0, end=3.0, original_text="Good morning, how are you today?")]
                out_s, _ = translate_segments(s, [], "en", tgt, "natural", {}, settings, use_tm=False)
                return (out_s[0].translated_text or "").strip()

            tr_km = _tr_one("km")
            tr_de = _tr_one("de")
            tr_hi = _tr_one("hi")

            ok = (
                len(wavs_16k) == 5
                and lang_de == "de" and len(segs_de) >= 1
                and lang_en == "en" and len(segs_en) >= 1
                and len(segs_hi) >= 1
                and g_f.get("gender") == "female"
                and g_m.get("gender") == "male"
                and bool(tr_km) and bool(tr_de) and bool(tr_hi)
            )
            record(
                "T6_Multilingual_KM_EN_DE_HI_TTS_ASR_Gender_Translation",
                ok,
                f"TTS=5/5 | ASR_lang=(en:{lang_en}, de:{lang_de}, hi:{lang_hi}) | Gender=(F:{g_f.get('gender')} {float(g_f.get('confidence', 0)):.0f}%, M:{g_m.get('gender')} {float(g_m.get('confidence', 0)):.0f}%) | TR=(km:'{tr_km[:18]}', de:'{tr_de[:22]}', hi:'{tr_hi[:18]}')",
            )
        except Exception as exc:
            record("T6_Multilingual_KM_EN_DE_HI_TTS_ASR_Gender_Translation", False, str(exc))

        # ------------------------------------------------------------------
        # TEST 7: 8-Track Timeline, Conflict Detection, FastAPI Endpoints & Persistence
        # ------------------------------------------------------------------
        try:
            client = TestClient(app)
            r_new = client.post("/api/projects", json={"name": "__QA_Compositing_Master__"})
            assert r_new.status_code == 200
            pid = r_new.json()["id"]
            created_project_ids.append(pid)

            # Attach synthetic pattern video cleanly
            proj = load_project(pid)
            proj.video = pattern_meta
            save_project(proj)

            logo_p = work / "logo_alpha.png"
            kol_p = work / "kol_green.mp4"
            sp_p = work / "sponsor_cyan_2s.mp4"

            payload = {
                "masks": [
                    {"id": "m1", "label": "Sub Mask", "enabled": True, "mode": "blur", "x": 0.1, "y": 0.8, "w": 0.8, "h": 0.15}
                ],
                "logos": [
                    {"id": "l1", "label": "Corner Logo", "enabled": True, "image_path": str(logo_p), "preset": "custom", "x": 0.1, "y": 0.3, "w": 0.2, "h": 0.2}
                ],
                "kols": [
                    {"id": "k1", "label": "Overlapping KOL", "enabled": True, "video_path": str(kol_p), "x": 0.12, "y": 0.32, "scale": 0.3, "loop_enabled": True}
                ],
                "sponsors": [
                    {"id": "s1", "label": "Midroll Ad", "enabled": True, "video_path": str(sp_p), "insert_mode": "auto", "insert_count": 2, "duration_sec": 2.0}
                ],
            }
            r_put = client.put(f"/api/projects/{pid}/compositing", json=payload)
            assert r_put.status_code == 200, r_put.text

            r_get = client.get(f"/api/projects/{pid}/compositing")
            assert r_get.status_code == 200
            assert len(r_get.json()["masks"]) == 1

            r_auto = client.post(f"/api/projects/{pid}/compositing/auto-sponsor-times", json={})
            assert r_auto.status_code == 200 and len(r_auto.json()["schedule"]) == 2

            r_tl = client.get(f"/api/projects/{pid}/compositing/timeline")
            assert r_tl.status_code == 200
            tl = r_tl.json()
            assert len(tl["tracks"]) == 8
            conflict_types = [c["type"] for c in tl["conflicts"]]
            assert "logo_kol_overlap" in conflict_types, f"Expected logo_kol_overlap conflict, got {conflict_types}"

            r_prev = client.post(f"/api/projects/{pid}/compositing/preview-frame", json={"timestamp_sec": 1.5})
            assert r_prev.status_code == 200 and r_prev.json()["image_url"]

            # Reload from disk to verify persistence
            reloaded = load_project(pid)
            assert len(reloaded.compositing.masks) == 1
            assert len(reloaded.compositing.logos) == 1
            assert len(reloaded.compositing.kols) == 1
            assert len(reloaded.compositing.sponsors) == 1

            record(
                "T7_API_8TrackTimeline_ConflictDetection_Persistence",
                True,
                f"8 tracks ok, conflicts={conflict_types}, schedule={len(r_auto.json()['schedule'])} ads, image_url=OK, persistence=OK",
            )
        except Exception as exc:
            record("T7_API_8TrackTimeline_ConflictDetection_Persistence", False, str(exc))

    finally:
        for pid in created_project_ids:
            try:
                delete_project(pid)
            except Exception:
                pass
        shutil.rmtree(work, ignore_errors=True)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\n=== MASTER COMPOSITING & MULTILINGUAL QA SUMMARY: {passed}/{total} PASSED ===", flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
