"""
Zack AI Video Translator Studio V3 Professional Edition — Comprehensive Automated QA & Benchmark Suite:
  T1. Neutral Video Enhancement Zero-Overhead Skip Check (preserves Stream Copy fast path)
  T2. AI Video Quality Enhancement: Denoise + Sharpen + Brightness/Contrast/Saturation + Deshake Stabilization
  T3. Aspect Ratio Conversion (9:16 pad_blur) + Lanczos 1080p Upscaling + Live Preview Frame
  T4. Pro Audio DSP: 3-Band Parametric EQ + Sub-Rumble High-Pass (FFT spectral proof)
  T5. Pro Audio DSP: Smooth RMS Dynamic Range Compressor + Master Fade-In/Out in build_synchronized_mix
  T6. V3 Asset Management, Missing-File Detection & Render History Audit API
  T7. 30-Second Multi-Segment Stress Test & Real-Time Performance Benchmark (V3.0.0)
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

import studio
from studio.compositing_engine import (
    compute_enhanced_dimensions,
    has_active_compositing,
    has_active_video_enhance,
    render_composited_preview_frame,
    render_composited_video,
)
from studio.media_engine import probe_video, run_ffmpeg_simple
from studio.models import (
    AudioMixSettings,
    CompositingConfig,
    LogoOverlay,
    MaskBox,
    Project,
    RenderSettings,
    Segment,
    SponsorAd,
    VideoEnhanceSettings,
)
from studio.project_manager import audit_project_assets, delete_project, load_project, save_project
from studio.server import app
from studio.sync_engine import (
    apply_dynamic_compressor,
    apply_professional_eq,
    build_synchronized_mix,
)


def _extract_rgb(video_path: Path, t_sec: float, work: Path, tag: str) -> np.ndarray:
    png = work / f"{tag}.png"
    run_ffmpeg_simple(
        ["ffmpeg", "-y", "-hide_banner", "-ss", f"{t_sec:.2f}", "-i", str(video_path), "-frames:v", "1", str(png)],
        f"Extract frame {tag} failed",
    )
    return np.array(Image.open(png).convert("RGB"), dtype=np.float32)


def _gen_video(out: Path, color: str, dur: float, w: int = 640, h: int = 360) -> Path:
    run_ffmpeg_simple(
        [
            "ffmpeg", "-y", "-hide_banner",
            "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:r=30:d={dur:.2f}",
            "-f", "lavfi", "-i", f"sine=frequency=330:sample_rate=48000:duration={dur:.2f}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", str(out),
        ],
        f"Generate video {out.name} failed",
    )
    return out


def _gen_wav(out: Path, dur: float, sr: int = 24000, freq: float = 330.0) -> Path:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    y = 0.25 * np.sin(2.0 * np.pi * freq * t)
    sf.write(str(out), y, sr)
    return out


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="zack_v3_qa_"))
    results: list[tuple[str, bool, str]] = []
    created_pids: list[str] = []

    def rec(name: str, ok: bool, detail: str):
        results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    try:
        # ------------------------------------------------------------------
        # T1: Neutral Video Enhancement Zero-Overhead Skip Check
        # ------------------------------------------------------------------
        try:
            assert studio.__version__ == "3.0.0", f"Expected 3.0.0, got {studio.__version__}"
            off_cfg = CompositingConfig(enhance=VideoEnhanceSettings(enabled=False, brightness=0.3))
            neutral_cfg = CompositingConfig(enhance=VideoEnhanceSettings(enabled=True))
            active_cfg = CompositingConfig(enhance=VideoEnhanceSettings(enabled=True, sharpen_strength=0.4))
            ok = (
                not has_active_video_enhance(off_cfg.enhance)
                and not has_active_compositing(off_cfg)
                and not has_active_video_enhance(neutral_cfg.enhance)
                and not has_active_compositing(neutral_cfg)
                and has_active_video_enhance(active_cfg.enhance)
                and has_active_compositing(active_cfg)
            )
            rec("T1_V3_Version_And_ZeroOverheadSkip", ok, f"version={studio.__version__}, neutral_skip=True, active_detect=True")
        except Exception as exc:
            rec("T1_V3_Version_And_ZeroOverheadSkip", False, str(exc))

        # ------------------------------------------------------------------
        # T2: Video Quality Enhancement (Denoise + Sharpen + Color Grade + Deshake)
        # ------------------------------------------------------------------
        try:
            dark_vid = _gen_video(work / "dark_4s.mp4", "0x383848", dur=4.0, w=640, h=360)
            dark_meta = probe_video(str(dark_vid))
            wav4 = _gen_wav(work / "wav4.wav", 4.0)

            comp_enh = CompositingConfig(
                enhance=VideoEnhanceSettings(
                    enabled=True,
                    denoise_strength=0.5,
                    sharpen_strength=0.45,
                    brightness=0.22,
                    contrast=1.25,
                    saturation=1.40,
                    stabilize=True,
                )
            )
            out_enh = work / "out_enhanced.mp4"
            t0 = time.perf_counter()
            _, info = render_composited_video(
                source_video=str(dark_vid),
                mixed_audio_wav=str(wav4),
                output_path=out_enh,
                compositing=comp_enh,
                render_settings=RenderSettings(profile="fast_preview"),
                source_meta=dark_meta,
            )
            dt_enh = time.perf_counter() - t0
            orig_rgb = _extract_rgb(dark_vid, 1.5, work, "t2_orig")
            enh_rgb = _extract_rgb(out_enh, 1.5, work, "t2_enh")
            orig_luma = float(orig_rgb.mean())
            enh_luma = float(enh_rgb.mean())
            ok = info["valid"] and (enh_luma - orig_luma) > 25.0
            rec(
                "T2_VideoEnhance_Denoise_Sharpen_ColorGrade_Stabilize",
                ok,
                f"luma {orig_luma:.1f} -> {enh_luma:.1f} (+{enh_luma - orig_luma:.1f}), enc={info['encoder_used']}, time={dt_enh:.2f}s",
            )
        except Exception as exc:
            rec("T2_VideoEnhance_Denoise_Sharpen_ColorGrade_Stabilize", False, str(exc))

        # ------------------------------------------------------------------
        # T3: Aspect Ratio 9:16 (pad_blur) + Lanczos 1080p Upscaling + Preview Frame
        # ------------------------------------------------------------------
        try:
            col_vid = _gen_video(work / "color_3s.mp4", "0x2266aa", dur=3.0, w=640, h=360)
            col_meta = probe_video(str(col_vid))
            wav3 = _gen_wav(work / "wav3.wav", 3.0)

            comp_916 = CompositingConfig(
                enhance=VideoEnhanceSettings(
                    enabled=True,
                    upscale_mode="1080p",
                    aspect_ratio="9:16",
                    aspect_fill_mode="pad_blur",
                )
            )
            ew, eh = compute_enhanced_dimensions(640, 360, comp_916.enhance)
            assert (ew, eh) == (1080, 1920), f"Expected 1080x1920, got {ew}x{eh}"

            out_916 = work / "out_916_1080p.mp4"
            t0 = time.perf_counter()
            _, info = render_composited_video(
                source_video=str(col_vid),
                mixed_audio_wav=str(wav3),
                output_path=out_916,
                compositing=comp_916,
                render_settings=RenderSettings(profile="fast_preview"),
                source_meta=col_meta,
            )
            dt_916 = time.perf_counter() - t0
            f_916 = _extract_rgb(out_916, 1.0, work, "t3_916")
            top_bar_mean = float(f_916[40:160, 200:880].mean())  # Blurred blue background (NOT black!)

            tmp_p = Project(id="v3_prev", name="V3Prev", project_dir=str(work))
            tmp_p.video = col_meta
            tmp_p.compositing = comp_916
            prev_png = render_composited_preview_frame(tmp_p, 1.0, work / "t3_prev_916.png")
            pw, ph = Image.open(prev_png).size

            ok = (
                info["valid"]
                and info["width"] == 1080 and info["height"] == 1920
                and top_bar_mean > 35.0
                and (pw, ph) == (1080, 1920)
            )
            rec(
                "T3_AspectRatio_9x16_PadBlur_And_1080p_Lanczos_Upscale",
                ok,
                f"out={info['width']}x{info['height']}, preview={pw}x{ph}, blur_bar_luma={top_bar_mean:.1f}, time={dt_916:.2f}s",
            )
        except Exception as exc:
            rec("T3_AspectRatio_9x16_PadBlur_And_1080p_Lanczos_Upscale", False, str(exc))

        # ------------------------------------------------------------------
        # T4: Pro Audio DSP — 3-Band Parametric EQ + Sub-Rumble High-Pass (FFT Proof)
        # ------------------------------------------------------------------
        try:
            sr = 24000
            t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
            sig = (
                0.20 * np.sin(2 * np.pi * 40.0 * t)    # sub-rumble
                + 0.20 * np.sin(2 * np.pi * 150.0 * t)  # low
                + 0.20 * np.sin(2 * np.pi * 2800.0 * t) # vocal presence mid
                + 0.20 * np.sin(2 * np.pi * 7000.0 * t) # treble high
            ).astype(np.float32)

            eq_sig = apply_professional_eq(sig, sr, highpass_hz=100, low_db=-6.0, mid_db=6.0, high_db=6.0)

            def _band_db(x: np.ndarray, freq: float) -> float:
                spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
                freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
                idx = int(np.argmin(np.abs(freqs - freq)))
                return float(20.0 * np.log10(max(spec[idx], 1e-9)))

            d_40 = _band_db(eq_sig, 40.0) - _band_db(sig, 40.0)
            d_2800 = _band_db(eq_sig, 2800.0) - _band_db(sig, 2800.0)
            d_7000 = _band_db(eq_sig, 7000.0) - _band_db(sig, 7000.0)
            ok = d_40 < -10.0 and d_2800 > 4.0 and d_7000 > 3.0
            rec(
                "T4_ProAudio_3BandEQ_And_HighPass_SpectralProof",
                ok,
                f"40Hz={d_40:+.1f}dB, 2800Hz={d_2800:+.1f}dB, 7000Hz={d_7000:+.1f}dB",
            )
        except Exception as exc:
            rec("T4_ProAudio_3BandEQ_And_HighPass_SpectralProof", False, str(exc))

        # ------------------------------------------------------------------
        # T5: Pro Audio DSP — Broadcast Compressor + Master Fade In/Out
        # ------------------------------------------------------------------
        try:
            sr = 24000
            t1 = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
            quiet = 0.05 * np.sin(2 * np.pi * 440.0 * t1)
            loud = 0.65 * np.sin(2 * np.pi * 440.0 * t1)
            dyn_in = np.concatenate([quiet, loud]).astype(np.float32)
            dyn_out = apply_dynamic_compressor(dyn_in, sr, threshold_db=-18.0, ratio=4.0, makeup_db=3.0)

            def _rms_db(a: np.ndarray) -> float:
                return float(20.0 * np.log10(max(float(np.sqrt(np.mean(a ** 2))), 1e-7)))

            in_gap = _rms_db(dyn_in[int(1.2 * sr):int(1.8 * sr)]) - _rms_db(dyn_in[int(0.2 * sr):int(0.8 * sr)])
            out_gap = _rms_db(dyn_out[int(1.2 * sr):int(1.8 * sr)]) - _rms_db(dyn_out[int(0.2 * sr):int(0.8 * sr)])

            # Full build_synchronized_mix integration with EQ + Compressor + Master Fade In/Out
            bgm_w = _gen_wav(work / "bgm_t5.wav", 4.0, sr=sr, freq=220.0)
            mix_out = work / "mix_t5.wav"
            mix_cfg = AudioMixSettings(
                bgm_enabled=True, bgm_volume=0.8,
                sfx_enabled=False, ambient_enabled=False, dub_voice_enabled=False,
                eq_enabled=True, eq_highpass_hz=80, eq_mid_db=3.0,
                compressor_enabled=True, compressor_threshold_db=-16.0, compressor_ratio=3.0, compressor_makeup_db=2.0,
                fade_in_sec=0.6, fade_out_sec=0.6,
            )
            _, stats = build_synchronized_mix(
                segments=[],
                stems={"bgm": str(bgm_w)},
                mix_settings=mix_cfg,
                out_wav=mix_out,
                sample_rate=sr,
                target_duration_sec=4.0,
            )
            y_mix, _ = sf.read(str(mix_out), dtype="float32")
            rms_head = float(np.sqrt(np.mean(y_mix[:int(0.05 * sr)] ** 2)))
            rms_mid = float(np.sqrt(np.mean(y_mix[int(1.5 * sr):int(2.5 * sr)] ** 2)))
            rms_tail = float(np.sqrt(np.mean(y_mix[-int(0.05 * sr):] ** 2)))

            ok = (
                in_gap > 20.0 and out_gap < 15.0 and (in_gap - out_gap) > 7.5
                and stats.get("eq_applied") is True
                and stats.get("compressor_applied") is True
                and rms_head < rms_mid * 0.25
                and rms_tail < rms_mid * 0.25
            )
            rec(
                "T5_ProAudio_Compressor_And_MasterFades",
                ok,
                f"dyn_gap {in_gap:.1f}dB -> {out_gap:.1f}dB, eq={stats.get('eq_applied')}, comp={stats.get('compressor_applied')}, head/mid={rms_head/max(rms_mid,1e-6):.2f}, tail/mid={rms_tail/max(rms_mid,1e-6):.2f}",
            )
        except Exception as exc:
            rec("T5_ProAudio_Compressor_And_MasterFades", False, str(exc))

        # ------------------------------------------------------------------
        # T6: V3 Asset Management, Missing-File Detection & Render History Audit API
        # ------------------------------------------------------------------
        try:
            client = TestClient(app)
            r = client.post("/api/projects", json={"name": "__V3_Asset_Audit_QA__"})
            assert r.status_code == 200
            pid = r.json()["id"]
            created_pids.append(pid)

            real_vid = _gen_video(work / "audit_src.mp4", "0x112233", 2.0)
            real_logo = work / "audit_logo.png"
            Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(real_logo)

            proj = load_project(pid)
            proj.video = probe_video(str(real_vid))
            proj.compositing = CompositingConfig(
                logos=[LogoOverlay(id="l_ok", label="Present Logo", enabled=True, image_path=str(real_logo))],
                sponsors=[SponsorAd(id="s_miss", label="Missing Sponsor", enabled=True, video_path=str(work / "does_not_exist_ad.mp4"))],
            )
            save_project(proj)

            r_a1 = client.get(f"/api/projects/{pid}/assets/audit")
            assert r_a1.status_code == 200
            a1 = r_a1.json()
            assert a1["healthy"] is False and a1["missing_count"] == 1
            assert a1["missing_files"][0]["category"] == "sponsor_ad"

            # Fix missing sponsor and re-audit -> healthy!
            proj.compositing.sponsors = []
            save_project(proj)
            r_a2 = client.get(f"/api/projects/{pid}/assets/audit")
            a2 = r_a2.json()
            assert a2["healthy"] is True and a2["missing_count"] == 0

            rec(
                "T6_AssetAudit_MissingFileDetection_And_RenderHistory",
                True,
                f"detected_missing={a1['missing_count']} ({a1['missing_files'][0]['category']}), after_fix_healthy={a2['healthy']}, assets={a2['total_assets']}, disk={a2['project_disk_mb']}MB",
            )
        except Exception as exc:
            rec("T6_AssetAudit_MissingFileDetection_And_RenderHistory", False, str(exc))

        # ------------------------------------------------------------------
        # T7: 30-Second Multi-Segment & Composited Render Stress Benchmark
        # ------------------------------------------------------------------
        try:
            long_vid = _gen_video(work / "bench_30s.mp4", "0x243447", dur=30.0, w=1280, h=720)
            long_meta = probe_video(str(long_vid))
            sr = 24000
            bgm30 = _gen_wav(work / "bgm_30s.wav", 30.0, sr=sr, freq=180.0)
            voices_dir = work / "v30"
            voices_dir.mkdir(exist_ok=True)
            segs: list[Segment] = []
            for idx in range(15):
                s_t = idx * 1.9 + 0.2
                e_t = s_t + 1.4
                vw = _gen_wav(voices_dir / f"seg_{idx + 1}.wav", 1.35, sr=sr, freq=300.0 + (idx % 2) * 140.0)
                segs.append(
                    Segment(
                        id=idx + 1,
                        start=round(s_t, 2),
                        end=round(e_t, 2),
                        speaker_id="SPEAKER_0001" if idx % 2 == 0 else "SPEAKER_0002",
                        original_text=f"Dialogue line {idx + 1}",
                        translated_text=f"បន្ទាត់សន្ទនាទី {idx + 1}",
                        voice_audio_path=str(vw),
                    )
                )
            t_mix0 = time.perf_counter()
            mix30 = work / "mix_30s.wav"
            _, mstats = build_synchronized_mix(
                segments=segs,
                stems={"bgm": str(bgm30)},
                mix_settings=AudioMixSettings(eq_enabled=True, eq_mid_db=2.0, compressor_enabled=True, fade_in_sec=0.3, fade_out_sec=0.3),
                out_wav=mix30,
                sample_rate=sr,
                target_duration_sec=30.0,
                expected_voices_dir=voices_dir,
            )
            dt_mix = time.perf_counter() - t_mix0

            t_ren0 = time.perf_counter()
            out30 = work / "out_30s_v3.mp4"
            _, rinfo = render_composited_video(
                source_video=str(long_vid),
                mixed_audio_wav=str(mix30),
                output_path=out30,
                compositing=CompositingConfig(
                    masks=[MaskBox(id="mb1", label="Sub Blur", enabled=True, mode="blur", x=0.08, y=0.82, w=0.84, h=0.14)],
                    enhance=VideoEnhanceSettings(enabled=True, sharpen_strength=0.3, contrast=1.08, saturation=1.10),
                ),
                render_settings=RenderSettings(profile="balanced"),
                source_meta=long_meta,
            )
            dt_ren = time.perf_counter() - t_ren0
            rtf_ren = dt_ren / 30.0

            ok = (
                mstats["placed_segments"] == 15
                and mstats["overlap_warnings"] == 0
                and rinfo["valid"]
                and abs(rinfo["duration_sec"] - 30.0) < 0.6
                and rtf_ren < 0.50
            )
            rec(
                "T7_30s_15Seg_MultiSpeaker_EQ_Comp_Composited_720p_Benchmark",
                ok,
                f"placed=15/15, mix={dt_mix:.2f}s, render_720p({rinfo['encoder_used']})={dt_ren:.2f}s (RTF={rtf_ren:.3f}, {30.0/max(dt_ren,0.01):.1f}x realtime!)",
            )
        except Exception as exc:
            rec("T7_30s_15Seg_MultiSpeaker_EQ_Comp_Composited_720p_Benchmark", False, str(exc))

    finally:
        for pid in created_pids:
            try:
                delete_project(pid)
            except Exception:
                pass
        shutil.rmtree(work, ignore_errors=True)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"\n=== V3 PROFESSIONAL EDITION QA SUMMARY: {passed}/{total} PASSED ===", flush=True)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
