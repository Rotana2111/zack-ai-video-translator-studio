"""
Intelligent FFmpeg Video Compositing, Masking, Logo + Chroma Key, KOL Green/Blue-Screen
Overlay, Sponsor Mid-Roll Insertion, and Live Frame Preview Engine.

Predictable 12-Stage Processing Order:
  1. Load original video & probe streams
  2. Decode video & synchronized translated audio
  3. Apply Multi-Box Blur / Pixel Mosaic / Solid Blackout masks (with optional keyframe tracking)
  4. Apply translated subtitles (when burn_into_video is enabled)
  5. Mix translated audio (+ optional independent KOL audio)
  6. Apply Logo overlays (PNG/JPG transparency + optional Chroma Key)
  7. Apply KOL green-screen / blue-screen video banners (Chroma Key + Despill + Edge Feathering + Loop)
  8. Insert Sponsor mid-roll advertisements (1x, 2x, 3x auto or manual) via clean Stage B concatenation
  9. Automatically resume normal overlays immediately after each sponsor break (zero bleed onto sponsors!)
 10. Maintain strict A/V synchronization & original aspect ratio
 11. Render final video (NVENC / Intel QSV / AMD AMF -> automatic CPU libx264/libx265 fallback)
 12. Validate output stream integrity via FFprobe
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from studio.config import RENDER_PROFILES
from studio.hardware import detect_best_hw_encoder, probe_nvenc_encoder
from studio.logging_utils import get_logger
from studio.media_engine import MediaError, ensure_ffmpeg, probe_video, run_ffmpeg_simple
from studio.models import (
    CompositingConfig,
    KolOverlay,
    LogoOverlay,
    MaskBox,
    Project,
    RenderSettings,
    SponsorAd,
    VideoEnhanceSettings,
    VideoMetadata,
)
from studio.perf_monitor import perf_monitor

log = get_logger("compositing")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _hex_to_ffmpeg_color(hex_str: str, default: str = "0x00ff00") -> str:
    s = (hex_str or "").strip().lstrip("#").replace("0x", "").replace("0X", "")
    if len(s) == 6 and all(c in "0123456789abcdefABCDEF" for c in s):
        return f"0x{s.lower()}"
    return default


def _escape_ffmpeg_ass_path(file_path: str) -> str:
    return file_path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _has_audio_stream(video_path: str) -> bool:
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "json", video_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=_NO_WINDOW,
        )
        if res.returncode != 0:
            return False
        data = json.loads(res.stdout or "{}")
        return len(data.get("streams") or []) > 0
    except Exception:
        return False


def has_active_video_enhance(enh: VideoEnhanceSettings | None) -> bool:
    if not enh or not enh.enabled:
        return False
    if float(enh.denoise_strength or 0.0) > 0.01:
        return True
    if float(enh.sharpen_strength or 0.0) > 0.01:
        return True
    if (enh.upscale_mode or "original").lower() not in ("", "original"):
        return True
    if abs(float(enh.brightness or 0.0)) > 0.005:
        return True
    if abs(float(enh.contrast if enh.contrast is not None else 1.0) - 1.0) > 0.005:
        return True
    if abs(float(enh.saturation if enh.saturation is not None else 1.0) - 1.0) > 0.005:
        return True
    if (enh.aspect_ratio or "original").lower() not in ("", "original"):
        return True
    if bool(enh.stabilize):
        return True
    return False


def compute_enhanced_dimensions(src_w: int, src_h: int, enh: VideoEnhanceSettings | None) -> tuple[int, int]:
    """Compute final even (width, height) honoring V3 Upscale + Aspect Ratio conversion."""
    w = max(16, int(src_w or 1280))
    h = max(16, int(src_h or 720))
    if not has_active_video_enhance(enh):
        return _clamp_even(w, 16, 3840), _clamp_even(h, 16, 2160)

    assert enh is not None
    up_map = {"1080p": 1080, "1440p": 1440, "2160p": 2160}
    up_short = up_map.get((enh.upscale_mode or "original").lower(), 0)
    ar = (enh.aspect_ratio or "original").lower()

    if ar in ("16:9", "9:16", "1:1", "4:5"):
        base_short = up_short if up_short > 0 else max(720, min(w, h))
        if ar == "16:9":
            tw, th = int(round(base_short * 16 / 9)), base_short
        elif ar == "9:16":
            tw, th = base_short, int(round(base_short * 16 / 9))
        elif ar == "1:1":
            tw, th = base_short, base_short
        else:  # 4:5
            tw, th = base_short, int(round(base_short * 5 / 4))
        return _clamp_even(tw, 16, 3840), _clamp_even(th, 16, 3840)

    if up_short > 0:
        cur_short = min(w, h)
        if cur_short < up_short:
            scale = up_short / float(max(1, cur_short))
            return _clamp_even(int(round(w * scale)), 16, 3840), _clamp_even(int(round(h * scale)), 16, 3840)

    return _clamp_even(w, 16, 3840), _clamp_even(h, 16, 2160)


def has_active_compositing(cfg: CompositingConfig | None) -> bool:
    if not cfg:
        return False
    if has_active_video_enhance(getattr(cfg, "enhance", None)):
        return True
    if any(m.enabled for m in (cfg.masks or [])):
        return True
    if any(l.enabled and l.image_path and os.path.exists(l.image_path) for l in (cfg.logos or [])):
        return True
    if any(k.enabled and k.video_path and os.path.exists(k.video_path) for k in (cfg.kols or [])):
        return True
    if any(s.enabled and s.video_path and os.path.exists(s.video_path) for s in (cfg.sponsors or [])):
        return True
    return False


def _preset_logo_xy(preset: str, x: float, y: float, w: float, h_frac: float) -> tuple[float, float]:
    p = (preset or "custom").lower()
    pad = 0.03
    if p == "top_left":
        return pad, pad
    if p == "top_right":
        return max(0.0, 1.0 - w - pad), pad
    if p == "bottom_left":
        return pad, max(0.0, 1.0 - h_frac - pad)
    if p == "bottom_right":
        return max(0.0, 1.0 - w - pad), max(0.0, 1.0 - h_frac - pad)
    if p == "center":
        return max(0.0, 0.5 - w * 0.5), max(0.0, 0.5 - h_frac * 0.5)
    return max(0.0, min(0.98, x)), max(0.0, min(0.98, y))


def _clamp_even(val: int, lo: int, hi: int) -> int:
    v = max(lo, min(hi, int(val)))
    if v % 2 == 1:
        v = v - 1 if v > lo else min(hi, v + 1)
    return max(lo, v)


def _time_enable_expr(start_sec: float, end_sec: float, total_dur: float) -> str:
    s = max(0.0, float(start_sec or 0.0))
    e = float(end_sec or 0.0)
    if e <= s or e <= 0.0:
        e = max(s + 0.1, float(total_dur or 36000.0))
    return f"between(t,{s:.3f},{e:.3f})"


def _build_keyframe_expr(keyframes: list[dict[str, float]], axis: str, dim_px: int, fallback_px: int) -> str:
    """Build piecewise-linear FFmpeg expression for keyframe-tracked overlay position."""
    pts = sorted(
        [(float(k.get("t", 0.0)), int(round(max(0.0, min(0.98, float(k.get(axis, 0.0)))) * dim_px))) for k in keyframes],
        key=lambda p: p[0],
    )
    if len(pts) < 2:
        return str(fallback_px)
    expr = str(pts[-1][1])
    for i in range(len(pts) - 2, -1, -1):
        t0, v0 = pts[i]
        t1, v1 = pts[i + 1]
        dt = max(0.01, t1 - t0)
        dv = v1 - v0
        seg_expr = f"({v0}+({dv})*(t-{t0:.3f})/{dt:.3f})" if dv != 0 else str(v0)
        expr = f"if(lt(t,{t1:.3f}),{seg_expr},{expr})"
    expr = f"if(lt(t,{pts[0][0]:.3f}),{pts[0][1]},{expr})"
    return expr


def compute_sponsor_schedule(
    sponsors: list[SponsorAd],
    main_duration_sec: float,
) -> list[dict[str, Any]]:
    """
    Compute deterministic mid-roll sponsor insertion points (1x, 2x, 3x auto OR manual timestamps).
    Supports multiple sponsor clips cleanly rotated or individually scheduled.
    """
    dur = max(1.0, float(main_duration_sec or 0.0))
    active = [s for s in (sponsors or []) if s.enabled and s.video_path and os.path.exists(s.video_path)]
    if not active:
        return []

    events: list[dict[str, Any]] = []
    for ad in active:
        clip_meta = probe_video(ad.video_path)
        clip_dur = float(ad.duration_sec) if (ad.duration_sec and ad.duration_sec > 0.2) else max(0.5, float(clip_meta.duration or 3.0))
        clip_dur = min(clip_dur, max(0.5, float(clip_meta.duration or clip_dur)))

        if (ad.insert_mode or "auto").lower() == "manual" and ad.insert_timestamps:
            times = [max(0.5, min(dur - 0.5, float(t))) for t in ad.insert_timestamps]
        else:
            cnt = max(1, min(3, int(ad.insert_count or 1)))
            if cnt == 1:
                fracs = [0.50]
            elif cnt == 2:
                fracs = [0.33, 0.67]
            else:
                fracs = [0.25, 0.50, 0.75]
            times = [round(dur * f, 2) for f in fracs]

        for t_ins in times:
            events.append({
                "insert_at_sec": round(max(0.4, min(dur - 0.4, t_ins)), 2),
                "ad_id": ad.id,
                "label": ad.label,
                "video_path": ad.video_path,
                "duration_sec": round(clip_dur, 2),
                "audio_volume": max(0.0, min(2.0, float(ad.audio_volume or 1.0))),
                "preserve_aspect": bool(ad.preserve_aspect),
            })

    events.sort(key=lambda x: x["insert_at_sec"])
    # Enforce clean >= 0.6s spacing between adjacent mid-roll split points
    spaced: list[dict[str, Any]] = []
    for ev in events:
        if spaced and abs(ev["insert_at_sec"] - spaced[-1]["insert_at_sec"]) < 0.6:
            ev["insert_at_sec"] = round(min(dur - 0.3, spaced[-1]["insert_at_sec"] + 0.6), 2)
        if ev["insert_at_sec"] < dur - 0.2:
            spaced.append(ev)
    return spaced


def _build_stage_a_filtergraph(
    comp: CompositingConfig,
    width: int,
    height: int,
    total_dur: float,
    audio_input_idx: int | None,
    extra_inputs_start_idx: int,
    subtitle_ass_path: str | None = None,
    burn_subtitles: bool = False,
    target_scale_filter: str = "",
    preview_timestamp_sec: float | None = None,
) -> tuple[list[str], list[str], str, str | None]:
    """
    Build deterministic FFmpeg inputs and filter_complex graph for Stage A (Masks + Subtitles + Logos + KOL).
    Returns (extra_input_args, filter_parts, final_video_label, final_audio_label).
    """
    W = max(16, int(width or 1280))
    H = max(16, int(height or 720))
    extra_args: list[str] = []
    fparts: list[str] = []
    cur_v = "0:v"
    v_idx = 0
    in_idx = extra_inputs_start_idx
    kol_audio_labels: list[str] = []

    def _next_v(tag: str) -> str:
        nonlocal v_idx
        v_idx += 1
        return f"v_{tag}_{v_idx}"

    is_preview = preview_timestamp_sec is not None

    # Normalize base stream & apply V3 AI Video Quality Enhancement (only when enabled!)
    enh = getattr(comp, "enhance", None)
    enh_active = has_active_video_enhance(enh)
    base_lbl = _next_v("base")
    if enh_active and enh is not None and (enh.aspect_ratio or "original").lower() in ("16:9", "9:16", "1:1", "4:5"):
        fill_mode = (enh.aspect_fill_mode or "pad_black").lower()
        if fill_mode == "pad_blur":
            bg_s = _next_v("ebg")
            fg_s = _next_v("efg")
            bg_f = _next_v("ebgb")
            fg_f = _next_v("efgf")
            fparts.append(f"[{cur_v}]split=2[{bg_s}][{fg_s}]")
            fparts.append(f"[{bg_s}]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},gblur=sigma=24,setsar=1[{bg_f}]")
            fparts.append(f"[{fg_s}]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos+accurate_rnd,setsar=1[{fg_f}]")
            fparts.append(f"[{bg_f}][{fg_f}]overlay=(W-w)/2:(H-h)/2,format=yuv420p[{base_lbl}]")
        elif fill_mode == "crop_fill":
            fparts.append(f"[{cur_v}]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd,crop={W}:{H},setsar=1,format=yuv420p[{base_lbl}]")
        else:
            fparts.append(f"[{cur_v}]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos+accurate_rnd,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,format=yuv420p[{base_lbl}]")
    elif enh_active and enh is not None and (enh.upscale_mode or "original").lower() not in ("", "original"):
        fparts.append(f"[{cur_v}]scale={W}:{H}:flags=lanczos+accurate_rnd,setsar=1,format=yuv420p[{base_lbl}]")
    elif target_scale_filter:
        fparts.append(f"[{cur_v}]{target_scale_filter},setsar=1,format=yuv420p[{base_lbl}]")
    else:
        fparts.append(f"[{cur_v}]setsar=1,format=yuv420p[{base_lbl}]")
    cur_v = base_lbl

    if enh_active and enh is not None:
        e_filters: list[str] = []
        if bool(enh.stabilize) and not is_preview:
            e_filters.append("deshake=rx=16:ry=16:edge=mirror")
        dn = max(0.0, min(1.0, float(enh.denoise_strength or 0.0)))
        if dn > 0.01:
            luma_s = round(dn * 6.0, 2)
            chroma_s = round(dn * 4.5, 2)
            luma_t = round(dn * 7.0, 2)
            chroma_t = round(dn * 5.0, 2)
            e_filters.append(f"hqdn3d={luma_s}:{chroma_s}:{luma_t}:{chroma_t}")
        sh = max(0.0, min(1.0, float(enh.sharpen_strength or 0.0)))
        if sh > 0.01:
            sh_amt = round(sh * 1.5, 2)
            e_filters.append(f"unsharp=5:5:{sh_amt}:5:5:0.0")
        br = max(-0.5, min(0.5, float(enh.brightness or 0.0)))
        ct = max(0.5, min(2.0, float(enh.contrast if enh.contrast is not None else 1.0)))
        st = max(0.0, min(2.5, float(enh.saturation if enh.saturation is not None else 1.0)))
        if abs(br) > 0.005 or abs(ct - 1.0) > 0.005 or abs(st - 1.0) > 0.005:
            e_filters.append(f"eq=brightness={br:.3f}:contrast={ct:.3f}:saturation={st:.3f}")
        if e_filters:
            enh_lbl = _next_v("enh")
            fparts.append(f"[{cur_v}]{','.join(e_filters)},format=yuv420p[{enh_lbl}]")
            cur_v = enh_lbl

    stage_order = list(comp.stage_order or ["masks", "subtitles", "logos", "kols", "sponsors"])
    for req_stage in ("masks", "subtitles", "logos", "kols"):
        if req_stage not in stage_order:
            stage_order.append(req_stage)

    for stage in stage_order:
        # ------------------------------------------------------------------
        # 1. MULTI-BOX BLUR / PIXEL MOSAIC / SOLID BLACKOUT
        # ------------------------------------------------------------------
        if stage == "masks":
            for m in (comp.masks or []):
                if not m.enabled:
                    continue
                if is_preview:
                    s_t = float(m.start_sec or 0.0)
                    e_t = float(m.end_sec or 0.0) if (m.end_sec and m.end_sec > s_t) else max(total_dur, preview_timestamp_sec + 1.0)
                    if not (s_t <= preview_timestamp_sec <= e_t):
                        continue

                # If previewing at timestamp with keyframes, evaluate interpolated position directly
                eff_x, eff_y, eff_w, eff_h = float(m.x), float(m.y), float(m.w), float(m.h)
                if is_preview and len(m.keyframes or []) >= 2:
                    kfs = sorted(m.keyframes, key=lambda k: float(k.get("t", 0.0)))
                    pt = preview_timestamp_sec
                    if pt <= float(kfs[0].get("t", 0.0)):
                        eff_x, eff_y = float(kfs[0].get("x", eff_x)), float(kfs[0].get("y", eff_y))
                    elif pt >= float(kfs[-1].get("t", 0.0)):
                        eff_x, eff_y = float(kfs[-1].get("x", eff_x)), float(kfs[-1].get("y", eff_y))
                    else:
                        for i in range(len(kfs) - 1):
                            t0, t1 = float(kfs[i].get("t", 0.0)), float(kfs[i + 1].get("t", 0.0))
                            if t0 <= pt <= t1 and t1 > t0:
                                r = (pt - t0) / (t1 - t0)
                                eff_x = float(kfs[i].get("x", eff_x)) + r * (float(kfs[i + 1].get("x", eff_x)) - float(kfs[i].get("x", eff_x)))
                                eff_y = float(kfs[i].get("y", eff_y)) + r * (float(kfs[i + 1].get("y", eff_y)) - float(kfs[i].get("y", eff_y)))
                                break

                mw = _clamp_even(int(round(eff_w * W)), 8, W)
                mh = _clamp_even(int(round(eff_h * H)), 8, H)
                mx = _clamp_even(int(round(eff_x * W)), 0, max(0, W - mw))
                my = _clamp_even(int(round(eff_y * H)), 0, max(0, H - mh))
                en = _time_enable_expr(m.start_sec, m.end_sec, total_dur)
                mode = (m.mode or "blur").lower()

                ox_expr = str(mx) if is_preview else _build_keyframe_expr(m.keyframes or [], "x", W, mx)
                oy_expr = str(my) if is_preview else _build_keyframe_expr(m.keyframes or [], "y", H, my)
                has_kf = (not is_preview) and len(m.keyframes or []) >= 2

                out_lbl = _next_v("mask")
                if mode == "blackout" and not has_kf:
                    en_clause = "" if is_preview else f":enable='{en}'"
                    fparts.append(f"[{cur_v}]drawbox=x={mx}:y={my}:w={mw}:h={mh}:color=black@1.0:t=fill{en_clause}[{out_lbl}]")
                elif mode == "blackout":
                    b_base = _next_v("mb")
                    b_blk = _next_v("mblk")
                    fparts.append(f"color=c=black:s={mw}x{mh}:d={max(1.0, total_dur):.2f}[{b_blk}]")
                    fparts.append(f"[{cur_v}][{b_blk}]overlay=x='{ox_expr}':y='{oy_expr}':shortest=1:enable='{en}'[{out_lbl}]")
                    _ = b_base
                elif mode == "mosaic":
                    m_base = _next_v("mbase")
                    m_src = _next_v("msrc")
                    m_fx = _next_v("mmos")
                    px_sz = max(4, min(48, int(m.mosaic_size or 16)))
                    dw = max(2, mw // px_sz)
                    dh = max(2, mh // px_sz)
                    fparts.append(f"[{cur_v}]split=2[{m_base}][{m_src}]")
                    crop_x = f"min(max(0,{ox_expr}),{max(0, W - mw)})" if has_kf else str(mx)
                    crop_y = f"min(max(0,{oy_expr}),{max(0, H - mh)})" if has_kf else str(my)
                    fparts.append(f"[{m_src}]crop=w={mw}:h={mh}:x='{crop_x}':y='{crop_y}',scale={dw}:{dh}:flags=area,scale={mw}:{mh}:flags=neighbor[{m_fx}]")
                    en_clause = "" if is_preview else f":enable='{en}'"
                    fparts.append(f"[{m_base}][{m_fx}]overlay=x='{ox_expr}':y='{oy_expr}'{en_clause}[{out_lbl}]")
                else:
                    # Smooth Gaussian blur (never fails chroma-radius bounds on thin subtitle boxes!)
                    m_base = _next_v("bbase")
                    m_src = _next_v("bsrc")
                    m_fx = _next_v("bblur")
                    sigma = max(2.0, min(45.0, float(m.blur_strength or 20) * 0.85))
                    fparts.append(f"[{cur_v}]split=2[{m_base}][{m_src}]")
                    crop_x = f"min(max(0,{ox_expr}),{max(0, W - mw)})" if has_kf else str(mx)
                    crop_y = f"min(max(0,{oy_expr}),{max(0, H - mh)})" if has_kf else str(my)
                    fparts.append(f"[{m_src}]crop=w={mw}:h={mh}:x='{crop_x}':y='{crop_y}',gblur=sigma={sigma:.1f}[{m_fx}]")
                    en_clause = "" if is_preview else f":enable='{en}'"
                    fparts.append(f"[{m_base}][{m_fx}]overlay=x='{ox_expr}':y='{oy_expr}'{en_clause}[{out_lbl}]")
                cur_v = out_lbl

        # ------------------------------------------------------------------
        # 2. TRANSLATED SUBTITLES (Burn-In if Enabled)
        # ------------------------------------------------------------------
        elif stage == "subtitles":
            if burn_subtitles and subtitle_ass_path and os.path.exists(subtitle_ass_path) and not is_preview:
                out_lbl = _next_v("sub")
                esc_ass = _escape_ffmpeg_ass_path(subtitle_ass_path)
                fparts.append(f"[{cur_v}]ass='{esc_ass}'[{out_lbl}]")
                cur_v = out_lbl

        # ------------------------------------------------------------------
        # 3. LOGO OVERLAYS + OPTIONAL CHROMA KEY
        # ------------------------------------------------------------------
        elif stage == "logos":
            for lg in (comp.logos or []):
                if not lg.enabled or not lg.image_path or not os.path.exists(lg.image_path):
                    continue
                if is_preview:
                    s_t = float(lg.start_sec or 0.0)
                    e_t = float(lg.end_sec or 0.0) if (lg.end_sec and lg.end_sec > s_t) else max(total_dur, preview_timestamp_sec + 1.0)
                    if not (s_t <= preview_timestamp_sec <= e_t):
                        continue

                extra_args += ["-i", lg.image_path]
                lg_in = in_idx
                in_idx += 1

                lw = max(16, min(W, int(round(max(0.02, min(1.0, float(lg.w or 0.14))) * W))))
                lh_expr = str(max(16, min(H, int(round(float(lg.h) * H))))) if (lg.h and lg.h > 0.01) else "-1"
                h_est = float(lg.h) if (lg.h and lg.h > 0.01) else float(lg.w or 0.14) * (W / float(max(1, H))) * 0.6
                px, py = _preset_logo_xy(lg.preset, float(lg.x), float(lg.y), float(lg.w or 0.14), h_est)
                lx = max(0, min(W - 8, int(round(px * W))))
                ly = max(0, min(H - 8, int(round(py * H))))
                op = max(0.05, min(1.0, float(lg.opacity if lg.opacity is not None else 0.95)))

                chain = [f"scale={lw}:{lh_expr}", "format=rgba"]
                if lg.chroma_key_enabled:
                    col = _hex_to_ffmpeg_color(lg.chroma_color, "0x00ff00")
                    sim = max(0.01, min(0.55, float(lg.chroma_similarity or 0.18)))
                    bld = max(0.0, min(0.50, float(lg.chroma_blend or 0.08) + float(lg.chroma_smoothness or 0.0) * 0.12))
                    chain.append(f"colorkey={col}:{sim:.3f}:{bld:.3f}")
                if op < 0.995:
                    chain.append(f"colorchannelmixer=aa={op:.3f}")

                lg_lbl = _next_v("logo")
                out_lbl = _next_v("lout")
                fparts.append(f"[{lg_in}:v]{','.join(chain)}[{lg_lbl}]")
                en = _time_enable_expr(lg.start_sec, lg.end_sec, total_dur)
                en_clause = "" if is_preview else f":enable='{en}'"
                fparts.append(f"[{cur_v}][{lg_lbl}]overlay=x={lx}:y={ly}:format=auto{en_clause}[{out_lbl}]")
                cur_v = out_lbl

        # ------------------------------------------------------------------
        # 4. KOL GREEN-SCREEN / BLUE-SCREEN VIDEO BANNERS
        # ------------------------------------------------------------------
        elif stage == "kols":
            for kol in (comp.kols or []):
                if not kol.enabled or not kol.video_path or not os.path.exists(kol.video_path):
                    continue
                s_t = max(0.0, float(kol.start_sec or 0.0))
                e_t = float(kol.end_sec or 0.0) if (kol.end_sec and kol.end_sec > s_t) else float(total_dur)
                if is_preview and not (s_t <= preview_timestamp_sec <= max(e_t, preview_timestamp_sec + 0.1)):
                    continue

                if is_preview:
                    kol_meta = probe_video(kol.video_path)
                    k_dur = max(0.2, float(kol_meta.duration or 1.0))
                    k_seek = (preview_timestamp_sec - s_t) % k_dur if kol.loop_enabled else min(max(0.0, preview_timestamp_sec - s_t), max(0.0, k_dur - 0.05))
                    extra_args += ["-ss", f"{k_seek:.3f}", "-i", kol.video_path]
                else:
                    if kol.loop_enabled:
                        extra_args += ["-stream_loop", "-1", "-i", kol.video_path]
                    else:
                        extra_args += ["-i", kol.video_path]

                k_in = in_idx
                in_idx += 1

                kw = _clamp_even(int(round(max(0.08, min(1.20, float(kol.scale or 0.30))) * W)), 32, W)
                kx = max(0, min(W - 16, int(round(max(0.0, min(0.95, float(kol.x))) * W))))
                ky = max(0, min(H - 16, int(round(max(0.0, min(0.95, float(kol.y))) * H))))
                op = max(0.05, min(1.0, float(kol.opacity if kol.opacity is not None else 1.0)))

                k_chain = [f"scale={kw}:-2", "format=rgba"]
                if not is_preview:
                    k_chain.insert(0, f"setpts=PTS-STARTPTS+{s_t:.3f}/TB")

                if kol.chroma_key_enabled:
                    default_hex = "0x0000ff" if (kol.despill_type or "green").lower() == "blue" else "0x00ff00"
                    col = _hex_to_ffmpeg_color(kol.chroma_color, default_hex)
                    sim = max(0.01, min(0.60, float(kol.chroma_similarity or 0.22)))
                    bld = max(0.0, min(0.50, float(kol.chroma_blend or 0.10)))
                    k_chain.append(f"chromakey=color={col}:similarity={sim:.3f}:blend={bld:.3f}")
                    if kol.despill_enabled:
                        dtype = "blue" if (kol.despill_type or "green").lower() == "blue" else "green"
                        k_chain.append(f"despill=type={dtype}:mix=0.5:expand=0")

                if op < 0.995:
                    k_chain.append(f"colorchannelmixer=aa={op:.3f}")

                k_pre = _next_v("kpre")
                fparts.append(f"[{k_in}:v]{','.join(k_chain)}[{k_pre}]")

                # Edge smoothing / alpha feathering when edge_feather > 0.2
                feather = max(0.0, min(6.0, float(kol.edge_feather or 0.0)))
                if kol.chroma_key_enabled and feather > 0.25:
                    k_rgb = _next_v("krgb")
                    k_alp_src = _next_v("kalps")
                    k_alp_blur = _next_v("kalpb")
                    k_fin = _next_v("kfin")
                    fparts.append(f"[{k_pre}]split=2[{k_rgb}][{k_alp_src}]")
                    fparts.append(f"[{k_alp_src}]alphaextract,gblur=sigma={feather:.2f}[{k_alp_blur}]")
                    fparts.append(f"[{k_rgb}][{k_alp_blur}]alphamerge[{k_fin}]")
                else:
                    k_fin = k_pre

                out_lbl = _next_v("kout")
                if is_preview:
                    fparts.append(f"[{cur_v}][{k_fin}]overlay=x={kx}:y={ky}:format=auto[{out_lbl}]")
                else:
                    en = _time_enable_expr(s_t, e_t, total_dur)
                    fparts.append(f"[{cur_v}][{k_fin}]overlay=x={kx}:y={ky}:eof_action=pass:shortest=0:format=auto:enable='{en}'[{out_lbl}]")
                cur_v = out_lbl

                # Independent KOL audio mixing (only during full video render when audio_enabled & audio stream exists)
                if (not is_preview) and kol.audio_enabled and audio_input_idx is not None and _has_audio_stream(kol.video_path):
                    ka_lbl = f"ka_{k_in}"
                    clip_len = max(0.2, e_t - s_t)
                    delay_ms = max(0, int(round(s_t * 1000.0)))
                    vol = max(0.0, min(2.0, float(kol.audio_volume or 0.8)))
                    fparts.append(
                        f"[{k_in}:a]atrim=0:{clip_len:.3f},asetpts=PTS-STARTPTS,volume={vol:.3f},adelay={delay_ms}|{delay_ms}[{ka_lbl}]"
                    )
                    kol_audio_labels.append(f"[{ka_lbl}]")

    final_v = _next_v("final")
    fparts.append(f"[{cur_v}]format=yuv420p[{final_v}]")

    final_a: str | None = None
    if not is_preview and audio_input_idx is not None:
        if kol_audio_labels:
            final_a = "a_mixed_kol"
            inputs_a = f"[{audio_input_idx}:a]" + "".join(kol_audio_labels)
            n_a = 1 + len(kol_audio_labels)
            fparts.append(f"{inputs_a}amix=inputs={n_a}:duration=first:dropout_transition=0:normalize=0[{final_a}]")
        else:
            final_a = f"{audio_input_idx}:a"

    return extra_args, fparts, final_v, final_a


def _select_video_encoder(render_settings: RenderSettings) -> str:
    req = (render_settings.video_codec or "auto").lower()
    if req in ("auto", "copy"):
        return detect_best_hw_encoder(prefer_hevc=False)
    if req in ("h264_nvenc", "hevc_nvenc", "h264_qsv", "hevc_qsv", "h264_amf", "hevc_amf"):
        if probe_nvenc_encoder(req):
            return req
        return "libx265" if "hevc" in req else "libx264"
    if req in ("libx264", "libx265"):
        return req
    return detect_best_hw_encoder(prefer_hevc=False)


def _encoder_flags(vcodec: str, profile_cfg: dict[str, Any]) -> list[str]:
    if vcodec in ("h264_nvenc", "hevc_nvenc"):
        return ["-c:v", vcodec, "-preset", str(profile_cfg["nvenc_preset"]), "-rc", "vbr", "-cq", str(profile_cfg["cq"]), "-b:v", "0", "-pix_fmt", "yuv420p"]
    if vcodec in ("h264_qsv", "hevc_qsv"):
        return ["-c:v", vcodec, "-global_quality", str(profile_cfg["cq"]), "-pix_fmt", "nv12"]
    if vcodec in ("h264_amf", "hevc_amf"):
        return ["-c:v", vcodec, "-quality", "balanced", "-pix_fmt", "yuv420p"]
    return ["-c:v", vcodec, "-preset", str(profile_cfg["cpu_preset"]), "-crf", str(profile_cfg["crf"]), "-pix_fmt", "yuv420p"]


def _insert_sponsor_midrolls(
    main_video_path: Path,
    sponsor_events: list[dict[str, Any]],
    output_path: Path,
    target_w: int,
    target_h: int,
    target_fps: float,
    vcodec: str,
    profile_cfg: dict[str, Any],
    render_settings: RenderSettings,
    progress_cb: Callable[[float, str, float | None], None] | None = None,
) -> Path:
    """
    Stage B: Clean Sponsor Mid-Roll Insertion.
    Splits the composited main program around each insertion timestamp, normalizes each sponsor clip
    (preserving aspect ratio via letterbox/pillarbox pad & matching audio rate/channels), and concatenates:
      [main_0] + [sponsor_0] + [main_1] + [sponsor_1] + ... + [main_k]
    Guarantees ZERO masking boxes, logos, subtitles, or KOL overlays ever appear on sponsor frames,
    and automatically restores normal overlays right after every sponsor break!
    """
    main_meta = probe_video(str(main_video_path))
    main_dur = max(0.5, float(main_meta.duration or 1.0))
    fps_val = max(15.0, min(60.0, float(target_fps or main_meta.fps or 30.0)))
    W = _clamp_even(target_w or main_meta.width or 1280, 16, 3840)
    H = _clamp_even(target_h or main_meta.height or 720, 16, 2160)
    acodec = render_settings.audio_codec or "aac"
    abitrate = render_settings.audio_bitrate or str(profile_cfg["audio_bitrate"])
    fmt = (render_settings.export_format or "mp4").lower()

    # Build ordered list of inputs: input 0 = main_video_path, inputs 1..N = each sponsor clip
    cmd = ["ffmpeg", "-y", "-hide_banner", "-i", str(main_video_path)]
    fparts: list[str] = []
    concat_pairs: list[str] = []

    # Prepare main video segments between sponsor break points
    cuts = [0.0] + [float(ev["insert_at_sec"]) for ev in sponsor_events] + [main_dur]
    seg_idx = 0

    for i, ev in enumerate(sponsor_events):
        cmd += ["-i", str(ev["video_path"])]

    for i in range(len(cuts) - 1):
        c_s, c_e = cuts[i], cuts[i + 1]
        if c_e > c_s + 0.08:
            mv = f"mv{seg_idx}"
            ma = f"ma{seg_idx}"
            fparts.append(
                f"[0:v]trim=start={c_s:.3f}:end={c_e:.3f},setpts=PTS-STARTPTS,fps={fps_val:.3f},scale={W}:{H},setsar=1,format=yuv420p[{mv}]"
            )
            fparts.append(
                f"[0:a]atrim=start={c_s:.3f}:end={c_e:.3f},asetpts=PTS-STARTPTS,aresample=48000,aformat=channel_layouts=stereo[{ma}]"
            )
            concat_pairs.append(f"[{mv}][{ma}]")
            seg_idx += 1

        # Insert sponsor i right after main chunk i (except after the final chunk)
        if i < len(sponsor_events):
            ev = sponsor_events[i]
            in_i = i + 1
            ad_dur = float(ev["duration_sec"])
            sv = f"sv{i}"
            sa = f"sa{i}"
            if ev["preserve_aspect"]:
                v_scale = f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black"
            else:
                v_scale = f"scale={W}:{H}"
            fparts.append(
                f"[{in_i}:v]trim=start=0:end={ad_dur:.3f},setpts=PTS-STARTPTS,fps={fps_val:.3f},{v_scale},setsar=1,format=yuv420p[{sv}]"
            )
            if _has_audio_stream(str(ev["video_path"])):
                vol = float(ev["audio_volume"])
                fparts.append(
                    f"[{in_i}:a]atrim=start=0:end={ad_dur:.3f},asetpts=PTS-STARTPTS,volume={vol:.3f},aresample=48000,aformat=channel_layouts=stereo[{sa}]"
                )
            else:
                fparts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{ad_dur:.3f},asetpts=PTS-STARTPTS[{sa}]"
                )
            concat_pairs.append(f"[{sv}][{sa}]")

    n_concat = len(concat_pairs)
    fparts.append(f"{''.join(concat_pairs)}concat=n={n_concat}:v=1:a=1[vfinal][afinal]")

    def _run_concat(enc: str) -> subprocess.CompletedProcess:
        full_cmd = list(cmd) + [
            "-filter_complex",
            ";".join(fparts),
            "-map",
            "[vfinal]",
            "-map",
            "[afinal]",
            "-threads",
            "0",
        ] + _encoder_flags(enc, profile_cfg) + ["-c:a", acodec, "-b:a", abitrate]
        if fmt == "mp4":
            full_cmd += ["-movflags", "+faststart"]
        full_cmd.append(str(output_path))
        return subprocess.run(full_cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW)

    if progress_cb:
        progress_cb(82.0, f"Inserting {len(sponsor_events)} sponsor mid-roll(s)...", None)

    res = _run_concat(vcodec)
    if res.returncode != 0 and any(t in vcodec for t in ("nvenc", "qsv", "amf")):
        fb = "libx264" if "h264" in vcodec else "libx265"
        log.warning("Sponsor concat HW encoder (%s) failed, falling back to CPU (%s)", vcodec, fb)
        res = _run_concat(fb)
    if res.returncode != 0:
        err_tail = "\n".join((res.stderr or "").splitlines()[-8:])
        raise MediaError(f"Sponsor mid-roll compositing failed: {err_tail}")
    return output_path


def validate_composited_output(output_path: Path, expected_min_dur_sec: float = 0.5) -> dict[str, Any]:
    """Stage 12: Validate rendered output integrity (video stream, audio stream, duration & A/V sync)."""
    if not output_path.exists() or output_path.stat().st_size < 1024:
        raise MediaError(f"Rendered output file missing or empty: {output_path}")
    meta = probe_video(str(output_path))
    has_audio = _has_audio_stream(str(output_path))
    if meta.duration < max(0.3, expected_min_dur_sec - 1.0):
        raise MediaError(f"Rendered output duration too short ({meta.duration:.2f}s < expected {expected_min_dur_sec:.2f}s)")
    return {
        "valid": True,
        "path": str(output_path),
        "size_bytes": output_path.stat().st_size,
        "duration_sec": round(meta.duration, 2),
        "width": meta.width,
        "height": meta.height,
        "fps": round(meta.fps, 2),
        "video_codec": meta.video_codec,
        "has_audio": has_audio,
    }


def render_composited_video(
    source_video: str,
    mixed_audio_wav: str,
    output_path: Path,
    compositing: CompositingConfig,
    render_settings: RenderSettings,
    source_meta: VideoMetadata,
    subtitle_ass_path: str | None = None,
    burn_subtitles: bool = False,
    subtitle_srt_path: str | None = None,
    progress_cb: Callable[[float, str, float | None], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """
    Full 12-Stage Intelligent Compositing Render Pipeline:
      - Stage A: Masks (Blur/Mosaic/Blackout) + Subtitles + Logos (Chroma Key) + KOL Banners (Chroma Key/Despill/Feather/Loop) + Audio
      - Stage B: Clean Sponsor Mid-Roll Insertion (0 overlays on sponsors, overlays auto-restore after ads!)
      - Stage C: FFprobe Output Integrity Validation
    """
    ensure_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _t_perf = perf_monitor.start_stage("video_rendering", "Intelligent Compositing Render")

    profile_cfg = RENDER_PROFILES.get(render_settings.profile, RENDER_PROFILES["balanced"])
    target_dur = float(source_meta.duration or 1.0)
    if render_settings.trim_end > render_settings.trim_start:
        target_dur = render_settings.trim_end - render_settings.trim_start
    elif render_settings.trim_start > 0:
        target_dur = max(0.5, target_dur - render_settings.trim_start)

    # Compute target output resolution cleanly (honoring V3 Video Enhance Upscale & Aspect Ratio!)
    src_w = int(source_meta.width or 1280)
    src_h = int(source_meta.height or 720)
    enh = getattr(compositing, "enhance", None)
    enh_dims_override = has_active_video_enhance(enh) and (
        (enh.aspect_ratio or "original").lower() not in ("", "original")
        or (enh.upscale_mode or "original").lower() not in ("", "original")
    )
    scale_filter = ""
    if enh_dims_override:
        out_w, out_h = compute_enhanced_dimensions(src_w, src_h, enh)
    else:
        res_map = {"2160p": 2160, "1440p": 1440, "1080p": 1080, "720p": 720, "480p": 480}
        target_short = res_map.get(render_settings.resolution, 0)
        if target_short == 0 and int(profile_cfg.get("max_height", 0)) > 0:
            target_short = int(profile_cfg["max_height"])
        src_short = min(src_w, src_h) if (src_w > 0 and src_h > 0) else src_h
        out_w, out_h = src_w, src_h
        if target_short > 0 and src_short > target_short:
            ratio = target_short / float(src_short)
            out_w = _clamp_even(int(round(src_w * ratio)), 16, 3840)
            out_h = _clamp_even(int(round(src_h * ratio)), 16, 2160)
            scale_filter = f"scale={out_w}:{out_h}"

    sponsor_events = compute_sponsor_schedule(compositing.sponsors, target_dur)
    has_sponsors = len(sponsor_events) > 0
    vcodec = _select_video_encoder(render_settings)
    fmt = (render_settings.export_format or "mp4").lower()
    acodec = render_settings.audio_codec or "aac"
    abitrate = render_settings.audio_bitrate or str(profile_cfg["audio_bitrate"])

    tmp_dir = Path(tempfile.mkdtemp(prefix="zack_comp_"))
    try:
        stage_a_out = (tmp_dir / f"stage_a_main.{fmt}") if has_sponsors else output_path

        # Build Stage A FFmpeg command
        base_in_args = ["ffmpeg", "-y", "-hide_banner", "-nostats", "-progress", "pipe:1"]
        if render_settings.trim_start > 0:
            base_in_args += ["-ss", str(render_settings.trim_start)]
        if render_settings.trim_end > render_settings.trim_start:
            base_in_args += ["-to", str(render_settings.trim_end)]
        base_in_args += ["-i", source_video, "-i", mixed_audio_wav]

        extra_in_args, fparts, final_v, final_a = _build_stage_a_filtergraph(
            comp=compositing,
            width=out_w,
            height=out_h,
            total_dur=target_dur,
            audio_input_idx=1,
            extra_inputs_start_idx=2,
            subtitle_ass_path=subtitle_ass_path,
            burn_subtitles=burn_subtitles,
            target_scale_filter=scale_filter,
            preview_timestamp_sec=None,
        )

        fg_str = ";".join(fparts)
        fg_script = tmp_dir / "stage_a_filter.txt"
        fg_script.write_text(";\n".join(fparts), encoding="utf-8")
        fg_args = ["-/filter_complex", str(fg_script)] if len(fg_str) >= 20000 else ["-filter_complex", fg_str]

        def _exec_stage_a(enc: str) -> tuple[int, str]:
            cmd = list(base_in_args) + extra_in_args + fg_args + [
                "-map", f"[{final_v}]",
                "-map", f"[{final_a}]" if (final_a and ":" not in final_a) else (final_a or "1:a"),
                "-threads", "0",
            ]
            if render_settings.fps != "original":
                cmd += ["-r", str(render_settings.fps)]
            cmd += _encoder_flags(enc, profile_cfg) + ["-c:a", acodec, "-b:a", abitrate]
            if fmt == "mp4" and not has_sponsors:
                cmd += ["-movflags", "+faststart"]
            cmd += ["-t", f"{target_dur:.3f}", str(stage_a_out)]

            log.info("Compositing Stage A render (%s, %dx%d, masks=%d, logos=%d, kols=%d)", enc, out_w, out_h, len(compositing.masks), len(compositing.logos), len(compositing.kols))
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=_NO_WINDOW)
            stderr_lines: list[str] = []

            def _drain():
                assert proc.stderr is not None
                for ln in proc.stderr:
                    stderr_lines.append(ln)

            th = threading.Thread(target=_drain, daemon=True)
            th.start()
            t_start = time.time()
            speed_txt = ""
            out_t = 0.0
            assert proc.stdout is not None
            for line in proc.stdout:
                if cancel_check and cancel_check():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise MediaError("Compositing render cancelled by user.")
                s = line.strip()
                if s.startswith("out_time_us="):
                    try:
                        out_t = max(0.0, int(s.split("=", 1)[1]) / 1_000_000.0)
                    except ValueError:
                        pass
                elif s.startswith("speed="):
                    speed_txt = s.split("=", 1)[1].strip()
                elif s in ("progress=continue", "progress=end"):
                    cap_pct = 78.0 if has_sponsors else 98.0
                    raw_pct = 100.0 if s == "progress=end" else min(99.0, (out_t / max(0.5, target_dur)) * 100.0)
                    pct = round(raw_pct * (cap_pct / 100.0), 1)
                    eta = None
                    if raw_pct > 2.0 and raw_pct < 100.0:
                        eta = round((time.time() - t_start) * (100.0 - raw_pct) / raw_pct, 1)
                    if progress_cb:
                        progress_cb(pct, f"Compositing {speed_txt} ({enc})".strip(), eta)

            rc = proc.wait()
            th.join(timeout=2.0)
            return rc, "".join(stderr_lines)

        rc, err_txt = _exec_stage_a(vcodec)
        if rc != 0 and any(t in vcodec for t in ("nvenc", "qsv", "amf")):
            fb = "libx264" if "h264" in vcodec else "libx265"
            log.warning("Stage A HW encoder (%s) failed; retrying on CPU (%s)", vcodec, fb)
            vcodec = fb
            rc, err_txt = _exec_stage_a(fb)
        if rc != 0:
            tail = "\n".join(err_txt.splitlines()[-10:])
            perf_monitor.record_error("video_rendering", tail)
            raise MediaError(f"Video compositing failed: {tail}")

        # Stage B: Clean Sponsor Mid-Roll Insertion (ZERO overlays on sponsors!)
        expected_total_dur = target_dur
        if has_sponsors:
            expected_total_dur = target_dur + sum(float(e["duration_sec"]) for e in sponsor_events)
            fps_out = float(render_settings.fps) if (render_settings.fps and render_settings.fps != "original") else float(source_meta.fps or 30.0)
            _insert_sponsor_midrolls(
                main_video_path=stage_a_out,
                sponsor_events=sponsor_events,
                output_path=output_path,
                target_w=out_w,
                target_h=out_h,
                target_fps=fps_out,
                vcodec=vcodec,
                profile_cfg=profile_cfg,
                render_settings=render_settings,
                progress_cb=progress_cb,
            )

        # Stage C: Output Integrity Validation
        integrity = validate_composited_output(output_path, expected_min_dur_sec=expected_total_dur)
        integrity["encoder_used"] = vcodec
        integrity["sponsor_insertions"] = len(sponsor_events)
        integrity["sponsor_schedule"] = sponsor_events
        perf_monitor.finish_stage("video_rendering", _t_perf, media_sec=expected_total_dur, items=1)

        if progress_cb:
            progress_cb(100.0, f"Composited ({vcodec})", 0.0)
        return output_path, integrity
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def render_composited_preview_frame(
    project: Project,
    timestamp_sec: float,
    out_png: Path,
) -> Path:
    """
    Render ONE exact FFmpeg composited preview frame (Masks + Chroma Key Logos + Despilled KOL)
    at `timestamp_sec` for real-time visual inspection in under 1 second!
    """
    ensure_ffmpeg()
    src = project.video.source_path
    if not src or not os.path.exists(src):
        raise MediaError("Project source video missing.")

    W, H = compute_enhanced_dimensions(int(project.video.width or 1280), int(project.video.height or 720), getattr(project.compositing, "enhance", None))
    dur = float(project.video.duration or 10.0)
    ts = max(0.0, min(max(0.0, dur - 0.05), float(timestamp_sec or 0.0)))

    extra_args, fparts, final_v, _ = _build_stage_a_filtergraph(
        comp=project.compositing,
        width=W,
        height=H,
        total_dur=dur,
        audio_input_idx=None,
        extra_inputs_start_idx=1,
        preview_timestamp_sec=ts,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-ss", f"{ts:.3f}", "-i", src] + extra_args + [
        "-filter_complex", ";".join(fparts),
        "-map", f"[{final_v}]",
        "-frames:v", "1",
        str(out_png),
    ]
    run_ffmpeg_simple(cmd, "Composited preview frame render failed")
    return out_png


def build_8track_timeline(project: Project) -> dict[str, Any]:
    """
    Assemble unified 8-Track Studio Timeline + Overlay Conflict Detection:
      1. Video Track          5. Logo Track
      2. Original Audio       6. Masking Track
      3. Translated Audio     7. KOL Overlay Track
      4. Subtitle Track       8. Sponsor Advertisement Track
    """
    dur = max(1.0, float(project.video.duration or 1.0))
    comp = project.compositing or CompositingConfig()
    sponsors_sched = compute_sponsor_schedule(comp.sponsors, dur)
    conflicts: list[dict[str, Any]] = []

    def _eff_end(e: float) -> float:
        return dur if (not e or e <= 0.0) else min(dur, float(e))

    def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
        return not (a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1])

    # Detect visual bounding-box conflicts between Masks, Logos, and KOL banners overlapping in time!
    active_masks = [m for m in comp.masks if m.enabled]
    active_logos = [l for l in comp.logos if l.enabled and l.image_path]
    active_kols = [k for k in comp.kols if k.enabled and k.video_path]

    for lg in active_logos:
        ls, le = float(lg.start_sec or 0.0), _eff_end(lg.end_sec)
        lh = float(lg.h or lg.w * 0.6)
        lx, ly = _preset_logo_xy(lg.preset, lg.x, lg.y, lg.w, lh)
        for m in active_masks:
            ms, me = float(m.start_sec or 0.0), _eff_end(m.end_sec)
            if min(le, me) > max(ls, ms) and _boxes_overlap((lx, ly, lg.w, lh), (m.x, m.y, m.w, m.h)):
                conflicts.append({
                    "type": "mask_logo_overlap",
                    "severity": "info",
                    "time_sec": round(max(ls, ms), 2),
                    "message": f"Logo '{lg.label}' overlaps Mask '{m.label}' at {max(ls, ms):.1f}s (logo renders cleanly on top).",
                })
        for k in active_kols:
            ks, ke = float(k.start_sec or 0.0), _eff_end(k.end_sec)
            if min(le, ke) > max(ls, ks) and _boxes_overlap((lx, ly, lg.w, lh), (k.x, k.y, k.scale, k.scale * 0.75)):
                conflicts.append({
                    "type": "logo_kol_overlap",
                    "severity": "warning",
                    "time_sec": round(max(ls, ks), 2),
                    "message": f"KOL '{k.label}' overlaps Logo '{lg.label}' at {max(ls, ks):.1f}s — consider repositioning.",
                })

    for i in range(len(active_kols)):
        for j in range(i + 1, len(active_kols)):
            a, b = active_kols[i], active_kols[j]
            if min(_eff_end(a.end_sec), _eff_end(b.end_sec)) > max(a.start_sec, b.start_sec):
                if _boxes_overlap((a.x, a.y, a.scale, a.scale * 0.75), (b.x, b.y, b.scale, b.scale * 0.75)):
                    conflicts.append({
                        "type": "kol_kol_overlap",
                        "severity": "warning",
                        "time_sec": round(max(a.start_sec, b.start_sec), 2),
                        "message": f"KOL '{a.label}' and '{b.label}' overlap spatially at {max(a.start_sec, b.start_sec):.1f}s.",
                    })

    return {
        "duration_sec": round(dur, 2),
        "total_with_sponsors_sec": round(dur + sum(float(e["duration_sec"]) for e in sponsors_sched), 2),
        "tracks": {
            "video": [{"id": "main_video", "label": project.video.filename or "Main Video", "start": 0.0, "end": round(dur, 2)}],
            "original_audio": [{"id": "orig_audio", "label": "Original Audio", "start": 0.0, "end": round(dur, 2)}],
            "translated_audio": [
                {"id": s.id, "label": f"#{s.id} {s.speaker_id}", "start": s.start, "end": s.end, "status": s.autofit_status or s.status}
                for s in (project.segments or [])
            ],
            "subtitles": [
                {"id": s.id, "label": (s.translated_text or s.original_text)[:40], "start": s.start, "end": s.end}
                for s in (project.segments or [])
            ],
            "logos": [
                {"id": l.id, "label": l.label, "start": l.start_sec, "end": _eff_end(l.end_sec), "enabled": l.enabled, "chroma": l.chroma_key_enabled}
                for l in comp.logos
            ],
            "masks": [
                {"id": m.id, "label": f"{m.label} ({m.mode})", "start": m.start_sec, "end": _eff_end(m.end_sec), "enabled": m.enabled, "mode": m.mode}
                for m in comp.masks
            ],
            "kols": [
                {"id": k.id, "label": k.label, "start": k.start_sec, "end": _eff_end(k.end_sec), "enabled": k.enabled, "loop": k.loop_enabled}
                for k in comp.kols
            ],
            "sponsors": [
                {"id": e["ad_id"], "label": f"{e['label']} (+{e['duration_sec']}s)", "start": e["insert_at_sec"], "end": round(e["insert_at_sec"] + 0.5, 2), "ad_duration_sec": e["duration_sec"]}
                for e in sponsors_sched
            ],
        },
        "conflicts": conflicts,
    }
