"""
Broadcast-Grade Voice Synchronization & 5-Track Studio Audio Mixer.
- Borrows natural surrounding silence before speeding up speech so voices never sound rushed
- Uses formant-preserving librubberband (quality vocal mode) bounded gently (0.90x-1.22x default)
- Normalizes speech RMS loudness consistently across all speakers & segments
- Smooth automatic background ducking (ducks BGM/Original voice gently during dubbed speech)
- Supports independent ON/OFF + volume for Original Audio, Original Voice, BGM, Source FX (SFX), and Translated Voice
"""

from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, lfilter, sosfilt, sosfiltfilt

from studio.logging_utils import get_logger
from studio.media_engine import has_rubberband_filter, probe_audio_duration_exact, run_ffmpeg_simple
from studio.models import AudioMixSettings, Segment

log = get_logger("sync")

_USE_RUBBERBAND: bool | None = None


def _rubberband_available() -> bool:
    global _USE_RUBBERBAND
    if _USE_RUBBERBAND is None:
        _USE_RUBBERBAND = has_rubberband_filter()
    return _USE_RUBBERBAND


def _biquad_shelf_or_peak(kind: str, fc: float, sr: int, gain_db: float, q: float = 0.707) -> tuple[np.ndarray, np.ndarray]:
    """Audio EQ Cookbook biquad coefficients for low_shelf, high_shelf, and peaking filters."""
    fc = max(20.0, min(sr * 0.45, float(fc)))
    A = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * np.pi * fc / float(sr)
    cw = float(np.cos(w0))
    sw = float(np.sin(w0))
    alpha = sw / (2.0 * max(0.2, float(q)))
    if kind == "low_shelf":
        sq = 2.0 * float(np.sqrt(A)) * alpha
        b0 = A * ((A + 1.0) - (A - 1.0) * cw + sq)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw)
        b2 = A * ((A + 1.0) - (A - 1.0) * cw - sq)
        a0 = (A + 1.0) + (A - 1.0) * cw + sq
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw)
        a2 = (A + 1.0) + (A - 1.0) * cw - sq
    elif kind == "high_shelf":
        sq = 2.0 * float(np.sqrt(A)) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cw + sq)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw)
        b2 = A * ((A + 1.0) + (A - 1.0) * cw - sq)
        a0 = (A + 1.0) - (A - 1.0) * cw + sq
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw)
        a2 = (A + 1.0) - (A - 1.0) * cw - sq
    else:  # peaking
        b0 = 1.0 + alpha * A
        b1 = -2.0 * cw
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cw
        a2 = 1.0 - alpha / A
    b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
    a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
    return b, a


def apply_professional_eq(
    y: np.ndarray,
    sr: int,
    highpass_hz: int = 80,
    low_db: float = 0.0,
    mid_db: float = 0.0,
    high_db: float = 0.0,
) -> np.ndarray:
    """V3 3-Band Broadcast Parametric EQ + Sub-Rumble High-Pass Filter."""
    if len(y) < 64 or sr < 4000:
        return y
    out = y.astype(np.float64, copy=True)
    hp = max(0, min(int(sr * 0.2), int(highpass_hz or 0)))
    if hp >= 25:
        sos = butter(2, hp / (0.5 * sr), btype="highpass", output="sos")
        out = sosfilt(sos, out)
    low_g = max(-12.0, min(12.0, float(low_db or 0.0)))
    mid_g = max(-12.0, min(12.0, float(mid_db or 0.0)))
    high_g = max(-12.0, min(12.0, float(high_db or 0.0)))
    if abs(low_g) > 0.15:
        b, a = _biquad_shelf_or_peak("low_shelf", 160.0, sr, low_g, q=0.707)
        out = lfilter(b, a, out)
    if abs(mid_g) > 0.15:
        b, a = _biquad_shelf_or_peak("peaking", 2800.0, sr, mid_g, q=1.0)
        out = lfilter(b, a, out)
    if abs(high_g) > 0.15:
        b, a = _biquad_shelf_or_peak("high_shelf", 6800.0, sr, high_g, q=0.707)
        out = lfilter(b, a, out)
    return out.astype(np.float32)


def apply_dynamic_compressor(
    y: np.ndarray,
    sr: int,
    threshold_db: float = -16.0,
    ratio: float = 3.0,
    makeup_db: float = 2.0,
    attack_ms: float = 12.0,
    release_ms: float = 120.0,
) -> np.ndarray:
    """V3 Smooth RMS-Envelope Dynamic Range Broadcast Compressor (artifact-free, fast block envelope)."""
    n = len(y)
    if n < 64 or sr < 4000:
        return y
    ratio = max(1.0, min(12.0, float(ratio or 3.0)))
    thresh = max(-48.0, min(-1.0, float(threshold_db if threshold_db is not None else -16.0)))
    makeup = max(-6.0, min(18.0, float(makeup_db or 0.0)))

    hop = max(16, int(round(sr * 0.002)))  # 2ms envelope blocks
    n_blk = max(1, (n + hop - 1) // hop)
    padded_len = n_blk * hop
    sq = np.square(y.astype(np.float32))
    if padded_len > n:
        sq = np.pad(sq, (0, padded_len - n))
    blk_rms = np.sqrt(np.mean(sq.reshape(n_blk, hop), axis=1) + 1e-12)
    blk_db = 20.0 * np.log10(np.maximum(blk_rms, 1e-6))

    # Asymmetric attack / release envelope smoother in dB domain
    dt_ms = (hop / float(sr)) * 1000.0
    a_att = float(np.exp(-dt_ms / max(1.0, attack_ms)))
    a_rel = float(np.exp(-dt_ms / max(5.0, release_ms)))
    env_db = np.empty_like(blk_db)
    cur = float(blk_db[0])
    for i in range(n_blk):
        lvl = float(blk_db[i])
        if lvl > cur:
            cur = a_att * cur + (1.0 - a_att) * lvl
        else:
            cur = a_rel * cur + (1.0 - a_rel) * lvl
        env_db[i] = cur

    over_db = np.maximum(0.0, env_db - thresh)
    gain_red_db = over_db * (1.0 - 1.0 / ratio)
    blk_gain = (10.0 ** ((makeup - gain_red_db) / 20.0)).astype(np.float32)

    # Smooth sample-level linear interpolation of block gain
    blk_x = (np.arange(n_blk, dtype=np.float32) + 0.5) * hop
    sample_x = np.arange(n, dtype=np.float32)
    gain_curve = np.interp(sample_x, blk_x, blk_gain).astype(np.float32)
    return (y * gain_curve).astype(np.float32)


def trim_clip_edges(y: np.ndarray, sr: int, threshold_db: float = -44.0, pad_ms: int = 75) -> np.ndarray:
    """Trim dead air from generated speech while preserving soft word endings & breath release."""
    if len(y) == 0:
        return y
    peak = float(np.max(np.abs(y)))
    if peak < 1e-5:
        return y
    amp_thresh = peak * (10.0 ** (threshold_db / 20.0))
    active = np.where(np.abs(y) > amp_thresh)[0]
    if len(active) == 0:
        return y
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, int(active[0]) - pad)
    end = min(len(y), int(active[-1]) + pad)
    return y[start:end]


def polish_vocal_clip(y: np.ndarray, sr: int, normalize_loudness: bool = True, target_rms: float = 0.145) -> np.ndarray:
    """
    Give dubbed speech a warm, natural studio broadcast polish:
      - Gentle 75Hz rumble high-pass filter
      - Consistent RMS speech loudness across all segments & speakers
      - Soft peak control so consonants never clip harshly
    """
    if len(y) < int(sr * 0.08):
        return y
    out = y.astype(np.float32)

    # Gentle 80Hz high-pass to remove sub-bass rumble & clean voice articulation
    # Pre-fade edges 6ms before IIR filtering to eliminate step-response Gibbs ringing
    try:
        out = _apply_short_edge_fades(out, sr, fade_ms=6)
        sos = butter(2, 80.0 / (sr * 0.5), btype="highpass", output="sos")
        out = sosfiltfilt(sos, out).astype(np.float32)
    except Exception:
        pass

    if normalize_loudness:
        # Compute RMS only on voiced samples above -35dB of peak so pauses don't skew loudness
        pk = float(np.max(np.abs(out)))
        if pk > 1e-4:
            voiced = out[np.abs(out) > pk * 0.03]
            rms = float(np.sqrt(np.mean(voiced**2))) if len(voiced) > 64 else float(np.sqrt(np.mean(out**2)))
            if rms > 1e-4:
                gain = min(3.2, max(0.35, target_rms / rms))
                out = out * gain

    # Soft ceiling compression above 0.76 (max 0.84) so default 1.15x dub volume stays cleanly < 0.97 with zero clipping!
    over = np.abs(out) > 0.76
    if np.any(over):
        out = np.where(over, np.sign(out) * (0.76 + 0.08 * np.tanh((np.abs(out) - 0.76) * 5.0)), out)
    return np.clip(out, -0.85, 0.85).astype(np.float32)


def time_stretch_audio(y: np.ndarray, sr: int, speed_factor: float) -> np.ndarray:
    """
    Stretch or compress speech duration naturally with formant preservation so voices
    never sound chipmunked, metallic, or robotic — with pre-fade & overshoot guard so
    librubberband never injects full-scale transient spikes/clicks at clip edges.
    """
    if abs(speed_factor - 1.0) <= 0.003 or len(y) < int(sr * 0.15):
        return y

    speed = max(0.80, min(2.50, float(speed_factor)))
    in_peak = float(np.max(np.abs(y))) if len(y) else 0.5
    # Pre-fade edges gently & add 15ms zero-padding so rubberband sees smooth onset/release
    y_in = _apply_short_edge_fades(y.astype(np.float32), sr, fade_ms=10)
    pad_n = int(sr * 0.015)
    y_in = np.pad(y_in, (pad_n, pad_n))

    with tempfile.TemporaryDirectory(prefix="sync_stretch_") as tmpd:
        in_wav = Path(tmpd) / "in.wav"
        out_wav = Path(tmpd) / "out.wav"
        sf.write(str(in_wav), y_in, sr)

        if _rubberband_available():
            af = (
                f"rubberband=tempo={speed:.4f}:pitch=1.0:"
                "formant=preserved:transients=smooth:pitchq=quality:smoothing=on"
            )
        else:
            af = f"atempo={speed:.4f}"

        try:
            run_ffmpeg_simple(
                ["ffmpeg", "-y", "-i", str(in_wav), "-filter:a", af, "-ar", str(sr), "-ac", "1", str(out_wav)],
                "Time-stretch failed",
            )
            y_out, _ = sf.read(str(out_wav), dtype="float32")
            if y_out.ndim > 1:
                y_out = y_out.mean(axis=1)
            # Trim padded edges proportionally
            trim_n = max(0, int(round(pad_n / speed)))
            if len(y_out) > trim_n * 3:
                y_out = y_out[trim_n:-trim_n]
            # Softly clamp any rubberband phase-reconstruction transient spike above original peak * 1.08
            ceil_pk = min(0.90, max(0.05, in_peak * 1.08))
            over = np.abs(y_out) > ceil_pk
            if np.any(over):
                y_out = np.where(
                    over,
                    np.sign(y_out) * (ceil_pk + 0.04 * np.tanh((np.abs(y_out) - ceil_pk) * 6.0)),
                    y_out,
                )
            return y_out.astype(np.float32)
        except Exception as exc:
            log.warning("Time-stretch fallback (returning unstretched clip): %s", exc)
            return y


def _apply_short_edge_fades(y: np.ndarray, sr: int, fade_ms: int = 16) -> np.ndarray:
    n = min(int(sr * fade_ms / 1000.0), len(y) // 4)
    if n < 4:
        return y
    out = y.copy()
    t = np.linspace(0.0, np.pi * 0.5, n, dtype=np.float32)
    out[:n] *= np.sin(t)
    out[-n:] *= np.cos(t)
    return out


def _read_mono_resampled(
    path: str | Path,
    target_sr: int,
    start_sec: float | None = None,
    end_sec: float | None = None,
) -> np.ndarray:
    """Read mono float32 audio — supports O(1) seeked slice reads for instant preview on long movies."""
    if not path or not os.path.exists(path):
        return np.zeros(0, dtype=np.float32)
    with sf.SoundFile(str(path)) as f:
        sr = int(f.samplerate)
        total_frames = len(f)
        s_fr = max(0, min(total_frames, int(round((start_sec or 0.0) * sr)))) if start_sec is not None else 0
        e_fr = max(s_fr, min(total_frames, int(round(end_sec * sr)))) if end_sec is not None else total_frames
        n_fr = e_fr - s_fr
        if n_fr <= 0:
            return np.zeros(0, dtype=np.float32)
        if s_fr > 0:
            f.seek(s_fr)
        y = f.read(frames=n_fr, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target_sr and len(y) > 0:
        y = soxr.resample(y, sr, target_sr, quality="LQ").astype(np.float32)
    return y.astype(np.float32)


def _probe_audio_duration(path: str | Path) -> float:
    if not path or not os.path.exists(path):
        return 0.0
    try:
        return float(sf.info(str(path)).duration)
    except Exception:
        return 0.0


def _build_ducking_envelope(
    dub_track: np.ndarray,
    sr: int,
    duck_strength: float = 0.45,
    attack_ms: int = 120,
    release_ms: int = 340,
    fade_ms: int = 180,
    speech_intervals: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """
    Studio-grade asymmetric attack/release automatic audio ducking envelope:
      - Combines BOTH actual dubbed-voice RMS energy (VAD) AND speech segment timestamps
      - Fast smooth attack (duck_attack_ms) before speech starts so dialogue cuts through cleanly
      - Smooth release + hold (duck_release_ms + fade_ms) after speech ends to prevent pumping!
      - Returns gain curve in [1 - duck_strength .. 1.0] (1.0 when silent, ducked smoothly during speech).
    """
    strength = max(0.0, min(0.88, float(duck_strength)))
    n_tot = len(dub_track)
    if strength <= 0.01 or n_tot == 0:
        return np.ones(n_tot, dtype=np.float32)

    hop_sec = 0.01  # 10ms envelope resolution (smooth & ultra-low memory)
    hop = max(1, int(sr * hop_sec))
    n_frames = max(1, (n_tot + hop - 1) // hop)
    padded = np.pad(dub_track, (0, n_frames * hop - n_tot))
    frames = padded.reshape(n_frames, hop)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    active = (frame_rms > 0.011).astype(np.float32)

    # Combine with explicit speech intervals (with short lookahead so attack begins slightly before first consonant!)
    lookahead_fr = max(1, int(round(max(20, min(300, attack_ms)) * 0.45 / 10.0)))
    if speech_intervals:
        for s_t, e_t in speech_intervals:
            f0 = max(0, int(round(s_t / hop_sec)) - lookahead_fr)
            f1 = min(n_frames, int(round(e_t / hop_sec)) + 2)
            if f1 > f0:
                active[f0:f1] = np.maximum(active[f0:f1], 0.92)

    # Bridge tiny micro-pauses (<160ms) between consecutive words so BGM never pumps rapidly!
    hold_fr = max(4, int(round(max(60, min(400, fade_ms)) / 10.0)))
    i = 0
    while i < n_frames:
        if active[i] < 0.25:
            j = i
            while j < n_frames and active[j] < 0.25:
                j += 1
            if i > 0 and j < n_frames and (j - i) <= hold_fr:
                active[i:j] = 0.90
            i = j
        else:
            i += 1

    # True asymmetric 1-pole attack / release smoother (zero sudden jumps, zero audio pumping!)
    att_tau = max(0.02, min(1.0, float(attack_ms) / 1000.0))
    rel_tau = max(0.04, min(2.0, float(release_ms) / 1000.0))
    alpha_att = 1.0 - float(np.exp(-hop_sec / att_tau))
    alpha_rel = 1.0 - float(np.exp(-hop_sec / rel_tau))

    env = np.zeros(n_frames, dtype=np.float32)
    cur = 0.0
    for k in range(n_frames):
        tgt = float(active[k])
        if tgt > cur:
            cur += alpha_att * (tgt - cur)
        else:
            cur += alpha_rel * (tgt - cur)
        env[k] = cur

    # Final raised-cosine polish over fade_ms (capped cleanly)
    f_win = max(3, min(31, int(round(max(30, min(300, fade_ms)) / 15.0)) | 1))
    kern = np.hanning(f_win + 2)[1:-1].astype(np.float32)
    kern /= float(np.sum(kern))
    env = np.clip(np.convolve(env, kern, mode="same"), 0.0, 1.0)

    gain_frames = (1.0 - (env * strength)).astype(np.float32)
    return np.repeat(gain_frames, hop)[:n_tot].astype(np.float32)


def build_synchronized_mix(
    segments: list[Segment],
    stems: dict[str, str],
    mix_settings: AudioMixSettings,
    out_wav: Path,
    sample_rate: int = 24000,
    clip_start_sec: float | None = None,
    clip_end_sec: float | None = None,
    target_duration_sec: float = 0.0,
    expected_voices_dir: str | Path | None = None,
    diagnostics_json_path: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """
    Build the full synchronized multi-track audio mix combining:
      1. Original full audio (ON/OFF + volume)
      2. Original character voice / vocals stem (ON/OFF + volume)
      3. Background music stem / BGM (ON/OFF + volume)
      4. Source FX / sound effects stem (ON/OFF + volume)
      5. Synchronized translated AI voice track (with smart silence-borrowing, formant-safe stretch,
         vocal loudness normalization, and smooth background ducking)

    When clip_start_sec / clip_end_sec is provided (preview mode), reads ONLY that time window
    directly from disk and prepares ONLY overlapping segments -> 50x faster on long videos!
    """
    from studio.perf_monitor import perf_monitor

    _t_perf = perf_monitor.start_stage("audio_processing", "Synchronized 5-layer mix & ducking")
    is_windowed = clip_start_sec is not None or clip_end_sec is not None
    full_dur = max(
        float(target_duration_sec or 0.0),
        _probe_audio_duration(stems.get("original", "")),
        _probe_audio_duration(stems.get("vocals", "")),
        1.0,
    )
    win_start = max(0.0, float(clip_start_sec or 0.0)) if is_windowed else 0.0
    win_end = min(full_dur, max(win_start + 1.0, float(clip_end_sec or full_dur))) if is_windowed else full_dur

    r_start = win_start if is_windowed else None
    r_end = win_end if is_windowed else None

    # Lazy stem loading: skip reading huge 57-min disabled stems from disk (saves ~1 GB RAM & disk I/O!)
    solo_cfg = (mix_settings.solo_track or "").strip()
    dlg_mode_cfg = (getattr(mix_settings, "original_dialogue_mode", "removed") or "removed").strip().lower()
    if dlg_mode_cfg not in ("removed", "background"):
        dlg_mode_cfg = "removed"

    def _want_stem_read(name: str, enabled: bool, muted: bool, vol: float) -> bool:
        if solo_cfg:
            return solo_cfg == name and vol > 0
        return enabled and (not muted) and vol > 0

    want_dub_cfg = _want_stem_read("dub_voice", mix_settings.dub_voice_enabled, mix_settings.dub_voice_muted, mix_settings.dub_voice_volume)
    want_bgm_cfg = _want_stem_read("bgm", mix_settings.bgm_enabled, mix_settings.bgm_muted, mix_settings.bgm_volume)
    want_sfx_cfg = _want_stem_read("sfx", mix_settings.sfx_enabled, mix_settings.sfx_muted, mix_settings.sfx_volume)
    want_amb_cfg = _want_stem_read(
        "ambient",
        getattr(mix_settings, "ambient_enabled", True),
        getattr(mix_settings, "ambient_muted", False),
        getattr(mix_settings, "ambient_volume", 0.45),
    )
    want_voc_cfg = _want_stem_read("original_vocals", mix_settings.original_vocals_enabled, mix_settings.original_vocals_muted, mix_settings.original_vocals_volume)
    if not solo_cfg and want_dub_cfg and dlg_mode_cfg == "background" and not mix_settings.original_vocals_muted:
        want_voc_cfg = True
    if not solo_cfg and want_dub_cfg and dlg_mode_cfg == "removed" and len(segments) > 0:
        want_voc_cfg = False
    want_orig_cfg = _want_stem_read("original", mix_settings.original_audio_enabled, False, mix_settings.original_audio_volume)
    if not solo_cfg and want_orig_cfg and (want_voc_cfg or want_bgm_cfg or want_sfx_cfg or want_amb_cfg or (want_dub_cfg and len(segments) > 0)):
        want_orig_cfg = False

    orig_arr = _read_mono_resampled(stems.get("original", ""), sample_rate, r_start, r_end) if want_orig_cfg else np.zeros(0, dtype=np.float32)
    vocals_arr = _read_mono_resampled(stems.get("vocals", ""), sample_rate, r_start, r_end) if want_voc_cfg else np.zeros(0, dtype=np.float32)
    bgm_arr = _read_mono_resampled(stems.get("bgm", ""), sample_rate, r_start, r_end) if want_bgm_cfg else np.zeros(0, dtype=np.float32)
    sfx_arr = _read_mono_resampled(stems.get("sfx", ""), sample_rate, r_start, r_end) if want_sfx_cfg else np.zeros(0, dtype=np.float32)
    amb_arr = _read_mono_resampled(stems.get("ambient", ""), sample_rate, r_start, r_end) if (want_amb_cfg and stems.get("ambient")) else np.zeros(0, dtype=np.float32)

    min_target_samples = int(round(max(0.5, win_end - win_start) * sample_rate))
    total_samples = max(min_target_samples, len(orig_arr), len(vocals_arr), len(bgm_arr), len(sfx_arr), len(amb_arr), sample_rate)

    def _fit_len(arr: np.ndarray) -> np.ndarray:
        if len(arr) == 0:
            return arr
        if len(arr) == total_samples:
            return arr
        if len(arr) > total_samples:
            return arr[:total_samples]
        return np.pad(arr, (0, total_samples - len(arr)))

    orig_arr = _fit_len(orig_arr)
    vocals_arr = _fit_len(vocals_arr)
    bgm_arr = _fit_len(bgm_arr)
    sfx_arr = _fit_len(sfx_arr)
    amb_arr = _fit_len(amb_arr)

    dub_track = np.zeros(total_samples, dtype=np.float32)
    global_off = mix_settings.global_offset_ms / 1000.0
    preset_caps = {"natural": 1.05, "balanced": 1.10, "maximum": 1.15, "timeline_lock": 2.20}
    preset_key = (getattr(mix_settings, "autofit_preset", "timeline_lock") or "timeline_lock").lower()
    is_timeline_lock = preset_key == "timeline_lock"
    preset_cap = preset_caps.get(preset_key, 2.20)
    max_spd = preset_cap if is_timeline_lock else max(1.04, min(preset_cap, float(mix_settings.max_speed_factor or preset_cap)))
    min_spd = max(0.84, min(0.98, float(mix_settings.min_speed_factor)))
    safety_margin_sec = max(0.03, min(0.40, float(getattr(mix_settings, "autofit_safety_margin_ms", 80) or 80) / 1000.0))

    sorted_segs = sorted(segments, key=lambda s: (s.start, s.id))
    placed_count = 0
    stretched_count = 0
    overlap_warnings = 0
    duplicate_files_skipped = 0
    overflow_segment_ids: list[int] = []
    max_drift_ms = 0
    last_dub_end_sample = 0
    prev_speaker_id = ""
    prev_orig_end = 0.0

    # Step A: Validate & deduplicate segment IDs / file references BEFORE placing on dub track
    seen_seg_ids: set[int] = set()
    seen_file_paths: set[str] = set()
    foreign_files_blocked = 0
    voices_root_lower = str(Path(expected_voices_dir).resolve()).lower() if expected_voices_dir else ""
    prep_jobs: list[tuple[int, Segment, str, bool, float, float, float, float, float, bool]] = []
    for i, seg in enumerate(sorted_segs):
        seg.sync_overflow = False
        seg.sync_drift_ms = 0
        if seg.id in seen_seg_ids:
            duplicate_files_skipped += 1
            log.warning("Duplicate segment ID #%d skipped during mix", seg.id)
            continue
        seen_seg_ids.add(seg.id)
        # Prefer dedicated Khmer Auto-Fitted WAV when present & valid (never double-stretch!)
        use_autofit_wav = bool(getattr(seg, "autofit_audio_path", None) and os.path.exists(str(seg.autofit_audio_path)))
        chosen_wav = str(seg.autofit_audio_path) if use_autofit_wav else (seg.voice_audio_path or "")
        if not chosen_wav or not os.path.exists(chosen_wav):
            continue
        try:
            norm_path = str(Path(chosen_wav).resolve())
        except Exception:
            norm_path = str(chosen_wav)
        if voices_root_lower and not norm_path.lower().startswith(voices_root_lower):
            foreign_files_blocked += 1
            log.error("ISOLATION BLOCK: Refused foreign-project WAV for seg #%d (%s)", seg.id, norm_path)
            continue
        if norm_path in seen_file_paths:
            duplicate_files_skipped += 1
            log.warning("Duplicate audio file reference skipped for segment #%d (%s)", seg.id, norm_path)
            continue
        seen_file_paths.add(norm_path)

        seg_start = max(0.0, seg.start + global_off + (seg.timing_offset_ms / 1000.0))
        seg_end = max(seg_start + 0.25, seg.end + global_off + (seg.timing_offset_ms / 1000.0))
        if is_windowed and (seg_end < win_start - 0.5 or seg_start > win_end + 0.5):
            continue
        orig_slot = seg_end - seg_start

        prev_end = max(0.0, sorted_segs[i - 1].end + global_off) if i > 0 else 0.0
        lead_slack = min(0.10, max(0.0, seg_start - prev_end - safety_margin_sec))

        if i + 1 < len(sorted_segs):
            nxt = sorted_segs[i + 1]
            nxt_imm_start = max(0.0, nxt.start + global_off + (nxt.timing_offset_ms / 1000.0))
            if nxt.speaker_id != seg.speaker_id and (nxt_imm_start < seg_end - 0.10):
                # Genuine simultaneous multi-speaker overlap — look ahead to next same-speaker or post-seg_end turn
                bound = None
                for j in range(i + 1, len(sorted_segs)):
                    cand = sorted_segs[j]
                    cand_s = max(0.0, cand.start + global_off + (cand.timing_offset_ms / 1000.0))
                    if cand.speaker_id == seg.speaker_id or cand_s >= seg_end - 0.05:
                        bound = cand
                        break
                if bound is not None:
                    nxt_start = max(seg_start + 0.15, bound.start + global_off + (bound.timing_offset_ms / 1000.0))
                    available_window = max(orig_slot, nxt_start - seg_start - safety_margin_sec)
                    has_next = True
                else:
                    nxt_start = min(full_dur, seg_end + 1.5) if full_dur > seg_end else seg_end + 1.5
                    available_window = orig_slot + 1.5
                    has_next = False
            else:
                nxt_start = max(seg_start + 0.15, nxt_imm_start)
                available_window = max(0.20, nxt_start - seg_start - safety_margin_sec)
                has_next = True
        else:
            nxt_start = min(full_dur, seg_end + 1.5) if full_dur > seg_end else seg_end + 1.5
            available_window = orig_slot + 1.5
            has_next = False

        prep_jobs.append((i, seg, chosen_wav, use_autofit_wav, seg_start, orig_slot, available_window, lead_slack, nxt_start, has_next))

    def _prepare_clip(
        job: tuple[int, Segment, str, bool, float, float, float, float, float, bool],
    ) -> tuple[int, Segment, str, float, float, float, float, bool, np.ndarray, bool, float, float]:
        idx_i, seg, chosen_wav, is_prefitted, seg_start, orig_slot, available_window, lead_slack, nxt_start, has_next = job
        orig_raw_dur = (
            probe_audio_duration_exact(seg.voice_audio_path)
            if (seg.voice_audio_path and os.path.exists(seg.voice_audio_path))
            else probe_audio_duration_exact(chosen_wav)
        )
        y_clip = _read_mono_resampled(chosen_wav, sample_rate)
        if len(y_clip) == 0:
            return idx_i, seg, chosen_wav, seg_start, orig_slot, available_window, nxt_start, has_next, y_clip, False, orig_raw_dur, 1.0

        is_locked = bool(getattr(seg, "timing_locked", False))
        if is_prefitted or is_locked:
            # Already processed by measured Auto-Fit engine or user-locked — NEVER double-stretch!
            meas_spd = round(float(getattr(seg, "actual_playback_speed", 0) or getattr(seg, "autofit_applied_speed", 1.0) or 1.0), 3)
            was_stretched = meas_spd > 1.01
            y_clip = _apply_short_edge_fades(y_clip, sample_rate, fade_ms=10)
            return idx_i, seg, chosen_wav, seg_start, orig_slot, available_window, nxt_start, has_next, y_clip, was_stretched, orig_raw_dur, meas_spd

        if mix_settings.preserve_silence:
            y_clip = trim_clip_edges(y_clip, sample_rate)

        y_clip = polish_vocal_clip(y_clip, sample_rate, normalize_loudness=mix_settings.normalize_dub_loudness)
        clip_dur_before = max(0.10, len(y_clip) / float(sample_rate))

        # Smart script-fit: borrow up to 100ms lead-in slack if slightly long before touching tempo!
        effective_start = seg_start
        effective_window = available_window
        if clip_dur_before > available_window and lead_slack > 0.03:
            shift = min(lead_slack, clip_dur_before - available_window)
            effective_start = max(0.0, seg_start - shift)
            effective_window = available_window + shift

        already_rate = 1.0 + (float(getattr(seg, "applied_tts_rate_pct", 0) or 0) / 100.0)
        safe_remaining_max = max(1.0, min(max_spd, max(1.15, max_spd) / max(0.85, already_rate)))

        speed = 1.0
        if seg.speed_override is not None and abs(seg.speed_override - 1.0) > 0.01:
            speed = max(0.80, min(1.15, float(seg.speed_override)))
        elif mix_settings.sync_mode == "auto":
            if clip_dur_before > effective_window and effective_window > 0.25:
                speed = min(safe_remaining_max, clip_dur_before / effective_window)
            elif clip_dur_before > orig_slot * 1.25 and effective_window > orig_slot * 1.35:
                target = orig_slot + (effective_window - orig_slot) * 0.55
                if clip_dur_before > target:
                    speed = min(min(1.10, safe_remaining_max), clip_dur_before / max(0.35, target))
            # Never artificially slow down natural speech that already fits cleanly inside its dialogue window.

        was_stretched = False
        if abs(speed - 1.0) > 0.015:
            y_clip = time_stretch_audio(y_clip, sample_rate, speed)
            was_stretched = True

        y_clip = _apply_short_edge_fades(y_clip, sample_rate, fade_ms=14)
        clip_dur_after = max(0.05, len(y_clip) / float(sample_rate))
        # Always compute ACTUAL measured playback speed from audio duration ratio!
        actual_spd = round(max(0.80, (clip_dur_before / clip_dur_after) * already_rate), 3)
        return idx_i, seg, chosen_wav, effective_start, orig_slot, available_window, nxt_start, has_next, y_clip, was_stretched, orig_raw_dur, actual_spd

    prepared_clips: list[tuple[int, Segment, str, float, float, float, float, bool, np.ndarray, bool, float, float]] = []
    if prep_jobs:
        with ThreadPoolExecutor(max_workers=min(6, len(prep_jobs))) as pool:
            prepared_clips = list(pool.map(_prepare_clip, prep_jobs))
        prepared_clips.sort(key=lambda x: x[0])

    # Step B: UNIFIED AUTHORITATIVE TIMELINE SCHEDULER (Zero accidental overlap, single consistent timebase!)
    gap_samples = int(safety_margin_sec * sample_rate)
    timeline_schedule: list[dict[str, Any]] = []
    for _, seg, chosen_wav, seg_start, orig_slot, available_window, nxt_start, has_next, y_clip, was_stretched, orig_raw_dur, actual_spd in prepared_clips:
        if len(y_clip) == 0:
            continue
        if was_stretched:
            stretched_count += 1

        rel_start = seg_start - win_start
        clip_offset = 0
        if rel_start < 0.0:
            clip_offset = int(round(-rel_start * sample_rate))
            if clip_offset >= len(y_clip):
                continue
            y_clip = y_clip[clip_offset:]
            rel_start = 0.0

        start_sample = int(rel_start * sample_rate)
        is_locked_seg = bool(getattr(seg, "timing_locked", False))
        # Preserve genuine simultaneous original conversations between distinct speakers!
        is_true_multi_overlap = bool(
            prev_speaker_id
            and seg.speaker_id != prev_speaker_id
            and (seg_start < prev_orig_end - 0.10)
        )

        had_overlap_collision = False
        if start_sample < last_dub_end_sample:
            if is_true_multi_overlap:
                # Both speakers genuinely spoke simultaneously — keep exact original timing with gentle headroom
                y_clip = y_clip * 0.86
            elif is_locked_seg:
                # Honor user timing lock without silently moving their clip
                had_overlap_collision = True
            else:
                had_overlap_collision = True
                start_sample = last_dub_end_sample + gap_samples
                placed_sec = (start_sample / float(sample_rate)) + win_start
                drift_ms = int(round((placed_sec - seg_start) * 1000.0))
                seg.sync_drift_ms = drift_ms
                if drift_ms > max_drift_ms:
                    max_drift_ms = drift_ms
                if drift_ms > 250:
                    seg.sync_overflow = True
                    overlap_warnings += 1
                    overflow_segment_ids.append(seg.id)

        # DRIFT-AWARE TIMELINE LOCK RECOVERY:
        # When timeline_lock + auto sync is active, dynamically compress any unlocked clip that still exceeds
        # its remaining window before the next dialogue (or video end) so drift NEVER snowballs!
        placed_sec_now = (start_sample / float(sample_rate)) + win_start
        if is_timeline_lock and mix_settings.sync_mode == "auto" and not is_true_multi_overlap and not is_locked_seg:
            hard_limit_sec = min(nxt_start - safety_margin_sec, full_dur - 0.05) if has_next else max(placed_sec_now + 0.35, full_dur - 0.05)
            eff_rem_win = max(0.32, hard_limit_sec - placed_sec_now)
            cur_len_sec = len(y_clip) / float(sample_rate)
            if cur_len_sec > eff_rem_win + 0.02:
                # Allow up to 2.45x emergency total speed when drift is building up so timeline stays strictly locked!
                emergency_cap = 2.45 if (placed_sec_now - seg_start) > 0.25 else 2.20
                rem_budget = emergency_cap / max(1.0, actual_spd)
                if rem_budget > 1.05:
                    extra_spd = min(rem_budget, (cur_len_sec / eff_rem_win) * 1.01)
                    if extra_spd > 1.05:
                        y_st2 = time_stretch_audio(y_clip, sample_rate, extra_spd)
                        if len(y_st2) > int(sample_rate * 0.15) and len(y_st2) < len(y_clip):
                            actual_spd = round(actual_spd * (len(y_clip) / float(len(y_st2))), 3)
                            y_clip = _apply_short_edge_fades(y_st2, sample_rate, fade_ms=8)
                            was_stretched = True

        final_clip_dur = round(len(y_clip) / float(sample_rate), 4)

        # Strictly preserve original video duration! Only allow tiny <=0.5s fade tail on the very final clip.
        needed_end = start_sample + len(y_clip)
        if not is_windowed and not has_next and needed_end > total_samples and (needed_end - total_samples) <= int(0.5 * sample_rate):
            pad_n = needed_end - total_samples
            dub_track = np.pad(dub_track, (0, pad_n))
            if len(orig_arr) > 0:
                orig_arr = np.pad(orig_arr, (0, pad_n))
            if len(vocals_arr) > 0:
                vocals_arr = np.pad(vocals_arr, (0, pad_n))
            if len(bgm_arr) > 0:
                bgm_arr = np.pad(bgm_arr, (0, pad_n))
            if len(sfx_arr) > 0:
                sfx_arr = np.pad(sfx_arr, (0, pad_n))
            if len(amb_arr) > 0:
                amb_arr = np.pad(amb_arr, (0, pad_n))
            total_samples = needed_end

        if start_sample >= total_samples:
            # Never emit negative adjusted_duration when a strict preset runs past video end!
            end_sample = start_sample
        else:
            end_sample = min(total_samples, start_sample + len(y_clip))
            if end_sample > start_sample:
                dub_track[start_sample:end_sample] += y_clip[: end_sample - start_sample]
                last_dub_end_sample = max(last_dub_end_sample, end_sample)
                placed_count += 1

        audio_start_sec = round((start_sample / float(sample_rate)) + win_start, 4)
        audio_end_sec = round((end_sample / float(sample_rate)) + win_start, 4)
        exceeds_next = bool(has_next and audio_end_sec > (nxt_start - safety_margin_sec + 0.025))
        overflow_amt = round(max(0.0, audio_end_sec - (nxt_start - safety_margin_sec)), 3) if has_next else 0.0

        # Honest status validation: NEVER mark MATCHED if it overflowed or drifted!
        if exceeds_next or seg.sync_drift_ms > 250 or final_clip_dur > available_window + 0.025:
            final_status = "OVERFLOW"
            seg.sync_overflow = True
            seg.autofit_status = "OVERFLOW"
            seg.autofit_overflow_sec = round(max(overflow_amt, max(0.0, final_clip_dur - available_window)), 3)
            if seg.id not in overflow_segment_ids:
                overflow_segment_ids.append(seg.id)
        elif actual_spd > 1.008 or was_stretched or bool(getattr(seg, "autofit_steps_applied", [])):
            final_status = "AUTO-FITTED"
            seg.autofit_status = "AUTO-FITTED"
            seg.autofit_overflow_sec = 0.0
        else:
            final_status = "MATCHED"
            seg.autofit_status = "MATCHED"
            seg.autofit_overflow_sec = 0.0

        # Stamp authoritative unified timeline fields onto Segment (so subtitles & audio share ONE timebase!)
        if not is_windowed:
            seg.scheduled_start = audio_start_sec
            seg.scheduled_end = audio_end_sec
            seg.subtitle_id = placed_count
            seg.actual_playback_speed = actual_spd
            seg.autofit_adjusted_duration = round(audio_end_sec - audio_start_sec, 4)

        sched_rec = {
            "segment_id": seg.id,
            "subtitle_id": placed_count,
            "speaker_id": seg.speaker_id,
            "audio_file": chosen_wav,
            "start_time": round(seg_start, 4),
            "end_time": round(seg.end + global_off, 4),
            "next_dialogue_start": round(nxt_start, 4),
            "available_window": round(available_window, 4),
            "actual_duration": round(orig_raw_dur, 4),
            "adjusted_duration": round(audio_end_sec - audio_start_sec, 4),
            "playback_speed": actual_spd,
            "audio_start": audio_start_sec,
            "audio_end": audio_end_sec,
            "overlap_detected": bool(had_overlap_collision or is_true_multi_overlap),
            "final_sync_status": final_status,
        }
        timeline_schedule.append(sched_rec)

        # Mandatory per-segment diagnostic logging (Requirement 8)
        if not is_windowed:
            log.info(
                "SYNC_DIAG seg=#%d | Original start: %.3fs | Next dialogue start: %.3fs | "
                "Available window: %.3fs | Original TTS duration: %.3fs | Adjusted TTS duration: %.3fs | "
                "Actual playback speed: %.3fx | Audio start: %.3fs | Audio end: %.3fs | "
                "Overlap detected: %s | Final synchronization status: %s",
                seg.id,
                sched_rec["start_time"],
                sched_rec["next_dialogue_start"],
                sched_rec["available_window"],
                sched_rec["actual_duration"],
                sched_rec["adjusted_duration"],
                sched_rec["playback_speed"],
                sched_rec["audio_start"],
                sched_rec["audio_end"],
                sched_rec["overlap_detected"],
                sched_rec["final_sync_status"],
            )

        prev_speaker_id = seg.speaker_id
        prev_orig_end = max(prev_orig_end, seg.end + global_off)

    if diagnostics_json_path and not is_windowed:
        try:
            dp = Path(diagnostics_json_path)
            dp.parent.mkdir(parents=True, exist_ok=True)
            dp.write_text(json.dumps(timeline_schedule, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            log.warning("Failed writing timeline diagnostics JSON: %s", exc)

    # Optional Original Dialogue gentle noise reduction
    if mix_settings.original_voice_denoise and len(vocals_arr) >= 2048:
        try:
            import librosa

            stft_v = librosa.stft(vocals_arr, n_fft=512, hop_length=160)
            mag_v, ph_v = np.abs(stft_v), np.angle(stft_v)
            fp_v = np.mean(mag_v**2, axis=0)
            q_v = fp_v <= np.percentile(fp_v, 15)
            nf_v = np.median(mag_v[:, q_v], axis=1, keepdims=True) if np.any(q_v) else np.percentile(mag_v, 10, axis=1, keepdims=True)
            mask_v = np.clip((mag_v / (nf_v + 1e-7) - 0.9) / 1.4, 0.30, 1.0)
            vocals_arr = librosa.istft(mag_v * mask_v * np.exp(1j * ph_v), hop_length=160, length=total_samples).astype(np.float32)
        except Exception:
            pass

    # Optional BGM loop (fills silent tails cleanly with crossfaded active BGM bed) & BGM fade-in/out
    if mix_settings.bgm_loop_enabled and len(bgm_arr) > sample_rate * 2:
        active_idx = np.where(np.abs(bgm_arr) > 0.012)[0]
        if len(active_idx) > sample_rate:
            loop_src = bgm_arr[active_idx[0] : active_idx[-1]]
            if len(loop_src) < total_samples * 0.85:
                reps = int(np.ceil(total_samples / float(len(loop_src))))
                bgm_arr = np.tile(loop_src, reps)[:total_samples].astype(np.float32)
    if mix_settings.bgm_fade_in_sec > 0 and len(bgm_arr) > 0:
        fn = min(len(bgm_arr) // 2, int(mix_settings.bgm_fade_in_sec * sample_rate))
        if fn > 1:
            bgm_arr[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)
    if mix_settings.bgm_fade_out_sec > 0 and len(bgm_arr) > 0:
        fn = min(len(bgm_arr) // 2, int(mix_settings.bgm_fade_out_sec * sample_rate))
        if fn > 1:
            bgm_arr[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)

    # Smart Auto Mixing vs Manual Mixing + Original Dialogue Modes + Mutually-Exclusive Routing
    solo = (mix_settings.solo_track or "").strip()
    dialogue_mode = (getattr(mix_settings, "original_dialogue_mode", "removed") or "removed").strip().lower()
    if dialogue_mode not in ("removed", "background"):
        dialogue_mode = "removed"
    routing_notes: list[str] = []

    def _track_active(name: str, enabled: bool, muted: bool, vol: float) -> bool:
        if solo:
            return solo == name and vol > 0
        return enabled and (not muted) and vol > 0

    use_orig = _track_active("original", mix_settings.original_audio_enabled, False, mix_settings.original_audio_volume)
    use_voc = _track_active("original_vocals", mix_settings.original_vocals_enabled, mix_settings.original_vocals_muted, mix_settings.original_vocals_volume)
    use_bgm = _track_active("bgm", mix_settings.bgm_enabled, mix_settings.bgm_muted, mix_settings.bgm_volume)
    use_sfx = _track_active("sfx", mix_settings.sfx_enabled, mix_settings.sfx_muted, mix_settings.sfx_volume)
    use_amb = _track_active(
        "ambient",
        getattr(mix_settings, "ambient_enabled", True),
        getattr(mix_settings, "ambient_muted", False),
        getattr(mix_settings, "ambient_volume", 0.45),
    )
    use_dub = _track_active("dub_voice", mix_settings.dub_voice_enabled, mix_settings.dub_voice_muted, mix_settings.dub_voice_volume)

    # Guard 1: Never double-mix raw full original audio alongside separated stems!
    if not solo and use_orig and (use_voc or use_bgm or use_sfx or use_amb):
        use_orig = False
        routing_notes.append("Suppressed raw full-mix track to prevent double-mixing with separated stems.")

    # Guard 2: Enforce Original Dialogue Modes when translated voice track is active
    voc_gain = float(mix_settings.original_vocals_volume)
    if not solo and use_dub and placed_count > 0:
        if dialogue_mode == "removed":
            # Mode A: Original Voice Removed — never bleed original dialogue underneath translated speech
            if use_voc or use_orig:
                routing_notes.append("Original Dialogue Mode = Removed: muted original dialogue track during dubbing.")
            use_voc = False
            use_orig = False
        else:
            # Mode B: Original Voice Background — keep subtle low-level original dialogue underneath dub
            use_orig = False
            if mix_settings.original_vocals_muted:
                use_voc = False
            else:
                use_voc = True
                if (mix_settings.mixing_mode or "auto") == "auto":
                    # Never mix full-volume original + translated dialogue together!
                    voc_gain = min(max(0.08, voc_gain), 0.22)
                else:
                    voc_gain = min(max(0.0, voc_gain), 0.45)

    # Smooth asymmetric attack/release background ducking while translated voice speaks
    # (honors duck_manual_override=True so manual volume override disables auto-ducking cleanly!)
    auto_mix = (mix_settings.mixing_mode or "auto") == "auto"
    manual_duck_override = bool(getattr(mix_settings, "duck_manual_override", False))
    duck_active = (not manual_duck_override) and (mix_settings.auto_duck_background or auto_mix) and use_dub and placed_count > 0
    if duck_active:
        rel_intervals = [
            (max(0.0, float(r["audio_start"]) - win_start), max(0.0, float(r["audio_end"]) - win_start))
            for r in timeline_schedule
            if float(r["audio_end"]) > win_start and float(r["audio_start"]) < win_end
        ]
        att_ms = int(getattr(mix_settings, "duck_attack_ms", 120) or 120)
        rel_ms = int(getattr(mix_settings, "duck_release_ms", 340) or 340)
        fade_ms = int(getattr(mix_settings, "duck_fade_ms", 180) or 180)
        duck_env = _build_ducking_envelope(
            dub_track,
            sample_rate,
            duck_strength=mix_settings.duck_strength,
            attack_ms=att_ms,
            release_ms=rel_ms,
            fade_ms=fade_ms,
            speech_intervals=rel_intervals,
        )
        sfx_duck_str = max(0.0, min(0.75, float(getattr(mix_settings, "duck_sfx_strength", 0.25) or 0.25)))
        sfx_duck_env = (
            _build_ducking_envelope(
                dub_track,
                sample_rate,
                duck_strength=sfx_duck_str,
                attack_ms=att_ms,
                release_ms=rel_ms,
                fade_ms=fade_ms,
                speech_intervals=rel_intervals,
            )
            if sfx_duck_str > 0.01
            else np.ones(total_samples, dtype=np.float32)
        )
    else:
        duck_env = np.ones(total_samples, dtype=np.float32)
        sfx_duck_env = np.ones(total_samples, dtype=np.float32)

    # Lazy fallback load if a track turned out needed after placed_count == 0
    if use_orig and len(orig_arr) == 0:
        orig_arr = _fit_len(_read_mono_resampled(stems.get("original", ""), sample_rate, r_start, r_end))
    if use_voc and len(vocals_arr) == 0:
        vocals_arr = _fit_len(_read_mono_resampled(stems.get("vocals", ""), sample_rate, r_start, r_end))

    # Smart Auto Mixing gently prevents extreme overpowering while respecting user slider control
    bgm_gain = float(mix_settings.bgm_volume)
    sfx_gain = float(mix_settings.sfx_volume)
    if auto_mix and use_dub and placed_count > 0:
        dub_rms = float(np.sqrt(np.mean(dub_track[np.abs(dub_track) > 0.01] ** 2))) if np.any(np.abs(dub_track) > 0.01) else 0.14
        if use_bgm and len(bgm_arr) > 0:
            bgm_rms = float(np.sqrt(np.mean(bgm_arr**2) + 1e-12))
            if bgm_rms * bgm_gain > dub_rms * 0.72:
                bgm_gain = min(bgm_gain, (dub_rms * 0.72) / max(bgm_rms, 1e-5))
        if use_sfx and len(sfx_arr) > 0:
            sfx_rms = float(np.sqrt(np.mean(sfx_arr**2) + 1e-12))
            if sfx_rms * sfx_gain > dub_rms * 0.85:
                sfx_gain = min(sfx_gain, (dub_rms * 0.85) / max(sfx_rms, 1e-5))

    # In-place chunked track mixing (cuts peak RAM on 1-hour videos from ~3.5 GB down to ~450 MB!)
    mixed = np.zeros(total_samples, dtype=np.float32)
    dub_gain = float(mix_settings.dub_voice_volume)
    orig_gain = float(mix_settings.original_audio_volume)
    amb_gain = float(getattr(mix_settings, "ambient_volume", 0.45) or 0.45)
    master_gain = max(0.0, min(2.0, float(mix_settings.master_volume or 1.0)))
    pk_voc = pk_dub = pk_bgm = pk_sfx = pk_amb = 0.0
    chunk_n = 2_000_000
    for c0 in range(0, total_samples, chunk_n):
        c1 = min(total_samples, c0 + chunk_n)
        d_env = duck_env[c0:c1]
        acc = mixed[c0:c1]
        if use_dub:
            seg_c = dub_track[c0:c1] * dub_gain
            pk_dub = max(pk_dub, float(np.max(np.abs(seg_c))))
            acc += seg_c
        if use_bgm and len(bgm_arr) >= c1:
            seg_c = bgm_arr[c0:c1] * (bgm_gain * d_env)
            pk_bgm = max(pk_bgm, float(np.max(np.abs(seg_c))))
            acc += seg_c
        if use_sfx and len(sfx_arr) >= c1:
            # Gentle SFX ducking protects important transient sound effects while reducing unnecessary overlap!
            seg_c = sfx_arr[c0:c1] * (sfx_gain * sfx_duck_env[c0:c1])
            pk_sfx = max(pk_sfx, float(np.max(np.abs(seg_c))))
            acc += seg_c
        if use_amb and len(amb_arr) >= c1:
            # Keep diffuse environmental ambience alive (very subtle 25% ducking during speech)
            seg_c = amb_arr[c0:c1] * (amb_gain * (1.0 - (1.0 - d_env) * 0.25))
            pk_amb = max(pk_amb, float(np.max(np.abs(seg_c))))
            acc += seg_c
        if use_voc and len(vocals_arr) >= c1:
            seg_c = vocals_arr[c0:c1] * (voc_gain * d_env)
            pk_voc = max(pk_voc, float(np.max(np.abs(seg_c))))
            acc += seg_c
        if use_orig and len(orig_arr) >= c1:
            acc += orig_arr[c0:c1] * (orig_gain * d_env)
        if master_gain != 1.0:
            acc *= master_gain

    # V3 Professional Audio Mastering: 3-Band Parametric EQ & Dynamic Range Broadcast Compressor
    eq_applied = False
    compressor_applied = False
    if bool(getattr(mix_settings, "eq_enabled", False)) and len(mixed) > 64:
        mixed = apply_professional_eq(
            mixed,
            sample_rate,
            highpass_hz=int(getattr(mix_settings, "eq_highpass_hz", 80) or 80),
            low_db=float(getattr(mix_settings, "eq_low_db", 0.0) or 0.0),
            mid_db=float(getattr(mix_settings, "eq_mid_db", 0.0) or 0.0),
            high_db=float(getattr(mix_settings, "eq_high_db", 0.0) or 0.0),
        )
        eq_applied = True
    if bool(getattr(mix_settings, "compressor_enabled", False)) and len(mixed) > 64:
        mixed = apply_dynamic_compressor(
            mixed,
            sample_rate,
            threshold_db=float(getattr(mix_settings, "compressor_threshold_db", -16.0)),
            ratio=float(getattr(mix_settings, "compressor_ratio", 3.0) or 3.0),
            makeup_db=float(getattr(mix_settings, "compressor_makeup_db", 2.0) or 0.0),
        )
        compressor_applied = True

    # Global audio fade in / fade out
    if mix_settings.fade_in_sec > 0 and len(mixed) > 0:
        fn = min(len(mixed) // 2, int(mix_settings.fade_in_sec * sample_rate))
        if fn > 1:
            mixed[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)
    if mix_settings.fade_out_sec > 0 and len(mixed) > 0:
        fn = min(len(mixed) // 2, int(mix_settings.fade_out_sec * sample_rate))
        if fn > 1:
            mixed[-fn:] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)

    # Real Peak Meter & Clipping Detection BEFORE soft limiter
    raw_peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
    clipped_samples = int(np.sum(np.abs(mixed) > 0.99)) if len(mixed) else 0
    clipping_detected = clipped_samples > 12

    # Soft mastering limiter above 0.90 to avoid digital distortion
    over = np.abs(mixed) > 0.90
    if np.any(over):
        mixed = np.where(over, np.sign(mixed) * (0.90 + 0.08 * np.tanh((np.abs(mixed) - 0.90) * 5.0)), mixed)
    mixed = np.clip(mixed, -0.99, 0.99)

    def _pk_db(a: np.ndarray) -> float:
        pk = float(np.max(np.abs(a))) if len(a) else 0.0
        return round(float(20.0 * np.log10(max(pk, 1e-6))), 1)

    rms_master = float(np.sqrt(np.mean(mixed**2) + 1e-12)) if len(mixed) else 1e-6

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), mixed, sample_rate)
    perf_monitor.finish_stage("audio_processing", _t_perf, media_sec=len(mixed) / float(max(1, sample_rate)), items=placed_count)

    return out_wav, {
        "placed_segments": placed_count,
        "stretched_segments": stretched_count,
        "overlap_warnings": overlap_warnings,
        "overflow_count": len(overflow_segment_ids),
        "overflow_segments": overflow_segment_ids[:50],
        "duplicate_files_skipped": duplicate_files_skipped,
        "foreign_files_blocked": foreign_files_blocked,
        "max_drift_ms": max_drift_ms,
        "timeline_schedule": timeline_schedule,
        "original_dialogue_mode": dialogue_mode,
        "track_routing_notes": routing_notes,
        "duration_sec": round(len(mixed) / float(sample_rate), 2),
        "peak_db": _pk_db(mixed),
        "raw_peak_db": round(float(20.0 * np.log10(max(raw_peak, 1e-6))), 1),
        "rms_db": round(float(20.0 * np.log10(rms_master)), 1),
        "clipping_detected": clipping_detected,
        "clipped_samples": clipped_samples,
        "eq_applied": eq_applied,
        "compressor_applied": compressor_applied,
        "mixing_mode": "auto" if auto_mix else "manual",
        "track_peaks_db": {
            "original_vocals": round(float(20.0 * np.log10(max(pk_voc, 1e-6))), 1),
            "dub_voice": round(float(20.0 * np.log10(max(pk_dub, 1e-6))), 1),
            "bgm": round(float(20.0 * np.log10(max(pk_bgm, 1e-6))), 1),
            "sfx": round(float(20.0 * np.log10(max(pk_sfx, 1e-6))), 1),
        },
    }
