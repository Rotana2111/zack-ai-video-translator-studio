"""
Broadcast-Grade Voice Synchronization & 5-Track Studio Audio Mixer.
- Borrows natural surrounding silence before speeding up speech so voices never sound rushed
- Uses formant-preserving librubberband (quality vocal mode) bounded gently (0.90x-1.22x default)
- Normalizes speech RMS loudness consistently across all speakers & segments
- Smooth automatic background ducking (ducks BGM/Original voice gently during dubbed speech)
- Supports independent ON/OFF + volume for Original Audio, Original Voice, BGM, Source FX (SFX), and Translated Voice
"""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfiltfilt

from studio.logging_utils import get_logger
from studio.media_engine import has_rubberband_filter, run_ffmpeg_simple
from studio.models import AudioMixSettings, Segment

log = get_logger("sync")

_USE_RUBBERBAND: bool | None = None


def _rubberband_available() -> bool:
    global _USE_RUBBERBAND
    if _USE_RUBBERBAND is None:
        _USE_RUBBERBAND = has_rubberband_filter()
    return _USE_RUBBERBAND


def trim_clip_edges(y: np.ndarray, sr: int, threshold_db: float = -36.0, pad_ms: int = 45) -> np.ndarray:
    """Trim dead air from generated speech while keeping natural breath onset/release."""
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

    # Gentle 75Hz high-pass to remove sub-bass rumble
    try:
        sos = butter(2, 75.0 / (sr * 0.5), btype="highpass", output="sos")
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

    # Soft ceiling compression above 0.85 for smooth natural dynamics
    over = np.abs(out) > 0.85
    if np.any(over):
        out = np.where(over, np.sign(out) * (0.85 + 0.11 * np.tanh((np.abs(out) - 0.85) * 4.0)), out)
    return np.clip(out, -0.96, 0.96).astype(np.float32)


def time_stretch_audio(y: np.ndarray, sr: int, speed_factor: float) -> np.ndarray:
    """
    Stretch or compress speech duration naturally with formant preservation so voices
    never sound chipmunked, metallic, or robotic.
    """
    if abs(speed_factor - 1.0) <= 0.025 or len(y) < int(sr * 0.15):
        return y

    speed = max(0.80, min(1.38, float(speed_factor)))

    with tempfile.TemporaryDirectory(prefix="sync_stretch_") as tmpd:
        in_wav = Path(tmpd) / "in.wav"
        out_wav = Path(tmpd) / "out.wav"
        sf.write(str(in_wav), y.astype(np.float32), sr)

        if _rubberband_available():
            af = (
                f"rubberband=tempo={speed:.4f}:pitch=1.0:"
                "formant=preserved:transients=crisp:pitchq=quality:smoothing=on"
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


def _build_ducking_envelope(dub_track: np.ndarray, sr: int, duck_strength: float = 0.45) -> np.ndarray:
    """
    Build a smooth gain envelope (1.0 when silent, down to 1 - duck_strength during dubbed speech)
    using 180ms attack/release smoothing so BGM/Original vocals breathe naturally around dialogue.
    """
    strength = max(0.0, min(0.80, float(duck_strength)))
    if strength <= 0.01 or len(dub_track) == 0:
        return np.ones(len(dub_track), dtype=np.float32)

    # Frame-level RMS activity at 20ms hop for fast smooth envelope computation
    hop = max(1, int(sr * 0.02))
    n_frames = max(1, (len(dub_track) + hop - 1) // hop)
    padded = np.pad(dub_track, (0, n_frames * hop - len(dub_track)))
    frames = padded.reshape(n_frames, hop)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    active = (frame_rms > 0.012).astype(np.float32)

    # Smooth over ~240ms window (12 frames) with raised-cosine kernel
    win = 13
    kernel = np.hanning(win + 2)[1:-1].astype(np.float32)
    kernel /= float(np.sum(kernel))
    smooth_active = np.convolve(active, kernel, mode="same")
    smooth_active = np.clip(smooth_active * 1.25, 0.0, 1.0)

    gain_frames = 1.0 - (smooth_active * strength)
    # Upsample frame envelope linearly back to sample rate
    x_frames = np.linspace(0, len(dub_track) - 1, n_frames)
    x_samples = np.arange(len(dub_track))
    return np.interp(x_samples, x_frames, gain_frames).astype(np.float32)


def build_synchronized_mix(
    segments: list[Segment],
    stems: dict[str, str],
    mix_settings: AudioMixSettings,
    out_wav: Path,
    sample_rate: int = 24000,
    clip_start_sec: float | None = None,
    clip_end_sec: float | None = None,
    target_duration_sec: float = 0.0,
) -> tuple[Path, dict[str, float | int]]:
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

    orig_arr = _read_mono_resampled(stems.get("original", ""), sample_rate, r_start, r_end)
    vocals_arr = _read_mono_resampled(stems.get("vocals", ""), sample_rate, r_start, r_end)
    bgm_arr = _read_mono_resampled(stems.get("bgm", ""), sample_rate, r_start, r_end)
    sfx_arr = _read_mono_resampled(stems.get("sfx", ""), sample_rate, r_start, r_end)

    min_target_samples = int(round(max(0.5, win_end - win_start) * sample_rate))
    total_samples = max(min_target_samples, len(orig_arr), len(vocals_arr), len(bgm_arr), len(sfx_arr), sample_rate)

    def _fit_len(arr: np.ndarray) -> np.ndarray:
        if len(arr) == total_samples:
            return arr
        if len(arr) > total_samples:
            return arr[:total_samples]
        return np.pad(arr, (0, total_samples - len(arr)))

    orig_arr = _fit_len(orig_arr)
    vocals_arr = _fit_len(vocals_arr)
    bgm_arr = _fit_len(bgm_arr)
    sfx_arr = _fit_len(sfx_arr)

    dub_track = np.zeros(total_samples, dtype=np.float32)
    global_off = mix_settings.global_offset_ms / 1000.0
    max_spd = max(1.05, min(1.38, float(mix_settings.max_speed_factor)))
    min_spd = max(0.80, min(0.98, float(mix_settings.min_speed_factor)))

    sorted_segs = sorted(segments, key=lambda s: (s.start, s.id))
    placed_count = 0
    stretched_count = 0
    overlap_warnings = 0
    last_dub_end_sample = 0

    # Step A: Compute each segment's natural window (skip out-of-window segments in preview mode!)
    prep_jobs: list[tuple[int, Segment, float, float, float, float]] = []
    for i, seg in enumerate(sorted_segs):
        if not seg.voice_audio_path or not os.path.exists(seg.voice_audio_path):
            continue
        seg_start = max(0.0, seg.start + global_off + (seg.timing_offset_ms / 1000.0))
        seg_end = max(seg_start + 0.25, seg.end + global_off + (seg.timing_offset_ms / 1000.0))
        if is_windowed and (seg_end < win_start - 0.5 or seg_start > win_end + 0.5):
            continue
        orig_slot = seg_end - seg_start

        prev_end = max(0.0, sorted_segs[i - 1].end + global_off) if i > 0 else 0.0
        lead_slack = min(0.10, max(0.0, seg_start - prev_end - 0.05))

        if i + 1 < len(sorted_segs):
            nxt = sorted_segs[i + 1]
            nxt_start = max(0.0, nxt.start + global_off + (nxt.timing_offset_ms / 1000.0))
            available_window = max(orig_slot, nxt_start - seg_start - 0.08)
        else:
            available_window = orig_slot + 1.5

        prep_jobs.append((i, seg, seg_start, orig_slot, available_window, lead_slack))

    def _prepare_clip(job: tuple[int, Segment, float, float, float, float]) -> tuple[int, float, np.ndarray, bool]:
        idx_i, seg, seg_start, orig_slot, available_window, lead_slack = job
        y_clip = _read_mono_resampled(seg.voice_audio_path, sample_rate)
        if len(y_clip) == 0:
            return idx_i, seg_start, y_clip, False

        if mix_settings.preserve_silence:
            y_clip = trim_clip_edges(y_clip, sample_rate)

        y_clip = polish_vocal_clip(y_clip, sample_rate, normalize_loudness=mix_settings.normalize_dub_loudness)
        clip_dur = len(y_clip) / float(sample_rate)

        # Smart script-fit: borrow up to 100ms lead-in slack if slightly long before touching tempo!
        effective_start = seg_start
        effective_window = available_window
        if clip_dur > available_window and lead_slack > 0.03:
            shift = min(lead_slack, clip_dur - available_window)
            effective_start = max(0.0, seg_start - shift)
            effective_window = available_window + shift

        speed = 1.0
        if seg.speed_override is not None and abs(seg.speed_override - 1.0) > 0.01:
            speed = float(seg.speed_override)
        elif mix_settings.sync_mode == "auto":
            if clip_dur > effective_window and effective_window > 0.25:
                # Only speed up as much as strictly needed, gently clamped to max_spd (1.22x default)
                speed = min(max_spd, clip_dur / effective_window)
            elif clip_dur > orig_slot * 1.25 and effective_window > orig_slot * 1.35:
                # Slight gentle pacing (max 1.12x) if clip overflows well into a long quiet scene
                target = orig_slot + (effective_window - orig_slot) * 0.55
                if clip_dur > target:
                    speed = min(min(1.12, max_spd), clip_dur / max(0.35, target))
            elif clip_dur < orig_slot * 0.45 and orig_slot > 2.4:
                # Gently relax very brief lines so they don't feel clipped
                speed = max(min_spd, clip_dur / (orig_slot * 0.60))

        was_stretched = False
        if abs(speed - 1.0) > 0.03:
            y_clip = time_stretch_audio(y_clip, sample_rate, speed)
            was_stretched = True

        y_clip = _apply_short_edge_fades(y_clip, sample_rate, fade_ms=14)
        return idx_i, effective_start, y_clip, was_stretched

    prepared_clips: list[tuple[int, float, np.ndarray, bool]] = []
    if prep_jobs:
        with ThreadPoolExecutor(max_workers=min(6, len(prep_jobs))) as pool:
            prepared_clips = list(pool.map(_prepare_clip, prep_jobs))
        prepared_clips.sort(key=lambda x: x[0])

    # Step B: Place clips chronologically on the master dub track (shifted by -win_start when windowed)
    for _, seg_start, y_clip, was_stretched in prepared_clips:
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
        if start_sample < last_dub_end_sample:
            gap_samples = int(0.05 * sample_rate)
            shifted = last_dub_end_sample + gap_samples
            if shifted - start_sample < int(0.55 * sample_rate):
                start_sample = shifted
            else:
                overlap_warnings += 1

        end_sample = min(total_samples, start_sample + len(y_clip))
        if start_sample < total_samples and end_sample > start_sample:
            dub_track[start_sample:end_sample] += y_clip[: end_sample - start_sample]
            last_dub_end_sample = max(last_dub_end_sample, end_sample)
            placed_count += 1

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

    # Smart Auto Mixing vs Manual Mixing + Mute / Solo Controls
    solo = (mix_settings.solo_track or "").strip()

    def _track_active(name: str, enabled: bool, muted: bool, vol: float) -> bool:
        if solo:
            return solo == name and vol > 0
        return enabled and (not muted) and vol > 0

    use_orig = _track_active("original", mix_settings.original_audio_enabled, False, mix_settings.original_audio_volume)
    use_voc = _track_active("original_vocals", mix_settings.original_vocals_enabled, mix_settings.original_vocals_muted, mix_settings.original_vocals_volume)
    use_bgm = _track_active("bgm", mix_settings.bgm_enabled, mix_settings.bgm_muted, mix_settings.bgm_volume)
    use_sfx = _track_active("sfx", mix_settings.sfx_enabled, mix_settings.sfx_muted, mix_settings.sfx_volume)
    use_dub = _track_active("dub_voice", mix_settings.dub_voice_enabled, mix_settings.dub_voice_muted, mix_settings.dub_voice_volume)

    # Smooth background ducking while translated voice speaks (always active in Auto Smart Mixing!)
    auto_mix = (mix_settings.mixing_mode or "auto") == "auto"
    if (mix_settings.auto_duck_background or auto_mix) and use_dub and placed_count > 0:
        duck_env = _build_ducking_envelope(dub_track, sample_rate, mix_settings.duck_strength)
    else:
        duck_env = np.ones(total_samples, dtype=np.float32)

    # Smart Auto Mixing gently prevents extreme overpowering while respecting user slider control
    bgm_gain = float(mix_settings.bgm_volume)
    sfx_gain = float(mix_settings.sfx_volume)
    if auto_mix and use_dub and placed_count > 0:
        dub_rms = float(np.sqrt(np.mean(dub_track[np.abs(dub_track) > 0.01] ** 2))) if np.any(np.abs(dub_track) > 0.01) else 0.14
        if use_bgm:
            bgm_rms = float(np.sqrt(np.mean(bgm_arr**2) + 1e-12))
            if bgm_rms * bgm_gain > dub_rms * 0.78:
                bgm_gain = min(bgm_gain, (dub_rms * 0.78) / max(bgm_rms, 1e-5))
        if use_sfx:
            sfx_rms = float(np.sqrt(np.mean(sfx_arr**2) + 1e-12))
            if sfx_rms * sfx_gain > dub_rms * 0.90:
                sfx_gain = min(sfx_gain, (dub_rms * 0.90) / max(sfx_rms, 1e-5))

    t_voc = (vocals_arr * float(mix_settings.original_vocals_volume) * duck_env) if use_voc else np.zeros(total_samples, dtype=np.float32)
    t_bgm = (bgm_arr * bgm_gain * duck_env) if use_bgm else np.zeros(total_samples, dtype=np.float32)
    sfx_env = 1.0 - (1.0 - duck_env) * 0.35
    t_sfx = (sfx_arr * sfx_gain * sfx_env) if use_sfx else np.zeros(total_samples, dtype=np.float32)
    t_dub = (dub_track * float(mix_settings.dub_voice_volume)) if use_dub else np.zeros(total_samples, dtype=np.float32)
    t_raw = (orig_arr * float(mix_settings.original_audio_volume) * duck_env) if use_orig else np.zeros(total_samples, dtype=np.float32)

    mixed = (t_raw + t_voc + t_bgm + t_sfx + t_dub) * max(0.0, min(2.0, float(mix_settings.master_volume or 1.0)))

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

    return out_wav, {
        "placed_segments": placed_count,
        "stretched_segments": stretched_count,
        "overlap_warnings": overlap_warnings,
        "duration_sec": round(len(mixed) / float(sample_rate), 2),
        "peak_db": _pk_db(mixed),
        "raw_peak_db": round(float(20.0 * np.log10(max(raw_peak, 1e-6))), 1),
        "rms_db": round(float(20.0 * np.log10(rms_master)), 1),
        "clipping_detected": clipping_detected,
        "clipped_samples": clipped_samples,
        "mixing_mode": "auto" if auto_mix else "manual",
        "track_peaks_db": {
            "original_vocals": _pk_db(t_voc),
            "dub_voice": _pk_db(t_dub),
            "bgm": _pk_db(t_bgm),
            "sfx": _pk_db(t_sfx),
        },
    }
