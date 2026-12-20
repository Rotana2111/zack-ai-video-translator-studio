"""
Auto-Fit Long Khmer Speech Duration Engine.

Automatically fits long Khmer (and multilingual) generated speech into the actual
available dialogue timing window WITHOUT cutting words, clipping Khmer syllables,
overlapping speakers, or producing robotic/chipmunk voices.

Adjustment order (strictly progressive, stops as soon as speech fits naturally):
  1. Remove unnecessary dead air at beginning & end (Khmer-safe -46 dB / 65 ms breath pad)
  2. Optimize ONLY unnatural internal pauses between phrases (>= 240 ms -> ~110 ms with 12 ms crossfade)
  3. Apply gentle natural native TTS speaking-rate adjustment within preset speed cap
  4. Regenerate with slightly faster native speaking rate when supported (Primary Edge-TTS)
  5. Apply formant-preserving high-quality librubberband time-stretching as final adjustment

Configurable speed limits (combined native rate * stretch NEVER exceeds preset cap):
  - natural:  1.05x
  - balanced: 1.10x
  - maximum:  1.15x (default)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
import soxr

from studio.assignment_manager import resolve_and_validate_segment
from studio.cache_manager import compute_text_hash
from studio.logging_utils import get_logger
from studio.models import AppSettings, Project, Segment, SpeakerProfile, VoiceTemplate
from studio.sync_engine import _apply_short_edge_fades, polish_vocal_clip, time_stretch_audio

log = get_logger("autofit")

AUTOFIT_PRESETS: dict[str, dict[str, Any]] = {
    "natural": {"label": "Natural (Max 1.05x)", "max_speed": 1.05, "max_native_rate_pct": 5},
    "balanced": {"label": "Balanced (Max 1.10x)", "max_speed": 1.10, "max_native_rate_pct": 9},
    "maximum": {"label": "Maximum (Max 1.15x)", "max_speed": 1.15, "max_native_rate_pct": 12},
}


def get_autofit_preset_config(preset: str | None) -> dict[str, Any]:
    key = (preset or "maximum").strip().lower()
    return AUTOFIT_PRESETS.get(key, AUTOFIT_PRESETS["maximum"])


# ---------------------------------------------------------------------------
# 1. Exact Dialogue Timing Window Detection (Never assumes video.duration!)
# ---------------------------------------------------------------------------
def compute_segment_timing_windows(
    segments: list[Segment],
    video_duration: float = 0.0,
    safety_margin_ms: int = 80,
    allow_gap_extension: bool = True,
    global_offset_ms: int = 0,
) -> dict[int, dict[str, float | bool]]:
    """
    Calculate exact per-segment timing windows using real dialogue boundaries:
      available_duration = next_dialogue_start - current_dialogue_start - safety_margin
    Never assumes the entire remaining video duration is available speech time.
    """
    ordered = sorted(segments or [], key=lambda s: (s.start, s.id))
    margin_sec = max(0.02, min(0.50, float(safety_margin_ms) / 1000.0))
    g_off = float(global_offset_ms) / 1000.0
    vid_dur = max(float(video_duration or 0.0), max((s.end for s in ordered), default=0.0))

    windows: dict[int, dict[str, float | bool]] = {}
    for i, seg in enumerate(ordered):
        cur_start = max(0.0, seg.start + g_off + (seg.timing_offset_ms / 1000.0))
        cur_end = max(cur_start + 0.15, seg.end + g_off + (seg.timing_offset_ms / 1000.0))
        orig_dur = round(cur_end - cur_start, 3)

        if i + 1 < len(ordered):
            nxt = ordered[i + 1]
            nxt_start = max(cur_start + 0.15, nxt.start + g_off + (nxt.timing_offset_ms / 1000.0))
            raw_gap_to_next = nxt_start - cur_end
            # Actual available audio window respecting next speaker's start time & safety margin
            if allow_gap_extension and raw_gap_to_next > margin_sec:
                # Cap borrowed silent tail to <= 2.2s so dialogue stays anchored to its scene
                usable_gap = min(2.2, raw_gap_to_next - margin_sec)
                avail_dur = round(max(0.25, orig_dur + usable_gap), 3)
            else:
                # Respect next_start strictly so different speakers never overlap
                avail_dur = round(max(0.25, min(orig_dur, max(0.25, nxt_start - cur_start - margin_sec))), 3)
            has_next = True
            next_start_out = round(nxt_start, 3)
        else:
            # Final segment: NEVER assume full remaining video duration! Allow at most +1.5s natural tail
            max_tail = min(1.5, max(0.0, vid_dur - cur_end)) if vid_dur > cur_end else 0.8
            avail_dur = round(orig_dur + (max_tail if allow_gap_extension else 0.0), 3)
            has_next = False
            next_start_out = round(min(vid_dur, cur_end + max_tail) if vid_dur > 0 else cur_end + max_tail, 3)

        # Also measure safe lead-in silence before current segment (never encroaching on previous segment)
        if i > 0:
            prev_end = max(0.0, ordered[i - 1].end + g_off + (ordered[i - 1].timing_offset_ms / 1000.0))
            safe_lead_in = round(min(0.10, max(0.0, cur_start - prev_end - margin_sec)), 3)
        else:
            safe_lead_in = round(min(0.10, cur_start), 3)

        windows[seg.id] = {
            "start": round(cur_start, 3),
            "end": round(cur_end, 3),
            "orig_duration": orig_dur,
            "next_start": next_start_out,
            "has_next": has_next,
            "safety_margin_sec": round(margin_sec, 3),
            "safe_lead_in_sec": safe_lead_in,
            "available_duration": avail_dur,
            "silent_gap_after_sec": round(max(0.0, next_start_out - cur_end), 3),
        }
    return windows


# ---------------------------------------------------------------------------
# 2. Khmer-Safe Audio Trim & Phrase-Level Internal Pause Optimization
# ---------------------------------------------------------------------------
def khmer_safe_trim_edges(y: np.ndarray, sr: int, threshold_db: float = -46.0, pad_ms: int = 65) -> tuple[np.ndarray, float]:
    """
    Remove unnecessary dead air at start/end while preserving soft Khmer vowels,
    aspirated consonants, and final syllable releases (-46 dB + 65 ms breath pad).
    Returns (trimmed_audio, seconds_saved).
    """
    if len(y) < int(sr * 0.15):
        return y, 0.0
    peak = float(np.max(np.abs(y)))
    if peak < 1e-5:
        return y, 0.0
    amp_thresh = peak * (10.0 ** (threshold_db / 20.0))
    active = np.where(np.abs(y) > amp_thresh)[0]
    if len(active) == 0:
        return y, 0.0
    pad = int(sr * pad_ms / 1000.0)
    s_idx = max(0, int(active[0]) - pad)
    e_idx = min(len(y), int(active[-1]) + pad)
    trimmed = y[s_idx:e_idx]
    saved = max(0.0, (len(y) - len(trimmed)) / float(sr))
    return trimmed.astype(np.float32), round(saved, 3)


def optimize_khmer_phrase_pauses(
    y: np.ndarray,
    sr: int,
    target_duration_sec: float,
    min_pause_ms: int = 230,
    keep_pause_ms: int = 105,
    silence_db: float = -42.0,
) -> tuple[np.ndarray, float]:
    """
    Optimize ONLY genuine unnatural pauses between spoken phrases (>= 230 ms below -42 dB RMS)
    down to a natural ~105 ms breath using smooth 12 ms equal-power crossfades.
    NEVER cuts active speech, Khmer syllables, or consonants!
    Returns (optimized_audio, seconds_saved).
    """
    cur_dur = len(y) / float(max(1, sr))
    if cur_dur <= target_duration_sec or len(y) < int(sr * 0.6):
        return y, 0.0

    peak = float(np.max(np.abs(y)))
    if peak < 1e-5:
        return y, 0.0

    hop = max(1, int(sr * 0.01))  # 10 ms frame resolution
    n_fr = len(y) // hop
    if n_fr < 40:
        return y, 0.0

    frames = y[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    thresh = peak * (10.0 ** (silence_db / 20.0))
    is_silent = rms < thresh

    min_pause_fr = max(12, int(round(min_pause_ms / 10.0)))
    keep_pause_fr = max(6, int(round(keep_pause_ms / 10.0)))

    # Identify strictly internal silent spans (leave speech onset/offset untouched)
    silent_runs: list[tuple[int, int]] = []
    i = 0
    while i < n_fr:
        if is_silent[i]:
            j = i
            while j < n_fr and is_silent[j]:
                j += 1
            if i > 4 and j < n_fr - 4 and (j - i) >= min_pause_fr:
                silent_runs.append((i, j))
            i = j
        else:
            i += 1

    if not silent_runs:
        return y, 0.0

    need_to_save = max(0.0, cur_dur - target_duration_sec)
    total_reducible = sum(((j - i) - keep_pause_fr) * 0.01 for i, j in silent_runs)
    if total_reducible <= 0.02:
        return y, 0.0

    # Only trim as much pause as needed (proportional compression if pauses are ample)
    trim_ratio = min(1.0, need_to_save / max(total_reducible, 1e-5))
    xfade_n = max(8, int(sr * 0.012))  # 12 ms smooth crossfade

    pieces: list[np.ndarray] = []
    cursor = 0
    for s_fr, e_fr in silent_runs:
        run_len = e_fr - s_fr
        remove_fr = int(round((run_len - keep_pause_fr) * trim_ratio))
        if remove_fr < 4:
            continue
        keep_each = max(3, (run_len - remove_fr) // 2)
        cut_start = min(len(y), (s_fr + keep_each) * hop)
        cut_end = min(len(y), (e_fr - keep_each) * hop)
        if cut_end <= cut_start + xfade_n * 2:
            continue
        pieces.append(y[cursor:cut_start])
        cursor = cut_end

    if not pieces:
        return y, 0.0
    pieces.append(y[cursor:])

    # Stitch pieces with 12 ms raised-cosine crossfade so phrase transitions sound 100% seamless
    out = pieces[0].astype(np.float32)
    for nxt in pieces[1:]:
        nxt_f = nxt.astype(np.float32)
        f = min(xfade_n, len(out) // 4, len(nxt_f) // 4)
        if f > 6:
            t = np.linspace(0.0, np.pi * 0.5, f, dtype=np.float32)
            blend = out[-f:] * np.cos(t) + nxt_f[:f] * np.sin(t)
            out = np.concatenate([out[:-f], blend, nxt_f[f:]])
        else:
            out = np.concatenate([out, nxt_f])

    saved = max(0.0, (len(y) - len(out)) / float(sr))
    return out.astype(np.float32), round(saved, 3)


def _read_mono_f32(path: str | Path, target_sr: int) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target_sr and len(y) > 0:
        y = soxr.resample(y, sr, target_sr, quality="HQ").astype(np.float32)
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Real-Time Auto-Fit Analysis & Status Evaluation (Without Modifying Audio)
# ---------------------------------------------------------------------------
def analyze_project_autofit_status(project: Project) -> dict[str, Any]:
    """
    Compute live duration, available window, speed, overflow, and status for EVERY segment.
    Statuses: MATCHED | AUTO-FITTED | OVERFLOW | NEEDS REVIEW
    """
    mix = project.audio_mix
    windows = compute_segment_timing_windows(
        project.segments,
        video_duration=project.video.duration,
        safety_margin_ms=mix.autofit_safety_margin_ms,
        allow_gap_extension=mix.autofit_allow_gap_extension,
        global_offset_ms=mix.global_offset_ms,
    )

    counts = {"MATCHED": 0, "AUTO-FITTED": 0, "OVERFLOW": 0, "NEEDS REVIEW": 0}
    rows: list[dict[str, Any]] = []

    for seg in sorted(project.segments or [], key=lambda s: (s.start, s.id)):
        win = windows.get(seg.id, {})
        orig_dur = float(win.get("orig_duration", max(0.2, seg.end - seg.start)))
        avail_dur = float(win.get("available_duration", orig_dur))
        seg.autofit_available_sec = avail_dur

        cur_text = (seg.translated_text or seg.original_text or "").strip()
        cur_hash = compute_text_hash(cur_text) if cur_text else ""

        raw_exists = bool(seg.voice_audio_path and os.path.exists(seg.voice_audio_path))
        af_exists = bool(seg.autofit_audio_path and os.path.exists(seg.autofit_audio_path))

        raw_dur = float(seg.voice_duration or 0.0)
        if raw_exists and raw_dur <= 0.0:
            try:
                raw_dur = round(float(sf.info(str(seg.voice_audio_path)).duration), 3)
                seg.voice_duration = raw_dur
            except Exception:
                pass

        eff_dur = raw_dur
        if af_exists:
            if seg.autofit_adjusted_duration and seg.autofit_adjusted_duration > 0:
                eff_dur = float(seg.autofit_adjusted_duration)
            else:
                try:
                    eff_dur = round(float(sf.info(str(seg.autofit_audio_path)).duration), 3)
                    seg.autofit_adjusted_duration = eff_dur
                except Exception:
                    eff_dur = raw_dur

        # Detect text-audio desync (user edited translated text after generating/fitting audio!)
        text_stale = bool(cur_hash and seg.autofit_text_hash and seg.autofit_text_hash != cur_hash)
        if not text_stale and cur_hash and seg.source_text_hash and seg.voice_audio_path:
            # Note: voice_engine stamps source_text_hash of synthesized text when voicing
            if seg.translated_text.strip() and seg.source_text_hash != cur_hash and not seg.autofit_text_hash:
                # Only treat as stale if user manually edited translation AFTER voicing
                if seg.user_edited_trans and seg.status == "edited":
                    text_stale = True

        overflow_sec = round(max(0.0, eff_dur - avail_dur), 3) if eff_dur > 0 else 0.0
        if not raw_exists or seg.status == "error" or text_stale:
            status = "NEEDS REVIEW"
        elif overflow_sec > 0.05:
            status = "OVERFLOW"
        elif af_exists and (seg.autofit_applied_speed > 1.005 or len(seg.autofit_steps_applied) > 0):
            status = "AUTO-FITTED"
        else:
            status = "MATCHED"

        seg.autofit_status = status
        seg.autofit_overflow_sec = overflow_sec
        seg.sync_overflow = status == "OVERFLOW"
        counts[status] = counts.get(status, 0) + 1

        rows.append(
            {
                "segment_id": seg.id,
                "speaker_id": seg.speaker_id,
                "start": win.get("start", seg.start),
                "end": win.get("end", seg.end),
                "orig_duration": orig_dur,
                "available_duration": avail_dur,
                "raw_voice_duration": round(raw_dur, 3),
                "adjusted_duration": round(eff_dur, 3),
                "applied_speed": round(float(seg.autofit_applied_speed or 1.0), 3),
                "overflow_sec": overflow_sec,
                "status": status,
                "steps_applied": list(seg.autofit_steps_applied or []),
                "text_stale": text_stale,
                "has_adjusted_audio": af_exists,
                "text": cur_text[:95],
            }
        )

    preset_cfg = get_autofit_preset_config(mix.autofit_preset)
    return {
        "preset": mix.autofit_preset,
        "max_speed": preset_cfg["max_speed"],
        "safety_margin_ms": mix.autofit_safety_margin_ms,
        "allow_gap_extension": mix.autofit_allow_gap_extension,
        "allow_tts_regen": mix.autofit_allow_tts_regen,
        "counts": counts,
        "total_segments": len(rows),
        "segments": rows,
    }


# ---------------------------------------------------------------------------
# 4. Full 5-Stage Auto-Fit Processor (Single Segment, Selected, or All)
# ---------------------------------------------------------------------------
def autofit_project_segments(
    project: Project,
    settings: AppSettings,
    templates_map: dict[str, VoiceTemplate] | None = None,
    preset: str | None = None,
    segment_ids: list[int] | None = None,
    safety_margin_ms: int | None = None,
    allow_gap_extension: bool | None = None,
    allow_tts_regen: bool | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """
    Execute the 5-stage Khmer-safe Auto-Fit Speech Duration Engine across all or selected segments.
    Saves adjusted WAVs inside `<project_dir>/voices/autofit_seg_{id}_{hash}.wav` while keeping
    original raw TTS WAVs untouched so Reset Original Speed works instantaneously!
    """
    from studio.voice_engine import _edge_tts_save, _prepare_tts_text, _resolve_script_safe_edge_voice, _run_async, build_speaker_from_character
    from studio.media_engine import run_ffmpeg_simple

    mix = project.audio_mix
    if preset and preset.lower() in AUTOFIT_PRESETS:
        mix.autofit_preset = preset.lower()
    if safety_margin_ms is not None:
        mix.autofit_safety_margin_ms = max(20, min(500, int(safety_margin_ms)))
    if allow_gap_extension is not None:
        mix.autofit_allow_gap_extension = bool(allow_gap_extension)
    if allow_tts_regen is not None:
        mix.autofit_allow_tts_regen = bool(allow_tts_regen)

    p_cfg = get_autofit_preset_config(mix.autofit_preset)
    max_speed = float(p_cfg["max_speed"])
    max_native_rate = int(p_cfg["max_native_rate_pct"])
    target_sr = int(settings.audio_sample_rate or 24000)
    voices_dir = Path(project.project_dir) / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    templates_map = templates_map or {}

    windows = compute_segment_timing_windows(
        project.segments,
        video_duration=project.video.duration,
        safety_margin_ms=mix.autofit_safety_margin_ms,
        allow_gap_extension=mix.autofit_allow_gap_extension,
        global_offset_ms=mix.global_offset_ms,
    )

    id_filter = set(segment_ids) if segment_ids else None
    targets = [
        s for s in sorted(project.segments or [], key=lambda x: (x.start, x.id))
        if id_filter is None or s.id in id_filter
    ]

    single_spk = (
        build_speaker_from_character(
            project.single_voice_character_id,
            voice_engine=project.single_voice_engine or project.default_tts_engine or "edge_tts",
            fallback_lang=project.target_language,
        )
        if project.voice_mode == "single"
        else None
    )

    total = max(1, len(targets))
    fitted_n = 0
    matched_n = 0
    overflow_n = 0
    review_n = 0

    for idx, seg in enumerate(targets):
        if cancel_check and cancel_check():
            raise RuntimeError("Auto-Fit cancelled by user.")

        win = windows.get(seg.id, {})
        avail_dur = float(win.get("available_duration", max(0.3, seg.end - seg.start)))
        seg.autofit_available_sec = avail_dur

        cur_text = (seg.translated_text or seg.original_text or "").strip()
        cur_hash = compute_text_hash(cur_text) if cur_text else ""

        if not seg.voice_audio_path or not os.path.exists(seg.voice_audio_path):
            seg.autofit_status = "NEEDS REVIEW"
            seg.autofit_overflow_sec = 0.0
            review_n += 1
            continue

        y_raw = _read_mono_f32(seg.voice_audio_path, target_sr)
        raw_dur = len(y_raw) / float(target_sr)
        seg.voice_duration = round(raw_dur, 3)

        steps: list[str] = []
        base_native_rate_pct = int(getattr(seg, "applied_tts_rate_pct", 0) or 0)
        eff_native_factor = 1.0 + (base_native_rate_pct / 100.0)
        y_work = y_raw.copy()

        # Already fits cleanly inside available timing window -> MATCHED!
        if raw_dur <= avail_dur + 0.02:
            # Clean up any old autofit WAV if segment now fits natively
            if seg.autofit_audio_path and os.path.exists(seg.autofit_audio_path):
                try:
                    Path(seg.autofit_audio_path).unlink(missing_ok=True)
                except OSError:
                    pass
            seg.autofit_audio_path = None
            seg.autofit_adjusted_duration = round(raw_dur, 3)
            seg.autofit_applied_speed = 1.0
            seg.autofit_overflow_sec = 0.0
            seg.autofit_steps_applied = []
            seg.autofit_text_hash = cur_hash
            seg.autofit_status = "MATCHED"
            seg.sync_overflow = False
            matched_n += 1
            if progress_cb:
                progress_cb(round(((idx + 1) / total) * 100.0, 1), f"Auto-Fit {idx + 1}/{len(targets)} (Matched #{seg.id})")
            continue

        # STAGE 1: Khmer-safe leading/trailing dead-air trim (-46 dB, 65 ms breath pad)
        y_work, saved_trim = khmer_safe_trim_edges(y_work, target_sr, threshold_db=-46.0, pad_ms=65)
        if saved_trim >= 0.02:
            steps.append(f"trim_edges(-{saved_trim:.2f}s)")

        # STAGE 2: Phrase-level internal pause optimization (never touches syllables!)
        if (len(y_work) / float(target_sr)) > avail_dur:
            y_work, saved_pauses = optimize_khmer_phrase_pauses(y_work, target_sr, target_duration_sec=avail_dur)
            if saved_pauses >= 0.03:
                steps.append(f"optimize_pauses(-{saved_pauses:.2f}s)")

        # STAGE 3 & 4: Natural native TTS speaking-rate regeneration (when supported by Primary Edge-TTS!)
        cur_dur = len(y_work) / float(target_sr)
        if cur_dur > avail_dur + 0.03 and mix.autofit_allow_tts_regen and cur_text:
            res = resolve_and_validate_segment(project, seg, settings, templates_map, single_voice_speaker=single_spk)
            if res.valid and res.selected_engine == "edge_tts":
                needed_ratio = cur_dur / max(0.3, avail_dur)
                # Request a gentle native rate bump capped strictly at preset max_native_rate (e.g. +5% / +9% / +12%)
                desired_rate_pct = min(
                    max_native_rate,
                    max(base_native_rate_pct, int(round((needed_ratio * eff_native_factor - 1.0) * 100.0))),
                )
                if desired_rate_pct > base_native_rate_pct + 1:
                    clean_txt = _prepare_tts_text(cur_text, project.target_language)
                    voice_id = _resolve_script_safe_edge_voice(clean_txt, res.edge_voice_id, res.speaker_gender)
                    tmp_mp3 = voices_dir / f"_af_tmp_{seg.id:04d}.mp3"
                    tmp_wav = voices_dir / f"_af_tmp_{seg.id:04d}.wav"
                    try:
                        ok = _run_async(_edge_tts_save(clean_txt, voice_id, desired_rate_pct, res.pitch_shift_hz, tmp_mp3))
                        if ok:
                            run_ffmpeg_simple(
                                ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", str(target_sr), "-ac", "1", str(tmp_wav)],
                                "Auto-Fit TTS wav decode failed",
                            )
                            y_regen = _read_mono_f32(tmp_wav, target_sr)
                            y_regen, _ = khmer_safe_trim_edges(y_regen, target_sr, threshold_db=-46.0, pad_ms=65)
                            if (len(y_regen) / float(target_sr)) > avail_dur:
                                y_regen, _ = optimize_khmer_phrase_pauses(y_regen, target_sr, target_duration_sec=avail_dur)
                            if len(y_regen) < len(y_work) and len(y_regen) > int(target_sr * 0.25):
                                y_work = y_regen
                                eff_native_factor = 1.0 + (desired_rate_pct / 100.0)
                                steps.append(f"native_tts_rate(+{desired_rate_pct}%)")
                    except Exception as exc:
                        log.debug("Auto-Fit native rate regen skipped for seg #%d: %s", seg.id, exc)
                    finally:
                        tmp_mp3.unlink(missing_ok=True)
                        tmp_wav.unlink(missing_ok=True)

        # STAGE 5: High-quality formant-preserving librubberband time-stretch (strictly capped by preset max_speed!)
        cur_dur = len(y_work) / float(target_sr)
        stretch_factor = 1.0
        if cur_dur > avail_dur + 0.02:
            # Remaining stretch budget so combined speed (native_factor * stretch_factor) NEVER exceeds max_speed!
            remaining_cap = max(1.0, max_speed / max(1.0, eff_native_factor))
            if remaining_cap > 1.012:
                needed_stretch = cur_dur / max(0.3, avail_dur)
                stretch_factor = min(remaining_cap, needed_stretch)
                if stretch_factor > 1.012:
                    y_stretched = time_stretch_audio(y_work, target_sr, stretch_factor)
                    if len(y_stretched) > int(target_sr * 0.20):
                        y_work = y_stretched
                        steps.append(f"formant_stretch({stretch_factor:.2f}x)")

        # Final studio vocal polish (pitch preserved, smooth edge fades, zero clipping!)
        y_work = polish_vocal_clip(y_work, target_sr, normalize_loudness=mix.normalize_dub_loudness)
        y_work = _apply_short_edge_fades(y_work, target_sr, fade_ms=12)

        final_dur = round(len(y_work) / float(target_sr), 3)
        combined_speed = round(min(max_speed, max(1.0, eff_native_factor * stretch_factor)), 3)

        # Persist adjusted WAV in project voices/ dir (never overwriting raw original voice_audio_path!)
        out_af = voices_dir / f"autofit_seg_{seg.id:04d}_{cur_hash[:8]}.wav"
        old_af = seg.autofit_audio_path
        sf.write(str(out_af), np.clip(y_work, -0.96, 0.96), target_sr)
        if old_af and old_af != str(out_af):
            try:
                old_p = Path(old_af)
                if old_p.exists() and old_p.parent.resolve() == voices_dir.resolve():
                    old_p.unlink(missing_ok=True)
            except Exception:
                pass

        overflow_sec = round(max(0.0, final_dur - avail_dur), 3)
        seg.autofit_audio_path = str(out_af)
        seg.autofit_adjusted_duration = final_dur
        seg.autofit_applied_speed = combined_speed
        seg.autofit_overflow_sec = overflow_sec
        seg.autofit_steps_applied = steps
        seg.autofit_text_hash = cur_hash

        if overflow_sec > 0.05:
            seg.autofit_status = "OVERFLOW"
            seg.sync_overflow = True
            overflow_n += 1
        else:
            seg.autofit_status = "AUTO-FITTED"
            seg.sync_overflow = False
            fitted_n += 1

        if progress_cb:
            progress_cb(
                round(((idx + 1) / total) * 100.0, 1),
                f"Auto-Fit {idx + 1}/{len(targets)}: #{seg.id} -> {seg.autofit_status} ({combined_speed:.2f}x)",
            )

    report = analyze_project_autofit_status(project)
    report["run_summary"] = {
        "processed": len(targets),
        "matched": matched_n,
        "auto_fitted": fitted_n,
        "overflow": overflow_n,
        "needs_review": review_n,
        "preset": mix.autofit_preset,
        "max_speed": max_speed,
    }
    log.info(
        "Auto-Fit (%s, max %.2fx) processed %d segments: %d matched, %d auto-fitted, %d overflow, %d review",
        mix.autofit_preset,
        max_speed,
        len(targets),
        matched_n,
        fitted_n,
        overflow_n,
        review_n,
    )
    return report


def reset_project_autofit(project: Project, segment_ids: list[int] | None = None) -> dict[str, Any]:
    """Reset adjusted speed & delete autofit WAVs, restoring original unmodified voice speed instantaneously."""
    voices_dir = Path(project.project_dir) / "voices"
    id_filter = set(segment_ids) if segment_ids else None
    reset_count = 0

    for seg in project.segments or []:
        if id_filter is not None and seg.id not in id_filter:
            continue
        if seg.autofit_audio_path:
            try:
                p = Path(seg.autofit_audio_path)
                if p.exists() and p.parent.resolve() == voices_dir.resolve():
                    p.unlink(missing_ok=True)
            except Exception:
                pass
        seg.autofit_audio_path = None
        seg.autofit_adjusted_duration = seg.voice_duration
        seg.autofit_applied_speed = 1.0
        seg.autofit_steps_applied = []
        seg.autofit_text_hash = ""
        seg.speed_override = None
        reset_count += 1

    report = analyze_project_autofit_status(project)
    report["reset_count"] = reset_count
    return report
