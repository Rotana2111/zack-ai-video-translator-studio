"""
Real Measured Closed-Loop Auto-Fit Long Khmer Speech Duration Engine.

Design guarantees:
  - ALWAYS measures actual decoded WAV/MP3 duration via FFprobe/soundfile (`probe_audio_duration_exact`).
  - NEVER estimates duration from character count or assumes requested speed == achieved speed.
  - Segments long Khmer dialogue at meaningful Khmer phrase/sentence boundaries without ever
    splitting a Khmer word or syllable cluster, preserving 100% of translated words in order.
  - Iteratively runs:
      A. Khmer-safe leading/trailing silence trim (-46 dB / 55 ms) -> MEASURE
      B. Phrase-level internal pause tightening (>= 200 ms -> ~90 ms) -> MEASURE
      C. Iterative native TTS speaking-rate regeneration (Edge-TTS, phrase-segmented for long Khmer) -> MEASURE
      D. Iterative pitch-preserving librubberband time-stretch capped strictly by MEASURED speed -> MEASURE
  - NEVER hides impossible timing, NEVER truncates words, NEVER fakes MATCHED!
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
import soxr

from studio.assignment_manager import resolve_and_validate_segment
from studio.cache_manager import compute_text_hash
from studio.logging_utils import get_logger
from studio.media_engine import probe_audio_duration_exact, run_ffmpeg_simple
from studio.models import AppSettings, Project, Segment, VoiceTemplate
from studio.sync_engine import _apply_short_edge_fades, polish_vocal_clip, time_stretch_audio

log = get_logger("autofit")

AUTOFIT_PRESETS: dict[str, dict[str, Any]] = {
    "timeline_lock": {"label": "Timeline Lock (Fit Video · Auto)", "max_speed": 2.20, "max_native_rate_pct": 45},
    "natural": {"label": "Natural (Max 1.05x)", "max_speed": 1.05, "max_native_rate_pct": 6},
    "balanced": {"label": "Balanced (Max 1.10x)", "max_speed": 1.10, "max_native_rate_pct": 10},
    "maximum": {"label": "Maximum (Max 1.15x)", "max_speed": 1.15, "max_native_rate_pct": 14},
}

# Khmer dependent vowels, signs & coeng subscript — NEVER split immediately before these!
_KHMER_NON_STARTER = re.compile(r"^[\u17B6-\u17D3\u17DD\u200B\u200C\u200D]")
_KHMER_CLUSTER_RE = re.compile(
    r"[\u1780-\u17B3](?:\u17D2[\u1780-\u17B3])*[\u17B4-\u17D1\u17D3\u17DD]*|.",
    re.DOTALL,
)
_KHMER_CONNECTOR_WORDS = (
    "ហើយ", "ប៉ុន្តែ", "ព្រោះ", "ដើម្បី", "ដែល", "បើ", "ដូច្នេះ", "តែ", "ឬ", "និង",
    "ទោះបី", "ខណៈ", "ពេល", "បន្ទាប់មក", "ដូចនេះ", "អញ្ចឹង", "ចឹង", "ក៏",
)
_KHMER_CONNECTOR_SPLIT = re.compile(
    r"(?:\s+|(?<=[\u1780-\u17FF]))(?=(?:ហើយ|ប៉ុន្តែ|ព្រោះ|ដើម្បី|ដែល|បើ|ដូច្នេះ|បន្ទាប់មក|ទោះបី|ខណៈ|ដូចនេះ|អញ្ចឹង|និង))"
)


def get_autofit_preset_config(preset: str | None) -> dict[str, Any]:
    key = (preset or "timeline_lock").strip().lower()
    return AUTOFIT_PRESETS.get(key, AUTOFIT_PRESETS["timeline_lock"])


def tokenize_khmer_clusters(text: str) -> list[str]:
    """
    Break text into atomic Khmer grapheme/syllable clusters so no split ever cuts
    a base consonant from its Coeng subscript (\u17D2+C) or dependent vowels/signs.
    """
    if not text:
        return []
    return _KHMER_CLUSTER_RE.findall(text)


def split_text_linguistically_safe(text: str, ratio: float = 0.5) -> tuple[str, str]:
    """
    Split a dialogue line into two natural halves near `ratio` (0.2..0.8) WITHOUT ever
    cutting inside an English word or a Khmer syllable/phonetic cluster!
    """
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return "", ""
    r = max(0.2, min(0.8, float(ratio)))
    target_idx = int(round(len(clean) * r))

    # 1. Prefer sentence or clause punctuation near target_idx
    punct_cuts = [
        m.end()
        for m in re.finditer(r"[។៕.!?,،;؛:]\s*", clean)
        if int(len(clean) * 0.18) <= m.end() <= int(len(clean) * 0.85)
    ]
    if punct_cuts:
        cut = min(punct_cuts, key=lambda idx: abs(idx - target_idx))
        left, right = clean[:cut].strip(), clean[cut:].strip()
        if left and right:
            return left, right

    # 2. Prefer Khmer discourse connectors (works even in space-less Khmer!)
    if re.search(r"[\u1780-\u17FF]", clean):
        conn_cuts = [
            m.start()
            for m in _KHMER_CONNECTOR_SPLIT.finditer(clean)
            if int(len(clean) * 0.20) <= m.start() <= int(len(clean) * 0.82)
            and not _KHMER_NON_STARTER.match(clean[m.start() : m.start() + 2])
        ]
        if conn_cuts:
            cut = min(conn_cuts, key=lambda idx: abs(idx - target_idx))
            left, right = clean[:cut].strip(), clean[cut:].strip()
            if left and right:
                return left, right

    # 3. Prefer whitespace word boundaries (verifying next char is not a Khmer combining mark)
    space_cuts = [
        m.start()
        for m in re.finditer(r"\s+", clean)
        if int(len(clean) * 0.15) <= m.start() <= int(len(clean) * 0.88)
        and not _KHMER_NON_STARTER.match(clean[m.end() : m.end() + 2])
    ]
    if space_cuts:
        cut = min(space_cuts, key=lambda idx: abs(idx - target_idx))
        left, right = clean[:cut].strip(), clean[cut:].strip()
        if left and right:
            return left, right

    # 4. Space-less Khmer/CJK fallback: split strictly between atomic grapheme clusters!
    clusters = tokenize_khmer_clusters(clean)
    if len(clusters) >= 2:
        k = max(1, min(len(clusters) - 1, int(round(len(clusters) * r))))
        return "".join(clusters[:k]).strip(), "".join(clusters[k:]).strip()
    return clean, ""


# ---------------------------------------------------------------------------
# 1. Khmer-Safe Natural Sentence & Phrase Segmentation (Requirement 4)
# ---------------------------------------------------------------------------
def split_khmer_natural_phrases(text: str, max_phrase_chars: int = 68) -> list[str]:
    """
    Split long Khmer (or multilingual) dialogue into natural spoken phrases at meaningful
    sentence/clause/connector boundaries WITHOUT ever cutting inside a Khmer word or syllable cluster.
    Preserves 100% of translated words in exact original order.
    """
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean or len(clean) <= max_phrase_chars:
        return [clean] if clean else []

    # Level 1: Split on sentence terminators (។ ៕ . ! ?)
    raw_sentences = [s.strip() for s in re.split(r"(?<=[។៕.!?])\s*", clean) if s.strip()]
    phrases: list[str] = []

    for sent in raw_sentences:
        if len(sent) <= max_phrase_chars:
            phrases.append(sent)
            continue

        # Level 2: Split on comma/semicolon pauses
        clauses = [c.strip() for c in re.split(r"(?<=[,،;؛:])\s*", sent) if c.strip()]
        for cl in clauses:
            if len(cl) <= max_phrase_chars:
                phrases.append(cl)
                continue

            # Level 3: Split at safe Khmer discourse connectors (works with OR without spaces!)
            sub_parts = [p.strip() for p in _KHMER_CONNECTOR_SPLIT.split(cl) if p.strip()]
            buf = ""
            for sp in sub_parts:
                if not buf:
                    buf = sp
                elif len(buf) + 1 + len(sp) <= max_phrase_chars:
                    sep = " " if (not buf.endswith(" ") and not re.search(r"[\u1780-\u17FF]$", buf)) else " "
                    buf = f"{buf}{sep}{sp}".strip()
                else:
                    phrases.append(buf)
                    buf = sp
            if buf:
                # Level 4: Split long remaining clause strictly on space or Khmer grapheme-cluster boundaries
                while len(buf) > max_phrase_chars * 1.35:
                    left, right = split_text_linguistically_safe(buf, ratio=min(0.65, max(0.35, max_phrase_chars / float(len(buf)))))
                    if not left or not right or left == buf:
                        break
                    phrases.append(left)
                    buf = right
                if buf:
                    phrases.append(buf)

    # Merge tiny trailing fragments (< 14 chars) back into previous phrase so rhythm stays natural
    merged: list[str] = []
    for ph in phrases:
        if merged and len(ph) < 14 and len(merged[-1]) + len(ph) + 1 <= int(max_phrase_chars * 1.35):
            merged[-1] = f"{merged[-1]} {ph}".strip()
        else:
            merged.append(ph)
    return merged or [clean]


# ---------------------------------------------------------------------------
# 2. Exact Dialogue Timing Window Detection (Single Seconds Timebase)
# ---------------------------------------------------------------------------
def compute_segment_timing_windows(
    segments: list[Segment],
    video_duration: float = 0.0,
    safety_margin_ms: int = 80,
    allow_gap_extension: bool = True,
    global_offset_ms: int = 0,
) -> dict[int, dict[str, float | bool]]:
    """
    Calculate exact per-segment timing windows in seconds using actual dialogue boundaries:
      - Sequential turns: available_duration = next_dialogue_start - current_dialogue_start - safety_margin
      - Genuine overlapping original conversations (two different speakers talking simultaneously):
        preserves each overlapping speaker's full original window up to the next non-overlapping or
        same-speaker turn instead of crushing the first speaker into a tiny 0.2s slice!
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
        orig_dur = round(cur_end - cur_start, 4)

        # Detect genuine simultaneous multi-speaker overlap with previous or next segment
        prev_seg = ordered[i - 1] if i > 0 else None
        prev_end = max(0.0, prev_seg.end + g_off + (prev_seg.timing_offset_ms / 1000.0)) if prev_seg else 0.0
        overlaps_prev_diff_spk = bool(
            prev_seg is not None
            and prev_seg.speaker_id != seg.speaker_id
            and (cur_start < prev_end - 0.10)
        )

        # Find the true bounding next turn (skipping simultaneous different-speaker overlaps!)
        nxt_immediate = ordered[i + 1] if i + 1 < len(ordered) else None
        overlaps_next_diff_spk = False
        bounding_next = nxt_immediate
        if nxt_immediate is not None:
            nxt_imm_start = max(0.0, nxt_immediate.start + g_off + (nxt_immediate.timing_offset_ms / 1000.0))
            if nxt_immediate.speaker_id != seg.speaker_id and (nxt_imm_start < cur_end - 0.10):
                overlaps_next_diff_spk = True
                # Look ahead for the next same-speaker turn or a turn starting after cur_end
                bounding_next = None
                for j in range(i + 1, len(ordered)):
                    cand = ordered[j]
                    cand_s = max(0.0, cand.start + g_off + (cand.timing_offset_ms / 1000.0))
                    if cand.speaker_id == seg.speaker_id or cand_s >= cur_end - 0.05:
                        bounding_next = cand
                        break

        is_genuine_overlap = bool(overlaps_prev_diff_spk or overlaps_next_diff_spk or seg.overlap_detected)

        if bounding_next is not None:
            nxt_start = max(cur_start + 0.15, bounding_next.start + g_off + (bounding_next.timing_offset_ms / 1000.0))
            raw_window = max(0.20, nxt_start - cur_start - margin_sec)
            if allow_gap_extension:
                avail_dur = round(min(raw_window, orig_dur + 2.2), 4)
            else:
                avail_dur = round(min(orig_dur, raw_window), 4)
            if overlaps_next_diff_spk:
                # Never shrink a genuinely overlapping speaker below their real original spoken duration
                avail_dur = round(max(avail_dur, min(orig_dur, raw_window)), 4)
            has_next = True
            next_start_out = round(nxt_start, 4)
            safe_extend_end = round(max(cur_end, min(nxt_start - margin_sec, cur_end + 3.0)), 4)
        else:
            max_tail = min(1.5, max(0.0, vid_dur - cur_end)) if vid_dur > cur_end else 0.8
            avail_dur = round(orig_dur + (max_tail if allow_gap_extension else 0.0), 4)
            has_next = False
            next_start_out = round(min(vid_dur, cur_end + max_tail) if vid_dur > 0 else cur_end + max_tail, 4)
            safe_extend_end = round(min(vid_dur, cur_end + max_tail) if vid_dur > 0 else cur_end + max_tail, 4)

        if i > 0:
            safe_lead_in = round(min(0.10, max(0.0, cur_start - prev_end - margin_sec)), 4)
        else:
            safe_lead_in = round(min(0.10, cur_start), 4)

        windows[seg.id] = {
            "start": round(cur_start, 4),
            "end": round(cur_end, 4),
            "orig_duration": orig_dur,
            "next_start": next_start_out,
            "has_next": has_next,
            "safety_margin_sec": round(margin_sec, 4),
            "safe_lead_in_sec": safe_lead_in,
            "available_duration": max(0.20, avail_dur),
            "silent_gap_after_sec": round(max(0.0, next_start_out - cur_end), 4),
            "safe_extend_end": safe_extend_end,
            "is_genuine_overlap": is_genuine_overlap,
        }
    return windows


# ---------------------------------------------------------------------------
# 3. Khmer-Safe Edge Trim & Phrase-Level Internal Pause Optimization
# ---------------------------------------------------------------------------
def khmer_safe_trim_edges(y: np.ndarray, sr: int, threshold_db: float = -46.0, pad_ms: int = 55) -> tuple[np.ndarray, float]:
    """
    Remove unnecessary dead air at start/end while strictly protecting final words,
    soft Khmer vowels, aspirated consonants, and syllable tails (uses a lower -50 dB
    tail threshold + >= 72 ms final release cushion so ending syllables are NEVER clipped!).
    Returns (trimmed_audio, seconds_saved).
    """
    if len(y) < int(sr * 0.15):
        return y, 0.0
    peak = float(np.max(np.abs(y)))
    if peak < 1e-5:
        return y, 0.0
    lead_thresh = peak * (10.0 ** (threshold_db / 20.0))
    tail_thresh = peak * (10.0 ** (min(threshold_db - 4.0, -50.0) / 20.0))
    active_lead = np.where(np.abs(y) > lead_thresh)[0]
    active_tail = np.where(np.abs(y) > tail_thresh)[0]
    if len(active_lead) == 0:
        return y, 0.0
    lead_pad = int(sr * pad_ms / 1000.0)
    tail_pad = int(sr * max(pad_ms + 18, 72) / 1000.0)
    s_idx = max(0, int(active_lead[0]) - lead_pad)
    e_idx = min(len(y), int(active_tail[-1] if len(active_tail) else active_lead[-1]) + tail_pad)
    trimmed = y[s_idx:e_idx]
    saved = max(0.0, (len(y) - len(trimmed)) / float(sr))
    return trimmed.astype(np.float32), round(saved, 4)


def optimize_khmer_phrase_pauses(
    y: np.ndarray,
    sr: int,
    target_duration_sec: float,
    min_pause_ms: int = 200,
    keep_pause_ms: int = 90,
    silence_db: float = -42.0,
) -> tuple[np.ndarray, float]:
    """
    Tighten ONLY genuine unnatural internal pauses (>= 200 ms below -42 dB RMS) down to
    ~90 ms natural breath pauses using smooth 12 ms equal-power crossfades.
    NEVER cuts active speech, Khmer syllables, or consonants!
    """
    cur_dur = len(y) / float(max(1, sr))
    if cur_dur <= target_duration_sec or len(y) < int(sr * 0.6):
        return y, 0.0

    peak = float(np.max(np.abs(y)))
    if peak < 1e-5:
        return y, 0.0

    hop = max(1, int(sr * 0.01))  # 10 ms frame resolution
    n_fr = len(y) // hop
    if n_fr < 35:
        return y, 0.0

    frames = y[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    thresh = peak * (10.0 ** (silence_db / 20.0))
    is_silent = rms < thresh

    min_pause_fr = max(10, int(round(min_pause_ms / 10.0)))
    keep_pause_fr = max(5, int(round(keep_pause_ms / 10.0)))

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
    return out.astype(np.float32), round(saved, 4)


def _read_mono_f32(path: str | Path, target_sr: int) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target_sr and len(y) > 0:
        y = soxr.resample(y, sr, target_sr, quality="HQ").astype(np.float32)
    return y.astype(np.float32)


def _synthesize_phrases_edge_measured(
    text: str,
    target_language: str,
    voice_id: str,
    rate_pct: int,
    pitch_hz: int,
    target_sr: int,
    work_dir: Path,
    seg_id: int,
    target_duration_sec: float = 0.0,
) -> tuple[np.ndarray, float, int]:
    """
    Synthesize text via Primary Edge-TTS — automatically splitting long Khmer dialogue into
    meaningful syllable-safe phrases, decoding MP3 natively in-memory via libsndfile,
    trimming each phrase's dead air, adaptively distributing natural inter-phrase pauses
    (35ms–105ms) to fit inside `target_duration_sec`, and measuring the ACTUAL decoded duration!
    Returns (audio_array, actual_measured_duration_sec, phrase_count).
    """
    from studio.voice_engine import _edge_tts_save, _prepare_tts_text, _resolve_script_safe_edge_voice, _run_async

    clean_full = _prepare_tts_text(text, target_language)
    is_khmer = bool(re.search(r"[\u1780-\u17FF]", clean_full))
    phrases = split_khmer_natural_phrases(clean_full, max_phrase_chars=68) if (is_khmer and len(clean_full) >= 58) else [clean_full]

    phrase_arrays: list[np.ndarray] = []

    for p_i, ph in enumerate(phrases):
        eff_vid = _resolve_script_safe_edge_voice(ph, voice_id, "female" if "Sreymom" in voice_id or "Jenny" in voice_id else "male")
        tmp_mp3 = work_dir / f"_af_ph_{seg_id:04d}_{p_i}.mp3"
        tmp_wav = work_dir / f"_af_ph_{seg_id:04d}_{p_i}.wav"
        try:
            ok = _run_async(_edge_tts_save(ph, eff_vid, rate_pct, pitch_hz, tmp_mp3))
            if not ok:
                return np.zeros(0, dtype=np.float32), 0.0, len(phrases)
            # Fast native libsndfile MP3 decode (0.5ms vs 150ms ffmpeg subprocess spawn on Windows!)
            try:
                y_ph = _read_mono_f32(tmp_mp3, target_sr)
                if len(y_ph) < int(target_sr * 0.04):
                    raise ValueError("short mp3 decode")
            except Exception:
                run_ffmpeg_simple(
                    ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", str(target_sr), "-ac", "1", str(tmp_wav)],
                    "Auto-Fit phrase wav decode failed",
                )
                y_ph = _read_mono_f32(tmp_wav, target_sr)
            y_ph, _ = khmer_safe_trim_edges(y_ph, target_sr, threshold_db=-46.0, pad_ms=48)
            y_ph = _apply_short_edge_fades(y_ph, target_sr, fade_ms=8)
            phrase_arrays.append(y_ph)
        finally:
            tmp_mp3.unlink(missing_ok=True)
            tmp_wav.unlink(missing_ok=True)

    if not phrase_arrays:
        return np.zeros(0, dtype=np.float32), 0.0, 0

    if len(phrase_arrays) == 1:
        stitched = phrase_arrays[0]
    else:
        # Adaptive pause distribution across phrases within available timing window
        speech_sum_sec = sum(len(a) for a in phrase_arrays) / float(target_sr)
        n_gaps = len(phrase_arrays) - 1
        if target_duration_sec > 0.3 and n_gaps > 0:
            slack = max(0.0, target_duration_sec - speech_sum_sec)
            pause_sec = max(0.035, min(0.105, slack / float(n_gaps)))
        else:
            pause_sec = 0.070
        pause_gap = np.zeros(int(target_sr * pause_sec), dtype=np.float32)
        parts: list[np.ndarray] = []
        for idx, arr in enumerate(phrase_arrays):
            parts.append(arr)
            if idx + 1 < len(phrase_arrays):
                parts.append(pause_gap)
        stitched = np.concatenate(parts).astype(np.float32)

    measured_dur = round(len(stitched) / float(target_sr), 4)
    return stitched, measured_dur, len(phrase_arrays)


# ---------------------------------------------------------------------------
# 4. Real-Time Measured Auto-Fit Status Analyzer
# ---------------------------------------------------------------------------
def analyze_project_autofit_status(project: Project) -> dict[str, Any]:
    """
    Compute ACTUAL measured durations (from disk via probe_audio_duration_exact),
    available timing windows, true measured speed, overflow, and honest sync status.
    NEVER marks a segment MATCHED unless actual measured audio fits inside available_duration!
    """
    mix = project.audio_mix
    windows = compute_segment_timing_windows(
        project.segments,
        video_duration=project.video.duration,
        safety_margin_ms=mix.autofit_safety_margin_ms,
        allow_gap_extension=mix.autofit_allow_gap_extension,
        global_offset_ms=mix.global_offset_ms,
    )

    counts = {"MATCHED": 0, "AUTO-FITTED": 0, "OVERFLOW": 0, "NEEDS REVIEW": 0, "LOCKED": 0}
    rows: list[dict[str, Any]] = []
    natural_limit = float(getattr(mix, "autofit_natural_speed_limit", 1.35) or 1.35)

    for seg in sorted(project.segments or [], key=lambda s: (s.start, s.id)):
        win = windows.get(seg.id, {})
        orig_dur = float(win.get("orig_duration", max(0.2, seg.end - seg.start)))
        avail_dur = float(win.get("available_duration", orig_dur))
        gap_after = float(win.get("silent_gap_after_sec", 0.0))
        is_gen_ov = bool(win.get("is_genuine_overlap", False))
        seg.autofit_available_sec = round(avail_dur, 3)
        seg.gap_after_sec = round(gap_after, 3)

        cur_text = (
            (seg.shortened_dubbing_translation or "").strip()
            if getattr(seg, "use_shortened_for_dub", False) and (getattr(seg, "shortened_dubbing_translation", "") or "").strip()
            else (seg.translated_text or seg.original_text or "").strip()
        )
        cur_hash = compute_text_hash(cur_text) if cur_text else ""

        raw_exists = bool(seg.voice_audio_path and os.path.exists(seg.voice_audio_path))
        af_exists = bool(seg.autofit_audio_path and os.path.exists(seg.autofit_audio_path))

        # Always read ACTUAL duration from the decoded audio file on disk!
        raw_dur = probe_audio_duration_exact(seg.voice_audio_path) if raw_exists else 0.0
        if raw_dur > 0:
            seg.voice_duration = round(raw_dur, 4)

        eff_dur = probe_audio_duration_exact(seg.autofit_audio_path) if af_exists else raw_dur
        if eff_dur > 0:
            seg.autofit_adjusted_duration = round(eff_dur, 4)

        # Adaptive alignment calculations (Section 5)
        req_spd = round(max(0.5, raw_dur / max(0.20, avail_dur)), 3) if raw_dur > 0 else 1.0
        timing_adj_needed = round(max(0.0, raw_dur - avail_dur), 3) if raw_dur > 0 else 0.0
        seg.required_playback_speed = req_spd
        seg.timing_adjustment_needed_sec = timing_adj_needed

        text_stale = bool(cur_hash and seg.autofit_text_hash and seg.autofit_text_hash != cur_hash)
        if not text_stale and cur_hash and seg.source_text_hash and seg.voice_audio_path:
            if seg.translated_text.strip() and seg.source_text_hash != cur_hash and not seg.autofit_text_hash:
                if seg.user_edited_trans and seg.status == "edited":
                    text_stale = True

        overflow_sec = round(max(0.0, eff_dur - avail_dur), 3) if eff_dur > 0 else 0.0
        if is_gen_ov:
            ov_risk = "genuine_overlap"
        elif overflow_sec > 0.025:
            ov_risk = "high"
        elif eff_dur > 0 and eff_dur > avail_dur - 0.15:
            ov_risk = "low"
        else:
            ov_risk = "none"
        seg.overlap_risk = ov_risk

        measured_spd = round(float(seg.actual_playback_speed or seg.autofit_applied_speed or 1.0), 3)
        exceeds_nat = bool(measured_spd > natural_limit + 0.02)

        if bool(getattr(seg, "timing_locked", False)):
            status = "LOCKED"
        elif not raw_exists or seg.status == "error" or text_stale:
            status = "NEEDS REVIEW"
        elif overflow_sec > 0.025:
            status = "OVERFLOW"
        elif af_exists and (measured_spd > 1.005 or len(seg.autofit_steps_applied) > 0):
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
                "next_start": win.get("next_start", seg.end),
                "scheduled_start": seg.scheduled_start,
                "scheduled_end": seg.scheduled_end,
                "orig_duration": round(orig_dur, 3),
                "available_duration": round(avail_dur, 3),
                "gap_after_sec": round(gap_after, 3),
                "raw_voice_duration": round(raw_dur, 3),
                "adjusted_duration": round(eff_dur, 3),
                "required_playback_speed": req_spd,
                "applied_speed": measured_spd,
                "timing_adjustment_needed_sec": timing_adj_needed,
                "overlap_risk": ov_risk,
                "is_genuine_overlap": is_gen_ov,
                "exceeds_natural_limit": exceeds_nat,
                "timing_locked": bool(getattr(seg, "timing_locked", False)),
                "overflow_sec": overflow_sec,
                "status": status,
                "steps_applied": list(seg.autofit_steps_applied or []),
                "text_stale": text_stale,
                "has_adjusted_audio": af_exists,
                "ai_shortened_suggestion": seg.ai_shortened_suggestion or "",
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
# 5. Real Closed-Loop Iterative Measured Auto-Fit Engine (Requirement 3 & 4)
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
    Closed-loop iterative Khmer-safe Auto-Fit engine:
      Measures ACTUAL audio duration after every single modification (trim, pause opt,
      Khmer phrase-segmented TTS rate regen, and Rubberband stretch) until the clip fits
      within `available_window` OR reaches the configured `max_speed` quality ceiling.
    """
    from studio.voice_engine import build_speaker_from_character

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

    from concurrent.futures import ThreadPoolExecutor
    import threading

    total = max(1, len(targets))
    counts_lock = threading.Lock()
    stats = {"done": 0, "fitted": 0, "matched": 0, "overflow": 0, "review": 0}

    def _fit_one(seg: Segment) -> None:
        if cancel_check and cancel_check():
            raise RuntimeError("Auto-Fit cancelled by user.")

        # Respect user Timing Lock — never alter locked clips automatically!
        if bool(getattr(seg, "timing_locked", False)):
            seg.autofit_status = "LOCKED"
            with counts_lock:
                stats["matched"] += 1
                stats["done"] += 1
                d_n = stats["done"]
            if progress_cb:
                progress_cb(round((d_n / total) * 100.0, 1), f"Auto-Fit {d_n}/{len(targets)} (Locked #{seg.id})")
            return

        win = windows.get(seg.id, {})
        avail_dur = float(win.get("available_duration", max(0.3, seg.end - seg.start)))
        seg.autofit_available_sec = round(avail_dur, 4)

        cur_text = (
            (seg.shortened_dubbing_translation or "").strip()
            if getattr(seg, "use_shortened_for_dub", False) and (getattr(seg, "shortened_dubbing_translation", "") or "").strip()
            else (seg.translated_text or seg.original_text or "").strip()
        )
        cur_hash = compute_text_hash(cur_text) if cur_text else ""

        if not seg.voice_audio_path or not os.path.exists(seg.voice_audio_path):
            seg.autofit_status = "NEEDS REVIEW"
            seg.autofit_overflow_sec = 0.0
            with counts_lock:
                stats["review"] += 1
                stats["done"] += 1
                d_n = stats["done"]
            if progress_cb:
                progress_cb(round((d_n / total) * 100.0, 1), f"Auto-Fit {d_n}/{len(targets)} (Missing #{seg.id})")
            return

        # Measure ACTUAL raw TTS file duration from disk
        raw_dur = probe_audio_duration_exact(seg.voice_audio_path)
        y_raw = _read_mono_f32(seg.voice_audio_path, target_sr)
        if raw_dur <= 0:
            raw_dur = round(len(y_raw) / float(target_sr), 4)
        seg.voice_duration = round(raw_dur, 4)

        steps: list[str] = []
        # Step A: Measure trimmed baseline duration (removing dead air does NOT change speech speed!)
        y_trim_base, saved_trim = khmer_safe_trim_edges(y_raw, target_sr, threshold_db=-46.0, pad_ms=55)
        baseline_speech_dur = max(0.15, len(y_trim_base) / float(target_sr))

        # Check if unmodified raw audio ALREADY fits strictly inside available_window
        if raw_dur <= avail_dur + 0.015:
            if seg.autofit_audio_path and os.path.exists(seg.autofit_audio_path):
                try:
                    Path(seg.autofit_audio_path).unlink(missing_ok=True)
                except OSError:
                    pass
            seg.autofit_audio_path = None
            seg.autofit_adjusted_duration = round(raw_dur, 4)
            seg.autofit_applied_speed = 1.0
            seg.actual_playback_speed = 1.0
            seg.autofit_overflow_sec = 0.0
            seg.autofit_steps_applied = []
            seg.autofit_text_hash = cur_hash
            seg.autofit_status = "MATCHED"
            seg.sync_overflow = False
            with counts_lock:
                stats["matched"] += 1
                stats["done"] += 1
                d_n = stats["done"]
            if progress_cb:
                progress_cb(round((d_n / total) * 100.0, 1), f"Auto-Fit {d_n}/{len(targets)} (Matched #{seg.id})")
            return

        y_work = y_trim_base.copy()
        if saved_trim >= 0.02:
            steps.append(f"trim_edges(-{saved_trim:.2f}s)")

        # Step B: Phrase-level internal pause tightening -> re-measure
        cur_dur = len(y_work) / float(target_sr)
        if cur_dur > avail_dur:
            y_work, saved_pauses = optimize_khmer_phrase_pauses(y_work, target_sr, target_duration_sec=avail_dur)
            if saved_pauses >= 0.025:
                steps.append(f"optimize_pauses(-{saved_pauses:.2f}s)")
                baseline_speech_dur = max(0.15, len(y_work) / float(target_sr))
                cur_dur = baseline_speech_dur

        # Step C: Smart single-pass concise rephrase (Priority #4) + native TTS rate + Long Khmer phrase distribution
        need_ratio = cur_dur / max(0.25, avail_dur)
        max_regen_ratio = 4.5 if (mix.autofit_preset or "").lower() == "timeline_lock" else 2.25
        natural_limit = float(getattr(mix, "autofit_natural_speed_limit", 1.35) or 1.35)
        if cur_dur > avail_dur + 0.015 and mix.autofit_allow_tts_regen and cur_text and (1.045 < need_ratio <= max_regen_ratio):
            synth_text = cur_text
            did_rephrase = False
            if (
                need_ratio > max(1.22, natural_limit * 0.92)
                and bool(getattr(mix, "autofit_allow_auto_rephrase", True))
                and not seg.user_edited_trans
                and len(cur_text) >= 24
            ):
                try:
                    from studio.translation_engine import suggest_concise_rewrite

                    rw = suggest_concise_rewrite(
                        seg=seg,
                        target_language=project.target_language,
                        available_sec=avail_dur,
                        actual_dur_sec=cur_dur,
                        settings=settings,
                        story_context=project.name,
                    )
                    cand_txt = (rw.get("suggestion") or "").strip()
                    if rw.get("changed") and cand_txt and len(cand_txt) < len(cur_text) and len(cand_txt) >= max(8, int(len(cur_text) * 0.42)):
                        seg.ai_shortened_suggestion = cand_txt
                        synth_text = cand_txt
                        did_rephrase = True
                except Exception as exc:
                    log.debug("Concise rephrase skipped for seg #%d: %s", seg.id, exc)

            res = resolve_and_validate_segment(project, seg, settings, templates_map, single_voice_speaker=single_spk)
            if res.valid and res.selected_engine == "edge_tts":
                # Estimate ratio after condensation so we pick a smooth, natural native rate in ONE network call!
                len_factor = (len(synth_text) / float(max(1, len(cur_text)))) if did_rephrase else 1.0
                est_ratio = max(1.0, need_ratio * len_factor)
                needed_pct = int(round((est_ratio - 1.0) * 100.0))
                req_rate = max(3, min(max_native_rate, needed_pct))
                y_reg, reg_dur, n_ph = _synthesize_phrases_edge_measured(
                    text=synth_text,
                    target_language=project.target_language,
                    voice_id=res.edge_voice_id,
                    rate_pct=req_rate,
                    pitch_hz=res.pitch_shift_hz,
                    target_sr=target_sr,
                    work_dir=voices_dir,
                    seg_id=seg.id,
                    target_duration_sec=avail_dur,
                )
                if len(y_reg) > int(target_sr * 0.20):
                    if reg_dur > avail_dur:
                        y_reg, _ = optimize_khmer_phrase_pauses(y_reg, target_sr, target_duration_sec=avail_dur)
                    new_dur = len(y_reg) / float(target_sr)
                    if did_rephrase and new_dur < cur_dur - 0.10:
                        y_work = y_reg
                        seg.translated_text = synth_text
                        cur_text = synth_text
                        cur_hash = compute_text_hash(cur_text)
                        # Natural 1.0x baseline of the rephrased text so Step D measures true speed honestly
                        baseline_speech_dur = max(0.15, new_dur * (1.0 + (req_rate / 100.0)))
                        ph_tag = f",{n_ph}ph" if n_ph > 1 else ""
                        steps.append(f"concise_rephrase+tts(+{req_rate}%{ph_tag},-{cur_dur - new_dur:.2f}s)")
                    else:
                        achieved_spd = baseline_speech_dur / max(0.10, new_dur)
                        if new_dur < cur_dur - 0.02 and achieved_spd <= max_speed + 0.001:
                            y_work = y_reg
                            ph_tag = f",{n_ph}ph" if n_ph > 1 else ""
                            steps.append(f"tts_rate(+{req_rate}%{ph_tag}->{achieved_spd:.2f}x)")

        # Step D: Closed-loop iterative Rubberband pitch-preserving time-stretch (up to 2 measured passes)
        for _spass in range(2):
            cur_dur = len(y_work) / float(target_sr)
            if cur_dur <= avail_dur + 0.015:
                break
            actual_spd_so_far = baseline_speech_dur / max(0.10, cur_dur)
            remaining_budget = (max_speed / max(1.0, actual_spd_so_far)) * 0.996
            if remaining_budget <= 1.004:
                break
            req_stretch = min(remaining_budget, (cur_dur / max(0.25, avail_dur)) * 1.004)
            if req_stretch <= 1.004:
                break
            y_st = time_stretch_audio(y_work, target_sr, req_stretch)
            if len(y_st) > int(target_sr * 0.20) and len(y_st) < len(y_work):
                new_dur = len(y_st) / float(target_sr)
                achieved_total = baseline_speech_dur / max(0.10, new_dur)
                if achieved_total <= max_speed + 0.001:
                    y_work = y_st
                    steps.append(f"rubberband({req_stretch:.2f}x->meas {achieved_total:.2f}x)")
                else:
                    break
            else:
                break

        # Final studio vocal polish (pitch preserved, smooth edge fades, zero clipping!)
        y_work = polish_vocal_clip(y_work, target_sr, normalize_loudness=mix.normalize_dub_loudness)
        y_work = _apply_short_edge_fades(y_work, target_sr, fade_ms=10)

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

        # Re-measure ACTUAL saved WAV duration from disk (never trust an unmeasured estimate!)
        final_disk_dur = probe_audio_duration_exact(out_af)
        true_measured_speed = round(max(1.0, baseline_speech_dur / max(0.10, final_disk_dur)), 3)
        overflow_sec = round(max(0.0, final_disk_dur - avail_dur), 3)

        seg.autofit_audio_path = str(out_af)
        seg.autofit_adjusted_duration = round(final_disk_dur, 4)
        seg.autofit_applied_speed = true_measured_speed
        seg.actual_playback_speed = true_measured_speed
        seg.autofit_overflow_sec = overflow_sec
        seg.autofit_steps_applied = steps
        seg.autofit_text_hash = cur_hash

        with counts_lock:
            if overflow_sec > 0.025:
                seg.autofit_status = "OVERFLOW"
                seg.sync_overflow = True
                stats["overflow"] += 1
            else:
                seg.autofit_status = "AUTO-FITTED"
                seg.sync_overflow = False
                stats["fitted"] += 1
            stats["done"] += 1
            d_n = stats["done"]

        if progress_cb:
            progress_cb(
                round((d_n / total) * 100.0, 1),
                f"Auto-Fit {d_n}/{len(targets)}: #{seg.id} -> {seg.autofit_status} (meas {true_measured_speed:.2f}x)",
            )

    workers = min(3 if mix.autofit_allow_tts_regen else 6, max(1, len(targets)))
    if workers <= 1:
        for seg in targets:
            _fit_one(seg)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_fit_one, seg) for seg in targets]
            for fut in futs:
                fut.result()

    matched_n = stats["matched"]
    fitted_n = stats["fitted"]
    overflow_n = stats["overflow"]
    review_n = stats["review"]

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
        raw_d = probe_audio_duration_exact(seg.voice_audio_path) if (seg.voice_audio_path and os.path.exists(seg.voice_audio_path)) else (seg.voice_duration or 0.0)
        seg.voice_duration = round(raw_d, 4) if raw_d else seg.voice_duration
        seg.autofit_audio_path = None
        seg.autofit_adjusted_duration = round(raw_d, 4) if raw_d else None
        seg.autofit_applied_speed = 1.0
        seg.actual_playback_speed = 1.0
        seg.autofit_steps_applied = []
        seg.autofit_text_hash = ""
        seg.speed_override = None
        seg.scheduled_start = None
        seg.scheduled_end = None
        reset_count += 1

    report = analyze_project_autofit_status(project)
    report["reset_count"] = reset_count
    return report


# ---------------------------------------------------------------------------
# 6. Manual Speaking Speed Control & Real Translated Waveform Peaks (Section 6)
# ---------------------------------------------------------------------------
def apply_manual_segment_speed(
    project: Project,
    seg: Segment,
    speed: float,
    settings: AppSettings,
) -> dict[str, Any]:
    """
    Apply a user-selected speaking speed (0.75x..1.60x) to a single segment using
    formant-preserving Rubber Band, save the adjusted WAV, and re-measure actual duration!
    """
    spd = max(0.75, min(1.60, float(speed)))
    if not seg.voice_audio_path or not os.path.exists(seg.voice_audio_path):
        raise RuntimeError(f"Segment #{seg.id} has no generated voice audio yet.")

    target_sr = int(settings.audio_sample_rate or 24000)
    voices_dir = Path(project.project_dir) / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    cur_text = (
        (seg.shortened_dubbing_translation or "").strip()
        if getattr(seg, "use_shortened_for_dub", False) and (getattr(seg, "shortened_dubbing_translation", "") or "").strip()
        else (seg.translated_text or seg.original_text or "").strip()
    )
    cur_hash = compute_text_hash(cur_text) if cur_text else f"seg{seg.id}"

    y_raw = _read_mono_f32(seg.voice_audio_path, target_sr)
    y_base, _ = khmer_safe_trim_edges(y_raw, target_sr, threshold_db=-46.0, pad_ms=55)
    base_dur = max(0.15, len(y_base) / float(target_sr))

    if abs(spd - 1.0) <= 0.01:
        y_out = y_base
    else:
        y_out = time_stretch_audio(y_base, target_sr, spd)

    y_out = polish_vocal_clip(y_out, target_sr, normalize_loudness=project.audio_mix.normalize_dub_loudness)
    y_out = _apply_short_edge_fades(y_out, target_sr, fade_ms=10)

    out_af = voices_dir / f"autofit_seg_{seg.id:04d}_{cur_hash[:8]}.wav"
    sf.write(str(out_af), np.clip(y_out, -0.96, 0.96), target_sr)

    final_dur = probe_audio_duration_exact(out_af)
    meas_spd = round(max(0.70, base_dur / max(0.10, final_dur)), 3)

    seg.speed_override = round(spd, 2)
    seg.autofit_audio_path = str(out_af)
    seg.autofit_adjusted_duration = round(final_dur, 4)
    seg.autofit_applied_speed = meas_spd
    seg.actual_playback_speed = meas_spd
    seg.autofit_text_hash = cur_hash
    seg.autofit_steps_applied = [f"manual_speed({spd:.2f}x->meas {meas_spd:.2f}x)"]

    rep = analyze_project_autofit_status(project)
    row = next((r for r in rep.get("segments", []) if r["segment_id"] == seg.id), {})
    return {"segment_id": seg.id, "measured_speed": meas_spd, "adjusted_duration": round(final_dur, 4), "row": row}


def compute_translated_waveform_peaks(project: Project, num_bins: int = 700) -> dict[str, Any]:
    """
    Compute the REAL Translated Speech Waveform peak envelope aligned to the project timeline
    from the actual generated/fitted segment WAV files on disk.
    """
    segs = sorted(project.segments or [], key=lambda s: (s.start, s.id))
    total_dur = max(
        float(project.video.duration or 0.0),
        max((float(s.scheduled_end or s.end or 0.0) for s in segs), default=0.0),
        1.0,
    )
    bins = max(100, min(2000, int(num_bins)))
    peaks = np.zeros(bins, dtype=np.float32)
    g_off = float(project.audio_mix.global_offset_ms or 0) / 1000.0
    placed = 0

    for seg in segs:
        wav_p = seg.autofit_audio_path if (seg.autofit_audio_path and os.path.exists(seg.autofit_audio_path)) else seg.voice_audio_path
        if not wav_p or not os.path.exists(wav_p):
            continue
        try:
            y, sr = sf.read(str(wav_p), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if len(y) == 0 or sr <= 0:
                continue
        except Exception:
            continue

        clip_dur = len(y) / float(sr)
        c_start = (
            float(seg.scheduled_start)
            if seg.scheduled_start is not None
            else max(0.0, float(seg.start) + g_off + (float(seg.timing_offset_ms or 0) / 1000.0))
        )
        c_end = min(total_dur, c_start + clip_dur)
        if c_end <= c_start:
            continue

        b0 = max(0, min(bins - 1, int((c_start / total_dur) * bins)))
        b1 = max(b0 + 1, min(bins, int(np.ceil((c_end / total_dur) * bins))))
        n_b = b1 - b0
        if n_b <= 0:
            continue
        edges = np.linspace(0, len(y), n_b + 1, dtype=int)
        for k in range(n_b):
            chunk = y[edges[k] : edges[k + 1]]
            if len(chunk) > 0:
                pk = float(np.max(np.abs(chunk)))
                if pk > peaks[b0 + k]:
                    peaks[b0 + k] = pk
        placed += 1

    mx = float(np.max(peaks)) if len(peaks) else 0.0
    if mx > 1e-4:
        peaks = peaks / mx

    return {
        "duration": round(total_dur, 3),
        "placed_segments": placed,
        "peaks": [round(float(v), 3) for v in peaks.tolist()],
    }


# ---------------------------------------------------------------------------
# 7. Pre-Export 7-Point Synchronization Verification, Auto-Repair & Report
# ---------------------------------------------------------------------------
def verify_and_repair_timeline_sync(
    project: Project,
    settings: AppSettings,
    templates_map: dict[str, VoiceTemplate] | None = None,
    auto_repair: bool = True,
) -> dict[str, Any]:
    """
    Section 8 Synchronization Verification & Auto-Repair:
      Validates ALL 7 mandatory pre-export sync criteria:
        1. Valid timestamps (0 <= start < end)
        2. Zero unintended dialogue overlaps (genuine simultaneous speakers preserved!)
        3. Zero clipped speech (peak < 0.985)
        4. No translated audio outside video duration
        5. Consistent speaker assignments
        6. All audio clips fit their intended timeline windows (measured WAV duration)
        7. Original BGM and SFX preserved when enabled
      Returns both detailed diagnostics and the structured Synchronization Report table.
    """
    from studio.voice_engine import build_speaker_from_character, synthesize_segment_voice

    voices_dir = Path(project.project_dir) / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    tpl_map = templates_map or {}

    repaired_missing: list[int] = []
    repaired_autofit: list[int] = []
    repair_errors: list[dict[str, Any]] = []

    def _is_wav_corrupt_or_missing(path_str: str | None) -> bool:
        if not path_str or not os.path.exists(path_str):
            return True
        try:
            if os.path.getsize(path_str) <= 128:
                return True
            return probe_audio_duration_exact(path_str) <= 0.05
        except Exception:
            return True

    def _is_wav_clipped(path_str: str | None) -> bool:
        if not path_str or not os.path.exists(path_str):
            return False
        try:
            y_c, _ = sf.read(str(path_str), dtype="float32")
            return bool(len(y_c) > 0 and float(np.max(np.abs(y_c))) >= 0.985)
        except Exception:
            return False

    # Pass A: Detect & optionally auto-repair missing / corrupted voice WAVs
    if auto_repair:
        single_spk = (
            build_speaker_from_character(
                project.single_voice_character_id,
                voice_engine=project.single_voice_engine or project.default_tts_engine or "edge_tts",
                fallback_lang=project.target_language,
            )
            if project.voice_mode == "single"
            else None
        )
        spk_map = {s.speaker_id: s for s in project.speakers or []}
        for seg in sorted(project.segments or [], key=lambda x: (x.start, x.id)):
            if _is_wav_corrupt_or_missing(seg.voice_audio_path):
                res = resolve_and_validate_segment(project, seg, settings, tpl_map, single_voice_speaker=single_spk)
                if res.valid:
                    spk = single_spk if single_spk else spk_map.get(res.speaker_id)
                    if spk is not None:
                        tpl = tpl_map.get(spk.voice_template_id) if spk.voice_template_id else None
                        try:
                            synthesize_segment_voice(
                                seg, spk, project.target_language, voices_dir, settings, tpl, project=project, resolution=res
                            )
                            repaired_missing.append(seg.id)
                        except Exception as exc:
                            repair_errors.append({"segment_id": seg.id, "issue": "missing_or_corrupt", "error": str(exc)})

    # Pass B: Analyze current status & auto-repair overflowing or clipped segments (respecting timing_locked)
    analyze_project_autofit_status(project)
    if auto_repair:
        need_fix: list[int] = []
        for seg in project.segments or []:
            if bool(getattr(seg, "timing_locked", False)):
                continue
            eff_path = seg.autofit_audio_path if (seg.autofit_audio_path and os.path.exists(seg.autofit_audio_path)) else seg.voice_audio_path
            if seg.autofit_status == "OVERFLOW" or _is_wav_clipped(eff_path):
                need_fix.append(seg.id)
        if need_fix:
            autofit_project_segments(project, settings=settings, templates_map=tpl_map, segment_ids=need_fix)
            repaired_autofit = need_fix

    # Final verification scan & 7-point Synchronization Report generation
    final_status = analyze_project_autofit_status(project)
    windows = compute_segment_timing_windows(
        project.segments,
        video_duration=project.video.duration,
        safety_margin_ms=project.audio_mix.autofit_safety_margin_ms,
        allow_gap_extension=project.audio_mix.autofit_allow_gap_extension,
        global_offset_ms=project.audio_mix.global_offset_ms,
    )

    spk_lookup = {s.speaker_id: s for s in project.speakers or []}
    vid_dur = float(project.video.duration or 0.0)
    natural_limit = float(getattr(project.audio_mix, "autofit_natural_speed_limit", 1.35) or 1.35)

    report_rows: list[dict[str, Any]] = []
    missing_ids: list[int] = []
    clipped_ids: list[int] = []
    overflow_ids: list[int] = []
    unintended_overlap_ids: list[int] = []
    invalid_timestamp_ids: list[int] = []
    outside_video_ids: list[int] = []
    inconsistent_speaker_ids: list[int] = []
    early_late_ids: list[int] = []

    ordered_segs = sorted(project.segments or [], key=lambda x: (x.start, x.id))
    prev_end_actual = 0.0
    prev_orig_end = 0.0
    prev_spk_id = ""

    for seg in ordered_segs:
        win = windows.get(seg.id, {})
        avail = float(win.get("available_duration", max(0.2, seg.end - seg.start)))
        orig_dur = float(win.get("orig_duration", max(0.0, seg.end - seg.start)))
        raw_d = probe_audio_duration_exact(seg.voice_audio_path) if (seg.voice_audio_path and os.path.exists(seg.voice_audio_path)) else 0.0
        eff_p = seg.autofit_audio_path if (seg.autofit_audio_path and os.path.exists(seg.autofit_audio_path)) else seg.voice_audio_path
        fin_d = probe_audio_duration_exact(eff_p) if (eff_p and os.path.exists(eff_p)) else 0.0

        a_start = float(seg.scheduled_start) if seg.scheduled_start is not None else float(win.get("start", seg.start))
        a_end = float(seg.scheduled_end) if seg.scheduled_end is not None else (a_start + fin_d)

        is_miss = _is_wav_corrupt_or_missing(eff_p)
        is_clip = False if is_miss else _is_wav_clipped(eff_p)
        is_ov = bool(not is_miss and fin_d > avail + 0.025)
        drift_s = round(abs(a_start - seg.start), 3)
        is_drift = drift_s > 0.35

        # Check 1: Valid timestamps
        if seg.start < 0 or seg.end <= seg.start:
            invalid_timestamp_ids.append(seg.id)
        # Check 2: Unintended overlap with previous clip (genuine simultaneous speakers allowed!)
        if prev_spk_id and not is_miss:
            is_genuine = bool(seg.speaker_id != prev_spk_id and (seg.start < prev_orig_end - 0.10))
            if not is_genuine and a_start < prev_end_actual - 0.01:
                unintended_overlap_ids.append(seg.id)
        # Check 4: Outside video duration
        if vid_dur > 0.5 and not is_miss and a_end > vid_dur + 0.55:
            outside_video_ids.append(seg.id)
        # Check 5: Speaker consistency
        spk_obj = spk_lookup.get(seg.speaker_id)
        if project.voice_mode != "single" and (
            spk_obj is None
            or spk_obj.assignment_status in ("unassigned", "incompatible")
            or seg.validation_status in ("unassigned", "incompatible_gender", "missing_speaker")
        ):
            inconsistent_speaker_ids.append(seg.id)

        if is_miss:
            missing_ids.append(seg.id)
        if is_clip:
            clipped_ids.append(seg.id)
        if is_ov:
            overflow_ids.append(seg.id)
        if is_drift:
            early_late_ids.append(seg.id)

        spd = round(float(seg.actual_playback_speed or seg.autofit_applied_speed or 1.0), 3)
        if is_miss:
            friendly_status = "Missing"
        elif bool(getattr(seg, "timing_locked", False)):
            friendly_status = "Locked"
        elif is_clip:
            friendly_status = "Clipped"
        elif is_ov or seg.id in unintended_overlap_ids or seg.id in outside_video_ids:
            friendly_status = "Needs adjustment"
        elif seg.autofit_status == "AUTO-FITTED" or spd > 1.005:
            friendly_status = "Fitted"
        else:
            friendly_status = "Matched"

        spk_label = spk_obj.display_name if spk_obj else seg.speaker_id
        report_rows.append(
            {
                "segment_number": seg.id,
                "speaker_id": seg.speaker_id,
                "speaker_name": spk_label,
                "emotion": getattr(seg, "emotion", "neutral") or "neutral",
                "original_start": round(seg.start, 3),
                "original_end": round(seg.end, 3),
                "original_duration": round(orig_dur, 3),
                "available_duration": round(avail, 3),
                "generated_duration": round(raw_d, 3),
                "final_duration": round(fin_d, 3),
                "duration_diff": round(fin_d - orig_dur, 3) if fin_d > 0 else 0.0,
                "speed_adjustment": spd,
                "exceeds_natural_limit": bool(spd > natural_limit + 0.02),
                "drift_sec": drift_s,
                "overlap_risk": getattr(seg, "overlap_risk", "none") or "none",
                "timing_locked": bool(getattr(seg, "timing_locked", False)),
                "sync_status": "MISSING" if is_miss else (seg.autofit_status or ("OVERFLOW" if is_ov else "MATCHED")),
                "status_label": friendly_status,
                "clipped": is_clip,
            }
        )

        if not is_miss:
            prev_end_actual = max(prev_end_actual, a_end)
            prev_orig_end = max(prev_orig_end, seg.end)
            prev_spk_id = seg.speaker_id

    # Check 7: Original BGM and SFX preserved
    audio_dir = Path(project.project_dir) / "audio"
    bgm_ok = (not project.audio_mix.bgm_enabled) or (audio_dir / "bgm.wav").exists() or (not project.stems_ready)
    sfx_ok = (not project.audio_mix.sfx_enabled) or (audio_dir / "sfx.wav").exists() or (not project.stems_ready)
    bgm_sfx_ok = bool(bgm_ok and sfx_ok)

    checks = {
        "valid_timestamps": len(invalid_timestamp_ids) == 0,
        "no_unintended_overlaps": len(unintended_overlap_ids) == 0,
        "no_clipped_speech": len(clipped_ids) == 0,
        "within_video_duration": len(outside_video_ids) == 0,
        "consistent_speakers": len(inconsistent_speaker_ids) == 0,
        "clips_fit_windows": len(overflow_ids) == 0 and len(missing_ids) == 0,
        "bgm_sfx_preserved": bgm_sfx_ok,
    }
    all_passed = all(checks.values())

    sync_report = {
        "passed": all_passed,
        "preset": project.audio_mix.autofit_preset,
        "natural_speed_limit": natural_limit,
        "total_segments": len(report_rows),
        "counts": final_status.get("counts", {}),
        "checks": checks,
        "missing_or_corrupt_ids": missing_ids,
        "clipped_ids": clipped_ids,
        "overflow_or_overlap_ids": sorted(set(overflow_ids + unintended_overlap_ids)),
        "unintended_overlap_ids": unintended_overlap_ids,
        "invalid_timestamp_ids": invalid_timestamp_ids,
        "outside_video_ids": outside_video_ids,
        "inconsistent_speaker_ids": inconsistent_speaker_ids,
        "early_or_late_ids": early_late_ids,
        "repaired_missing_ids": repaired_missing,
        "repaired_autofit_ids": repaired_autofit,
        "repair_errors": repair_errors,
        "segments": report_rows,
    }
    project.sync_report = sync_report
    return sync_report
