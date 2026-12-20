"""
Intelligent Multi-Speaker Character Detection, Acoustic Profiling,
Overlap Detection, Voice Library Matching, and Manual Speaker Management.

Architecture:
  - Optional pyannote.audio backend when installed & HF token configured
  - High-precision local acoustic voice-embedding diarizer (noise/BGM-resilient
    band-pass filtering + speech-frame energy gating + MFCC C1..C19 + Delta-MFCC +
    Formant-band ratios + Spectral Contrast + Log-F0 statistics)
  - 3-class voice gender presentation: female | male | uncertain with high/medium/low confidence
  - Global timeline clustering so returning speakers keep the same Speaker ID
  - Temporal overlap detection across dialogue segments
  - Intelligent SQLite Voice Character Library matcher (never silently assigns incompatible gender)
  - Full Manual Mode operations: Add, Delete, Merge duplicate speakers, Split merged speakers
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import librosa
import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from studio.config import FALLBACK_VOICE_POOLS, SPEAKER_COLORS
from studio.logging_utils import get_logger
from studio.models import Project, Segment, SpeakerProfile

log = get_logger("speakers")


# ---------------------------------------------------------------------------
# Band-pass & Speech-Gated Acoustic Voice Embedding Extraction
# ---------------------------------------------------------------------------
def _bandpass_speech(y: np.ndarray, sr: int) -> np.ndarray:
    """Filter out sub-bass rumble (<85Hz) and high-frequency hiss/cymbals (>7400Hz)."""
    if len(y) < 64:
        return y
    nyq = 0.5 * sr
    low = min(0.45, max(0.005, 85.0 / nyq))
    high = min(0.96, max(low + 0.05, 7400.0 / nyq))
    try:
        sos = butter(4, [low, high], btype="bandpass", output="sos")
        return sosfiltfilt(sos, y).astype(np.float32)
    except Exception:
        return y.astype(np.float32)


def _extract_segment_acoustic_features(y: np.ndarray, sr: int) -> tuple[np.ndarray | None, dict[str, float]]:
    """
    Extract noise-resilient speaker timbre embedding + vocal characteristics.
    Returns (embedding_vector_or_None, stats_dict).
    """
    empty_stats = {"f0_med": 0.0, "f0_iqr": 0.0, "centroid": 0.0, "energy_db": -60.0, "voiced_ratio": 0.0}
    if len(y) < int(sr * 0.25):
        return None, empty_stats

    y_bp = _bandpass_speech(y, sr)
    y_trim, _ = librosa.effects.trim(y_bp, top_db=24)
    if len(y_trim) < int(sr * 0.20):
        y_trim = y_bp

    rms = float(np.sqrt(np.mean(y_trim**2) + 1e-12))
    if rms < 1e-4:
        return None, empty_stats
    energy_db = round(float(20.0 * np.log10(rms)), 1)

    y_norm = y_trim / (np.max(np.abs(y_trim)) + 1e-7)

    # 1. Pitch F0 via YIN across human speech range (65Hz - 380Hz)
    f0_med = 0.0
    f0_iqr = 0.0
    voiced_ratio = 0.0
    try:
        f0 = librosa.yin(y_norm, fmin=65, fmax=380, sr=sr, frame_length=1024, hop_length=256)
        energy = librosa.feature.rms(y=y_norm, frame_length=1024, hop_length=256)[0]
        min_len = min(len(f0), len(energy))
        if min_len >= 3:
            e_thresh = float(np.percentile(energy[:min_len], 38))
            voiced_mask = (f0[:min_len] > 72) & (f0[:min_len] < 355) & (energy[:min_len] >= e_thresh)
            voiced_f0 = f0[:min_len][voiced_mask]
            voiced_ratio = float(len(voiced_f0)) / float(min_len)
            if len(voiced_f0) >= 3:
                f0_med = float(np.median(voiced_f0))
                f0_iqr = float(np.percentile(voiced_f0, 75) - np.percentile(voiced_f0, 25))
    except Exception:
        pass

    # 2. Speech-frame energy gating so BGM in silent pauses doesn't corrupt timbre
    mfcc = librosa.feature.mfcc(y=y_norm, sr=sr, n_mfcc=20, n_fft=512, hop_length=160)
    frame_e = librosa.feature.rms(y=y_norm, frame_length=512, hop_length=160)[0]
    m_len = min(mfcc.shape[1], len(frame_e))
    mfcc = mfcc[:, :m_len]
    frame_e = frame_e[:m_len]
    speech_mask = frame_e >= float(np.percentile(frame_e, 40)) if m_len >= 5 else np.ones(m_len, dtype=bool)
    if not np.any(speech_mask):
        speech_mask = np.ones(m_len, dtype=bool)

    # Drop C0 (loudness) so volume/BGM changes never split the same speaker
    mfcc_timbre = mfcc[1:, speech_mask]
    mfcc_mean = np.mean(mfcc_timbre, axis=1)
    mfcc_std = np.std(mfcc_timbre, axis=1)

    if mfcc_timbre.shape[1] >= 5:
        delta = librosa.feature.delta(mfcc_timbre, width=min(5, mfcc_timbre.shape[1] | 1))
        delta_mean = np.mean(delta, axis=1)
    else:
        delta_mean = np.zeros_like(mfcc_mean)

    # 3. Formant-band spectral energy ratios (separate vocal tract length & similar voices!)
    S = np.abs(librosa.stft(y_norm, n_fft=512, hop_length=160))[:, :m_len][:, speech_mask]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    total_spec = float(np.sum(S) + 1e-8)
    b1 = float(np.sum(S[(freqs >= 250) & (freqs < 850), :])) / total_spec
    b2 = float(np.sum(S[(freqs >= 850) & (freqs < 2100), :])) / total_spec
    b3 = float(np.sum(S[(freqs >= 2100) & (freqs < 3800), :])) / total_spec
    b4 = float(np.sum(S[(freqs >= 3800) & (freqs < 7200), :])) / total_spec

    centroid = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(S=S, sr=sr)))
    try:
        contrast = np.mean(librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=5), axis=1)
    except Exception:
        contrast = np.zeros(6, dtype=np.float32)

    log_f0 = float(np.log2(max(70.0, f0_med) / 150.0)) if f0_med > 0 else 0.0

    # Crisp 39-dim speaker timbre embedding (weights applied AFTER standardization!)
    emb = np.concatenate([
        mfcc_mean,          # 0..18  (19 dims): core vocal-tract timbre (C1..C19)
        contrast,           # 19..24 (6 dims): harmonic vs noise spectral contrast
        np.array([
            b1, b2, b3, b4, # 25..28 (4 dims): formant-band energy ratios
            log_f0,         # 29     (1 dim):  log pitch register
            centroid,       # 30     (1 dim):  spectral brightness
            bandwidth,      # 31     (1 dim):  vocal tract bandwidth
        ]),
        mfcc_std[:7],       # 32..38 (7 dims): low-order articulation spread
    ]).astype(np.float32)

    stats = {
        "f0_med": round(f0_med, 1),
        "f0_iqr": round(f0_iqr, 1),
        "centroid": round(centroid, 1),
        "energy_db": energy_db,
        "voiced_ratio": round(voiced_ratio, 2),
    }
    return emb, stats


def classify_gender_from_acoustics(
    f0_values: list[float],
    centroids: list[float],
    total_duration: float = 0.0,
) -> tuple[str, float, str, float]:
    """
    3-class acoustic voice gender presentation classifier:
      - 'female' (high/medium confidence)
      - 'male' (high/medium confidence)
      - 'uncertain' (low/medium confidence when in ambiguous 148-172Hz zone or insufficient voiced frames)
    Returns (gender_presentation, confidence_0_to_1, confidence_level, median_f0_hz).
    """
    valid_f0 = [v for v in f0_values if 72.0 <= v <= 355.0]
    avg_cent = float(np.median(centroids)) if centroids else 1500.0

    if not valid_f0:
        return "uncertain", 0.42, "low", 0.0

    med_f0 = float(np.median(valid_f0))
    dur_bonus = 0.05 if total_duration >= 4.0 else (-0.06 if total_duration < 1.2 else 0.0)

    # Clear Female register (>= 175 Hz)
    if med_f0 >= 175.0:
        conf = max(0.55, min(0.98, 0.76 + (med_f0 - 175.0) / 135.0 + dur_bonus))
        level = "high" if conf >= 0.78 else "medium"
        return "female", round(conf, 2), level, round(med_f0, 1)

    # Clear Male register (<= 145 Hz)
    if med_f0 <= 145.0:
        conf = max(0.55, min(0.98, 0.76 + (145.0 - med_f0) / 105.0 + dur_bonus))
        level = "high" if conf >= 0.78 else "medium"
        return "male", round(conf, 2), level, round(med_f0, 1)

    # Ambiguous overlap zone (145 Hz - 175 Hz): classify as uncertain if close to center (152-168Hz)
    if 152.0 <= med_f0 <= 168.0:
        conf = round(max(0.35, min(0.58, 0.50 + dur_bonus)), 2)
        return "uncertain", conf, "low", round(med_f0, 1)

    # Mildly leaning female (168 - 175Hz) or male (145 - 152Hz) -> medium confidence
    if med_f0 > 168.0:
        conf = round(max(0.58, min(0.75, 0.64 + (0.04 if avg_cent > 1750 else -0.04) + dur_bonus)), 2)
        return "female", conf, "medium", round(med_f0, 1)

    conf = round(max(0.58, min(0.75, 0.64 + (0.04 if avg_cent < 1650 else -0.04) + dur_bonus)), 2)
    return "male", conf, "medium", round(med_f0, 1)


def summarize_voice_characteristics(f0_med: float, f0_iqr: float, centroid: float, energy_db: float, gender: str) -> dict[str, Any]:
    """Produce human-readable voice characteristic descriptors for UI & library matching."""
    if centroid >= 2000:
        brightness = "Bright"
    elif centroid <= 1350:
        brightness = "Warm"
    else:
        brightness = "Balanced"

    if f0_med == 0:
        pitch_band = "Unknown"
    elif gender == "female":
        pitch_band = "High" if f0_med >= 225 else ("Low-Alto" if f0_med < 190 else "Mid-Female")
    elif gender == "male":
        pitch_band = "Deep" if f0_med <= 115 else ("Tenor" if f0_med >= 135 else "Baritone")
    else:
        pitch_band = "Mid-Range"

    if f0_iqr >= 35:
        estimated_style = "Emotional"
    elif brightness == "Warm" and f0_iqr < 20:
        estimated_style = "Documentary"
    elif brightness == "Bright":
        estimated_style = "Friendly"
    else:
        estimated_style = "Natural"

    tone_summary = f"{brightness} {pitch_band}" if pitch_band != "Unknown" else brightness
    return {
        "avg_pitch_hz": round(f0_med, 1),
        "pitch_range_hz": round(f0_iqr, 1),
        "spectral_centroid_hz": round(centroid, 1),
        "energy_db": round(energy_db, 1),
        "brightness": brightness,
        "pitch_band": pitch_band,
        "tone_summary": tone_summary,
        "estimated_style": estimated_style,
    }


# ---------------------------------------------------------------------------
# Overlap Detection Across Dialogue Timeline
# ---------------------------------------------------------------------------
def detect_overlapping_segments(segments: list[Segment], min_overlap_sec: float = 0.05) -> int:
    """
    Identify temporally overlapping dialogue segments (e.g. two speakers talking simultaneously).
    Updates overlap_detected & overlap_with on each Segment and returns count of overlapping segments.
    """
    for s in segments:
        s.overlap_detected = False
        s.overlap_with = []

    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    for i in range(len(ordered)):
        a = ordered[i]
        for j in range(i + 1, len(ordered)):
            b = ordered[j]
            if b.start >= a.end - min_overlap_sec:
                break
            overlap_dur = min(a.end, b.end) - max(a.start, b.start)
            if overlap_dur >= min_overlap_sec:
                a.overlap_detected = True
                b.overlap_detected = True
                if b.id not in a.overlap_with:
                    a.overlap_with.append(b.id)
                if a.id not in b.overlap_with:
                    b.overlap_with.append(a.id)

    return sum(1 for s in segments if s.overlap_detected)


# ---------------------------------------------------------------------------
# Optional pyannote.audio Integration Hook
# ---------------------------------------------------------------------------
def _try_pyannote_diarization(audio_path: str | Path, segments: list[Segment], num_speakers: int | None) -> list[int] | None:
    """
    Use pyannote.audio speaker diarization pipeline if installed AND HF_TOKEN is configured.
    Falls back cleanly to our high-precision local embedding diarizer otherwise.
    """
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or ""
    if not token:
        return None
    try:
        from pyannote.audio import Pipeline  # type: ignore

        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)
        diar = pipe(str(audio_path), num_speakers=num_speakers) if num_speakers else pipe(str(audio_path))
        turns = [(turn.start, turn.end, spk) for turn, _, spk in diar.itertracks(yield_label=True)]
        if not turns:
            return None

        spk_to_idx: dict[str, int] = {}
        labels: list[int] = []
        for seg in segments:
            best_spk = None
            best_ov = 0.0
            for t0, t1, spk in turns:
                ov = max(0.0, min(seg.end, t1) - max(seg.start, t0))
                if ov > best_ov:
                    best_ov = ov
                    best_spk = spk
            if best_spk is None:
                labels.append(0)
            else:
                if best_spk not in spk_to_idx:
                    spk_to_idx[best_spk] = len(spk_to_idx)
                labels.append(spk_to_idx[best_spk])
        log.info("pyannote.audio diarization succeeded with %d speakers", len(spk_to_idx))
        return labels
    except Exception as exc:
        log.debug("pyannote.audio not active (%s); using local acoustic embedding diarizer.", exc)
        return None


# ---------------------------------------------------------------------------
# Intelligent Voice Character Library Matching & Compatibility Check
# ---------------------------------------------------------------------------
def pick_fallback_voice_for_speaker(target_lang: str, gender: str, same_gender_index: int) -> tuple[str, int, int]:
    """Strictly enforce Female -> Female and Male -> Male voice mapping."""
    pool_lang = FALLBACK_VOICE_POOLS.get(target_lang) or FALLBACK_VOICE_POOLS.get("en")
    g_key = "female" if gender == "female" else "male"
    voices = pool_lang.get(g_key) or FALLBACK_VOICE_POOLS["en"][g_key]
    entry = voices[same_gender_index % len(voices)]
    return str(entry["id"]), int(entry.get("pitch", 0)), int(entry.get("rate", 0))


def evaluate_speaker_compatibility(spk: SpeakerProfile, char_obj: dict[str, Any] | None) -> tuple[str, bool, str]:
    """
    Evaluate whether a speaker's current voice assignment is compatible, unassigned, or needs review.
    Returns (assignment_status, needs_review, recommendation).
    """
    if spk.gender == "uncertain":
        return (
            "needs_review",
            True,
            "Uncertain gender presentation — confirm Female/Male or clone the original voice before dubbing.",
        )

    if not spk.voice_character_id:
        if spk.reference_audio_path and spk.voice_engine == "voxcpm2":
            # VoxCPM2 direct voice cloning from original speaker audio is valid!
            needs_rev = spk.confidence_level == "low"
            return ("assigned", needs_rev, spk.recommendation or "")
        return (
            "unassigned",
            True,
            spk.recommendation or f"No {spk.gender} AI character assigned yet — select one from Voice Library or clone.",
        )

    if char_obj:
        cg = str(char_obj.get("gender", "")).lower()
        if cg in ("female", "male") and spk.gender in ("female", "male") and cg != spk.gender:
            if spk.manual_override:
                return ("incompatible", False, f"Manual override active: {spk.gender} speaker using {cg} character '{char_obj.get('name')}'.")
            return (
                "incompatible",
                True,
                f"Incompatible voice: detected {spk.gender} speaker assigned {cg} character '{char_obj.get('name')}'.",
            )

    needs_rev = (spk.confidence_level == "low") and not spk.manual_override
    return ("assigned", needs_rev, spk.recommendation or "")


def assign_distinct_speaker_voices(
    speakers: list[SpeakerProfile],
    target_language: str,
    preferred_engine: str = "voxcpm2",
    force_reassign: bool = False,
) -> list[SpeakerProfile]:
    """
    Intelligently search the SQLite Voice Character Library and assign distinguishable,
    gender-compatible characters to every speaker:
      - Original female -> Female AI character
      - Original male -> Male AI character
      - Uncertain -> NEVER silently assign an incompatible voice; flag needs_review!
      - Respects manual_override unless force_reassign=True
    """
    from studio.voice_library import get_character, match_best_character_for_speaker

    used_char_ids: set[str] = set()
    # Reserve already manually-overridden characters first so auto-matching picks distinct ones
    for spk in speakers:
        if spk.manual_override and spk.voice_character_id and not force_reassign:
            used_char_ids.add(spk.voice_character_id)

    female_idx = 0
    male_idx = 0

    for spk in speakers:
        if spk.manual_override and not force_reassign:
            c_obj = get_character(spk.voice_character_id) if spk.voice_character_id else None
            spk.assigned_character_name = c_obj["name"] if c_obj else spk.assigned_character_name
            st, nr, rec = evaluate_speaker_compatibility(spk, c_obj)
            spk.assignment_status = st
            spk.needs_review = nr
            if rec:
                spk.recommendation = rec
            continue

        if spk.gender == "uncertain":
            # Never silently guess an opposite/incompatible character for an uncertain speaker!
            spk.voice_character_id = None
            spk.assigned_character_name = ""
            spk.assignment_status = "needs_review"
            spk.needs_review = True
            spk.recommendation = (
                "Voice presentation is uncertain (borderline pitch). "
                "Confirm Female/Male in Speaker Manager or clone original speaker with VoxCPM2."
            )
            if not spk.voice_engine:
                spk.voice_engine = preferred_engine
            continue

        idx = female_idx if spk.gender == "female" else male_idx
        fb_id, pitch, rate = pick_fallback_voice_for_speaker(target_language, spk.gender, idx)
        if spk.gender == "female":
            female_idx += 1
        else:
            male_idx += 1

        best_char, _score, rec_note = match_best_character_for_speaker(
            target_lang=target_language,
            gender=spk.gender,
            avg_pitch_hz=spk.avg_pitch_hz,
            voice_characteristics=spk.voice_characteristics,
            used_character_ids=used_char_ids,
        )

        if best_char:
            used_char_ids.add(str(best_char["id"]))
            spk.voice_character_id = str(best_char["id"])
            spk.assigned_character_name = str(best_char["name"])
            spk.fallback_voice_id = str(best_char.get("edge_voice_id") or fb_id)
            spk.pitch_shift_hz = int(best_char.get("pitch_hz", pitch))
            spk.rate_percent = int(best_char.get("rate_percent", rate))
            spk.recommendation = rec_note
            spk.assignment_status = "assigned"
            spk.needs_review = (spk.confidence_level == "low")
        else:
            spk.voice_character_id = None
            spk.assigned_character_name = ""
            spk.fallback_voice_id = fb_id
            spk.pitch_shift_hz = pitch
            spk.rate_percent = rate
            spk.assignment_status = "unassigned"
            spk.needs_review = True
            spk.recommendation = rec_note or f"No compatible {spk.gender} character in library — recommend cloning with VoxCPM2."

        if not spk.voice_engine:
            spk.voice_engine = preferred_engine
        if not spk.voxcpm_style_prompt:
            tone = spk.voice_characteristics.get("tone_summary", "natural clear").lower()
            spk.voxcpm_style_prompt = f"{tone} {spk.gender} voice, expressive conversational tone"

    return speakers


# ---------------------------------------------------------------------------
# Reference Audio Extraction for VoxCPM2 Cloning
# ---------------------------------------------------------------------------
def _extract_best_speaker_reference(
    y_vocals: np.ndarray,
    sr: int,
    spk_segments: list[Segment],
    out_wav: Path,
    target_min_sec: float = 4.0,
    target_max_sec: float = 9.0,
) -> tuple[str | None, str]:
    """Extract the cleanest 4-9s vocal reference sample for VoxCPM2 cloning."""
    candidates = []
    for seg in spk_segments:
        dur = seg.end - seg.start
        if dur < 0.6:
            continue
        s_idx = max(0, int(seg.start * sr))
        e_idx = min(len(y_vocals), int(seg.end * sr))
        clip = y_vocals[s_idx:e_idx]
        if len(clip) < int(sr * 0.45):
            continue
        rms = float(np.sqrt(np.mean(clip**2)))
        if rms < 0.003:
            continue
        # Penalize overlapping segments so reference audio stays pure single-speaker!
        ov_penalty = 0.35 if seg.overlap_detected else 0.0
        length_score = 1.0 - min(1.0, abs(dur - 5.5) / 6.0)
        score = length_score * 0.55 + seg.confidence * 0.30 + min(1.0, rms * 8.0) * 0.15 - ov_penalty
        candidates.append((score, dur, seg, clip))

    if not candidates:
        return None, ""

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_dur, best_seg, best_clip = candidates[0]
    chosen_clips: list[np.ndarray] = []
    chosen_texts: list[str] = []
    accum_dur = 0.0

    if best_dur >= 3.5:
        max_samples = int(target_max_sec * sr)
        chosen_clips.append(best_clip[:max_samples])
        chosen_texts.append(best_seg.original_text.strip())
    else:
        silence_gap = np.zeros(int(sr * 0.18), dtype=np.float32)
        for _, dur, seg, clip in candidates:
            if accum_dur >= target_min_sec and accum_dur + dur > target_max_sec:
                break
            chosen_clips.append(clip)
            chosen_clips.append(silence_gap)
            chosen_texts.append(seg.original_text.strip())
            accum_dur += dur + 0.18
            if accum_dur >= target_max_sec - 0.5:
                break

    if not chosen_clips:
        return None, ""

    ref_audio = np.concatenate(chosen_clips).astype(np.float32)
    try:
        ref_trimmed, _ = librosa.effects.trim(ref_audio, top_db=28)
        if len(ref_trimmed) >= int(sr * 1.0):
            ref_audio = ref_trimmed
    except Exception:
        pass
    peak = float(np.max(np.abs(ref_audio)))
    if peak > 0.01:
        ref_audio = (ref_audio / peak) * 0.88

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), ref_audio, sr)
    return str(out_wav), " ".join(t for t in chosen_texts if t).strip()


# ---------------------------------------------------------------------------
# Main Diarization & Automatic Character Detection Pipeline
# ---------------------------------------------------------------------------
def _cluster_embeddings_auto(
    X_raw: np.ndarray,
    valid_f0s: list[float],
    num_speakers: int | None,
    max_speakers: int,
) -> tuple[np.ndarray, int]:
    """
    Cluster segment embeddings cleanly across the full video timeline:
      - Accurately keeps single-speaker videos as 1 cluster (no false splits)
      - Separates 2..8 speakers including 3F+2M and similar-timbre voices
      - Merges recurring speakers appearing at the start & end into one ID
    """
    n = X_raw.shape[0]
    if n < 2:
        return np.zeros(n, dtype=int), 1

    # Standardize first, THEN apply domain weights (so weights aren't cancelled by StandardScaler!)
    X_std = StandardScaler().fit_transform(X_raw)
    X_std[:, 0:19] *= 1.45   # core vocal-tract MFCC C1..C19
    X_std[:, 19:25] *= 0.65  # spectral contrast
    X_std[:, 25:29] *= 1.35  # formant-band energy ratios (separates similar-pitch voices!)
    X_std[:, 29] *= 2.20     # log_f0 pitch register
    X_std[:, 30:32] *= 0.90  # spectral centroid & bandwidth
    X_std[:, 32:] *= 0.25    # articulation spread (low weight to avoid noise)
    norms = np.linalg.norm(X_std, axis=1, keepdims=True) + 1e-8
    X = X_std / norms

    upper_k = min(max_speakers, n - 1, 8)
    if num_speakers is not None and num_speakers >= 1:
        best_k = min(num_speakers, n)
        if best_k <= 1:
            return np.zeros(n, dtype=int), 1
        clust = AgglomerativeClustering(n_clusters=best_k, metric="cosine", linkage="average")
        return clust.fit_predict(X), best_k

    if upper_k < 2:
        return np.zeros(n, dtype=int), 1

    # Single-speaker homogeneity guard (prevents over-splitting 1 male or 1 female speaker!)
    nz_f0 = [v for v in valid_f0s if 72.0 <= v <= 355.0]
    f0_spread = float(np.percentile(nz_f0, 90) - np.percentile(nz_f0, 10)) if len(nz_f0) >= 3 else 0.0

    # Check raw unstandardized timbre spread (StandardScaler inflates noise when all segments are 1 identical speaker!)
    raw_mfcc = X_raw[:, :19]
    raw_mfcc_norm = raw_mfcc / (np.linalg.norm(raw_mfcc, axis=1, keepdims=True) + 1e-8)
    raw_p90 = float(np.percentile(pdist(raw_mfcc_norm, metric="cosine"), 90)) if len(raw_mfcc_norm) >= 2 else 0.0
    if raw_p90 < 0.035 and f0_spread < 28.0:
        return np.zeros(n, dtype=int), 1

    best_k = 1
    best_score = 0.22  # Calibrated threshold to split only genuinely distinct voices
    best_labels = np.zeros(n, dtype=int)

    for k in range(2, upper_k + 1):
        try:
            clust = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
            cand = clust.fit_predict(X)
            counts = np.bincount(cand)
            # Avoid single-utterance splinter noise when there are many segments
            if np.min(counts) == 1 and n >= 7 and k > 2:
                continue
            sil = float(silhouette_score(X, cand, metric="cosine"))
            if sil > best_score:
                best_score = sil
                best_k = k
                best_labels = cand
        except Exception:
            continue

    return best_labels, best_k


def diarize_and_match_speakers(
    vocals_wav_path: str | Path,
    segments: list[Segment],
    voices_dir: Path,
    target_language: str = "km",
    preferred_engine: str = "voxcpm2",
    num_speakers: int | None = None,
    max_speakers: int = 8,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[list[Segment], list[SpeakerProfile]]:
    """
    Automatically discover every distinct speaking character in the original video,
    detect overlapping speech, classify gender presentation (female/male/uncertain)
    with confidence levels, extract clean voice references & embeddings, and
    intelligently match each speaker to the SQLite Voice Character Library.
    """
    if not segments:
        return segments, []

    if progress_cb:
        progress_cb(8.0, "Detecting overlapping dialogue & preparing audio...")

    overlap_cnt = detect_overlapping_segments(segments)

    y, sr = sf.read(str(vocals_wav_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)

    if sr != 16000:
        y_16k = soxr.resample(y, sr, 16000, quality="LQ").astype(np.float32)
        sr_16k = 16000
    else:
        y_16k = y
        sr_16k = sr

    def _feat_for_seg(seg: Segment):
        s_i = max(0, int(seg.start * sr_16k))
        e_i = min(len(y_16k), int(seg.end * sr_16k))
        return _extract_segment_acoustic_features(y_16k[s_i:e_i], sr_16k)

    with ThreadPoolExecutor(max_workers=min(8, max(2, len(segments)))) as pool:
        feat_results = list(pool.map(_feat_for_seg, segments))

    embeddings: list[np.ndarray | None] = [r[0] for r in feat_results]
    seg_stats: list[dict[str, float]] = [r[1] for r in feat_results]
    f0s: list[float] = [s["f0_med"] for s in seg_stats]
    centroids: list[float] = [s["centroid"] for s in seg_stats]

    if progress_cb:
        progress_cb(52.0, f"Extracted voice embeddings for {len(segments)} segments...")

    # Try pyannote.audio first if available + authorized; otherwise use our local embedding clusterer
    pyannote_labels = _try_pyannote_diarization(vocals_wav_path, segments, num_speakers)
    valid_indices = [i for i, e in enumerate(embeddings) if e is not None]

    if pyannote_labels is not None and len(pyannote_labels) == len(segments):
        labels = pyannote_labels
        seg_confidences = [0.90] * len(segments)
    elif len(valid_indices) < 2:
        labels = [0] * len(segments)
        seg_confidences = [0.80] * len(segments)
    else:
        X_raw = np.vstack([embeddings[i] for i in valid_indices])
        valid_f0s = [f0s[i] for i in valid_indices]
        valid_labels, best_k = _cluster_embeddings_auto(X_raw, valid_f0s, num_speakers, max_speakers)

        # Compute per-segment cosine similarity confidence to its assigned cluster centroid
        X_std = StandardScaler().fit_transform(X_raw)
        X_norm = X_std / (np.linalg.norm(X_std, axis=1, keepdims=True) + 1e-8)
        cluster_centers = {
            cid: np.mean(X_norm[valid_labels == cid], axis=0)
            for cid in range(best_k)
        }
        for cid, vec in cluster_centers.items():
            cluster_centers[cid] = vec / (np.linalg.norm(vec) + 1e-8)

        labels = [-1] * len(segments)
        seg_confidences = [0.65] * len(segments)
        for pos, seg_idx in enumerate(valid_indices):
            lb = int(valid_labels[pos])
            labels[seg_idx] = lb
            sim = float(np.dot(X_norm[pos], cluster_centers[lb]))
            seg_confidences[seg_idx] = round(max(0.45, min(0.99, (sim + 1.0) * 0.5)), 2)

        # Fill any short/unvoiced segments from closest neighboring segment
        for i in range(len(segments)):
            if labels[i] == -1:
                if i > 0 and labels[i - 1] != -1:
                    labels[i] = labels[i - 1]
                else:
                    labels[i] = next((labels[j] for j in range(i + 1, len(segments)) if labels[j] != -1), 0)

    # Chronologically order Speaker IDs by first appearance (SPEAKER_01, SPEAKER_02, ...)
    first_seen_order: list[int] = []
    for lb in labels:
        if lb not in first_seen_order:
            first_seen_order.append(lb)
    remap = {old_lb: f"SPEAKER_{idx + 1:02d}" for idx, old_lb in enumerate(first_seen_order)}

    for seg, lb, sconf in zip(segments, labels, seg_confidences):
        seg.speaker_id = remap[lb]
        seg.speaker_confidence = sconf

    if progress_cb:
        progress_cb(72.0, f"Found {len(first_seen_order)} speaker(s); building profiles & matching Voice Library...")

    # Build comprehensive SpeakerProfile objects
    speakers: list[SpeakerProfile] = []
    for order_idx, old_lb in enumerate(first_seen_order):
        spk_id = remap[old_lb]
        spk_indices = [i for i, s in enumerate(segments) if s.speaker_id == spk_id]
        spk_segs = [segments[i] for i in spk_indices]

        spk_f0s = [f0s[i] for i in spk_indices if f0s[i] > 0]
        spk_iqrs = [seg_stats[i]["f0_iqr"] for i in spk_indices if seg_stats[i]["f0_iqr"] > 0]
        spk_cents = [centroids[i] for i in spk_indices if centroids[i] > 0]
        spk_energies = [seg_stats[i]["energy_db"] for i in spk_indices]
        spk_embs = [embeddings[i] for i in spk_indices if embeddings[i] is not None]

        first_app = round(min(s.start for s in spk_segs), 2)
        last_app = round(max(s.end for s in spk_segs), 2)
        total_dur = round(sum(max(0.0, s.end - s.start) for s in spk_segs), 2)

        gender, g_conf, conf_level, med_f0 = classify_gender_from_acoustics(spk_f0s, spk_cents, total_dur)
        med_iqr = float(np.median(spk_iqrs)) if spk_iqrs else 0.0
        med_cent = float(np.median(spk_cents)) if spk_cents else 1500.0
        med_energy = float(np.median(spk_energies)) if spk_energies else -25.0

        voice_chars = summarize_voice_characteristics(med_f0, med_iqr, med_cent, med_energy, gender)
        compact_emb = (
            [round(float(v), 4) for v in np.mean(np.vstack(spk_embs), axis=0)[:16]]
            if spk_embs
            else []
        )

        ref_wav_path, ref_text = _extract_best_speaker_reference(
            y,
            sr,
            spk_segs,
            voices_dir / f"{spk_id.lower()}_ref.wav",
        )

        color = SPEAKER_COLORS[order_idx % len(SPEAKER_COLORS)]
        if order_idx == 0 and gender == "male":
            color = "#3b82f6"
        elif order_idx == 0 and gender == "female":
            color = "#ec4899"
        elif gender == "uncertain":
            color = "#f59e0b"

        g_label = "Female" if gender == "female" else ("Male" if gender == "male" else "Uncertain")
        speakers.append(
            SpeakerProfile(
                speaker_id=spk_id,
                display_name=f"Speaker {order_idx + 1} ({g_label})",
                detected_gender=gender,
                gender=gender,
                gender_confidence=g_conf,
                confidence_level=conf_level,
                avg_pitch_hz=med_f0,
                first_appearance=first_app,
                last_appearance=last_app,
                segment_count=len(spk_segs),
                total_duration=total_dur,
                voice_characteristics=voice_chars,
                voice_embedding=compact_emb,
                color=color,
                reference_audio_path=ref_wav_path,
                reference_text=ref_text,
                voice_engine=preferred_engine,
                voxcpm_mode="clone" if ref_wav_path else "voice_design",
                needs_review=(gender == "uncertain" or conf_level == "low"),
            )
        )

    # Intelligently match every speaker to the SQLite Voice Character Library
    assign_distinct_speaker_voices(speakers, target_language, preferred_engine)

    spk_map = {s.speaker_id: s for s in speakers}
    for seg in segments:
        spk = spk_map.get(seg.speaker_id)
        if spk:
            seg.voice_assignment = f"{spk.voice_engine}:{spk.voice_character_id or spk.speaker_id}"

    if progress_cb:
        progress_cb(100.0, f"Detected {len(speakers)} speaker(s) ({overlap_cnt} overlapping segment(s)).")

    log.info(
        "Speaker detection complete: %s | overlaps=%d",
        [(s.speaker_id, s.gender, s.confidence_level, f"{s.avg_pitch_hz}Hz", s.segment_count) for s in speakers],
        overlap_cnt,
    )
    return segments, speakers


# ---------------------------------------------------------------------------
# Manual Speaker Management Operations (Add, Delete, Merge, Split, Review Summary)
# ---------------------------------------------------------------------------
def recompute_speaker_stats(project: Project) -> Project:
    """Recompute segment counts, durations, first/last appearance, overlaps & compatibility status."""
    from studio.voice_library import get_character

    detect_overlapping_segments(project.segments)
    for spk in project.speakers:
        s_segs = [s for s in project.segments if s.speaker_id == spk.speaker_id]
        spk.segment_count = len(s_segs)
        if s_segs:
            spk.first_appearance = round(min(s.start for s in s_segs), 2)
            spk.last_appearance = round(max(s.end for s in s_segs), 2)
            spk.total_duration = round(sum(max(0.0, s.end - s.start) for s in s_segs), 2)
        else:
            spk.first_appearance = 0.0
            spk.last_appearance = 0.0
            spk.total_duration = 0.0
        c_obj = get_character(spk.voice_character_id) if spk.voice_character_id else None
        spk.assigned_character_name = c_obj["name"] if c_obj else spk.assigned_character_name
        st, nr, rec = evaluate_speaker_compatibility(spk, c_obj)
        spk.assignment_status = st
        spk.needs_review = nr
        if rec:
            spk.recommendation = rec

    spk_map = {s.speaker_id: s for s in project.speakers}
    for seg in project.segments:
        spk = spk_map.get(seg.speaker_id)
        if spk:
            seg.voice_assignment = f"{spk.voice_engine}:{spk.voice_character_id or spk.speaker_id}"
    return project


def add_manual_speaker(
    project: Project,
    display_name: str = "",
    gender: str = "female",
    voice_character_id: str | None = None,
    voice_engine: str = "voxcpm2",
) -> SpeakerProfile:
    """Manually add a new speaker profile to the project."""
    existing_nums = []
    for s in project.speakers:
        try:
            existing_nums.append(int(s.speaker_id.split("_")[-1]))
        except Exception:
            pass
    next_num = (max(existing_nums) + 1) if existing_nums else 1
    spk_id = f"SPEAKER_{next_num:02d}"
    g = gender if gender in ("female", "male", "uncertain") else "female"
    color = SPEAKER_COLORS[(next_num - 1) % len(SPEAKER_COLORS)]
    g_lbl = "Female" if g == "female" else ("Male" if g == "male" else "Uncertain")

    spk = SpeakerProfile(
        speaker_id=spk_id,
        display_name=display_name.strip() or f"Speaker {next_num} ({g_lbl})",
        detected_gender=g,
        gender=g,
        gender_confidence=1.0 if g != "uncertain" else 0.5,
        confidence_level="high" if g != "uncertain" else "low",
        color=color,
        voice_engine=voice_engine,
        voxcpm_mode="voice_design",
        voice_character_id=voice_character_id,
        manual_override=True,
    )
    project.speakers.append(spk)
    if not voice_character_id and g in ("female", "male"):
        spk.manual_override = False
        assign_distinct_speaker_voices(project.speakers, project.target_language, voice_engine, force_reassign=False)
        spk.manual_override = True
    recompute_speaker_stats(project)
    return spk


def delete_speaker_profile(project: Project, speaker_id: str, reassign_to_id: str | None = None) -> bool:
    """Delete a speaker and safely reassign any orphaned segments to another speaker."""
    target = next((s for s in project.speakers if s.speaker_id == speaker_id), None)
    if not target:
        return False
    remaining = [s for s in project.speakers if s.speaker_id != speaker_id]
    fallback_id = reassign_to_id if any(s.speaker_id == reassign_to_id for s in remaining) else (remaining[0].speaker_id if remaining else "SPEAKER_01")
    for seg in project.segments:
        if seg.speaker_id == speaker_id:
            seg.speaker_id = fallback_id
    project.speakers = remaining
    recompute_speaker_stats(project)
    return True


def merge_speaker_profiles(project: Project, source_speaker_id: str, target_speaker_id: str) -> bool:
    """Merge duplicate speaker (source) into target speaker across all dialogue segments."""
    if source_speaker_id == target_speaker_id:
        return False
    src = next((s for s in project.speakers if s.speaker_id == source_speaker_id), None)
    tgt = next((s for s in project.speakers if s.speaker_id == target_speaker_id), None)
    if not src or not tgt:
        return False
    for seg in project.segments:
        if seg.speaker_id == source_speaker_id:
            seg.speaker_id = target_speaker_id
    tgt.manual_override = True
    project.speakers = [s for s in project.speakers if s.speaker_id != source_speaker_id]
    recompute_speaker_stats(project)
    return True


def split_speaker_profile(
    project: Project,
    speaker_id: str,
    segment_ids_for_new: list[int] | None = None,
    vocals_wav_path: str | Path | None = None,
    voices_dir: Path | None = None,
) -> SpeakerProfile | None:
    """
    Split an incorrectly merged speaker into two distinct speakers:
      - If segment_ids_for_new is provided, moves those exact segments to the new speaker.
      - Otherwise, runs 2-cluster acoustic embedding split on that speaker's segments (or half-split fallback).
    """
    src = next((s for s in project.speakers if s.speaker_id == speaker_id), None)
    if not src:
        return None
    spk_segs = [s for s in project.segments if s.speaker_id == speaker_id]
    if len(spk_segs) < 2:
        return None

    move_ids: set[int] = set()
    if segment_ids_for_new:
        move_ids = {sid for sid in segment_ids_for_new if any(s.id == sid for s in spk_segs)}

    if not move_ids and vocals_wav_path and os.path.exists(str(vocals_wav_path)):
        try:
            y, sr = sf.read(str(vocals_wav_path), dtype="float32")
            if y.ndim > 1:
                y = y.mean(axis=1)
            if sr != 16000:
                y = soxr.resample(y, sr, 16000, quality="LQ").astype(np.float32)
                sr = 16000
            embs = []
            valid_segs = []
            for seg in spk_segs:
                emb, _ = _extract_segment_acoustic_features(y[max(0, int(seg.start * sr)):min(len(y), int(seg.end * sr))], sr)
                if emb is not None:
                    embs.append(emb)
                    valid_segs.append(seg)
            if len(valid_segs) >= 2:
                X = StandardScaler().fit_transform(np.vstack(embs))
                lbls = AgglomerativeClustering(n_clusters=2, metric="cosine", linkage="average").fit_predict(X)
                move_ids = {valid_segs[i].id for i, lb in enumerate(lbls) if lb == 1}
        except Exception as exc:
            log.warning("Acoustic speaker split fallback: %s", exc)

    if not move_ids or len(move_ids) >= len(spk_segs):
        # Clean second-half fallback
        half = max(1, len(spk_segs) // 2)
        move_ids = {s.id for s in spk_segs[half:]}

    new_spk = add_manual_speaker(
        project,
        display_name=f"{src.display_name} B",
        gender=src.gender,
        voice_engine=src.voice_engine,
    )
    for seg in project.segments:
        if seg.id in move_ids:
            seg.speaker_id = new_spk.speaker_id

    # Extract fresh reference audio for the new speaker if audio is available
    if vocals_wav_path and voices_dir and os.path.exists(str(vocals_wav_path)):
        try:
            y_full, sr_full = sf.read(str(vocals_wav_path), dtype="float32")
            if y_full.ndim > 1:
                y_full = y_full.mean(axis=1)
            new_segs = [s for s in project.segments if s.speaker_id == new_spk.speaker_id]
            ref_p, ref_t = _extract_best_speaker_reference(y_full, sr_full, new_segs, voices_dir / f"{new_spk.speaker_id.lower()}_ref.wav")
            if ref_p:
                new_spk.reference_audio_path = ref_p
                new_spk.reference_text = ref_t
                new_spk.voxcpm_mode = "clone"
        except Exception:
            pass

    recompute_speaker_stats(project)
    return new_spk


def build_review_summary(project: Project) -> dict[str, Any]:
    """Build the comprehensive Auto/Hybrid Review summary before voice generation or final rendering."""
    recompute_speaker_stats(project)
    spks = project.speakers or []
    segs = project.segments or []

    female_n = sum(1 for s in spks if s.gender == "female")
    male_n = sum(1 for s in spks if s.gender == "male")
    uncertain_n = sum(1 for s in spks if s.gender == "uncertain")
    assigned_n = sum(1 for s in spks if s.assignment_status == "assigned")
    unassigned_n = sum(1 for s in spks if s.assignment_status == "unassigned")
    incompatible_n = sum(1 for s in spks if s.assignment_status == "incompatible")
    needs_review_n = sum(1 for s in spks if s.needs_review)

    high_conf_n = sum(1 for s in spks if s.confidence_level == "high")
    med_conf_n = sum(1 for s in spks if s.confidence_level == "medium")
    low_conf_n = sum(1 for s in spks if s.confidence_level == "low")

    translated_n = sum(1 for s in segs if (s.translated_text or "").strip())
    voiced_n = sum(1 for s in segs if s.voice_audio_path and s.status == "voiced")
    overlap_n = sum(1 for s in segs if s.overlap_detected)

    ready_for_dub = (len(segs) > 0) and (translated_n > 0) and (uncertain_n == 0) and (incompatible_n == 0) and (unassigned_n == 0)

    return {
        "workflow_mode": project.workflow_mode,
        "original_speakers": len(spks),
        "female_speakers": female_n,
        "male_speakers": male_n,
        "uncertain_speakers": uncertain_n,
        "assigned_voices": assigned_n,
        "unassigned_speakers": unassigned_n,
        "incompatible_speakers": incompatible_n,
        "needs_review_count": needs_review_n,
        "confidence_breakdown": {"high": high_conf_n, "medium": med_conf_n, "low": low_conf_n},
        "total_segments": len(segs),
        "translated_segments": translated_n,
        "voiced_segments": voiced_n,
        "overlapping_segments": overlap_n,
        "ready_for_dub": ready_for_dub,
        "speakers": [s.model_dump() for s in spks],
    }
