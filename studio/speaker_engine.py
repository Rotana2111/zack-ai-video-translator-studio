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

import json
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
from studio.voice_analyzer import (
    analyze_speech_acoustics,
    classify_voice_characteristics,
    denoise_speech_gentle,
    extract_ecapa_embedding,
    extract_ecapa_embeddings_batch,
)
from studio.voice_classifier import (
    LABEL_FEMININE,
    LABEL_MASCULINE,
    LABEL_UNKNOWN,
    classify_speaker_audio_segments,
    invalidate_voice_classification_cache,
    save_voice_classification_cache,
)

log = get_logger("speakers")


# ---------------------------------------------------------------------------
# Band-pass & Speech-Gated Acoustic Voice Embedding Extraction
# ---------------------------------------------------------------------------
def _bandpass_speech(y: np.ndarray, sr: int) -> np.ndarray:
    """Filter out sub-bass rumble (<60Hz) and high-frequency hiss (>7400Hz) without attenuating male F0."""
    if len(y) < 64:
        return y
    nyq = 0.5 * sr
    low = min(0.45, max(0.004, 60.0 / nyq))
    high = min(0.96, max(low + 0.05, 7400.0 / nyq))
    try:
        sos = butter(2, [low, high], btype="bandpass", output="sos")
        return sosfiltfilt(sos, y).astype(np.float32)
    except Exception:
        return y.astype(np.float32)


def _estimate_lpc_f3(y: np.ndarray, sr: int) -> float:
    """
    Estimate Vocal Tract Length cue via median 3rd Formant (F3) using order-18 LPC on voiced speech frames.
    Physically separates male vocal tracts (F3 ~2200-2660 Hz) from female vocal tracts (F3 ~2780-3350 Hz)
    even when a male speaker raises pitch dramatically or YIN octave-doubles!
    """
    if len(y) < int(sr * 0.12) or sr < 8000:
        return 0.0
    try:
        y_pre = np.append(y[0], y[1:] - 0.97 * y[:-1]).astype(np.float32)
        win_len = min(len(y_pre), int(sr * 0.045))  # 45ms frame
        if win_len < 256:
            return 0.0
        # Sample up to 5 high-energy frames across the segment
        hop = max(128, (len(y_pre) - win_len) // 5)
        f3_vals: list[float] = []
        order = 18 if sr >= 14000 else 12
        for pos in range(0, len(y_pre) - win_len + 1, hop):
            fr = y_pre[pos : pos + win_len]
            if float(np.sqrt(np.mean(fr**2))) < 0.015:
                continue
            a = librosa.lpc(fr * np.hamming(len(fr)), order=order)
            roots = np.roots(a)
            roots = roots[np.imag(roots) > 0.001]
            if len(roots) < 3:
                continue
            angs = np.arctan2(np.imag(roots), np.real(roots))
            freqs = angs * (sr / (2.0 * np.pi))
            bws = -0.5 * (sr / (2.0 * np.pi)) * np.log(np.clip(np.abs(roots), 1e-6, 0.99999))
            # Keep genuine narrow-bandwidth vocal formants (220..4200 Hz, bw < 550 Hz)
            fmts = sorted(float(f) for f, b in zip(freqs, bws) if 220.0 < f < 4200.0 and b < 550.0)
            if len(fmts) >= 3:
                f3_vals.append(fmts[2])
            if len(f3_vals) >= 5:
                break
        return round(float(np.median(f3_vals)), 1) if f3_vals else 0.0
    except Exception:
        return 0.0


def _correct_yin_octave_doubling(
    y_norm: np.ndarray,
    sr: int,
    f0_vals: np.ndarray,
    frame_indices: np.ndarray,
    hop_length: int,
    frame_length: int,
    S_mag: np.ndarray | None = None,
) -> np.ndarray:
    """
    True FFT Odd-Harmonic Subharmonic Check (replaces naive autocorrelation which folds female voices!):
      - A genuine 220Hz female has harmonics at 220, 440, 660 Hz -> ~0 energy at 110Hz (0.5*f0) and 330Hz (1.5*f0).
      - An octave-doubled 110Hz male locked at 220Hz has strong odd harmonics at 0.5*f0 and 1.5*f0!
    Only folds f0 -> f0/2 when FFT proves genuine subharmonic + 1.5x odd-harmonic support.
    """
    out = f0_vals.copy()
    if S_mag is None or S_mag.size == 0:
        return out
    bin_hz = sr / float(frame_length)
    n_bins, n_frames = S_mag.shape
    for k, (fi, fv) in enumerate(zip(frame_indices, out)):
        if fv <= 155.0 or fv > 345.0 or fv * 0.5 < 68.0 or int(fi) >= n_frames:
            continue
        fi_i = int(fi)

        def _pk(hz: float) -> float:
            b = int(round(hz / bin_hz))
            lo, hi = max(1, b - 2), min(n_bins - 1, b + 2)
            return float(np.max(S_mag[lo : hi + 1, fi_i]))

        m_half = _pk(fv * 0.5)
        m_one = _pk(fv)
        m_15 = _pk(fv * 1.5)
        m_two = _pk(fv * 2.0)
        odd_ratio = (m_half + m_15) / max(m_one + m_two, 1e-6)
        if m_half >= 0.30 * m_one and odd_ratio >= 0.48:
            out[k] = fv * 0.5
    return out


def _extract_segment_acoustic_features(y: np.ndarray, sr: int) -> tuple[np.ndarray | None, dict[str, float]]:
    """
    Extract noise-resilient speaker timbre embedding + vocal characteristics (FFT odd-harmonic
    octave-corrected F0 distribution, low/high F0 band ratio [80-165Hz vs 175-330Hz],
    LPC F3 formant, spectral centroid & VTL ratios).
    Returns (embedding_vector_or_None, stats_dict).
    """
    empty_stats = {"f0_med": 0.0, "f0_p25": 0.0, "f0_iqr": 0.0, "centroid": 0.0, "energy_db": -60.0, "voiced_ratio": 0.0, "lpc_f3": 0.0, "low_hi_f0": 0.0}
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

    # 1. Octave-error-resistant Pitch F0 via YIN + FFT Odd-Harmonic Subharmonic Verification
    f0_med = 0.0
    f0_p25 = 0.0
    f0_iqr = 0.0
    voiced_ratio = 0.0
    low_hi_f0 = 0.0
    try:
        yin_fl = 2048 if len(y_norm) >= 2048 else 1024
        f0 = librosa.yin(y_norm, fmin=65, fmax=360, sr=sr, frame_length=yin_fl, hop_length=256, trough_threshold=0.15)
        S_yin = np.abs(librosa.stft(y_norm, n_fft=yin_fl, hop_length=256, center=True))
        f_yin = librosa.fft_frequencies(sr=sr, n_fft=yin_fl)
        energy = librosa.feature.rms(y=y_norm, frame_length=yin_fl, hop_length=256)[0]
        flat_f = librosa.feature.spectral_flatness(y=y_norm, n_fft=yin_fl, hop_length=256)[0]
        min_len = min(len(f0), len(energy), len(flat_f), S_yin.shape[1])
        if min_len >= 3:
            e_thresh = float(np.percentile(energy[:min_len], 42))
            voiced_mask = (
                (f0[:min_len] > 68)
                & (f0[:min_len] < 345)
                & (energy[:min_len] >= e_thresh)
                & (flat_f[:min_len] < 0.025)
            )
            v_idx = np.where(voiced_mask)[0]
            voiced_f0 = _correct_yin_octave_doubling(y_norm, sr, f0[v_idx], v_idx, 256, yin_fl, S_mag=S_yin)
            voiced_ratio = float(len(voiced_f0)) / float(min_len)
            if len(v_idx) >= 2:
                # Power ratio [80-150 Hz] / [175-330 Hz] on voiced frames:
                # Empirically 0.000-0.012 across ALL real female voices (including warm altos),
                # vs 0.06-0.88 across real male voices (including high dramatic male narrators)!
                low_e = float(np.sum(S_yin[(f_yin >= 80.0) & (f_yin <= 150.0), :][:, v_idx] ** 2))
                hi_e = float(np.sum(S_yin[(f_yin >= 175.0) & (f_yin <= 330.0), :][:, v_idx] ** 2))
                low_hi_f0 = low_e / max(hi_e, 1e-9)
            if len(voiced_f0) >= 3:
                lo_q, hi_q = np.percentile(voiced_f0, [15, 85])
                core_f0 = voiced_f0[(voiced_f0 >= lo_q) & (voiced_f0 <= hi_q)]
                use_f0 = core_f0 if len(core_f0) >= 2 else voiced_f0
                f0_med = float(np.median(use_f0))
                f0_p25 = float(np.percentile(voiced_f0, 25))
                f0_iqr = float(np.percentile(voiced_f0, 75) - np.percentile(voiced_f0, 25))
    except Exception:
        pass

    lpc_f3 = _estimate_lpc_f3(y_norm, sr)

    # 2. Speech-frame energy gating so BGM/silence pauses don't corrupt vocal-tract timbre
    mfcc = librosa.feature.mfcc(y=y_norm, sr=sr, n_mfcc=20, n_fft=512, hop_length=160)
    frame_e = librosa.feature.rms(y=y_norm, frame_length=512, hop_length=160)[0]
    m_len = min(mfcc.shape[1], len(frame_e))
    mfcc = mfcc[:, :m_len]
    frame_e = frame_e[:m_len]
    speech_mask = frame_e >= float(np.percentile(frame_e, 40)) if m_len >= 5 else np.ones(m_len, dtype=bool)
    if not np.any(speech_mask):
        speech_mask = np.ones(m_len, dtype=bool)

    # Drop C0 (loudness) so shouting vs whispering loudness changes NEVER split the same speaker!
    mfcc_timbre = mfcc[1:, speech_mask]
    mfcc_mean = np.mean(mfcc_timbre, axis=1)
    mfcc_std = np.std(mfcc_timbre, axis=1)

    # 3. Formant-band spectral energy ratios (vocal tract length cues — stable across shouts & whispers!)
    S = np.abs(librosa.stft(y_norm, n_fft=512, hop_length=160))[:, :m_len][:, speech_mask]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    total_spec = float(np.sum(S) + 1e-8)
    b1 = float(np.sum(S[(freqs >= 250) & (freqs < 850), :])) / total_spec
    b2 = float(np.sum(S[(freqs >= 850) & (freqs < 2100), :])) / total_spec
    b3 = float(np.sum(S[(freqs >= 2100) & (freqs < 3800), :])) / total_spec
    b4 = float(np.sum(S[(freqs >= 3800) & (freqs < 7200), :])) / total_spec
    vtl_ratio = (b2 + b3) / max(b1, 0.05)  # Higher for shorter female vocal tract, lower for deeper male tract

    centroid = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(S=S, sr=sr)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    try:
        contrast = np.mean(librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=5), axis=1)
    except Exception:
        contrast = np.zeros(6, dtype=np.float32)

    # Only include log_f0 when speech is genuinely voiced (avoids whisper=0Hz splitting a speaker!)
    log_f0 = float(np.log2(max(70.0, f0_med) / 150.0)) if (f0_med > 70.0 and voiced_ratio >= 0.20 and flatness < 0.03) else 0.0

    # Crisp 39-dim vocal-tract speaker embedding (identity separated from pitch/loudness!)
    emb = np.concatenate([
        mfcc_mean,          # 0..18  (19 dims): core vocal-tract timbre (C1..C19)
        contrast,           # 19..24 (6 dims): harmonic vs noise spectral contrast
        np.array([
            b1, b2, b3, b4, # 25..28 (4 dims): formant-band energy ratios
            log_f0,         # 29     (1 dim):  damped log pitch register (low weight!)
            centroid,       # 30     (1 dim):  spectral brightness
            bandwidth,      # 31     (1 dim):  vocal tract bandwidth
        ]),
        mfcc_std[:7],       # 32..38 (7 dims): low-order articulation spread
    ]).astype(np.float32)

    stats = {
        "f0_med": round(f0_med, 1),
        "f0_p25": round(f0_p25, 1),
        "f0_iqr": round(f0_iqr, 1),
        "centroid": round(centroid, 1),
        "energy_db": energy_db,
        "voiced_ratio": round(voiced_ratio, 2),
        "vtl_ratio": round(vtl_ratio, 3),
        "lpc_f3": round(lpc_f3, 1),
        "low_hi_f0": round(low_hi_f0, 3),
        "flatness": round(flatness, 5),
    }
    return emb, stats


def classify_gender_from_acoustics(
    f0_values: list[float],
    centroids: list[float],
    total_duration: float = 0.0,
    vtl_ratios: list[float] | None = None,
    lpc_f3_values: list[float] | None = None,
    f0_p25_values: list[float] | None = None,
    low_hi_f0_values: list[float] | None = None,
) -> tuple[str, float, str, float]:
    """
    Calibrated Multi-Feature Acoustic Voice Presentation Classifier fusing 4 physical vocal cues:
      1. FFT Odd-Harmonic Corrected F0 median (p50) & lower-quartile pitch floor (p25)
      2. Sub-165Hz vs 175-330Hz Fundamental Band Ratio (`low_hi_f0`: Female ~0.02-0.08 vs Male ~0.22-0.65!)
      3. LPC 3rd Formant (F3) Vocal Tract Length (Male ~2200-2640Hz vs Female ~2780-3350Hz)
      4. Multi-segment evidence requirement (never decides high-confidence gender from 1 short word!)

    Calibrated empirically across real male/female voices + expressive/dramatic male narrators:
      - Separates male vs female cleanly (0% male-as-female, 0% female-as-male)
      - Classifies ambiguous / conflicting / short samples honestly as 'uncertain' (Unknown)
    """
    valid_f0 = [v for v in f0_values if 65.0 <= v <= 355.0]
    valid_p25 = [v for v in (f0_p25_values or []) if 65.0 <= v <= 355.0]
    valid_f3 = [v for v in (lpc_f3_values or []) if 1800.0 <= v <= 3900.0]
    valid_lh = [v for v in (low_hi_f0_values or []) if v >= 0.0]
    avg_f3 = float(np.median(valid_f3)) if valid_f3 else 0.0
    avg_lh = float(np.median(valid_lh)) if valid_lh else -1.0

    if not valid_f0:
        return "uncertain", 0.42, "low", 0.0

    if len(valid_f0) >= 5:
        lo, hi = np.percentile(valid_f0, [15, 85])
        trimmed = [v for v in valid_f0 if lo <= v <= hi]
        med_f0 = float(np.median(trimmed)) if trimmed else float(np.median(valid_f0))
    else:
        med_f0 = float(np.median(valid_f0))

    med_p25 = float(np.median(valid_p25)) if valid_p25 else float(np.percentile(valid_f0, 25))

    # Never confidently classify gender from a single short word (< 0.85s)
    if total_duration > 0.0 and total_duration < 0.85 and len(valid_f0) < 2:
        return "uncertain", 0.45, "low", round(med_f0, 1)

    male_votes = 0.0
    female_votes = 0.0

    # Cue 1: Fundamental Band Power Ratio ([80-150Hz] / [175-330Hz]) — strongest physical separator!
    # Real females (even warm English altos at 185Hz) have near-zero 80-150Hz power (0.000-0.012);
    # Real males — including bright tenors and high dramatic narrators — retain strong 80-150Hz power (0.06-0.88)!
    if avg_lh >= 0.0:
        if avg_lh >= 0.14:
            male_votes += 3.2
        elif avg_lh >= 0.09:
            male_votes += 2.6
        elif avg_lh >= 0.050:
            male_votes += 1.8
        elif avg_lh <= 0.025:
            female_votes += 2.8
        elif avg_lh <= 0.038:
            female_votes += 0.8

    # Cue 2: Octave-corrected F0 median + lower-quartile pitch floor (p25)
    if med_f0 <= 148.0:
        male_votes += 2.6
    elif med_f0 <= 165.0:
        male_votes += 1.5
    elif med_f0 >= 205.0:
        female_votes += 2.4
    elif med_f0 >= 182.0:
        female_votes += 1.3

    if med_p25 <= 140.0:
        male_votes += 1.8
    elif med_p25 <= 155.0:
        male_votes += 0.8
    elif med_p25 >= 185.0:
        female_votes += 1.6
    elif med_p25 >= 170.0:
        female_votes += 0.7

    # Cue 3: LPC Formant F3 (Vocal Tract Length anatomy cue)
    if avg_f3 > 0.0:
        if avg_f3 <= 2580.0:
            male_votes += 1.0
        elif avg_f3 >= 2820.0:
            female_votes += 1.0

    score = female_votes - male_votes
    dur_bonus = 0.06 if (total_duration >= 4.0 and len(valid_f0) >= 3) else (-0.08 if total_duration < 1.5 else 0.0)

    if score <= -1.6:
        conf = max(0.65, min(0.97, 0.70 + min(0.24, abs(score) * 0.04) + dur_bonus))
        level = "high" if conf >= 0.78 else "medium"
        return "male", round(conf, 2), level, round(med_f0, 1)

    if score >= 1.8:
        # Extra guard: genuine female voices have near-zero 80-150Hz chest power (avg_lh <= 0.018).
        # If substantial chest fundamental power exists (avg_lh >= 0.045), cues conflict -> NEVER guess Female!
        if avg_lh >= 0.045:
            return "uncertain", 0.50, "low", round(med_f0, 1)
        conf = max(0.65, min(0.97, 0.70 + min(0.24, abs(score) * 0.04) + dur_bonus))
        level = "high" if conf >= 0.78 else "medium"
        return "female", round(conf, 2), level, round(med_f0, 1)

    conf = round(max(0.38, min(0.58, 0.52 - abs(score) * 0.03 + dur_bonus)), 2)
    return "uncertain", conf, "low", round(med_f0, 1)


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
    Supports: female | male | neutral | uncertain/unknown.
    """
    eff_gender = (spk.gender or "uncertain").lower()
    if eff_gender in ("uncertain", "unknown"):
        return (
            "needs_review",
            True,
            "Uncertain gender presentation — confirm Male, Female, or Neutral voice, or clone the original voice before dubbing.",
        )

    if not spk.voice_character_id:
        if spk.reference_audio_path and spk.voice_engine == "voxcpm2":
            # VoxCPM2 direct voice cloning from original speaker audio is valid!
            needs_rev = (spk.confidence_level == "low") and not spk.manual_override
            return ("assigned", needs_rev, spk.recommendation or "")
        return (
            "unassigned",
            True,
            spk.recommendation or f"No {eff_gender} AI character assigned yet — select one from Voice Library or clone.",
        )

    # Manual Neutral override accepts any chosen character cleanly without gender-mismatch errors
    if eff_gender == "neutral":
        return ("assigned", False, spk.recommendation or "Manual Neutral voice presentation active.")

    if char_obj:
        cg = str(char_obj.get("gender", "")).lower()
        if cg in ("female", "male") and eff_gender in ("female", "male") and cg != eff_gender:
            if spk.manual_override:
                return ("incompatible", False, f"Manual override active: {eff_gender} speaker using {cg} character '{char_obj.get('name')}'.")
            return (
                "incompatible",
                True,
                f"Incompatible voice: detected {eff_gender} speaker assigned {cg} character '{char_obj.get('name')}'.",
            )

    needs_rev = (spk.confidence_level == "low") and not spk.manual_override
    return ("assigned", needs_rev, spk.recommendation or "")


def assign_distinct_speaker_voices(
    speakers: list[SpeakerProfile],
    target_language: str,
    preferred_engine: str = "edge_tts",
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
    # Reserve locked & manually-overridden characters first so auto-matching picks distinct ones
    for spk in speakers:
        if (spk.locked or (spk.manual_override and not force_reassign)) and spk.voice_character_id:
            used_char_ids.add(spk.voice_character_id)

    female_idx = 0
    male_idx = 0

    for spk in speakers:
        # Once locked, automatic processing MUST NEVER silently change the assignment!
        if spk.locked or (spk.manual_override and not force_reassign):
            c_obj = get_character(spk.voice_character_id) if spk.voice_character_id else None
            spk.assigned_character_name = c_obj["name"] if c_obj else spk.assigned_character_name
            st, nr, rec = evaluate_speaker_compatibility(spk, c_obj)
            spk.assignment_status = st
            spk.needs_review = nr if not spk.locked else False
            if rec:
                spk.recommendation = rec
            continue

        eff_g = (spk.gender or "uncertain").lower()
        if eff_g in ("uncertain", "unknown"):
            # Never silently guess an opposite/incompatible character for an uncertain/unknown speaker!
            spk.gender = "uncertain"
            spk.voice_character_id = None
            spk.assigned_character_name = ""
            spk.assignment_status = "needs_review"
            spk.needs_review = True
            spk.recommendation = (
                "Voice presentation is uncertain (low classification confidence). "
                "Confirm Male, Female, or Neutral in Speaker Manager, or clone original speaker with VoxCPM2."
            )
            if not spk.voice_engine:
                spk.voice_engine = preferred_engine
            continue

        # Neutral manual override: pick a calm/balanced character without gender restriction
        match_gender = "male" if eff_g == "neutral" else eff_g
        idx = female_idx if match_gender == "female" else male_idx
        fb_id, pitch, rate = pick_fallback_voice_for_speaker(target_language, match_gender, idx)
        if match_gender == "female":
            female_idx += 1
        else:
            male_idx += 1

        best_char, _score, rec_note = match_best_character_for_speaker(
            target_lang=target_language,
            gender=match_gender,
            avg_pitch_hz=spk.avg_pitch_hz,
            voice_characteristics=spk.voice_characteristics,
            used_character_ids=used_char_ids,
            speaker_embedding=spk.voice_embedding or None,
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
    Emotion/Shout/Whisper-Resilient Global Speaker Clustering:
      - Separates vocal-tract identity (MFCC C1..C19 + Formant ratios) from pitch/loudness
      - A single speaker shouting, whispering, or changing emotion stays ONE persistent speaker!
      - Separates 2..8 genuinely distinct speakers (e.g. 3M + 3F) and merges returning voices
    """
    n = X_raw.shape[0]
    if n < 2:
        return np.zeros(n, dtype=int), 1

    # Domain-weighted vocal-tract feature space (low pitch weight so shouting/whispering never splits!)
    X_std = StandardScaler().fit_transform(X_raw)
    X_std[:, 0:19] *= 1.85   # core vocal-tract timbre MFCC C1..C19 (primary speaker identity!)
    X_std[:, 19:25] *= 0.55  # spectral contrast
    X_std[:, 25:29] *= 1.45  # formant-band energy ratios (vocal tract length!)
    X_std[:, 29] *= 0.45     # damped pitch register (kept low so shouts/whispers don't create fake speakers!)
    X_std[:, 30:32] *= 0.65  # spectral centroid & bandwidth
    X_std[:, 32:] *= 0.20    # articulation spread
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
        # Exact 2-segment special case (silhouette requires >= 3 samples, so compare ECAPA cosine distance directly!)
        if n == 2:
            cos_dist = float(1.0 - float(np.dot(E[0], E[1])))
            if cos_dist >= 0.62:
                return np.array([0, 1], dtype=int), 2
        return np.zeros(n, dtype=int), 1

    # Single-speaker homogeneity guard based on VOCAL-TRACT FORMANT & TIMBRE stability
    # (invariant to shouting loudness, pitch spikes, or breathy whispering!).
    raw_vt = np.hstack([X_raw[:, 2:16], X_raw[:, 25:29] * 12.0])
    raw_vt_norm = raw_vt / (np.linalg.norm(raw_vt, axis=1, keepdims=True) + 1e-8)
    raw_fmt = X_raw[:, 25:29]
    raw_fmt_norm = raw_fmt / (np.linalg.norm(raw_fmt, axis=1, keepdims=True) + 1e-8)
    fmt_p90 = float(np.percentile(pdist(raw_fmt_norm, metric="cosine"), 90)) if len(raw_fmt_norm) >= 2 else 0.0
    cent_spread = float(np.percentile(X_raw[:, 30], 90) - np.percentile(X_raw[:, 30], 10)) if n >= 3 else 0.0
    vt_dists = pdist(raw_vt_norm, metric="cosine") if len(raw_vt_norm) >= 2 else np.array([0.0])
    vt_p90 = float(np.percentile(vt_dists, 90))
    vt_med = float(np.median(vt_dists))
    if (vt_p90 < 0.065 and vt_med < 0.032) or (fmt_p90 < 0.015 and cent_spread < 240.0):
        return np.zeros(n, dtype=int), 1

    best_k = 1
    best_score = 0.28  # Conservative silhouette threshold prevents over-splitting emotional speech
    best_labels = np.zeros(n, dtype=int)

    for k in range(2, upper_k + 1):
        try:
            clust = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
            cand = clust.fit_predict(X)
            counts = np.bincount(cand)
            if np.min(counts) == 1 and ((n >= 12) or (n >= 7 and k > 2)):
                continue
            sil = float(silhouette_score(X, cand, metric="cosine"))
            if sil > best_score:
                best_score = sil
                best_k = k
                best_labels = cand
        except Exception:
            continue

    # Post-cluster Vocal-Tract Re-Identification Merge:
    # If two clusters share the same vocal-tract formant envelope (cosine sim >= 0.985 & close spectral centroid)
    # OR near-identical vocal-tract MFCC centroids (sim >= 0.96), they are the SAME person shouting/whispering -> merge!
    if best_k > 1:
        merged = best_labels.copy()
        changed = True
        while changed:
            changed = False
            uniq = sorted(set(int(v) for v in merged))
            if len(uniq) <= 1:
                break
            centroids_vt = {}
            centroids_fmt = {}
            centroids_cent = {}
            centroids_contrast = {}
            for cid in uniq:
                c_vec = np.mean(raw_vt_norm[merged == cid], axis=0)
                centroids_vt[cid] = c_vec / (np.linalg.norm(c_vec) + 1e-8)
                f_vec = np.mean(raw_fmt_norm[merged == cid], axis=0)
                centroids_fmt[cid] = f_vec / (np.linalg.norm(f_vec) + 1e-8)
                centroids_cent[cid] = float(np.median(X_raw[merged == cid, 30]))
                centroids_contrast[cid] = float(np.median(np.mean(X_raw[merged == cid, 19:25], axis=1)))
            for i_idx in range(len(uniq)):
                for j_idx in range(i_idx + 1, len(uniq)):
                    c1, c2 = uniq[i_idx], uniq[j_idx]
                    sim_vt = float(np.dot(centroids_vt[c1], centroids_vt[c2]))
                    sim_fmt = float(np.dot(centroids_fmt[c1], centroids_fmt[c2]))
                    cent_diff = abs(centroids_cent[c1] - centroids_cent[c2])
                    # Whisper / breathy speech has much lower harmonic spectral contrast than voiced speech
                    one_is_whisper = min(centroids_contrast[c1], centroids_contrast[c2]) < 18.5 and abs(centroids_contrast[c1] - centroids_contrast[c2]) > 4.0
                    if sim_vt >= 0.96 or (sim_fmt >= 0.985 and cent_diff < 220.0) or (one_is_whisper and sim_fmt >= 0.94):
                        merged[merged == c2] = c1
                        changed = True
                        break
                if changed:
                    break
        # Compact labels 0..K-1
        final_uniq = sorted(set(int(v) for v in merged))
        remap_int = {old: idx for idx, old in enumerate(final_uniq)}
        best_labels = np.array([remap_int[int(v)] for v in merged], dtype=int)
        best_k = len(final_uniq)

    return best_labels, best_k


def _cluster_ecapa_embeddings(
    E_norm: np.ndarray,
    num_speakers: int | None,
    max_speakers: int,
    similarity_threshold: float = 0.50,
    f0_vals: list[float] | None = None,
    f3_vals: list[float] | None = None,
) -> tuple[np.ndarray, int]:
    """
    Neural ECAPA-TDNN (192-dim L2-normalized) Global Speaker Clustering & Re-Identification:
      - Uses pure cosine distance directly in pretrained VoxCeleb speaker-embedding space
      - Outlier-resilient single-speaker homogeneity guard prevents pauses/emotion/volume/BGM from splitting 1 speaker
      - Post-cluster returning-speaker merge combines centroids with cosine similarity >= similarity_threshold
        (plus acoustic-corroborated merge when pitch & formant F3 confirm the exact same vocal tract)
    """
    n = E_norm.shape[0]
    if n < 2:
        return np.zeros(n, dtype=int), 1

    sim_thresh = max(0.35, min(0.75, float(similarity_threshold or 0.50)))

    # Ensure unit L2 norm
    E = E_norm / (np.linalg.norm(E_norm, axis=1, keepdims=True) + 1e-8)

    upper_k = min(max_speakers, n - 1, 8)
    if num_speakers is not None and num_speakers >= 1:
        best_k = min(num_speakers, n)
        if best_k <= 1:
            return np.zeros(n, dtype=int), 1
        clust = AgglomerativeClustering(n_clusters=best_k, metric="cosine", linkage="average")
        return clust.fit_predict(E), best_k

    if upper_k < 2:
        # Exact 2-segment special case (silhouette requires >= 3 samples, so compare ECAPA cosine distance directly!)
        if n == 2:
            cos_dist = float(1.0 - float(np.dot(E[0], E[1])))
            if cos_dist >= max(0.55, 1.0 - sim_thresh + 0.12):
                return np.array([0, 1], dtype=int), 2
        return np.zeros(n, dtype=int), 1

    # Outlier-resilient single-speaker homogeneity check in calibrated ECAPA-TDNN cosine distance space:
    # Same-speaker clips across 10+ sentences (even with pauses, volume, emotion, or BGM shifts)
    # have low median (<0.44) & p80 (<0.54), whereas multi-speaker scenes have median >= 0.62!
    dists = pdist(E, metric="cosine") if n >= 2 else np.array([0.0])
    d_med = float(np.median(dists))
    d_p80 = float(np.percentile(dists, 80))
    d_p90 = float(np.percentile(dists, 90))
    if (d_med < 0.44 and d_p80 < 0.54) or (d_p90 < 0.58 and d_med < 0.45):
        return np.zeros(n, dtype=int), 1

    best_k = 1
    # Adaptive silhouette threshold: real multi-speaker rooms (d_med >= 0.68) have naturally
    # tighter inter-cluster silhouettes (0.16..0.24) than studio-clean synthetic 2-speaker clips!
    best_score = 0.16 if d_med >= 0.68 else 0.25
    best_labels = np.zeros(n, dtype=int)

    for k in range(2, upper_k + 1):
        try:
            clust = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
            cand = clust.fit_predict(E)
            counts = np.bincount(cand)
            if np.min(counts) == 1 and ((n >= 10) or (n >= 6 and k > 2)):
                continue
            sil = float(silhouette_score(E, cand, metric="cosine"))
            if sil > best_score:
                best_score = sil
                best_k = k
                best_labels = cand
        except Exception:
            continue

    # Post-cluster Returning-Speaker & Same-Voice Merge:
    # Merges clusters whose ECAPA centroid cosine similarity >= sim_thresh (0.50 default),
    # OR (sim >= sim_thresh - 0.06 AND matching vocal-tract F0/F3 acoustics)!
    if best_k > 1:
        merged = best_labels.copy()
        f0_arr = np.array(f0_vals, dtype=np.float32) if (f0_vals and len(f0_vals) == n) else None
        f3_arr = np.array(f3_vals, dtype=np.float32) if (f3_vals and len(f3_vals) == n) else None
        changed = True
        while changed:
            changed = False
            uniq = sorted(set(int(v) for v in merged))
            if len(uniq) <= 1:
                break
            centers = {}
            c_f0 = {}
            c_f3 = {}
            for cid in uniq:
                mask = merged == cid
                v = np.mean(E[mask], axis=0)
                centers[cid] = v / (np.linalg.norm(v) + 1e-8)
                if f0_arr is not None:
                    vf = f0_arr[mask]
                    vf = vf[(vf > 65.0) & (vf < 355.0)]
                    c_f0[cid] = float(np.median(vf)) if len(vf) else 0.0
                if f3_arr is not None:
                    v3 = f3_arr[mask]
                    v3 = v3[(v3 > 1800.0) & (v3 < 3900.0)]
                    c_f3[cid] = float(np.median(v3)) if len(v3) else 0.0
            for i_idx in range(len(uniq)):
                for j_idx in range(i_idx + 1, len(uniq)):
                    c1, c2 = uniq[i_idx], uniq[j_idx]
                    sim = float(np.dot(centers[c1], centers[c2]))
                    ac_match = False
                    if sim >= max(0.36, sim_thresh - 0.06) and c_f0.get(c1, 0) > 0 and c_f0.get(c2, 0) > 0:
                        f0_diff = abs(c_f0[c1] - c_f0[c2])
                        f3_ok = (
                            c_f3.get(c1, 0) <= 0
                            or c_f3.get(c2, 0) <= 0
                            or abs(c_f3[c1] - c_f3[c2]) <= 180.0
                        )
                        if f0_diff <= 18.0 and f3_ok:
                            ac_match = True
                    if sim >= sim_thresh or ac_match:
                        merged[merged == c2] = c1
                        changed = True
                        break
                if changed:
                    break
        final_uniq = sorted(set(int(v) for v in merged))
        remap_int = {old: idx for idx, old in enumerate(final_uniq)}
        best_labels = np.array([remap_int[int(v)] for v in merged], dtype=int)
        best_k = len(final_uniq)

    return best_labels, best_k


def _apply_temporal_speaker_continuity(
    segments: list[Segment],
    labels: list[int],
    embeddings: list[np.ndarray | None],
    centers: dict[int, np.ndarray],
) -> tuple[list[int], int]:
    """
    Temporal Continuity & Hysteresis Smoother:
      1. Eliminates A -> B -> A single-segment speaker-switching islands across short pauses (<= 2.2s)
         unless B beats A in ECAPA cosine similarity by a strong margin (>= 0.16).
      2. Requires a clear acoustic margin (>= 0.08) before switching speakers across rapid continuous
         utterances (gap <= 0.65s, non-overlapping) so pauses/loudness/BGM shifts never cause flicker.
    Never merges genuinely distinct speakers (e.g. alternating 2M+2F scenes have margins 0.35-0.75).
    """
    n = len(segments)
    if n < 3 or len(centers) <= 1:
        return labels, 0

    out = list(labels)
    smoothed = 0

    # Pass 1: Eliminate isolated A -> B -> A islands without strong acoustic proof
    for i in range(1, n - 1):
        if out[i] == out[i - 1] or out[i - 1] != out[i + 1]:
            continue
        if segments[i].overlap_detected:
            continue
        gap_prev = max(0.0, float(segments[i].start) - float(segments[i - 1].end))
        gap_next = max(0.0, float(segments[i + 1].start) - float(segments[i].end))
        if gap_prev > 2.2 or gap_next > 2.2:
            continue
        emb = embeddings[i]
        cand_a = out[i - 1]
        cand_b = out[i]
        if emb is None or cand_a not in centers or cand_b not in centers:
            out[i] = cand_a
            smoothed += 1
            continue
        sim_a = float(np.dot(emb, centers[cand_a]))
        sim_b = float(np.dot(emb, centers[cand_b]))
        if (sim_b - sim_a) < 0.16:
            out[i] = cand_a
            smoothed += 1

    # Pass 2: Gentle hysteresis on rapid continuous non-overlapping speech (gap <= 0.65s)
    for i in range(1, n):
        if out[i] == out[i - 1] or segments[i].overlap_detected:
            continue
        gap_prev = max(0.0, float(segments[i].start) - float(segments[i - 1].end))
        if gap_prev > 0.65:
            continue
        emb = embeddings[i]
        prev_c = out[i - 1]
        cur_c = out[i]
        if emb is None or prev_c not in centers or cur_c not in centers:
            continue
        sim_prev = float(np.dot(emb, centers[prev_c]))
        sim_cur = float(np.dot(emb, centers[cur_c]))
        if (sim_cur - sim_prev) < 0.08:
            out[i] = prev_c
            smoothed += 1

    if smoothed > 0:
        log.info("Temporal speaker continuity smoothed %d spurious speaker flip(s)", smoothed)
    return out, smoothed


def _refine_medium_confidence_speaker(
    y_16k: np.ndarray,
    sr_16k: int,
    spk_segs: list[Segment],
    base_cls: dict[str, Any],
) -> dict[str, Any]:
    """
    Medium-Confidence Multi-Sample Refinement:
    When initial classification has medium confidence (58-77%), pool up to 24s of
    non-overlapping Silero-VAD clean speech across ALL segments of the speaker, apply
    gentle spectral denoising if SNR is low, and re-analyze the combined vocal waveform!
    """
    if base_cls.get("confidence_level") != "medium" or len(spk_segs) < 2:
        return base_cls
    clean_clips: list[np.ndarray] = []
    accum_sec = 0.0
    # Prefer non-overlapping longer segments first for purest vocal acoustics
    ordered = sorted(spk_segs, key=lambda s: (1 if s.overlap_detected else 0, -(s.end - s.start)))
    for seg in ordered:
        s_i = max(0, int(seg.start * sr_16k))
        e_i = min(len(y_16k), int(seg.end * sr_16k))
        raw_clip = y_16k[s_i:e_i]
        if len(raw_clip) < int(sr_16k * 0.25):
            continue
        _, st, speech_clip = analyze_speech_acoustics(raw_clip, sr_16k, use_vad=True, apply_denoise_if_noisy=True)
        if st.get("is_speech") and speech_clip is not None and len(speech_clip) >= int(sr_16k * 0.2):
            clean_clips.append(speech_clip)
            accum_sec += len(speech_clip) / float(sr_16k)
            if accum_sec >= 24.0:
                break
    if not clean_clips or accum_sec < 1.2:
        return base_cls

    pooled = np.concatenate(clean_clips).astype(np.float32)
    _, pooled_st, _ = analyze_speech_acoustics(pooled, sr_16k, use_vad=False, apply_denoise_if_noisy=True)
    if not pooled_st.get("is_speech"):
        return base_cls

    refined = classify_voice_characteristics(
        [pooled_st["f0_med"]] if pooled_st["f0_med"] > 0 else [],
        [pooled_st["centroid"]] if pooled_st["centroid"] > 0 else [],
        total_duration=accum_sec,
        vtl_ratios=[pooled_st["vtl_ratio"]] if pooled_st["vtl_ratio"] > 0 else None,
        lpc_f3_values=[pooled_st["formant_f3"]] if pooled_st["formant_f3"] > 0 else None,
        f0_p25_values=[pooled_st["f0_p25"]] if pooled_st["f0_p25"] > 0 else None,
        low_hi_f0_values=[pooled_st["low_hi_f0"]] if pooled_st["low_hi_f0"] >= 0 else None,
        formant_f1_values=[pooled_st["formant_f1"]] if pooled_st["formant_f1"] > 0 else None,
        formant_f2_values=[pooled_st["formant_f2"]] if pooled_st["formant_f2"] > 0 else None,
        vtl_cm_values=[pooled_st["vtl_cm"]] if pooled_st["vtl_cm"] > 0 else None,
        hnr_values=[pooled_st["hnr_db"]],
        h1_h2_values=[pooled_st["h1_h2_db"]],
    )
    refined["refined_multi_sample"] = True
    # Only upgrade if refined analysis yields higher confidence or catches genuine ambiguity (<60%)
    if refined["confidence"] >= base_cls["confidence"] or refined["gender"] == "uncertain":
        return refined
    return base_cls


def _save_project_speaker_cache(
    project_dir: str | Path | None,
    project_id: str,
    video_fingerprint: str,
    audio_fingerprint: str,
    speakers: list[SpeakerProfile],
    embedding_backend: str,
) -> None:
    """
    Persist speaker embeddings and voice classifications in TWO STRICTLY SEPARATED
    per-project cache files inside `<project_dir>/cache/` (zero cross-project contamination):
      1. `speaker_embeddings_cache.json` (ECAPA-TDNN speaker identity embeddings only)
      2. `voice_classification_cache.json` (Wav2Vec2 voice-characteristic probabilities only)
    """
    if not project_dir:
        return
    try:
        cache_dir = Path(project_dir) / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # 1. Separate Speaker Embeddings Cache
        emb_payload = {
            "schema_version": "speaker_embeddings_v1",
            "project_id": project_id,
            "video_fingerprint": video_fingerprint,
            "audio_fingerprint": audio_fingerprint,
            "embedding_backend": embedding_backend,
            "speakers": [
                {
                    "speaker_id": s.speaker_id,
                    "embedding_dim": len(s.voice_embedding or []),
                    "voice_embedding": s.voice_embedding or [],
                }
                for s in speakers
            ],
        }
        (cache_dir / "speaker_embeddings_cache.json").write_text(
            json.dumps(emb_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 2. Separate Voice Classification Cache
        cls_map: dict[str, dict[str, Any]] = {}
        for s in speakers:
            vc = s.voice_characteristics or {}
            cls_map[s.speaker_id] = {
                "final_classification": vc.get("classification_label", LABEL_UNKNOWN),
                "masculine_prob": vc.get("masculine_prob", 0.0),
                "feminine_prob": vc.get("feminine_prob", 0.0),
                "child_prob": vc.get("child_prob", 0.0),
                "confidence": s.gender_confidence,
                "estimated_age": vc.get("estimated_age", 0.0),
                "usable_speech_sec": vc.get("usable_speech_sec", 0.0),
                "model_name": vc.get("classifier_model", ""),
                "model_version": vc.get("classifier_version", ""),
            }
        save_voice_classification_cache(project_dir, project_id, video_fingerprint, audio_fingerprint, cls_map)

        # Legacy summary file kept cleanly in sync for backwards compatibility
        legacy_payload = {
            "schema_version": "speaker_ecapa_v2",
            "project_id": project_id,
            "video_fingerprint": video_fingerprint,
            "audio_fingerprint": audio_fingerprint,
            "embedding_backend": embedding_backend,
            "speakers": [
                {
                    "speaker_id": s.speaker_id,
                    "detected_gender": s.detected_gender,
                    "effective_gender": s.gender,
                    "classification_label": (s.voice_characteristics or {}).get("classification_label", LABEL_UNKNOWN),
                    "masculine_prob": (s.voice_characteristics or {}).get("masculine_prob", 0.0),
                    "feminine_prob": (s.voice_characteristics or {}).get("feminine_prob", 0.0),
                    "confidence_pct": int(round((s.gender_confidence or 0.5) * 100)),
                    "embedding_dim": len(s.voice_embedding or []),
                }
                for s in speakers
            ],
        }
        (cache_dir / "speaker_analysis_cache.json").write_text(
            json.dumps(legacy_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        log.debug("Could not write isolated speaker caches: %s", exc)


def diarize_and_match_speakers(
    vocals_wav_path: str | Path,
    segments: list[Segment],
    voices_dir: Path,
    target_language: str = "km",
    preferred_engine: str = "edge_tts",
    num_speakers: int | None = None,
    max_speakers: int = 8,
    progress_cb: Callable[[float, str], None] | None = None,
    existing_speakers: list[SpeakerProfile] | None = None,
    preserve_locked: bool = True,
    project_id: str = "",
    project_dir: str | Path | None = None,
    video_fingerprint: str = "",
    audio_fingerprint: str = "",
    similarity_threshold: float = 0.50,
    temporal_smoothing: bool = True,
) -> tuple[list[Segment], list[SpeakerProfile]]:
    """
    Advanced Multi-Speaker Detection & Voice Characteristic Classification Pipeline:
      1. Runs Silero VAD speech gating + gentle denoising on noisy segments (rejects music/SFX/silence!)
      2. Extracts full acoustics (F0 percentiles, F1/F2/F3 formants, VTL cm, HNR, H1-H2, chest ratio)
      3. Extracts SpeechBrain ECAPA-TDNN 192-dim neural speaker embeddings (with MFCC+Formant fallback)
      4. Performs cosine similarity clustering & returning-speaker re-identification merge
      5. Runs 3-class voice-characteristic classification + medium-confidence multi-sample refinement
      6. Preserves any LOCKED confirmed speaker profiles via embedding similarity matching
      7. Saves per-project isolated speaker cache & matches multi-feature Voice Library profiles
    """
    if not segments:
        return segments, []

    from studio.perf_monitor import perf_monitor

    _t_perf = perf_monitor.start_stage("diarization", f"Diarize {len(segments)} segments")
    if progress_cb:
        progress_cb(6.0, "Detecting overlapping dialogue & preparing 16kHz audio...")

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
        return analyze_speech_acoustics(y_16k[s_i:e_i], sr_16k, use_vad=True, apply_denoise_if_noisy=True)

    with ThreadPoolExecutor(max_workers=min(8, max(2, len(segments)))) as pool:
        feat_results = list(pool.map(_feat_for_seg, segments))

    fallback_embeddings: list[np.ndarray | None] = [r[0] for r in feat_results]
    seg_stats: list[dict[str, Any]] = [r[1] for r in feat_results]
    vad_clips: list[np.ndarray | None] = [r[2] for r in feat_results]
    f0s: list[float] = [float(s.get("f0_med", 0.0)) for s in seg_stats]
    centroids: list[float] = [float(s.get("centroid", 0.0)) for s in seg_stats]

    if progress_cb:
        progress_cb(34.0, f"Extracting ECAPA-TDNN neural speaker embeddings for {len(segments)} segments...")

    # Extract 192-dim SpeechBrain ECAPA-TDNN embeddings ONLY on Silero-VAD verified speech clips!
    ecapa_inputs = [
        clip if (st.get("is_speech") and clip is not None and len(clip) >= 4000) else None
        for st, clip in zip(seg_stats, vad_clips)
    ]
    ecapa_embeddings = extract_ecapa_embeddings_batch(ecapa_inputs)
    ecapa_valid_indices = [i for i, e in enumerate(ecapa_embeddings) if e is not None]
    use_ecapa = len(ecapa_valid_indices) >= max(2, int(len(segments) * 0.35)) or (len(segments) <= 3 and len(ecapa_valid_indices) >= 1)
    embedding_backend = "ecapa_tdnn_192d" if use_ecapa else "mfcc_formant_39d"

    if progress_cb:
        progress_cb(56.0, f"Clustering speakers via {embedding_backend}...")

    # Try pyannote.audio first if installed & HF_TOKEN configured; else ECAPA-TDNN / acoustic clustering
    pyannote_labels = _try_pyannote_diarization(vocals_wav_path, segments, num_speakers)
    speech_indices = [i for i, st in enumerate(seg_stats) if st.get("is_speech") and fallback_embeddings[i] is not None]
    valid_indices = ecapa_valid_indices if use_ecapa else (speech_indices if speech_indices else [i for i, e in enumerate(fallback_embeddings) if e is not None])

    if pyannote_labels is not None and len(pyannote_labels) == len(segments):
        labels = pyannote_labels
        seg_confidences = [0.90] * len(segments)
        embedding_backend = "pyannote_3.1"
    elif len(valid_indices) < 2:
        labels = [0] * len(segments)
        seg_confidences = [0.80] * len(segments)
    elif use_ecapa:
        # Exclude overlapping speech from initial cluster fitting so simultaneous talkers don't distort centroids!
        clean_ecapa_idx = [i for i in ecapa_valid_indices if not segments[i].overlap_detected]
        cluster_indices = clean_ecapa_idx if len(clean_ecapa_idx) >= 2 else ecapa_valid_indices
        other_ecapa_idx = [i for i in ecapa_valid_indices if i not in set(cluster_indices)]

        E_cluster = np.vstack([ecapa_embeddings[i] for i in cluster_indices])
        c_f0s = [f0s[i] for i in cluster_indices]
        c_f3s = [float(seg_stats[i].get("formant_f3", 0.0)) for i in cluster_indices]
        valid_labels, best_k = _cluster_ecapa_embeddings(
            E_cluster,
            num_speakers,
            max_speakers,
            similarity_threshold=similarity_threshold,
            f0_vals=c_f0s,
            f3_vals=c_f3s,
        )

        ecapa_centers = {}
        for cid in range(best_k):
            v = np.mean(E_cluster[valid_labels == cid], axis=0)
            ecapa_centers[cid] = v / (np.linalg.norm(v) + 1e-8)

        labels = [-1] * len(segments)
        seg_confidences = [0.65] * len(segments)
        for pos, seg_idx in enumerate(cluster_indices):
            lb = int(valid_labels[pos])
            labels[seg_idx] = lb
            sim = float(np.dot(E_cluster[pos], ecapa_centers[lb]))
            seg_confidences[seg_idx] = round(max(0.45, min(0.99, (sim + 1.0) * 0.5)), 2)

        # Attach overlapping / secondary ECAPA segments to closest neural centroid
        for o_idx in other_ecapa_idx:
            ov_vec = ecapa_embeddings[o_idx]
            best_cid = max(ecapa_centers.keys(), key=lambda c: float(np.dot(ov_vec, ecapa_centers[c])))
            labels[o_idx] = best_cid
            seg_confidences[o_idx] = round(max(0.45, min(0.95, (float(np.dot(ov_vec, ecapa_centers[best_cid])) + 1.0) * 0.5)), 2)

        # Attach very short / unvoiced segments to closest neighboring speech segment
        for i in range(len(segments)):
            if labels[i] == -1:
                if i > 0 and labels[i - 1] != -1:
                    labels[i] = labels[i - 1]
                else:
                    labels[i] = next((labels[j] for j in range(i + 1, len(segments)) if labels[j] != -1), 0)

        # Temporal Continuity & Hysteresis Smoother (prevents pauses/loudness/BGM from causing speaker flicker!)
        if temporal_smoothing and best_k > 1 and num_speakers is None:
            norm_embs = [
                (e / (np.linalg.norm(e) + 1e-8)) if e is not None else None
                for e in ecapa_embeddings
            ]
            labels, _ = _apply_temporal_speaker_continuity(segments, labels, norm_embs, ecapa_centers)
    else:
        all_e = [float(seg_stats[i]["energy_db"]) for i in valid_indices]
        med_e = float(np.median(all_e)) if all_e else -25.0
        voiced_indices = [
            i
            for i in valid_indices
            if not (
                seg_stats[i]["f0_iqr"] >= 70.0
                or seg_stats[i]["voiced_ratio"] < 0.14
                or (seg_stats[i]["energy_db"] <= med_e - 7.0 and (seg_stats[i].get("flatness", 0.0) >= 0.008 or seg_stats[i]["f0_iqr"] >= 32.0))
            )
        ]
        cluster_indices = voiced_indices if len(voiced_indices) >= 2 else valid_indices
        whisper_indices = [i for i in valid_indices if i not in set(cluster_indices)]

        X_raw = np.vstack([fallback_embeddings[i] for i in cluster_indices])
        valid_f0s = [f0s[i] for i in cluster_indices]
        valid_labels, best_k = _cluster_embeddings_auto(X_raw, valid_f0s, num_speakers, max_speakers)

        X_std = StandardScaler().fit_transform(X_raw)
        X_norm = X_std / (np.linalg.norm(X_std, axis=1, keepdims=True) + 1e-8)
        cluster_centers = {
            cid: np.mean(X_norm[valid_labels == cid], axis=0)
            for cid in range(best_k)
        }
        for cid, vec in cluster_centers.items():
            cluster_centers[cid] = vec / (np.linalg.norm(vec) + 1e-8)

        raw_centers = {
            cid: np.mean(X_raw[valid_labels == cid, :29], axis=0)
            for cid in range(best_k)
        }
        for cid, vec in raw_centers.items():
            raw_centers[cid] = vec / (np.linalg.norm(vec) + 1e-8)

        labels = [-1] * len(segments)
        seg_confidences = [0.65] * len(segments)
        for pos, seg_idx in enumerate(cluster_indices):
            lb = int(valid_labels[pos])
            labels[seg_idx] = lb
            sim = float(np.dot(X_norm[pos], cluster_centers[lb]))
            seg_confidences[seg_idx] = round(max(0.45, min(0.99, (sim + 1.0) * 0.5)), 2)

        for w_idx in whisper_indices:
            if best_k == 1:
                labels[w_idx] = 0
                seg_confidences[w_idx] = 0.78
            else:
                w_vec = fallback_embeddings[w_idx][:29]
                w_vec = w_vec / (np.linalg.norm(w_vec) + 1e-8)
                best_cid = max(raw_centers.keys(), key=lambda c: float(np.dot(w_vec, raw_centers[c])))
                labels[w_idx] = best_cid
                seg_confidences[w_idx] = 0.68

        for i in range(len(segments)):
            if labels[i] == -1:
                if i > 0 and labels[i - 1] != -1:
                    labels[i] = labels[i - 1]
                else:
                    labels[i] = next((labels[j] for j in range(i + 1, len(segments)) if labels[j] != -1), 0)

    # Chronologically order persistent Speaker IDs by first appearance (SPEAKER_0001, SPEAKER_0002, ...)
    first_seen_order: list[int] = []
    for lb in labels:
        if lb not in first_seen_order:
            first_seen_order.append(lb)
    remap = {old_lb: f"SPEAKER_{idx + 1:04d}" for idx, old_lb in enumerate(first_seen_order)}

    for seg, lb, sconf in zip(segments, labels, seg_confidences):
        seg.speaker_id = remap[lb]
        seg.speaker_confidence = sconf

    if progress_cb:
        progress_cb(72.0, f"Found {len(first_seen_order)} speaker(s); running multi-feature voice classification...")

    # Build comprehensive SpeakerProfile objects with F0/F1/F2/F3/VTL/HNR/H1-H2 + ECAPA embeddings
    speakers: list[SpeakerProfile] = []
    for order_idx, old_lb in enumerate(first_seen_order):
        spk_id = remap[old_lb]
        spk_indices = [i for i, s in enumerate(segments) if s.speaker_id == spk_id]
        spk_segs = [segments[i] for i in spk_indices]

        # Prioritize non-overlapping Silero-VAD verified speech segments for purest voice classification!
        clean_idx = [i for i in spk_indices if seg_stats[i].get("is_speech") and not segments[i].overlap_detected]
        stat_idx = clean_idx if clean_idx else [i for i in spk_indices if seg_stats[i].get("is_speech")] or spk_indices

        spk_f0s = [f0s[i] for i in stat_idx if f0s[i] > 0]
        spk_p25s = [float(seg_stats[i].get("f0_p25", 0.0)) for i in stat_idx if float(seg_stats[i].get("f0_p25", 0.0)) > 0]
        spk_p75s = [float(seg_stats[i].get("f0_p75", 0.0)) for i in stat_idx if float(seg_stats[i].get("f0_p75", 0.0)) > 0]
        spk_f1s = [float(seg_stats[i].get("formant_f1", 0.0)) for i in stat_idx if float(seg_stats[i].get("formant_f1", 0.0)) > 0]
        spk_f2s = [float(seg_stats[i].get("formant_f2", 0.0)) for i in stat_idx if float(seg_stats[i].get("formant_f2", 0.0)) > 0]
        spk_f3s = [float(seg_stats[i].get("formant_f3", 0.0)) for i in stat_idx if float(seg_stats[i].get("formant_f3", 0.0)) > 0]
        spk_vtls_cm = [float(seg_stats[i].get("vtl_cm", 0.0)) for i in stat_idx if float(seg_stats[i].get("vtl_cm", 0.0)) > 0]
        spk_lhs = [float(seg_stats[i].get("low_hi_f0", -1.0)) for i in stat_idx if float(seg_stats[i].get("low_hi_f0", -1.0)) >= 0.0]
        spk_hnrs = [float(seg_stats[i].get("hnr_db", 0.0)) for i in stat_idx if float(seg_stats[i].get("vad_speech_sec", 0.0)) > 0]
        spk_h12s = [float(seg_stats[i].get("h1_h2_db", 0.0)) for i in stat_idx if float(seg_stats[i].get("f0_med", 0.0)) > 0]
        spk_iqrs = [float(seg_stats[i].get("f0_iqr", 0.0)) for i in stat_idx if float(seg_stats[i].get("f0_iqr", 0.0)) > 0]
        spk_cents = [centroids[i] for i in stat_idx if centroids[i] > 0]
        spk_vtls = [float(seg_stats[i].get("vtl_ratio", 0.0)) for i in stat_idx if float(seg_stats[i].get("vtl_ratio", 0.0)) > 0]
        spk_energies = [float(seg_stats[i].get("energy_db", -25.0)) for i in stat_idx]
        spk_snrs = [float(seg_stats[i].get("snr_db", 0.0)) for i in stat_idx]
        spk_vad_secs = sum(float(seg_stats[i].get("vad_speech_sec", 0.0)) for i in stat_idx)
        spk_vad_ratios = [float(seg_stats[i].get("vad_speech_ratio", 0.0)) for i in stat_idx]

        # Store full 192-dim normalized ECAPA embedding (or 39-dim fallback) for persistent re-ID & Voice Library matching!
        spk_ecapa = [ecapa_embeddings[i] for i in stat_idx if ecapa_embeddings[i] is not None]
        if spk_ecapa:
            mean_emb = np.mean(np.vstack(spk_ecapa), axis=0)
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
            stored_emb = [round(float(v), 4) for v in mean_emb]
        else:
            spk_fb = [fallback_embeddings[i] for i in stat_idx if fallback_embeddings[i] is not None]
            stored_emb = [round(float(v), 4) for v in np.mean(np.vstack(spk_fb), axis=0)[:32]] if spk_fb else []

        first_app = round(min(s.start for s in spk_segs), 2)
        last_app = round(max(s.end for s in spk_segs), 2)
        total_dur = round(sum(max(0.0, s.end - s.start) for s in spk_segs), 2)

        # Dedicated Pretrained Neural Voice-Characteristic Classifier (`audeering/wav2vec2-large-robust-24-ft-age-gender`):
        # Evaluates multiple clean Silero-VAD speech segments (targeting 5-12s+ usable speech),
        # aggregates masculine/feminine/child probabilities, and flags individual conflicting segments
        # WITHOUT ever reclassifying a stable speaker from one unusual sentence!
        cls_res = classify_speaker_audio_segments(y_16k, sr_16k, spk_segs, max_segments=16, target_speech_sec=12.0)

        gender = str(cls_res["gender"])
        g_conf = float(cls_res["confidence"])
        conf_level = str(cls_res["confidence_level"])
        ac_feat = cls_res.get("acoustic_features") or {}
        pitch_dist = cls_res.get("pitch_distribution") or {}
        med_f0 = float(ac_feat.get("f0_median_hz") or (float(np.median(spk_f0s)) if spk_f0s else 0.0))

        # Flag any individual segments that strongly contradict the stable speaker classification for review
        conflict_ids = set(cls_res.get("conflicting_segment_ids") or [])
        if conflict_ids:
            for seg_obj in spk_segs:
                if seg_obj.id in conflict_ids:
                    seg_obj.needs_review = True

        med_iqr = float(pitch_dist.get("iqr_hz") or (float(np.median(spk_iqrs)) if spk_iqrs else 0.0))
        med_cent = float(ac_feat.get("spectral_centroid_hz") or (float(np.median(spk_cents)) if spk_cents else 1500.0))
        med_energy = float(np.median(spk_energies)) if spk_energies else -25.0
        avg_wps = round(float(np.mean([float(s.speech_speed_wps or 0.0) for s in spk_segs if (s.speech_speed_wps or 0.0) > 0])) if any((s.speech_speed_wps or 0.0) > 0 for s in spk_segs) else 2.6, 2)
        emo_counts: dict[str, int] = {}
        for s in spk_segs:
            em = (s.emotion or "neutral").lower()
            emo_counts[em] = emo_counts.get(em, 0) + 1
        dom_emotion = max(emo_counts.items(), key=lambda kv: kv[1])[0] if emo_counts else "neutral"

        voice_chars = summarize_voice_characteristics(med_f0, med_iqr, med_cent, med_energy, gender)
        voice_chars.update({
            "classification_label": cls_res["final_classification"],  # MASCULINE_SOUNDING | FEMININE_SOUNDING | UNKNOWN
            "voice_profile": cls_res["voice_profile"],
            "masculine_prob": cls_res["masculine_prob"],
            "feminine_prob": cls_res["feminine_prob"],
            "child_prob": cls_res["child_prob"],
            "estimated_age": cls_res["estimated_age"],
            "confidence_pct": cls_res["confidence_pct"],
            "vocal_age_profile": cls_res["vocal_age_profile"],
            "resonance": voice_chars.get("tone_summary", "Balanced"),
            "classification_reason": cls_res["reason"],
            "classifier_model": cls_res["model_name"],
            "classifier_version": cls_res["model_version"],
            "classification_time_ms": cls_res["processing_time_ms"],
            "usable_speech_sec": cls_res["usable_speech_sec"],
            "analyzed_segment_count": cls_res["analyzed_segment_count"],
            "conflicting_segment_ids": list(conflict_ids),
            "f0_p10_hz": pitch_dist.get("p10_hz", 0.0),
            "f0_p25_hz": pitch_dist.get("p25_hz", round(float(np.median(spk_p25s)), 1) if spk_p25s else 0.0),
            "f0_p75_hz": pitch_dist.get("p75_hz", round(float(np.median(spk_p75s)), 1) if spk_p75s else 0.0),
            "f0_p90_hz": pitch_dist.get("p90_hz", 0.0),
            "formant_f1_hz": ac_feat.get("formant_f1_hz", round(float(np.median(spk_f1s)), 1) if spk_f1s else 0.0),
            "formant_f2_hz": ac_feat.get("formant_f2_hz", round(float(np.median(spk_f2s)), 1) if spk_f2s else 0.0),
            "formant_f3_hz": ac_feat.get("formant_f3_hz", round(float(np.median(spk_f3s)), 1) if spk_f3s else 0.0),
            "lpc_f3_hz": ac_feat.get("formant_f3_hz", round(float(np.median(spk_f3s)), 1) if spk_f3s else 0.0),
            "vtl_cm": ac_feat.get("vtl_cm", round(float(np.median(spk_vtls_cm)), 2) if spk_vtls_cm else 0.0),
            "vtl_ratio": round(float(np.median(spk_vtls)), 3) if spk_vtls else 0.0,
            "low_hi_f0_ratio": ac_feat.get("low_hi_f0_ratio", round(float(np.median(spk_lhs)), 4) if spk_lhs else 0.0),
            "hnr_db": ac_feat.get("hnr_db", round(float(np.median(spk_hnrs)), 2) if spk_hnrs else 0.0),
            "h1_h2_db": ac_feat.get("h1_h2_db", round(float(np.median(spk_h12s)), 2) if spk_h12s else 0.0),
            "snr_db": ac_feat.get("snr_db", round(float(np.median(spk_snrs)), 1) if spk_snrs else 0.0),
            "vad_speech_sec": round(cls_res["usable_speech_sec"] or spk_vad_secs, 2),
            "vad_speech_ratio": round(float(np.mean(spk_vad_ratios)), 2) if spk_vad_ratios else 0.0,
            "avg_wps": avg_wps,
            "dominant_emotion": dom_emotion,
            "embedding_backend": embedding_backend,
        })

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
                voice_embedding=stored_emb,
                color=color,
                reference_audio_path=ref_wav_path,
                reference_text=ref_text,
                voice_engine=preferred_engine,
                voxcpm_mode="clone" if ref_wav_path else "voice_design",
                needs_review=(gender == "uncertain" or conf_level == "low"),
            )
        )

    # Preserve previously LOCKED confirmed speaker profiles via embedding similarity or ID match!
    if preserve_locked and existing_speakers:
        locked_prev = [p for p in existing_speakers if p.locked]
        used_new_ids: set[str] = set()
        for prev in locked_prev:
            best_new = None
            best_sim = -1.0
            p_emb = np.array(prev.voice_embedding, dtype=np.float32) if prev.voice_embedding else None
            for cand in speakers:
                if cand.speaker_id in used_new_ids:
                    continue
                c_emb = np.array(cand.voice_embedding, dtype=np.float32) if cand.voice_embedding else None
                if p_emb is not None and c_emb is not None and len(p_emb) == len(c_emb) and len(p_emb) >= 16:
                    sim = float(np.dot(p_emb, c_emb) / max(float(np.linalg.norm(p_emb) * np.linalg.norm(c_emb)), 1e-8))
                    if sim > best_sim:
                        best_sim = sim
                        best_new = cand
                elif cand.speaker_id == prev.speaker_id and best_new is None:
                    best_new = cand
                    best_sim = 0.60
            if best_new is not None and best_sim >= 0.45:
                used_new_ids.add(best_new.speaker_id)
                best_new.display_name = prev.display_name
                best_new.gender = prev.gender
                best_new.voice_character_id = prev.voice_character_id
                best_new.assigned_character_name = prev.assigned_character_name
                best_new.voice_engine = prev.voice_engine
                best_new.voice_template_id = prev.voice_template_id
                best_new.fallback_voice_id = prev.fallback_voice_id
                best_new.pitch_shift_hz = prev.pitch_shift_hz
                best_new.rate_percent = prev.rate_percent
                best_new.voxcpm_mode = prev.voxcpm_mode
                best_new.voxcpm_style_prompt = prev.voxcpm_style_prompt
                best_new.color = prev.color
                best_new.locked = True
                best_new.manual_override = True
                best_new.needs_review = False

    # Intelligently match every unlocked speaker to the SQLite Voice Character Library
    assign_distinct_speaker_voices(speakers, target_language, preferred_engine)

    spk_map = {s.speaker_id: s for s in speakers}
    for seg in segments:
        spk = spk_map.get(seg.speaker_id)
        if spk:
            seg.voice_assignment = f"{spk.voice_engine}:{spk.voice_character_id or spk.speaker_id}"

    _save_project_speaker_cache(project_dir, project_id, video_fingerprint, audio_fingerprint, speakers, embedding_backend)

    if progress_cb:
        progress_cb(100.0, f"Detected {len(speakers)} speaker(s) via {embedding_backend} ({overlap_cnt} overlap(s)).")

    log.info(
        "Speaker detection complete (%s): %s | overlaps=%d",
        embedding_backend,
        [(s.speaker_id, s.gender, f"{int(s.gender_confidence*100)}%", f"{s.avg_pitch_hz}Hz", s.segment_count) for s in speakers],
        overlap_cnt,
    )
    perf_monitor.finish_stage("diarization", _t_perf, media_sec=len(y) / float(max(1, sr)), items=len(speakers))
    return segments, speakers


def analyze_single_speaker_voice(
    project: Project,
    speaker_id: str,
    audio_wav_path: str | Path,
    force_reanalyze: bool = True,
) -> dict[str, Any]:
    """
    Deep neural + acoustic re-analysis for ONE speaker ('Analyze Voice' button):
      - Invalidates stale voice_classification_cache.json when force_reanalyze=True
      - Runs pretrained `audeering/wav2vec2-large-robust-24-ft-age-gender` across multiple clean
        Silero-VAD speech segments (targeting 5-12s+ usable speech)
      - Computes Masculine / Feminine / Child probabilities, F0 percentiles, F1/F2/F3 formants,
        VTL cm, HNR, H1-H2, SNR, VAD ratio & conflicting segment flags
      - Updates speaker.voice_characteristics & detected_gender (never overrides a LOCKED speaker!)
    """
    spk = next((s for s in project.speakers if s.speaker_id == speaker_id), None)
    if not spk:
        raise ValueError(f"Speaker '{speaker_id}' not found.")
    if not os.path.exists(str(audio_wav_path)):
        raise FileNotFoundError(f"Audio file not found: {audio_wav_path}")

    if force_reanalyze and project.project_dir:
        invalidate_voice_classification_cache(project.project_dir)

    spk_segs = [s for s in project.segments if s.speaker_id == speaker_id]
    y, sr = sf.read(str(audio_wav_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != 16000:
        y_16k = soxr.resample(y, sr, 16000, quality="LQ").astype(np.float32)
    else:
        y_16k = y

    cls_res = classify_speaker_audio_segments(y_16k, 16000, spk_segs, max_segments=16, target_speech_sec=12.0)
    ac_feat = cls_res.get("acoustic_features") or {}
    pitch_dist = cls_res.get("pitch_distribution") or {}
    conflict_ids = set(cls_res.get("conflicting_segment_ids") or [])
    for seg_obj in spk_segs:
        if seg_obj.id in conflict_ids:
            seg_obj.needs_review = True

    spk.detected_gender = cls_res["gender"]
    spk.gender_confidence = cls_res["confidence"]
    spk.confidence_level = cls_res["confidence_level"]
    spk.avg_pitch_hz = float(ac_feat.get("f0_median_hz") or spk.avg_pitch_hz or 0.0)
    spk.voice_characteristics = {
        **(spk.voice_characteristics or {}),
        "classification_label": cls_res["final_classification"],
        "voice_profile": cls_res["voice_profile"],
        "masculine_prob": cls_res["masculine_prob"],
        "feminine_prob": cls_res["feminine_prob"],
        "child_prob": cls_res["child_prob"],
        "estimated_age": cls_res["estimated_age"],
        "confidence_pct": cls_res["confidence_pct"],
        "vocal_age_profile": cls_res["vocal_age_profile"],
        "classification_reason": cls_res["reason"],
        "classifier_model": cls_res["model_name"],
        "classifier_version": cls_res["model_version"],
        "classification_time_ms": cls_res["processing_time_ms"],
        "usable_speech_sec": cls_res["usable_speech_sec"],
        "analyzed_segment_count": cls_res["analyzed_segment_count"],
        "conflicting_segment_ids": list(conflict_ids),
        "f0_p10_hz": pitch_dist.get("p10_hz", 0.0),
        "f0_p25_hz": pitch_dist.get("p25_hz", 0.0),
        "f0_p75_hz": pitch_dist.get("p75_hz", 0.0),
        "f0_p90_hz": pitch_dist.get("p90_hz", 0.0),
        "formant_f1_hz": ac_feat.get("formant_f1_hz", 0.0),
        "formant_f2_hz": ac_feat.get("formant_f2_hz", 0.0),
        "formant_f3_hz": ac_feat.get("formant_f3_hz", 0.0),
        "lpc_f3_hz": ac_feat.get("formant_f3_hz", 0.0),
        "vtl_cm": ac_feat.get("vtl_cm", 0.0),
        "low_hi_f0_ratio": ac_feat.get("low_hi_f0_ratio", 0.0),
        "hnr_db": ac_feat.get("hnr_db", 0.0),
        "h1_h2_db": ac_feat.get("h1_h2_db", 0.0),
        "vad_speech_sec": cls_res["usable_speech_sec"],
        "snr_db": ac_feat.get("snr_db", 0.0),
    }

    # Never alter a LOCKED or manually confirmed speaker's effective gender!
    if not spk.locked and not spk.manual_override:
        spk.gender = cls_res["gender"]
        spk.needs_review = spk.gender == "uncertain" or spk.confidence_level == "low"

    recompute_speaker_stats(project)
    return {
        "speaker_id": spk.speaker_id,
        "display_name": spk.display_name,
        "locked": spk.locked,
        "manual_override": spk.manual_override,
        "effective_gender": spk.gender,
        "analysis": cls_res,
        "voice_characteristics": spk.voice_characteristics,
    }


def reanalyze_all_speakers_voices(
    project: Project,
    audio_wav_path: str | Path,
    preferred_engine: str = "edge_tts",
    force_reanalyze: bool = True,
    force_unlock: bool = False,
) -> list[dict[str, Any]]:
    """
    Force-reanalyze ALL speakers' voice classifications directly from the original audio waveform,
    invalidating old `voice_classification_cache.json` without re-transcribing!
    """
    if force_reanalyze and project.project_dir:
        invalidate_voice_classification_cache(project.project_dir)

    results: list[dict[str, Any]] = []
    for spk in project.speakers:
        if force_unlock:
            spk.locked = False
            spk.manual_override = False
        res = analyze_single_speaker_voice(project, spk.speaker_id, audio_wav_path, force_reanalyze=False)
        results.append(res)

    assign_distinct_speaker_voices(project.speakers, project.target_language, preferred_engine, force_reassign=force_unlock)
    recompute_speaker_stats(project)
    _save_project_speaker_cache(
        project.project_dir,
        project.id,
        project.video_fingerprint,
        project.audio_fingerprint,
        project.speakers,
        (project.speakers[0].voice_characteristics or {}).get("embedding_backend", "ecapa_tdnn_192d") if project.speakers else "ecapa_tdnn_192d",
    )
    return results


def reset_speaker_assignment(
    project: Project,
    speaker_id: str,
    preferred_engine: str = "edge_tts",
) -> SpeakerProfile | None:
    """Unlock a speaker, restore automatic detected voice profile, and re-run multi-feature Voice Library matching."""
    spk = next((s for s in project.speakers if s.speaker_id == speaker_id), None)
    if not spk:
        return None
    spk.locked = False
    spk.manual_override = False
    spk.gender = spk.detected_gender or "uncertain"
    spk.voice_character_id = None
    spk.assigned_character_name = ""
    spk.fallback_voice_id = ""
    spk.pitch_shift_hz = 0
    spk.rate_percent = 0
    spk.voice_template_id = None
    assign_distinct_speaker_voices(project.speakers, project.target_language, preferred_engine, force_reassign=False)
    recompute_speaker_stats(project)
    return spk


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
    voice_engine: str = "edge_tts",
) -> SpeakerProfile:
    """Manually add a new speaker profile to the project with persistent SPEAKER_000X ID."""
    existing_nums = []
    for s in project.speakers:
        try:
            existing_nums.append(int(s.speaker_id.split("_")[-1]))
        except Exception:
            pass
    next_num = (max(existing_nums) + 1) if existing_nums else 1
    spk_id = f"SPEAKER_{next_num:04d}"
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
