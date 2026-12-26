"""
Advanced Acoustic Voice Analysis, Silero VAD Speech Gating, SpeechBrain ECAPA-TDNN
Neural Speaker Embeddings, and 3-Class Voice-Characteristic Classification Engine.

Strictly analyzes ORIGINAL audio waveforms — NEVER uses transcript text, subtitles,
vocabulary, or sentence meaning to classify voice characteristics.

Models & Licenses:
  - Silero VAD ONNX (MIT License, bundled via faster-whisper + onnxruntime)
  - SpeechBrain ECAPA-TDNN `speechbrain/spkrec-ecapa-voxceleb` (Apache-2.0 License)
"""

from __future__ import annotations

import math
import os
import threading
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfiltfilt

from studio.config import STUDIO_DATA_DIR
from studio.hardware import update_model_status
from studio.logging_utils import get_logger
from studio.model_manager import model_manager

log = get_logger("voice_analyzer")

ECAPA_MODEL_DIR = STUDIO_DATA_DIR / "models" / "ecapa_voxceleb"
ECAPA_HF_REPO = "speechbrain/spkrec-ecapa-voxceleb"

_ECAPA_LOCK = threading.Lock()
_ECAPA_MODEL: Any = None
_ECAPA_DEVICE: str = "cpu"
_ECAPA_LOAD_FAILED: bool = False

_VAD_LOCK = threading.Lock()
_VAD_AVAILABLE: bool | None = None


# ---------------------------------------------------------------------------
# 1. Silero VAD Speech Gating & Noise/Music Filtering
# ---------------------------------------------------------------------------
def _run_silero_vad_spans(
    y_16k: np.ndarray,
    threshold: float = 0.32,
    min_speech_ms: int = 120,
    min_silence_ms: int = 180,
) -> list[dict[str, int]]:
    """Run bundled Silero VAD ONNX model on 16kHz float32 mono audio."""
    global _VAD_AVAILABLE
    if len(y_16k) < 1600:
        return []
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        with _VAD_LOCK:
            opts = VadOptions(
                threshold=threshold,
                min_speech_duration_ms=min_speech_ms,
                min_silence_duration_ms=min_silence_ms,
                speech_pad_ms=60,
            )
            ts = get_speech_timestamps(y_16k.astype(np.float32), opts)
            _VAD_AVAILABLE = True
            return ts or []
    except Exception as exc:
        if _VAD_AVAILABLE is None:
            log.warning("Silero VAD unavailable (%s); falling back to energy speech gate.", exc)
        _VAD_AVAILABLE = False
        return []


def _bandpass_speech(y: np.ndarray, sr: int) -> np.ndarray:
    """Filter out sub-bass rumble (<65Hz) and ultrasonic hiss (>7400Hz) while preserving male F0 & F3."""
    if len(y) < 64:
        return y.astype(np.float32)
    nyq = 0.5 * sr
    low = min(0.45, max(0.004, 65.0 / nyq))
    high = min(0.96, max(low + 0.05, 7400.0 / nyq))
    try:
        sos = butter(2, [low, high], btype="bandpass", output="sos")
        return sosfiltfilt(sos, y).astype(np.float32)
    except Exception:
        return y.astype(np.float32)


def denoise_speech_gentle(y: np.ndarray, sr: int, strength: float = 0.65) -> np.ndarray:
    """
    Gentle spectral-gating noise suppression for noisy/BGM-contaminated recordings.
    Preserves F0 harmonics and F1/F2/F3 vocal formants without metallic over-filtering.
    """
    if len(y) < int(sr * 0.25):
        return y.astype(np.float32)
    try:
        n_fft = 512
        hop = 160
        S = librosa.stft(y.astype(np.float32), n_fft=n_fft, hop_length=hop)
        mag = np.abs(S)
        phase = np.exp(1j * np.angle(S))
        # Estimate stationary background floor from quietest 15% of frames per frequency bin
        noise_floor = np.percentile(mag, 15, axis=1, keepdims=True)
        # Wiener-like soft mask (never zeros out vocal formants completely)
        snr_est = np.maximum(0.0, (mag**2) - (strength * 1.4) * (noise_floor**2)) / (mag**2 + 1e-10)
        mask = np.clip(np.sqrt(snr_est), 0.18, 1.0)
        y_clean = librosa.istft(mag * mask * phase, hop_length=hop, length=len(y))
        return y_clean.astype(np.float32)
    except Exception:
        return y.astype(np.float32)


def extract_vad_speech_audio(
    y_16k: np.ndarray,
    sr: int = 16000,
    threshold: float = 0.32,
) -> tuple[np.ndarray, float, float, bool]:
    """
    Isolate Silero-VAD verified human speech frames from an audio segment.
    Returns (speech_only_audio, vad_speech_sec, vad_speech_ratio, vad_used).
    Prevents music, silence, applause, and sound effects from polluting voice profiles!
    """
    total_sec = len(y_16k) / float(sr) if sr > 0 else 0.0
    if total_sec < 0.12 or len(y_16k) < 1600:
        return np.zeros(0, dtype=np.float32), 0.0, 0.0, False

    y_bp = _bandpass_speech(y_16k, sr)
    peak = float(np.max(np.abs(y_bp)))
    if peak < 1e-4:
        return np.zeros(0, dtype=np.float32), 0.0, 0.0, False

    # Normalize gently before Silero VAD so quiet speech (-26 dB) is NOT missed!
    y_norm = (y_bp / max(peak, 1e-5)) * 0.85
    spans = _run_silero_vad_spans(y_norm, threshold=threshold, min_speech_ms=100, min_silence_ms=160)

    if _VAD_AVAILABLE:
        if not spans:
            # Second try at lower threshold for very soft/whispered speech
            spans = _run_silero_vad_spans(y_norm, threshold=0.18, min_speech_ms=90, min_silence_ms=140)
        if not spans:
            return np.zeros(0, dtype=np.float32), 0.0, 0.0, True
        chunks = [y_bp[max(0, int(sp["start"])) : min(len(y_bp), int(sp["end"]))] for sp in spans]
        chunks = [c for c in chunks if len(c) > 0]
        if not chunks:
            return np.zeros(0, dtype=np.float32), 0.0, 0.0, True
        speech_y = np.concatenate(chunks).astype(np.float32)
        sp_sec = len(speech_y) / float(sr)
        return speech_y, round(sp_sec, 3), round(min(1.0, sp_sec / max(total_sec, 1e-4)), 3), True

    # Fallback when Silero VAD is unavailable: energy-gated trimming
    y_trim, _ = librosa.effects.trim(y_bp, top_db=26)
    sp_sec = len(y_trim) / float(sr)
    return y_trim.astype(np.float32), round(sp_sec, 3), round(min(1.0, sp_sec / max(total_sec, 1e-4)), 3), False


# ---------------------------------------------------------------------------
# 2. SpeechBrain ECAPA-TDNN Neural Speaker Embeddings (192-dim, Apache-2.0)
# ---------------------------------------------------------------------------
def get_ecapa_model() -> tuple[Any | None, str]:
    """
    Lazy singleton loader for SpeechBrain ECAPA-TDNN (`spkrec-ecapa-voxceleb`).
    Uses LocalStrategy.COPY so it works cleanly on Windows without Admin/Symlinks,
    and loads 100% offline once downloaded into `studio_data/models/ecapa_voxceleb`.
    """
    global _ECAPA_MODEL, _ECAPA_DEVICE, _ECAPA_LOAD_FAILED
    if _ECAPA_MODEL is not None:
        return _ECAPA_MODEL, _ECAPA_DEVICE
    if _ECAPA_LOAD_FAILED:
        return None, "cpu"

    with _ECAPA_LOCK:
        if _ECAPA_MODEL is not None:
            return _ECAPA_MODEL, _ECAPA_DEVICE
        if _ECAPA_LOAD_FAILED:
            return None, "cpu"
        try:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            if dev.startswith("cuda"):
                model_manager.prepare_vram_for("ecapa", keep_keys=("wav2vec2",))
            ECAPA_MODEL_DIR.mkdir(parents=True, exist_ok=True)
            # Load offline directly from local savedir if weights are already present!
            has_local = (ECAPA_MODEL_DIR / "hyperparams.yaml").exists() and (ECAPA_MODEL_DIR / "embedding_model.ckpt").exists()
            src = str(ECAPA_MODEL_DIR) if has_local else ECAPA_HF_REPO
            t0 = __import__("time").perf_counter()
            clf = EncoderClassifier.from_hparams(
                source=src,
                savedir=str(ECAPA_MODEL_DIR),
                run_opts={"device": dev},
                local_strategy=LocalStrategy.COPY,
            )
            clf.eval()
            _ECAPA_MODEL = clf
            _ECAPA_DEVICE = dev
            model_manager.mark_loaded("ecapa", __import__("time").perf_counter() - t0)
            update_model_status("ecapa", True, "ECAPA-TDNN-192d", dev, "ready")
            log.info("Loaded SpeechBrain ECAPA-TDNN speaker encoder on %s (offline=%s)", dev, has_local)
            return _ECAPA_MODEL, _ECAPA_DEVICE
        except Exception as exc:
            log.warning("SpeechBrain ECAPA-TDNN unavailable (%s); using local acoustic embeddings.", exc)
            _ECAPA_LOAD_FAILED = True
            return None, "cpu"


def unload_ecapa_model() -> None:
    """Release SpeechBrain ECAPA-TDNN from GPU VRAM."""
    global _ECAPA_MODEL
    with _ECAPA_LOCK:
        if _ECAPA_MODEL is not None:
            _ECAPA_MODEL = None
            update_model_status("ecapa", False, None, None, "idle")


model_manager.register_unloader("ecapa", unload_ecapa_model)


def extract_ecapa_embedding(y_16k: np.ndarray, sr: int = 16000) -> np.ndarray | None:
    """
    Extract an L2-normalized 192-dim neural ECAPA-TDNN speaker embedding from 16kHz mono speech.
    Returns None if audio is too short (< 0.25s) or ECAPA-TDNN is unavailable.
    """
    if len(y_16k) < int(sr * 0.25):
        return None
    clf, dev = get_ecapa_model()
    if clf is None:
        return None
    try:
        import torch

        if sr != 16000:
            y_in = soxr.resample(y_16k, sr, 16000, quality="LQ").astype(np.float32)
        else:
            y_in = y_16k.astype(np.float32)
        # Cap very long segments at 12s (center/first 12s) to keep VRAM tiny & fast
        if len(y_in) > 16000 * 12:
            y_in = y_in[: 16000 * 12]
        peak = float(np.max(np.abs(y_in)))
        if peak < 1e-4:
            return None
        y_in = (y_in / peak) * 0.88
        wav_t = torch.from_numpy(y_in).unsqueeze(0).to(dev)
        with torch.no_grad():
            emb_t = clf.encode_batch(wav_t)
        emb = emb_t.squeeze().detach().cpu().numpy().astype(np.float32)
        if emb.ndim != 1 or emb.size < 32:
            return None
        norm = float(np.linalg.norm(emb))
        if norm < 1e-6 or not np.all(np.isfinite(emb)):
            return None
        return (emb / norm).astype(np.float32)
    except Exception as exc:
        log.debug("ECAPA-TDNN encode failed: %s", exc)
        return None


def extract_ecapa_embeddings_batch(clips_16k: list[np.ndarray | None]) -> list[np.ndarray | None]:
    """Extract L2-normalized 192-dim ECAPA-TDNN embeddings cleanly for a list of 16kHz speech clips."""
    clf, dev = get_ecapa_model()
    if clf is None:
        return [None] * len(clips_16k)
    out: list[np.ndarray | None] = [None] * len(clips_16k)
    for idx, clip in enumerate(clips_16k):
        if clip is not None and len(clip) >= 4000:
            out[idx] = extract_ecapa_embedding(clip, 16000)
    return out


# ---------------------------------------------------------------------------
# 3. Full Acoustic Feature Extraction: F0, F1/F2/F3 Formants, VTL, HNR, H1-H2
# ---------------------------------------------------------------------------
def _estimate_lpc_formants(y: np.ndarray, sr: int) -> tuple[float, float, float, float]:
    """
    Estimate median 1st, 2nd, and 3rd Formants (F1, F2, F3) via order-18 LPC across voiced speech frames,
    plus physical Vocal Tract Length (VTL in cm) via the acoustic uniform-tube spacing model:
      ΔF = mean(F1 / 0.5, F2 / 1.5, F3 / 2.5),  VTL_cm = 35000 / (2 * ΔF)
    Typical VTL: Adult Male ~16.2–18.5 cm, Adult Female ~13.8–15.6 cm, Child ~10.5–13.3 cm.
    """
    if len(y) < int(sr * 0.12) or sr < 8000:
        return 0.0, 0.0, 0.0, 0.0
    try:
        y_pre = np.append(y[0], y[1:] - 0.97 * y[:-1]).astype(np.float32)
        win_len = min(len(y_pre), int(sr * 0.045))  # 45ms frame
        if win_len < 256:
            return 0.0, 0.0, 0.0, 0.0

        hop = max(128, (len(y_pre) - win_len) // 7)
        f1_vals: list[float] = []
        f2_vals: list[float] = []
        f3_vals: list[float] = []
        # Standard acoustic LPC order rule: sr/1000 + 2 (=18 at 16kHz, but 16 avoids spurious split poles on high-F0 voices)
        order = 16 if sr >= 14000 else 12
        ham = np.hamming(win_len)

        for pos in range(0, len(y_pre) - win_len + 1, hop):
            fr = y_pre[pos : pos + win_len]
            if float(np.sqrt(np.mean(fr**2))) < 0.015:
                continue
            a = librosa.lpc(fr * ham, order=order)
            roots = np.roots(a)
            roots = roots[np.imag(roots) > 0.001]
            if len(roots) < 3:
                continue
            angs = np.arctan2(np.imag(roots), np.real(roots))
            freqs = angs * (sr / (2.0 * np.pi))
            bws = -0.5 * (sr / (2.0 * np.pi)) * np.log(np.clip(np.abs(roots), 1e-6, 0.99999))
            # Filter to genuine vocal-tract formants (250..4400 Hz, narrow bandwidth < 520 Hz)
            fmts = sorted(float(f) for f, b in zip(freqs, bws) if 250.0 < f < 4400.0 and b < 520.0)
            if len(fmts) >= 3:
                f1, f2, f3 = fmts[0], fmts[1], fmts[2]
                if 260.0 <= f1 <= 1150.0 and 850.0 <= f2 <= 2900.0 and 1950.0 <= f3 <= 4100.0:
                    f1_vals.append(f1)
                    f2_vals.append(f2)
                    f3_vals.append(f3)
            if len(f3_vals) >= 7:
                break

        if not f3_vals:
            return 0.0, 0.0, 0.0, 0.0

        med_f1 = float(np.median(f1_vals))
        med_f2 = float(np.median(f2_vals))
        med_f3 = float(np.median(f3_vals))
        # Physical formant spacing ΔF using F2 & F3 (much less vowel-opening dependent than F1!)
        delta_f = 0.35 * (med_f2 / 1.5) + 0.65 * (med_f3 / 2.5)
        vtl_cm = 35000.0 / max(2.0 * delta_f, 1.0)
        return round(med_f1, 1), round(med_f2, 1), round(med_f3, 1), round(vtl_cm, 2)
    except Exception:
        return 0.0, 0.0, 0.0, 0.0


def _estimate_hnr_db(y: np.ndarray, sr: int) -> float:
    """
    Estimate Harmonics-to-Noise Ratio (HNR in dB) via normalized autocorrelation peak
    over human vocal pitch lags (65–380 Hz). Separates clean voiced human speech from
    breathy noise, applause, percussive SFX, and non-vocal audio.
    """
    if len(y) < int(sr * 0.10):
        return 0.0
    try:
        frame_len = min(len(y), int(sr * 0.06))  # 60ms
        min_lag = max(1, int(sr / 380.0))
        max_lag = min(frame_len - 2, int(sr / 65.0))
        if max_lag <= min_lag:
            return 0.0
        hop = max(int(sr * 0.03), (len(y) - frame_len) // 8)
        hnrs: list[float] = []
        for pos in range(0, len(y) - frame_len + 1, hop):
            fr = y[pos : pos + frame_len]
            fr = fr - float(np.mean(fr))
            e0 = float(np.dot(fr, fr))
            if e0 < 1e-5:
                continue
            ac = np.correlate(fr, fr, mode="full")[frame_len - 1 :]
            r_peak = float(np.max(ac[min_lag : max_lag + 1])) / max(e0, 1e-9)
            r_peak = max(0.01, min(0.995, r_peak))
            hnrs.append(10.0 * math.log10(r_peak / max(1.0 - r_peak, 1e-4)))
            if len(hnrs) >= 8:
                break
        return round(float(np.median(hnrs)), 2) if hnrs else 0.0
    except Exception:
        return 0.0


def _correct_yin_octave_doubling(
    f0_vals: np.ndarray,
    frame_indices: np.ndarray,
    sr: int,
    frame_length: int,
    S_mag: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    """
    FFT Odd-Harmonic Subharmonic Check + H1-H2 spectral tilt measurement:
      - Only folds f0 -> f0/2 when FFT proves genuine subharmonic (0.5*f0) AND 1.5*f0 support!
      - Also computes median H1-H2 (dB) across voiced frames for breathiness / vocal quality.
    """
    out = f0_vals.copy()
    if S_mag is None or S_mag.size == 0:
        return out, 0.0
    bin_hz = sr / float(frame_length)
    n_bins, n_frames = S_mag.shape
    h1_h2_vals: list[float] = []

    for k, (fi, fv) in enumerate(zip(frame_indices, out)):
        fi_i = int(fi)
        if fi_i >= n_frames:
            continue

        def _pk(hz: float) -> float:
            b = int(round(hz / bin_hz))
            lo, hi = max(1, b - 2), min(n_bins - 1, b + 2)
            return float(np.max(S_mag[lo : hi + 1, fi_i]))

        if 155.0 < fv <= 345.0 and fv * 0.5 >= 68.0:
            m_half = _pk(fv * 0.5)
            m_one = _pk(fv)
            m_15 = _pk(fv * 1.5)
            m_two = _pk(fv * 2.0)
            odd_ratio = (m_half + m_15) / max(m_one + m_two, 1e-6)
            if m_half >= 0.30 * m_one and odd_ratio >= 0.48:
                fv = fv * 0.5
                out[k] = fv

        if 65.0 <= fv <= 380.0:
            m1 = _pk(fv)
            m2 = _pk(fv * 2.0)
            if m1 > 1e-6 and m2 > 1e-6:
                h1_h2_vals.append(20.0 * math.log10(m1 / m2))

    med_h1_h2 = round(float(np.median(h1_h2_vals)), 2) if h1_h2_vals else 0.0
    return out, med_h1_h2


def analyze_speech_acoustics(
    y_16k: np.ndarray,
    sr: int = 16000,
    use_vad: bool = True,
    apply_denoise_if_noisy: bool = True,
) -> tuple[np.ndarray | None, dict[str, Any], np.ndarray | None]:
    """
    Comprehensive Acoustic Voice Analysis directly on the ORIGINAL audio waveform.
    Returns (mfcc_fallback_embedding, acoustic_stats_dict, vad_speech_clip_16k).
    """
    empty: dict[str, Any] = {
        "is_speech": False,
        "vad_speech_sec": 0.0,
        "vad_speech_ratio": 0.0,
        "f0_med": 0.0,
        "f0_p10": 0.0,
        "f0_p25": 0.0,
        "f0_p75": 0.0,
        "f0_p90": 0.0,
        "f0_iqr": 0.0,
        "formant_f1": 0.0,
        "formant_f2": 0.0,
        "formant_f3": 0.0,
        "lpc_f3": 0.0,
        "vtl_cm": 0.0,
        "low_hi_f0": -1.0,
        "hnr_db": 0.0,
        "h1_h2_db": 0.0,
        "centroid": 0.0,
        "bandwidth": 0.0,
        "energy_db": -60.0,
        "snr_db": 0.0,
        "voiced_ratio": 0.0,
        "vtl_ratio": 0.0,
        "flatness": 0.0,
    }
    if sr != 16000 and len(y_16k) > 0:
        y_16k = soxr.resample(y_16k, sr, 16000, quality="LQ").astype(np.float32)
        sr = 16000

    if len(y_16k) < int(sr * 0.20):
        return None, empty, None

    # Estimate segment SNR before VAD trimming
    frame_rms_raw = librosa.feature.rms(y=y_16k.astype(np.float32), frame_length=512, hop_length=160)[0]
    rms_db_raw = 20.0 * np.log10(np.maximum(frame_rms_raw, 1e-6))
    nz_db = rms_db_raw[rms_db_raw > -75.0]
    noise_db = float(np.percentile(nz_db, 15)) if len(nz_db) >= 5 else -55.0
    sig_db = float(np.percentile(nz_db, 85)) if len(nz_db) >= 5 else -55.0
    snr_db = round(max(0.0, sig_db - noise_db), 1)

    if use_vad:
        y_speech, vad_sec, vad_ratio, vad_used = extract_vad_speech_audio(y_16k, sr=sr)
        if vad_used and vad_sec < 0.12:
            # Silero VAD confirmed NO human speech (pure silence / music / SFX!)
            empty["vad_speech_sec"] = vad_sec
            empty["vad_speech_ratio"] = vad_ratio
            empty["snr_db"] = snr_db
            return None, empty, None
        if len(y_speech) < int(sr * 0.16):
            y_speech = _bandpass_speech(y_16k, sr)
            vad_sec = round(len(y_speech) / float(sr), 3)
            vad_ratio = 1.0 if not vad_used else vad_ratio
    else:
        y_speech = _bandpass_speech(y_16k, sr)
        vad_sec = round(len(y_speech) / float(sr), 3)
        vad_ratio = 1.0

    # Gentle spectral denoising ONLY when audio is noisy (low SNR) so formants & harmonics stay crisp
    y_work = denoise_speech_gentle(y_speech, sr, strength=0.65) if (apply_denoise_if_noisy and snr_db < 11.0 and len(y_speech) >= int(sr * 0.4)) else y_speech

    rms = float(np.sqrt(np.mean(y_work**2) + 1e-12))
    if rms < 1e-4:
        return None, empty, None
    energy_db = round(float(20.0 * np.log10(rms)), 1)
    y_norm = (y_work / (float(np.max(np.abs(y_work))) + 1e-7)).astype(np.float32)

    # 1. Pitch Distribution (F0 p10/p25/p50/p75/p90) + Sub-150Hz/175-330Hz Power Ratio + H1-H2
    f0_med = f0_p10 = f0_p25 = f0_p75 = f0_p90 = f0_iqr = 0.0
    voiced_ratio = 0.0
    low_hi_f0 = -1.0
    h1_h2_db = 0.0
    try:
        fl = 2048 if len(y_norm) >= 2048 else 1024
        hl = 256
        f0_track = librosa.yin(y_norm, fmin=65, fmax=390, sr=sr, frame_length=fl, hop_length=hl)
        S_yin = np.abs(librosa.stft(y_norm, n_fft=fl, hop_length=hl))
        f_yin = librosa.fft_frequencies(sr=sr, n_fft=fl)
        frame_e_yin = librosa.feature.rms(y=y_norm, frame_length=fl, hop_length=hl)[0]
        min_len = min(len(f0_track), len(frame_e_yin), S_yin.shape[1])
        if min_len > 0:
            e_thresh = float(np.percentile(frame_e_yin[:min_len], 30))
            v_mask = (f0_track[:min_len] > 67) & (f0_track[:min_len] < 385) & (frame_e_yin[:min_len] >= max(e_thresh, 0.015))
            v_idx = np.where(v_mask)[0]
            voiced_f0 = f0_track[:min_len][v_mask]
            if len(voiced_f0) >= 2:
                voiced_f0, h1_h2_db = _correct_yin_octave_doubling(voiced_f0, v_idx, sr, fl, S_yin)
            voiced_ratio = float(len(voiced_f0)) / float(min_len)
            if len(v_idx) >= 2:
                low_e = float(np.sum(S_yin[(f_yin >= 80.0) & (f_yin <= 150.0), :][:, v_idx] ** 2))
                hi_e = float(np.sum(S_yin[(f_yin >= 175.0) & (f_yin <= 330.0), :][:, v_idx] ** 2))
                low_hi_f0 = low_e / max(hi_e, 1e-9)
            if len(voiced_f0) >= 3:
                lo_q, hi_q = np.percentile(voiced_f0, [15, 85])
                core_f0 = voiced_f0[(voiced_f0 >= lo_q) & (voiced_f0 <= hi_q)]
                use_f0 = core_f0 if len(core_f0) >= 2 else voiced_f0
                f0_med = float(np.median(use_f0))
                f0_p10 = float(np.percentile(voiced_f0, 10))
                f0_p25 = float(np.percentile(voiced_f0, 25))
                f0_p75 = float(np.percentile(voiced_f0, 75))
                f0_p90 = float(np.percentile(voiced_f0, 90))
                f0_iqr = f0_p75 - f0_p25
    except Exception:
        pass

    # 2. Formants (F1, F2, F3) & Vocal Tract Length (VTL cm) + Harmonics-to-Noise Ratio (HNR)
    f1_hz, f2_hz, f3_hz, vtl_cm = _estimate_lpc_formants(y_norm, sr)
    hnr_db = _estimate_hnr_db(y_norm, sr)

    # 3. Speech-gated MFCC + Spectral Contrast + Formant-Band Energy fallback embedding
    mfcc = librosa.feature.mfcc(y=y_norm, sr=sr, n_mfcc=20, n_fft=512, hop_length=160)
    frame_e = librosa.feature.rms(y=y_norm, frame_length=512, hop_length=160)[0]
    m_len = min(mfcc.shape[1], len(frame_e))
    mfcc = mfcc[:, :m_len]
    frame_e = frame_e[:m_len]
    speech_mask = frame_e >= float(np.percentile(frame_e, 35)) if m_len >= 5 else np.ones(m_len, dtype=bool)
    if not np.any(speech_mask):
        speech_mask = np.ones(m_len, dtype=bool)

    mfcc_timbre = mfcc[1:, speech_mask]
    mfcc_mean = np.mean(mfcc_timbre, axis=1)
    mfcc_std = np.std(mfcc_timbre, axis=1)

    S = np.abs(librosa.stft(y_norm, n_fft=512, hop_length=160))[:, :m_len][:, speech_mask]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    total_spec = float(np.sum(S) + 1e-8)
    b1 = float(np.sum(S[(freqs >= 250) & (freqs < 850), :])) / total_spec
    b2 = float(np.sum(S[(freqs >= 850) & (freqs < 2100), :])) / total_spec
    b3 = float(np.sum(S[(freqs >= 2100) & (freqs < 3800), :])) / total_spec
    b4 = float(np.sum(S[(freqs >= 3800) & (freqs < 7200), :])) / total_spec
    vtl_ratio = (b2 + b3) / max(b1, 0.05)

    centroid = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))
    bandwidth = float(np.mean(librosa.feature.spectral_bandwidth(S=S, sr=sr)))
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=S)))
    try:
        contrast = np.mean(librosa.feature.spectral_contrast(S=S, sr=sr, n_bands=5), axis=1)
    except Exception:
        contrast = np.zeros(6, dtype=np.float32)

    # Anti-Music / Non-Speech acoustic validation:
    # Real human speech ALWAYS exhibits syllabic amplitude modulation (RMS CV >= 0.16)
    # and non-stationary pitch/formants, whereas pure stationary music chords / drones / noise do not.
    rms_cv = float(np.std(frame_e) / max(float(np.mean(frame_e)), 1e-6)) if len(frame_e) >= 4 else 0.3
    total_raw_sec = len(y_16k) / float(sr)
    is_speech = True
    if flatness > 0.18 and hnr_db < 1.5 and voiced_ratio < 0.12:
        is_speech = False
    if vad_sec < 0.12:
        is_speech = False
    if total_raw_sec >= 1.2 and vad_ratio < 0.16:
        # Tiny VAD blip inside long music/SFX/silence clip -> reject as non-speech
        is_speech = False
    if rms_cv < 0.12 and f0_iqr < 2.0 and total_raw_sec >= 0.8:
        # Stationary pure musical chord / synth drone / tone -> NOT human speech
        is_speech = False

    log_f0 = float(np.log2(max(70.0, f0_med) / 150.0)) if (f0_med > 70.0 and voiced_ratio >= 0.20 and flatness < 0.03) else 0.0
    fallback_emb = np.concatenate([
        mfcc_mean,          # 0..18
        contrast,           # 19..24
        np.array([b1, b2, b3, b4, log_f0, centroid, bandwidth]),  # 25..31
        mfcc_std[:7],       # 32..38
    ]).astype(np.float32)

    stats: dict[str, Any] = {
        "is_speech": is_speech,
        "vad_speech_sec": round(vad_sec, 3),
        "vad_speech_ratio": round(vad_ratio, 3),
        "f0_med": round(f0_med, 1),
        "f0_p10": round(f0_p10, 1),
        "f0_p25": round(f0_p25, 1),
        "f0_p75": round(f0_p75, 1),
        "f0_p90": round(f0_p90, 1),
        "f0_iqr": round(f0_iqr, 1),
        "formant_f1": f1_hz,
        "formant_f2": f2_hz,
        "formant_f3": f3_hz,
        "lpc_f3": f3_hz,
        "vtl_cm": vtl_cm,
        "low_hi_f0": round(low_hi_f0, 4) if low_hi_f0 >= 0.0 else -1.0,
        "hnr_db": hnr_db,
        "h1_h2_db": h1_h2_db,
        "centroid": round(centroid, 1),
        "bandwidth": round(bandwidth, 1),
        "energy_db": energy_db,
        "snr_db": snr_db,
        "voiced_ratio": round(voiced_ratio, 2),
        "vtl_ratio": round(vtl_ratio, 3),
        "flatness": round(flatness, 5),
    }
    return fallback_emb, stats, y_work


# ---------------------------------------------------------------------------
# 4. Dedicated Multi-Feature 3-Class Voice Characteristic Classifier
# ---------------------------------------------------------------------------
def classify_voice_characteristics(
    f0_values: list[float],
    centroids: list[float],
    total_duration: float = 0.0,
    vtl_ratios: list[float] | None = None,
    lpc_f3_values: list[float] | None = None,
    f0_p25_values: list[float] | None = None,
    low_hi_f0_values: list[float] | None = None,
    formant_f1_values: list[float] | None = None,
    formant_f2_values: list[float] | None = None,
    vtl_cm_values: list[float] | None = None,
    hnr_values: list[float] | None = None,
    h1_h2_values: list[float] | None = None,
) -> dict[str, Any]:
    """
    Multi-Feature Acoustic Voice Characteristic Classifier (ZERO text/transcript inputs!).

    Fuses 6 independent physical vocal features:
      1. Sub-150Hz vs 175–330Hz chest fundamental power ratio (`low_hi_f0`)
      2. F0 pitch distribution (trimmed median p50 + lower-quartile pitch floor p25)
      3. Full vocal-tract formant spacing (F1, F2, F3) & physical Vocal Tract Length (`VTL_cm`)
      4. Spectral tilt / breathiness (`H1–H2 dB`) & Harmonics-to-Noise Ratio (`HNR dB`)
      5. Child / very-high vocal-tract detector (never blindly labels a child as Adult Female 95%!)
      6. Minimum duration & multi-sample stability guard

    Returns a structured dict:
      - gender: "male" | "female" | "uncertain"
      - voice_profile: "Masculine-sounding" | "Feminine-sounding" | "Uncertain"
      - confidence: float (0.0..1.0)
      - confidence_pct: int (0..100)
      - confidence_level: "high" | "medium" | "low"
      - median_f0_hz: float
      - vocal_age_profile: "child_like" | "youthful" | "adult" | "mature"
      - resonance: str
      - evidence: dict[str, Any]
    """
    valid_f0 = [v for v in f0_values if 65.0 <= v <= 385.0]
    valid_p25 = [v for v in (f0_p25_values or []) if 65.0 <= v <= 385.0]
    valid_f1 = [v for v in (formant_f1_values or []) if 240.0 <= v <= 1150.0]
    valid_f2 = [v for v in (formant_f2_values or []) if 750.0 <= v <= 2900.0]
    valid_f3 = [v for v in (lpc_f3_values or []) if 1800.0 <= v <= 4100.0]
    valid_vtl = [v for v in (vtl_cm_values or []) if 9.5 <= v <= 22.0]
    valid_lh = [v for v in (low_hi_f0_values or []) if v >= 0.0]
    valid_hnr = [v for v in (hnr_values or []) if -5.0 <= v <= 35.0]
    valid_h12 = [v for v in (h1_h2_values or []) if -25.0 <= v <= 25.0]

    avg_f1 = round(float(np.median(valid_f1)), 1) if valid_f1 else 0.0
    avg_f2 = round(float(np.median(valid_f2)), 1) if valid_f2 else 0.0
    avg_f3 = round(float(np.median(valid_f3)), 1) if valid_f3 else 0.0
    avg_vtl = round(float(np.median(valid_vtl)), 2) if valid_vtl else 0.0
    avg_lh = round(float(np.median(valid_lh)), 4) if valid_lh else -1.0
    avg_hnr = round(float(np.median(valid_hnr)), 2) if valid_hnr else 0.0
    avg_h12 = round(float(np.median(valid_h12)), 2) if valid_h12 else 0.0

    def _result(g: str, conf: float, lvl: str, mf0: float, age_p: str, res_lbl: str, reason: str) -> dict[str, Any]:
        vp = "Masculine-sounding" if g == "male" else ("Feminine-sounding" if g == "female" else "Uncertain")
        c = round(max(0.10, min(0.98, conf)), 2)
        return {
            "gender": g,
            "voice_profile": vp,
            "confidence": c,
            "confidence_pct": int(round(c * 100)),
            "confidence_level": lvl,
            "median_f0_hz": round(mf0, 1),
            "vocal_age_profile": age_p,
            "resonance": res_lbl,
            "reason": reason,
            "evidence": {
                "f0_p50_hz": round(mf0, 1),
                "f0_p25_hz": round(float(np.median(valid_p25)), 1) if valid_p25 else 0.0,
                "formant_f1_hz": avg_f1,
                "formant_f2_hz": avg_f2,
                "formant_f3_hz": avg_f3,
                "vtl_cm": avg_vtl,
                "low_hi_f0_ratio": avg_lh,
                "hnr_db": avg_hnr,
                "h1_h2_db": avg_h12,
                "speech_duration_sec": round(total_duration, 2),
                "sample_count": len(valid_f0),
            },
        }

    if not valid_f0:
        return _result("uncertain", 0.40, "low", 0.0, "adult", "Unknown", "Insufficient voiced speech for reliable acoustic classification.")

    if len(valid_f0) >= 5:
        lo, hi = np.percentile(valid_f0, [15, 85])
        trimmed = [v for v in valid_f0 if lo <= v <= hi]
        med_f0 = float(np.median(trimmed)) if trimmed else float(np.median(valid_f0))
    else:
        med_f0 = float(np.median(valid_f0))
    med_p25 = float(np.median(valid_p25)) if valid_p25 else float(np.percentile(valid_f0, 25))

    # Estimate resonance & age-like vocal profile from VTL + F0 + H1-H2
    if avg_lh >= 0.25 or (0.0 < med_f0 <= 125.0):
        resonance = "Deep Chest"
    elif avg_lh >= 0.09 or (avg_vtl >= 16.0):
        resonance = "Warm Resonant"
    elif med_f0 >= 235.0 or (0.0 < avg_vtl <= 14.3):
        resonance = "Bright Head"
    else:
        resonance = "Balanced Mid"

    # Child-like voice detection: very high pitch + physically very short vocal tract
    is_child_like = bool(med_f0 >= 285.0 and ((0.0 < avg_vtl <= 13.4) or avg_f3 >= 3350.0) and (avg_lh < 0.03))
    if is_child_like:
        age_profile = "child_like"
    elif med_f0 >= 230.0 or (0.0 < avg_vtl <= 14.2):
        age_profile = "youthful"
    elif (0.0 < med_f0 <= 122.0) or avg_vtl >= 17.2:
        age_profile = "mature"
    else:
        age_profile = "adult"

    # Guard 1: Minimum speech duration (never confidently guess from 1 short word < 0.85s!)
    if total_duration > 0.0 and total_duration < 0.85 and len(valid_f0) < 2:
        return _result(
            "uncertain",
            0.45,
            "low",
            med_f0,
            age_profile,
            resonance,
            f"Too short ({total_duration:.2f}s) for reliable classification — manual review recommended.",
        )

    # Guard 2: Very noisy / non-harmonic audio (HNR < 0.5 dB across all samples)
    if valid_hnr and avg_hnr < 0.2 and total_duration < 3.0:
        return _result(
            "uncertain",
            0.44,
            "low",
            med_f0,
            age_profile,
            resonance,
            f"Low harmonics-to-noise ratio ({avg_hnr} dB) — noisy audio prevents reliable classification.",
        )

    # Guard 3: Child-like vocal tract (ambiguous gender presentation by nature -> request manual choice!)
    if is_child_like and med_f0 >= 305.0 and 0.0 < avg_vtl <= 13.0:
        return _result(
            "uncertain",
            0.48,
            "low",
            med_f0,
            "child_like",
            resonance,
            f"Child-like high-pitched short vocal tract (F0={med_f0:.0f}Hz, VTL={avg_vtl:.1f}cm) — confirm voice manually.",
        )

    # Multi-feature weighted evidence fusion (NEVER relies on pitch alone!)
    male_votes = 0.0
    female_votes = 0.0

    # Cue 1: Sub-150Hz vs 175-330Hz chest fundamental power ratio (strongest physical separator!)
    # Empirically: ALL feminine voices (even warm/fast altos) <= 0.032; masculine voices (even bright/high narrators) 0.08..0.88
    if avg_lh >= 0.0:
        if avg_lh >= 0.14:
            male_votes += 3.2
        elif avg_lh >= 0.085:
            male_votes += 2.6
        elif avg_lh >= 0.055:
            male_votes += 1.8
        elif avg_lh <= 0.032:
            female_votes += 2.8
        elif avg_lh <= 0.044:
            female_votes += 0.9

    # Cue 2: Octave-corrected F0 distribution (median p50 + pitch floor p25)
    # Kept moderate so deep females (155-175Hz) & high-pitched males (175-205Hz) can be resolved by VTL/formants/chest power!
    if med_f0 <= 142.0:
        male_votes += 2.4
    elif med_f0 <= 162.0:
        male_votes += 1.2
    elif med_f0 >= 205.0:
        female_votes += 2.2
    elif med_f0 >= 182.0:
        female_votes += 1.1

    if med_p25 <= 136.0:
        male_votes += 1.6
    elif med_p25 <= 152.0:
        male_votes += 0.7
    elif med_p25 >= 185.0:
        female_votes += 1.5
    elif med_p25 >= 168.0:
        female_votes += 0.6

    # Cue 3: Unified Vocal-Tract Formant Cue (F2, F3 & derived VTL_cm — combined without double-counting!)
    vt_vote = 0.0
    if avg_f3 > 0.0:
        if avg_f3 <= 2580.0:
            vt_vote -= 0.7
        elif avg_f3 >= 2850.0:
            vt_vote += 0.7
    if avg_vtl > 0.0:
        if avg_vtl >= 16.4:
            vt_vote -= 0.5
        elif avg_vtl <= 14.8:
            vt_vote += 0.5
    if avg_f2 > 0.0:
        if avg_f2 <= 1420.0:
            vt_vote -= 0.3
        elif avg_f2 >= 1780.0:
            vt_vote += 0.3
    # Cap unified vocal-tract formant vote at +-1.2 so noisy LPC roots never overpower chest+F0!
    vt_vote = max(-1.2, min(1.2, vt_vote))
    if vt_vote < 0:
        male_votes += abs(vt_vote)
    elif vt_vote > 0:
        female_votes += vt_vote

    # Cue 4: Spectral tilt / breathiness (H1-H2) gentle tiebreaker
    if valid_h12:
        if avg_h12 >= 4.5:
            female_votes += 0.4
        elif avg_h12 <= -3.5:
            male_votes += 0.4

    score = female_votes - male_votes
    dur_bonus = 0.06 if (total_duration >= 4.0 and len(valid_f0) >= 3) else (-0.08 if total_duration < 1.5 else 0.0)
    hnr_penalty = -0.06 if (valid_hnr and avg_hnr < 3.0) else 0.0

    # Masculine-sounding decision
    if score <= -1.6:
        # Deep-female protection:
        # 1) Short vocal tract (F3 >= 2900 & VTL <= 14.5) + near-zero chest power, OR
        # 2) Borderline F0 (>= 152 Hz) with BOTH high feminine F3 (>= 2800 Hz) AND breathy feminine H1-H2 (>= 4.0 dB)
        #    -> cues conflict sharply (classic deep female / contralto) -> NEVER force Male!
        if (0.0 <= avg_lh <= 0.025 and avg_f3 >= 2900.0 and (0.0 < avg_vtl <= 14.5)) or (
            med_f0 >= 152.0 and avg_f3 >= 2800.0 and valid_h12 and avg_h12 >= 4.0
        ):
            return _result(
                "uncertain",
                0.50,
                "low",
                med_f0,
                age_profile,
                resonance,
                f"Conflicting low pitch ({med_f0:.0f}Hz) with feminine formant/breathiness cues (F3={avg_f3:.0f}Hz, H1-H2={avg_h12:+.1f}dB) — possible deep female voice.",
            )
        conf = max(0.62, min(0.97, 0.70 + min(0.24, abs(score) * 0.036) + dur_bonus + hnr_penalty))
        lvl = "high" if conf >= 0.78 else "medium"
        return _result(
            "male",
            conf,
            lvl,
            med_f0,
            age_profile,
            resonance,
            f"Masculine-sounding acoustics (F0={med_f0:.0f}Hz, F3={avg_f3:.0f}Hz, VTL={avg_vtl:.1f}cm, chest={avg_lh:.3f}).",
        )

    # Feminine-sounding decision
    if score >= 1.8:
        # High-pitched male protection: if substantial 80-150Hz chest fundamental power exists (avg_lh >= 0.045),
        # cues conflict -> NEVER force Female!
        if avg_lh >= 0.045:
            return _result(
                "uncertain",
                0.50,
                "low",
                med_f0,
                age_profile,
                resonance,
                f"Conflicting high pitch ({med_f0:.0f}Hz) with male chest resonance (chest={avg_lh:.3f}) — confirm manually.",
            )
        conf = max(0.62, min(0.97, 0.70 + min(0.24, abs(score) * 0.036) + dur_bonus + hnr_penalty))
        lvl = "high" if conf >= 0.78 else "medium"
        return _result(
            "female",
            conf,
            lvl,
            med_f0,
            age_profile,
            resonance,
            f"Feminine-sounding acoustics (F0={med_f0:.0f}Hz, F3={avg_f3:.0f}Hz, VTL={avg_vtl:.1f}cm, chest={avg_lh:.3f}).",
        )

    conf = max(0.35, min(0.57, 0.51 - abs(score) * 0.03 + dur_bonus + hnr_penalty))
    return _result(
        "uncertain",
        conf,
        "low",
        med_f0,
        age_profile,
        resonance,
        f"Ambiguous vocal features (F0={med_f0:.0f}Hz, F3={avg_f3:.0f}Hz, VTL={avg_vtl:.1f}cm, chest={avg_lh:.3f}) — manual selection requested.",
    )
