"""
Advanced Smart Two-Pass Fast-Speech Transcription Engine (v2.0).

Features:
  1. Dedicated audio preprocessing (channel check, soxr 16kHz, 70Hz rumble filter,
     gentle spectral noise suppression, speech-presence boost, RMS normalization)
     on a separate copy so original rendering audio is never altered.
  2. Three processing profiles:
       - fast:          beam=1, quick single-pass VAD
       - balanced:      beam=3, word timestamps, fast-speech VAD, Pass 2 refinement
       - high_accuracy: beam=5, temp fallback, word timestamps, full Pass 2 + gap recovery
  3. Smart speech-boundary overlapping chunking for long videos with overlap deduplication.
  4. Two-Pass Refinement:
       - Pass 1: Full transcription with context continuity & word timestamps
       - Pass 2: Re-decodes low-confidence / rapid-speech segments & high-energy missed-speech gaps
         (never fabricates words; flags unclear regions for manual review).
  5. Per-segment Green/Yellow/Red confidence, speech speed (WPS), local audio quality,
     unclear word detection, missing-speech warnings, and range re-transcription.
"""

from __future__ import annotations

import gc
import math
import re
import sys
import threading
import types
from pathlib import Path
from typing import Any, Callable

import librosa
import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfiltfilt

# Python 3.14+ compatibility shim if PyAV is absent
if "av" not in sys.modules:
    try:
        import av  # noqa: F401
    except ImportError:
        sys.modules["av"] = types.ModuleType("av")

from studio.audio_event_engine import (
    EVT_HUMAN_SPEECH,
    EVT_OVERLAPPING_SPEECH,
    EVT_UNCERTAIN,
    classify_audio_window,
)
from studio.cache_manager import compute_text_hash
from studio.config import LANGUAGES, WHISPER_MODELS
from studio.hardware import check_hf_model_cached, update_model_status
from studio.logging_utils import get_logger
from studio.model_manager import model_manager
from studio.models import AppSettings, Segment
from studio.perf_monitor import perf_monitor

log = get_logger("transcription")

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL = None
_CACHED_KEY: tuple[str, str, str] | None = None

_TERMINAL_PUNCT = re.compile(r"[.!?។៕。！？…\"'”’)\]]\s*$")


# ---------------------------------------------------------------------------
# Whisper Model Management (Cached, GPU CUDA with Automatic CPU Fallback)
# ---------------------------------------------------------------------------
def _resolve_whisper_repo(model_id: str) -> str:
    for item in WHISPER_MODELS:
        if item["id"] == model_id:
            return str(item.get("hf_repo") or model_id)
    return model_id


def _choose_device_and_compute(settings: AppSettings, force_cpu: bool = False, model_id: str = "") -> tuple[str, str]:
    if force_cpu or settings.ai_device == "cpu":
        return "cpu", "int8"

    has_ct2_cuda = False
    try:
        import ctranslate2

        has_ct2_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        has_ct2_cuda = False

    if has_ct2_cuda and settings.ai_device in ("auto", "cuda"):
        compute = settings.whisper_compute_type
        # Fine-tuned Khmer small model (~480MB) loses Khmer Unicode byte precision under int8 quantization;
        # ALWAYS keep full float16 on CUDA for crisp Khmer spelling!
        if model_id == "whisper-khmer":
            compute = "float16"
        elif compute == "auto":
            compute = "int8_float16"
        return "cuda", compute

    return "cpu", "int8"


def get_whisper_model(model_id: str, settings: AppSettings, force_cpu: bool = False):
    """Load and cache Faster-Whisper model without redundant reloads."""
    global _CACHED_MODEL, _CACHED_KEY
    try:
        import torch  # Ensures cuBLAS/CUDA DLL search paths are initialized on Windows before CTranslate2
    except Exception:
        pass
    from faster_whisper import WhisperModel

    repo = _resolve_whisper_repo(model_id)
    device, compute_type = _choose_device_and_compute(settings, force_cpu=force_cpu, model_id=model_id)
    cache_dir = settings.model_storage_dir.strip() or None
    key = (repo, device, compute_type)

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None and _CACHED_KEY == key:
            return _CACHED_MODEL, device

        if _CACHED_MODEL is not None:
            _CACHED_MODEL = None
            _CACHED_KEY = None
            gc.collect()

        update_model_status("whisper", False, model_id, device, "loading")
        model_manager.prepare_vram_for("whisper", keep_keys=("ast",))
        is_cached_local = bool(check_hf_model_cached(repo, cache_dir or "").get("cached"))
        t_load = __import__("time").perf_counter()
        try:
            log.info("Loading Whisper model '%s' (repo=%s, device=%s, compute=%s, local_only=%s)", model_id, repo, device, compute_type, is_cached_local)
            try:
                model = WhisperModel(repo, device=device, compute_type=compute_type, download_root=cache_dir, local_files_only=is_cached_local)
            except Exception as loc_err:
                if is_cached_local:
                    log.debug("Whisper local_files_only retry with online check: %s", loc_err)
                    model = WhisperModel(repo, device=device, compute_type=compute_type, download_root=cache_dir)
                else:
                    raise
            _CACHED_MODEL = model
            _CACHED_KEY = key
            model_manager.mark_loaded("whisper", __import__("time").perf_counter() - t_load)
            update_model_status("whisper", True, model_id, device, "ready")
            return model, device
        except Exception as exc:
            if device == "cuda":
                log.warning("CUDA Whisper load failed (%s), falling back to CPU int8", exc)
                model = WhisperModel(repo, device="cpu", compute_type="int8", download_root=cache_dir, local_files_only=is_cached_local)
                _CACHED_MODEL = model
                _CACHED_KEY = (repo, "cpu", "int8")
                model_manager.mark_loaded("whisper", __import__("time").perf_counter() - t_load)
                update_model_status("whisper", True, model_id, "cpu", "ready")
                return model, "cpu"
            update_model_status("whisper", False, model_id, None, "error")
            raise


def unload_whisper_model() -> None:
    """Release Whisper from GPU VRAM before loading VoxCPM2 on 6GB-8GB GPUs."""
    global _CACHED_MODEL, _CACHED_KEY
    with _MODEL_LOCK:
        if _CACHED_MODEL is not None:
            log.info("Unloading cached Whisper model to free memory/VRAM")
            _CACHED_MODEL = None
            _CACHED_KEY = None
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            update_model_status("whisper", False, None, None, "idle")


model_manager.register_unloader("whisper", unload_whisper_model)


# ---------------------------------------------------------------------------
# Advanced Audio Preprocessing (Separate Copy for ASR — Never Alters Original!)
# ---------------------------------------------------------------------------
def preprocess_audio_for_transcription(
    audio_wav_path: str | Path,
    apply_denoise: bool = True,
    speech_enhance: bool = False,
    low_volume_boost: bool = True,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """
    Artifact-free adaptive audio preprocessing for maximum Whisper accuracy:
      - Phase-safe stereo-to-mono fold-down
      - High-quality soxr resample to 16kHz
      - Ultra-gentle 55Hz sub-rumble filter (preserves vocal formants, Mandarin tones & Khmer consonants)
      - Adaptive noise attenuation ONLY when audio is genuinely noisy (SNR < 9.5 dB)
        so clean movie/cartoon/sitcom dialogue is NEVER spectrally distorted!
      - Gentle RMS loudness normalization (-18 dBFS) with soft peak protection
    Returns: (y_16k_clean, 16000, audio_report)
    """
    y, sr = sf.read(str(audio_wav_path), dtype="float32")
    channels = 1 if y.ndim == 1 else int(y.shape[1])

    # Channel analysis: prefer center mono unless strong anti-phase exists
    if y.ndim > 1:
        left, right = y[:, 0], y[:, 1]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        mid_e = float(np.sqrt(np.mean(mid**2) + 1e-12))
        side_e = float(np.sqrt(np.mean(side**2) + 1e-12))
        if mid_e >= side_e * 0.45:
            y_mono = mid
        else:
            y_mono = left if float(np.mean(left**2)) >= float(np.mean(right**2)) else right
    else:
        y_mono = y

    if sr != 16000 and len(y_mono) > 0:
        y_16k = soxr.resample(y_mono, sr, 16000, quality="HQ").astype(np.float32)
    else:
        y_16k = y_mono.astype(np.float32)
    sr = 16000

    if len(y_16k) < 160:
        return y_16k, sr, {"duration_sec": 0.0, "channels": channels, "snr_db": 0.0, "noise_floor_db": -60.0}

    # 1. Ultra-gentle 55Hz sub-rumble high-pass (keeps all speech fundamentals & tones intact)
    try:
        sos_hp = butter(2, 55.0 / (sr * 0.5), btype="highpass", output="sos")
        y_16k = sosfiltfilt(sos_hp, y_16k).astype(np.float32)
    except Exception:
        pass

    # Measure SNR on clean 16k audio
    hop = 320  # 20ms
    n_fr = max(1, len(y_16k) // hop)
    rms_fr = np.sqrt(np.mean(y_16k[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-12)
    db_fr = 20.0 * np.log10(rms_fr)
    noise_floor_db = float(np.percentile(db_fr, 15))
    speech_peak_db = float(np.percentile(db_fr, 85))
    snr_db = round(max(0.0, speech_peak_db - noise_floor_db), 1)

    # 2. Adaptive noise suppression ONLY when genuinely noisy (SNR < 9.5 dB).
    #    Clean dialogue (SNR >= 9.5 dB) is kept untouched so Whisper's mel features stay pristine!
    denoised_applied = False
    if apply_denoise and snr_db < 9.5 and len(y_16k) >= 2048:
        try:
            stft = librosa.stft(y_16k, n_fft=512, hop_length=160)
            mag = np.abs(stft)
            phase = np.angle(stft)
            frame_power = np.mean(mag**2, axis=0)
            quiet_mask = frame_power <= np.percentile(frame_power, 12)
            noise_prof = (
                np.median(mag[:, quiet_mask], axis=1, keepdims=True)
                if np.any(quiet_mask)
                else np.percentile(mag, 10, axis=1, keepdims=True)
            )
            # Soft floor at 0.52 prevents musical noise and preserves Mandarin tones & consonants
            ratio = mag / (noise_prof + 1e-7)
            mask = np.clip((ratio - 0.90) / 1.5, 0.52, 1.0)
            y_16k = librosa.istft(mag * mask * np.exp(1j * phase), hop_length=160, length=len(y_16k)).astype(np.float32)
            denoised_applied = True
        except Exception:
            pass

    # 3. Very subtle presence clarity lift ONLY if explicitly requested on muffled noisy recordings
    if speech_enhance and snr_db < 11.0 and len(y_16k) >= 512:
        try:
            sos_pres = butter(2, [1800.0 / (sr * 0.5), 4200.0 / (sr * 0.5)], btype="bandpass", output="sos")
            pres = sosfiltfilt(sos_pres, y_16k).astype(np.float32)
            y_16k = (y_16k + 0.10 * pres).astype(np.float32)
        except Exception:
            pass

    # 4. Gentle dynamic upward boost ONLY when the recording itself is genuinely quiet (speech_peak_db < -26 dB)
    #    (Quiet pockets inside normal-volume movies are normalized locally in Pass 2 gap recovery so Pass 1
    #    language detection on bilingual TV/movie audio is NEVER perturbed!)
    if low_volume_boost and speech_peak_db < -26.0 and len(y_16k) >= 3200:
        try:
            b_hop = 800  # 50ms
            nb = len(y_16k) // b_hop
            if nb >= 4:
                blk = y_16k[: nb * b_hop].reshape(nb, b_hop)
                b_rms = np.sqrt(np.mean(blk * blk, axis=1) + 1e-12)
                floor_lin = float(np.percentile(b_rms[b_rms > 1e-5], 15)) if np.any(b_rms > 1e-5) else 0.001
                quiet_gate = max(0.004, floor_lin * 2.0)
                gains = np.ones(nb, dtype=np.float32)
                q_mask = (b_rms >= quiet_gate) & (b_rms < 0.045)
                if np.any(q_mask):
                    gains[q_mask] = np.clip(0.085 / np.maximum(b_rms[q_mask], 1e-4), 1.0, 2.8)
                kern = np.ones(5, dtype=np.float32) / 5.0
                gains = np.convolve(gains, kern, mode="same")
                y_16k[: nb * b_hop] *= np.repeat(gains, b_hop)
        except Exception:
            pass

    # 5. Gentle RMS normalization (-18 dBFS) with transparent peak limiting
    active_mask = np.abs(y_16k) > 0.004
    active_rms = float(np.sqrt(np.mean(y_16k[active_mask] ** 2))) if np.any(active_mask) else float(np.sqrt(np.mean(y_16k**2)))
    if active_rms > 1e-4:
        gain = min(4.5, max(0.35, 0.125 / active_rms))
        y_16k = y_16k * gain
    over = np.abs(y_16k) > 0.92
    if np.any(over):
        y_16k = np.where(over, np.sign(y_16k) * (0.92 + 0.06 * np.tanh((np.abs(y_16k) - 0.92) * 4.0)), y_16k)
    y_16k = np.clip(y_16k, -0.98, 0.98).astype(np.float32)

    report = {
        "duration_sec": round(len(y_16k) / float(sr), 2),
        "channels": channels,
        "snr_db": snr_db,
        "noise_floor_db": round(noise_floor_db, 1),
        "speech_peak_db": round(speech_peak_db, 1),
        "denoised": denoised_applied,
        "preprocessed": True,
    }
    return y_16k, sr, report


# ---------------------------------------------------------------------------
# Smart Speech-Boundary Overlapping Chunk Planner (For Long Recordings)
# ---------------------------------------------------------------------------
def _plan_smart_chunks(
    y: np.ndarray,
    sr: int,
    chunk_sec: float = 55.0,
    overlap_sec: float = 4.0,
) -> list[tuple[float, float]]:
    """
    Split long audio (> 90s) at low-energy speech pauses with overlapping context windows
    so words are never cut in half and context stays intact across long videos.
    """
    total = len(y) / float(sr)
    if total <= 90.0:
        return [(0.0, total)]

    hop = int(sr * 0.05)  # 50ms energy resolution
    n_fr = max(1, len(y) // hop)
    rms = np.sqrt(np.mean(y[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-12)

    chunks: list[tuple[float, float]] = []
    cur_start = 0.0
    while cur_start < total:
        ideal_end = min(total, cur_start + chunk_sec)
        if total - ideal_end <= 14.0:
            chunks.append((round(cur_start, 2), round(total, 2)))
            break

        # Search +/- 5s around ideal_end for the quietest speech pause
        s_lo = max(0, int((ideal_end - 5.0) / 0.05))
        s_hi = min(n_fr - 1, int((ideal_end + 5.0) / 0.05))
        best_fr = s_lo + int(np.argmin(rms[s_lo : s_hi + 1])) if s_hi > s_lo else int(ideal_end / 0.05)
        cut_t = max(cur_start + 15.0, min(total, best_fr * 0.05))

        chunks.append((round(cur_start, 2), round(min(total, cut_t + overlap_sec * 0.5), 2)))
        cur_start = max(cur_start + 10.0, cut_t - overlap_sec * 0.5)

    return chunks


# ---------------------------------------------------------------------------
# Text Analysis: Deduplication, Speech Speed, Confidence Color & Completeness
# ---------------------------------------------------------------------------
def _normalize_for_dedupe(text: str) -> str:
    return re.sub(r"[\s.,!?;:\"'។៕。！？\-—]+", "", (text or "").lower())


def _is_incomplete_sentence(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 2:
        return True
    if _TERMINAL_PUNCT.search(t):
        return False
    if t.endswith((",", "、", "،", "-", "—", ";", ":")):
        return True
    return len(t.split()) <= 2 and not any("\u4e00" <= ch <= "\u9fff" or "\u1780" <= ch <= "\u17ff" for ch in t)


def _compute_speech_speed(text: str, duration_sec: float) -> tuple[float, str]:
    """Compute speech rate (words or syllable-equivalents per second) for Latin, CJK & Khmer."""
    dur = max(0.25, float(duration_sec))
    clean = re.sub(r"[^\w\u1780-\u17FF\u4e00-\u9fff\s]", "", (text or "").strip())
    if not clean:
        return 0.0, "normal"

    cjk = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", clean))
    khmer = len(re.findall(r"[\u1780-\u17FF]", clean))
    if cjk > len(clean) * 0.35:
        units = cjk / 1.45  # ~1.45 CJK chars per spoken word unit
    elif khmer > len(clean) * 0.35:
        units = khmer / 3.4  # ~3.4 Khmer chars per spoken syllable/word unit
    else:
        units = len(clean.split())

    wps = round(units / dur, 2)
    if wps >= 4.4:
        lbl = "very_fast"
    elif wps >= 3.2:
        lbl = "fast"
    elif wps < 1.3:
        lbl = "slow"
    else:
        lbl = "normal"
    return wps, lbl


def _local_audio_quality(y: np.ndarray, sr: int, start: float, end: float, global_noise_db: float) -> str:
    s_i = max(0, int(start * sr))
    e_i = min(len(y), int(end * sr))
    clip = y[s_i:e_i]
    if len(clip) < 64:
        return "fair"
    rms = float(np.sqrt(np.mean(clip**2) + 1e-12))
    seg_db = 20.0 * math.log10(rms)
    local_snr = seg_db - global_noise_db
    if local_snr >= 16.0:
        return "good"
    if local_snr >= 9.0:
        return "fair"
    return "noisy"


_HALLUCINATION_SUBSTRINGS = (
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "like and subscribe",
    "subtitles by",
    "amara.org",
    "请不吝点赞",
    "明镜与点点",
    "明镜需要您的支持",
    "欢迎订阅明镜",
    "欢迎订阅",
    "中文字幕",
    "字幕组",
    "打赏支持",
    "订阅转发",
    "谢谢观看",
    "感谢观看",
    "字幕由",
    "mbc뉴스",
    "視聴ありがとうございました",
    "សូមអរគុណសម្រាប់ការទស្សនា",
)


def _is_hallucination_or_garbage(text: str, duration_sec: float = 1.0) -> bool:
    """Detect Whisper repetition loops (e.g. '嘟嘟嘟嘟嘟...'), keyboard mash, or outro hallucinations."""
    t = (text or "").strip()
    if not t:
        return True
    norm = _normalize_for_dedupe(t)
    if not norm:
        return True

    # 1. Single-character, 2-char, or multi-char Khmer/CJK syllable runaway loop (e.g., 嘟嘟嘟嘟嘟, ប្រាប់ប្រាប់ប្រាប់ប្រាប់)
    if re.search(r"(.)\1{4,}", norm) or re.search(r"(.{2})\1{3,}", norm) or re.search(r"(.{3,12})\1{3,}", norm):
        return True

    # 2. Repeated word/phrase loop (e.g., "ha, ha, ha, ha, ha" or "we play, we play, we play")
    words = re.findall(r"[\w\u1780-\u17FF\u4e00-\u9fff]+", t.lower())
    if len(words) >= 5:
        unique_ratio = len(set(words)) / float(len(words))
        if unique_ratio <= 0.30:
            return True
    # Exact half-sentence stutter ("We're going to play a fun game, and we're going to play a fun game")
    if len(words) >= 8:
        half = len(words) // 2
        if words[:half] == words[half : half * 2] or words[: half - 1] == words[half + 1 : half * 2]:
            return True

    # 3. Keyboard mash / impossible consonant clusters in Latin-only text (e.g., "wsdfghjkl")
    if re.fullmatch(r"[a-z]{6,}", norm) and not re.search(r"[aeiouy]", norm):
        return True

    # 4. Known Whisper YouTube/outro hallucinations (substring match catches variants!)
    low_clean = re.sub(r"[.!?,。！？\s]+", " ", t.lower()).strip()
    if any(h in low_clean or h in norm for h in _HALLUCINATION_SUBSTRINGS):
        return True

    # 5. Extreme silence stretch: 1-2 chars spanning > 12s without real speech
    if len(norm) <= 2 and duration_sec > 12.0:
        return True

    return False


def _clean_stutter_repetition(text: str) -> str:
    """Trim accidental duplicated clause inside a single segment (e.g. 'X, and X' -> 'X')."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    # Catch exact repeated clause separated by comma / 'and'
    m = re.match(r"^(.{8,}?)[,，;；]\s*(?:and\s+)?\1[.!?。！？]*$", t, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return t


def _assign_confidence_indicators(seg: Segment) -> None:
    """Apply calibrated Green / Yellow / Red confidence indicators + manual review flag."""
    if seg.confidence < 0.50 or (len(seg.unclear_words) >= 4 and seg.confidence < 0.65):
        seg.confidence_color = "red"
        seg.needs_review = True
    elif (
        seg.confidence < 0.72
        or seg.missing_speech_warning
        or seg.audio_quality == "noisy"
        or len(seg.unclear_words) >= 2
        or (seg.speed_label == "very_fast" and seg.confidence < 0.76)
    ):
        seg.confidence_color = "yellow"
        seg.needs_review = True
    else:
        seg.confidence_color = "green"
        seg.needs_review = False


def _extract_raw_to_segment(
    raw,
    seg_id: int,
    detected_lang: str,
    time_offset: float,
    y_16k: np.ndarray,
    sr: int,
    noise_floor_db: float,
    refined_pass2: bool = False,
) -> Segment | None:
    text = _clean_stutter_repetition(re.sub(r"\s+", " ", (raw.text or "").replace("\ufffd", "").strip()))
    if not text:
        return None
    avg_lp = float(getattr(raw, "avg_logprob", -0.35) or -0.35)
    no_speech = float(getattr(raw, "no_speech_prob", 0.0) or 0.0)
    # Never silently discard uncertain segments that actually contain active speech energy!
    raw_s_chk = max(0.0, float(raw.start) + time_offset)
    raw_e_chk = max(raw_s_chk + 0.1, float(raw.end) + time_offset)
    clip_chk = y_16k[int(raw_s_chk * sr) : int(raw_e_chk * sr)] if sr > 0 else np.zeros(0, dtype=np.float32)
    clip_db = 20.0 * math.log10(float(np.sqrt(np.mean(clip_chk**2) + 1e-12))) if len(clip_chk) >= 32 else -90.0
    has_active_energy = (clip_db - noise_floor_db) >= 8.0
    if no_speech > 0.90 and avg_lp < -1.15 and not has_active_energy:
        return None

    total_audio_dur = len(y_16k) / float(sr) if sr > 0 else 0.0
    raw_s = float(raw.start) + time_offset
    raw_e = float(raw.end) + time_offset
    if total_audio_dur > 0.5 and raw_s >= total_audio_dur - 0.05:
        return None
    start = round(max(0.0, raw_s), 2)
    end = round(min(total_audio_dur if total_audio_dur > 0.5 else raw_e, max(start + 0.12, raw_e)), 2)
    conf = round(max(0.05, min(0.99, math.exp(max(-3.0, avg_lp)))), 2)

    words_out: list[dict[str, Any]] = []
    unclear: list[str] = []
    raw_words = getattr(raw, "words", None) or []
    for w in raw_words:
        wt = (getattr(w, "word", "") or "").strip()
        if not wt:
            continue
        wp = round(float(getattr(w, "probability", conf) or conf), 2)
        ws = round(max(0.0, float(getattr(w, "start", raw.start)) + time_offset), 2)
        we = round(max(ws + 0.04, float(getattr(w, "end", raw.end)) + time_offset), 2)
        words_out.append({"word": wt, "start": ws, "end": we, "prob": wp})
        if wp < 0.42 and len(unclear) < 8:
            unclear.append(wt)

    # Tighten start/end using word timestamps cleanly (zero artificial -0.04/+0.06 overlap drift!)
    if words_out:
        w_first = words_out[0]["start"]
        w_last = words_out[-1]["end"]
        if w_last > w_first:
            start = round(max(0.0, w_first), 2)
            end = round(max(start + 0.16, w_last + 0.02), 2)

    # Guard against runaway silence duration on tiny 1-2 word segments
    dur = end - start
    if _is_hallucination_or_garbage(text, dur):
        log.debug("Filtered Whisper hallucination/loop [%.2f-%.2f]: %s", start, end, text[:60])
        return None

    wps, speed_lbl = _compute_speech_speed(text, dur)
    aq = _local_audio_quality(y_16k, sr, start, end, noise_floor_db)

    seg = Segment(
        id=seg_id,
        speaker_id="SPEAKER_01",
        start=start,
        end=end,
        original_language=detected_lang,
        original_text=text,
        source_text_hash=compute_text_hash(text),
        confidence=conf,
        translated_text="",
        voice_assignment="",
        status="transcribed",
        incomplete_sentence=_is_incomplete_sentence(text),
        words=words_out,
        speech_speed_wps=wps,
        speed_label=speed_lbl,
        audio_quality=aq,
        unclear_words=unclear,
        unclear_flag=bool(conf < 0.65 or len(unclear) > 0),
        refined_pass2=refined_pass2,
    )
    _assign_confidence_indicators(seg)
    return seg


def _decode_window(
    model,
    audio_slice: np.ndarray,
    whisper_lang: str | None,
    mode: str,
    use_vad: bool,
    initial_prompt: str = "",
    vad_config: dict[str, Any] | None = None,
):
    """Build tuned Faster-Whisper decoding parameters with user-configurable high-recall VAD."""
    vc = vad_config or {}
    if mode == "fast":
        kwargs: dict[str, Any] = {
            "language": whisper_lang,
            "beam_size": 2,
            "best_of": 2,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.68,
            "compression_ratio_threshold": 2.4,
            "vad_filter": use_vad,
            "word_timestamps": True,
        }
        vad_params = {
            "threshold": float(vc.get("threshold", 0.24)),
            "min_speech_duration_ms": int(vc.get("min_speech_duration_ms", 90)),
            "min_silence_duration_ms": int(vc.get("min_silence_duration_ms", 200)),
            "speech_pad_ms": int(vc.get("speech_pad_ms", 320)),
        }
    elif mode == "high_accuracy":
        kwargs = {
            "language": whisper_lang,
            "beam_size": 5,
            "best_of": 5,
            "temperature": (0.0, 0.2, 0.4),
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.68,
            "log_prob_threshold": -1.35,
            "compression_ratio_threshold": 2.4,
            "vad_filter": use_vad,
            "word_timestamps": True,
        }
        vad_params = {
            "threshold": min(0.22, float(vc.get("threshold", 0.16))),
            "min_speech_duration_ms": min(90, int(vc.get("min_speech_duration_ms", 70))),
            "min_silence_duration_ms": int(vc.get("min_silence_duration_ms", 160)),
            "speech_pad_ms": max(320, int(vc.get("speech_pad_ms", 360))),
        }
    else:
        # balanced (high-recall for quiet, fast & single-word dialogue)
        kwargs = {
            "language": whisper_lang,
            "beam_size": 5,
            "best_of": 5,
            "temperature": (0.0, 0.2),
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.66,
            "compression_ratio_threshold": 2.4,
            "vad_filter": use_vad,
            "word_timestamps": True,
        }
        vad_params = {
            "threshold": float(vc.get("threshold", 0.24)),
            "min_speech_duration_ms": int(vc.get("min_speech_duration_ms", 100)),
            "min_silence_duration_ms": int(vc.get("min_silence_duration_ms", 200)),
            "speech_pad_ms": int(vc.get("speech_pad_ms", 320)),
        }

    # Clamp VAD bounds safely so user settings never discard quiet/short speech accidentally
    vad_params["threshold"] = max(0.08, min(0.65, float(vad_params["threshold"])))
    vad_params["min_speech_duration_ms"] = max(40, min(500, int(vad_params["min_speech_duration_ms"])))
    vad_params["min_silence_duration_ms"] = max(80, min(1200, int(vad_params["min_silence_duration_ms"])))
    vad_params["speech_pad_ms"] = max(120, min(800, int(vad_params["speech_pad_ms"])))

    if use_vad:
        kwargs["vad_parameters"] = vad_params
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt[-160:]

    # CRITICAL FOR KHMER/LAO/BURMESE (UTF-8 3-byte BPE tokens!):
    # Every Khmer character starts with the SAME UTF-8 prefix bytes (0xE1 0x9E / 0xE1 0x9F).
    # Setting no_repeat_ngram_size or repetition_penalty > 1.0 FORBIDS repeating those prefix bytes
    # and corrupts Khmer spelling into broken Unicode/ASCII! Keep repetition_penalty=1.0 & NO ngram ban!
    if whisper_lang in ("km", "lo", "my"):
        kwargs["log_prob_threshold"] = -2.2
        kwargs["compression_ratio_threshold"] = 3.2
        kwargs["no_speech_threshold"] = 0.72
        kwargs["repetition_penalty"] = 1.0
    else:
        # Suppress Whisper stutter loops cleanly for Latin/CJK scripts
        kwargs["repetition_penalty"] = 1.06
    try:
        return model.transcribe(audio_slice, **kwargs)
    except TypeError:
        kwargs.pop("repetition_penalty", None)
        kwargs.pop("no_repeat_ngram_size", None)
        return model.transcribe(audio_slice, **kwargs)


def _consolidate_broken_fragments(
    segments: list[Segment],
    y_16k: np.ndarray,
    sr: int,
    noise_floor_db: float,
) -> list[Segment]:
    """
    Reconstruct complete natural sentences from chopped rapid-speech micro-fragments
    (e.g. 1.3s Chinese narration pieces with 0.00s gap and no punctuation), and clamp
    adjacent timestamps so segments never artificially overlap by 0.10s!
    """
    if len(segments) < 2:
        return segments

    _CONTINUATION_TAIL = re.compile(
        r"(?:\b(?:to|the|a|an|of|in|on|at|for|with|and|but|or|that|say|know|when|if|because|so)|"
        r"的时候|如果|因为|但是|所以|就是|而且|然后|或者|还要|不知道|把这|要把|结果|居然|竟然|反而)$",
        re.IGNORECASE,
    )

    merged: list[Segment] = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg.start - prev.end
        prev_txt = prev.original_text.strip()
        cur_txt = seg.original_text.strip()
        comb_dur = seg.end - prev.start
        comb_len = len(prev_txt) + len(cur_txt)

        prev_cjk = bool(re.search(r"[\u4e00-\u9fff]", prev_txt))
        cur_cjk = bool(re.search(r"[\u4e00-\u9fff]", cur_txt))
        same_script = (prev_cjk == cur_cjk)
        prev_dur = max(0.0, prev.end - prev.start)
        cur_dur = max(0.0, seg.end - seg.start)

        prev_has_end = bool(_TERMINAL_PUNCT.search(prev_txt))
        # Merge chopped continuous-narration micro-fragments (<2.2s each, tiny gap <=0.22s, no terminal punct)
        is_chopped_narration = (
            same_script
            and prev_cjk
            and gap <= 0.22
            and not prev_has_end
            and prev_dur <= 2.3
            and cur_dur <= 2.5
            and comb_dur <= 5.8
            and comb_len <= 42
        )
        is_obvious_continuation = (
            same_script
            and gap <= 0.16
            and not prev_has_end
            and comb_dur <= 6.2
            and comb_len <= 115
            and (
                bool(_CONTINUATION_TAIL.search(prev_txt))
                or (cur_txt and cur_txt[0].islower())
                or (len(prev_txt) <= 18 and len(cur_txt) <= 22 and prev_txt.endswith((",", "，")))
            )
        )

        if is_obvious_continuation or is_chopped_narration:
            joiner = " " if (prev_txt[-1].isascii() and cur_txt[0].isascii()) else "，"
            if prev_txt.endswith((",", "，")):
                joiner = " " if cur_txt[0].isascii() else ""
            prev.original_text = f"{prev_txt}{joiner}{cur_txt}".strip()
            prev.end = max(prev.end, seg.end)
            prev.confidence = round((prev.confidence + seg.confidence) * 0.5, 2)
            prev.words = (prev.words or []) + (seg.words or [])
            prev.incomplete_sentence = _is_incomplete_sentence(prev.original_text)
            prev.speech_speed_wps, prev.speed_label = _compute_speech_speed(prev.original_text, prev.end - prev.start)
            prev.audio_quality = _local_audio_quality(y_16k, sr, prev.start, prev.end, noise_floor_db)
            _assign_confidence_indicators(prev)
        else:
            # Strictly prevent artificial 0.02-0.12s timestamp overlap on sequential single-stream turns
            if prev.end > seg.start and (prev.end - seg.start) <= 0.15:
                mid_t = round((prev.end + seg.start) * 0.5, 2)
                prev.end = max(prev.start + 0.15, mid_t)
                seg.start = max(prev.end, seg.start)
                if seg.end <= seg.start + 0.12:
                    seg.end = round(seg.start + 0.16, 2)
            merged.append(seg)

    for i, s in enumerate(merged, start=1):
        s.id = i
    return merged


def _split_long_asr_segments(
    segments: list[Segment],
    y_16k: np.ndarray,
    sr: int,
    noise_floor_db: float,
    max_dur_sec: float = 8.5,
) -> list[Segment]:
    """
    Break giant >8.5s Whisper run-on blobs (e.g. 27-30s unpunctuated Pass-2 dumps) into
    clean sentence-aligned segments using Whisper's REAL word-level timestamps & pauses!
    Prevents:
      - Silent MT truncation on huge multi-sentence walls of text
      - Swallowed speaker turns inside one 30s segment
      - Nested duplicate segments inside long spans
    """
    if not segments:
        return []
    out: list[Segment] = []

    for seg in segments:
        dur = max(0.0, float(seg.end) - float(seg.start))
        txt = (seg.original_text or "").strip()
        words = list(seg.words or [])
        cjk_n = len(re.findall(r"[\u4e00-\u9fff]", txt))
        too_long = dur > max_dur_sec or cjk_n > 58 or len(txt) > 165

        if not too_long:
            out.append(seg)
            continue

        # Strategy 1: Split using real Whisper word timestamps at punctuation OR >=0.28s speech pauses
        if len(words) >= 6:
            groups: list[list[dict[str, Any]]] = [[]]
            for idx_w, w in enumerate(words):
                groups[-1].append(w)
                wt = str(w.get("word") or "").strip()
                g_start = float(groups[-1][0]["start"])
                g_end = float(w["end"])
                g_dur = g_end - g_start
                g_chars = sum(len(str(x.get("word") or "")) for x in groups[-1])
                nxt_gap = (float(words[idx_w + 1]["start"]) - g_end) if idx_w + 1 < len(words) else 0.0

                is_sent_end = bool(re.search(r"[。！？.!?។៕]$", wt))
                is_clause_end = bool(re.search(r"[，,;；:：]$", wt))
                should_cut = (
                    (is_sent_end and g_dur >= 1.2)
                    or (is_clause_end and (g_dur >= 3.2 or g_chars >= 24))
                    or (nxt_gap >= 0.30 and (g_dur >= 1.6 or g_chars >= 12))
                    or (g_dur >= max_dur_sec * 0.88 or g_chars >= 48)
                )
                if should_cut and idx_w + 1 < len(words):
                    groups.append([])

            valid_groups = [g for g in groups if g]
            if len(valid_groups) >= 2:
                for grp in valid_groups:
                    sub_txt = "".join(
                        (
                            str(w.get("word") or "")
                            if (i == 0 or bool(re.search(r"[\u4e00-\u9fff]", str(w.get("word") or ""))))
                            else (" " + str(w.get("word") or "").lstrip())
                        )
                        for i, w in enumerate(grp)
                    )
                    sub_txt = re.sub(r"\s+", " ", sub_txt).strip()
                    if not sub_txt:
                        continue
                    s_t = round(max(seg.start, float(grp[0]["start"])), 2)
                    e_t = round(min(seg.end, max(s_t + 0.16, float(grp[-1]["end"]))), 2)
                    wps, sp_lbl = _compute_speech_speed(sub_txt, e_t - s_t)
                    sub_seg = seg.model_copy(
                        update={
                            "start": s_t,
                            "end": e_t,
                            "original_text": sub_txt,
                            "source_text_hash": compute_text_hash(sub_txt),
                            "words": grp,
                            "incomplete_sentence": _is_incomplete_sentence(sub_txt),
                            "speech_speed_wps": wps,
                            "speed_label": sp_lbl,
                            "audio_quality": _local_audio_quality(y_16k, sr, s_t, e_t, noise_floor_db),
                        }
                    )
                    _assign_confidence_indicators(sub_seg)
                    out.append(sub_seg)
                continue

        # Strategy 2: Sentence punctuation split with proportional timestamps when word list is absent
        parts = [p.strip() for p in re.split(r"(?<=[。！？.!?។៕])\s*", txt) if p.strip()]
        if len(parts) < 2:
            parts = [p.strip() for p in re.split(r"(?<=[，,;；])\s*", txt) if p.strip()]
        if len(parts) >= 2:
            tot_ch = max(1, sum(len(p) for p in parts))
            cur_t = seg.start
            for p_idx, part in enumerate(parts):
                p_dur = max(0.35, dur * (len(part) / float(tot_ch)))
                e_t = seg.end if p_idx == len(parts) - 1 else round(min(seg.end, cur_t + p_dur), 2)
                if e_t <= cur_t + 0.12:
                    e_t = round(cur_t + 0.25, 2)
                wps, sp_lbl = _compute_speech_speed(part, e_t - cur_t)
                sub_seg = seg.model_copy(
                    update={
                        "start": round(cur_t, 2),
                        "end": round(e_t, 2),
                        "original_text": part,
                        "source_text_hash": compute_text_hash(part),
                        "words": [],
                        "incomplete_sentence": _is_incomplete_sentence(part),
                        "speech_speed_wps": wps,
                        "speed_label": sp_lbl,
                        "audio_quality": _local_audio_quality(y_16k, sr, cur_t, e_t, noise_floor_db),
                    }
                )
                _assign_confidence_indicators(sub_seg)
                out.append(sub_seg)
                cur_t = e_t
            continue

        out.append(seg)

    for i, s in enumerate(out, start=1):
        s.id = i
    return out


def _dedupe_overlapping_segments(segments: list[Segment]) -> list[Segment]:
    """Reconcile overlapping chunk boundaries without duplicating or cutting words."""
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    kept: list[Segment] = []

    for seg in ordered:
        norm = _normalize_for_dedupe(seg.original_text)
        if not norm:
            continue
        if kept:
            prev = kept[-1]
            prev_norm = _normalize_for_dedupe(prev.original_text)
            ov = min(prev.end, seg.end) - max(prev.start, seg.start)
            # Identical or substring overlap across chunk seam -> keep higher-confidence / longer one
            if (norm == prev_norm and (seg.start - prev.end) < 2.2) or (ov > 0.35 and (norm in prev_norm or prev_norm in norm)):
                if len(norm) > len(prev_norm) or (len(norm) == len(prev_norm) and seg.confidence > prev.confidence):
                    kept[-1] = seg
                continue
            # Partial boundary word overlap across chunk seam -> trim duplicated leading words without cutting new speech!
            if ov > 0.12 and prev.original_text and seg.original_text:
                p_words = prev.original_text.strip().split()
                c_words = seg.original_text.strip().split()
                if len(p_words) >= 2 and len(c_words) >= 2:
                    max_k = min(4, len(p_words) - 1, len(c_words) - 1)
                    overlap_k = 0
                    for k in range(max_k, 0, -1):
                        if [_normalize_for_dedupe(w) for w in p_words[-k:]] == [_normalize_for_dedupe(w) for w in c_words[:k]]:
                            overlap_k = k
                            break
                    if overlap_k > 0:
                        rem_txt = " ".join(c_words[overlap_k:]).strip()
                        if rem_txt:
                            seg.original_text = rem_txt
                            seg.source_text_hash = compute_text_hash(rem_txt)
                            seg.start = round(max(prev.end, seg.start), 2)
                            if seg.end <= seg.start + 0.10:
                                seg.end = round(seg.start + 0.16, 2)
        kept.append(seg)

    # Guard against Whisper dumping an entire multi-sentence opening paragraph into a tiny 1-2s segment
    # whose tail is immediately repeated verbatim by the following 1-5 segments!
    cleaned: list[Segment] = []
    for idx, seg in enumerate(kept):
        dur = max(0.2, seg.end - seg.start)
        norm = _normalize_for_dedupe(seg.original_text)
        cjk_n = len(re.findall(r"[\u4e00-\u9fff]", norm))
        too_dense = (cjk_n / dur > 14.0 and cjk_n >= 22) or (len(norm) / dur > 34.0 and len(norm) >= 55)
        if too_dense and idx + 1 < len(kept):
            look_norms = [_normalize_for_dedupe(k.original_text) for k in kept[idx + 1 : idx + 6]]
            first_match_pos = None
            matched_chars = 0
            for ln in look_norms:
                if len(ln) >= 5:
                    pos = seg.original_text.find(ln[:6])
                    if pos >= 0:
                        matched_chars += len(ln)
                        if first_match_pos is None or pos < first_match_pos:
                            first_match_pos = pos
            if matched_chars >= len(norm) * 0.40 and first_match_pos is not None:
                trimmed = seg.original_text[:first_match_pos].strip(" ,，。、;；:：")
                if len(_normalize_for_dedupe(trimmed)) >= 2:
                    seg.original_text = trimmed
                    seg.source_text_hash = compute_text_hash(trimmed)
                    cleaned.append(seg)
                continue
        cleaned.append(seg)

    for i, s in enumerate(cleaned, start=1):
        s.id = i
    return cleaned


# ---------------------------------------------------------------------------
# PASS 2: Low-Confidence, Fast-Speech & Missed-Speech Gap Refinement
# ---------------------------------------------------------------------------
def detect_segment_language(text: str, fallback_lang: str, explicit_source_lang: str = "auto") -> str:
    """
    Detect spoken language per verified HUMAN_SPEECH segment:
      - Supports Khmer (km), English (en), Chinese Mandarin (zh-CN),
        Mixed Khmer-English (km-en), Mixed Chinese-English (zh-en).
      - Respects manual explicit source_language override unless obvious code-switching occurs.
    """
    t = (text or "").strip()
    if not t:
        return fallback_lang or "en"
    n_kh = len(re.findall(r"[\u1780-\u17FF]", t))
    n_zh = len(re.findall(r"[\u4e00-\u9fff]", t))
    n_en = len(re.findall(r"[A-Za-z]", t))
    tot = max(1, n_kh + n_zh + n_en)

    exp = (explicit_source_lang or "auto").strip().lower()
    if n_kh >= 4 and n_en >= 4 and (n_kh / tot >= 0.22) and (n_en / tot >= 0.18):
        return "km-en"
    if n_zh >= 2 and n_en >= 4 and (n_zh / tot >= 0.18) and (n_en / tot >= 0.20):
        return "zh-en"
    if exp not in ("", "auto"):
        return explicit_source_lang
    if n_kh / tot >= 0.45:
        return "km"
    if n_zh / tot >= 0.35:
        return "zh-CN"
    if n_en / tot >= 0.55:
        return "en"
    return fallback_lang or "en"


def _clean_khmer_and_mixed_transcript(text: str, seg_lang: str, explicit_source_lang: str = "auto") -> str:
    """
    Khmer & Multilingual Transcript Post-Processor:
      - Normalizes Khmer punctuation & spacing (។, ៗ)
      - Collapses duplicated consecutive Khmer words/syllables without losing meaning
      - When explicit source_language == 'km', removes stray hallucinated CJK/garbage characters
        while preserving legitimate numbers and proper nouns.
    """
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t:
        return t
    exp = (explicit_source_lang or "auto").strip().lower()
    has_khmer = bool(re.search(r"[\u1780-\u17FF]", t))
    if has_khmer:
        t = t.replace("\ufeff", "").replace("\u200c", "")
        t = re.sub(r"\s+។", "។", t)
        t = re.sub(r"([\u1780-\u17FF]{2,})(?:\s+\1){2,}", r"\1", t)
        if exp == "km":
            t = re.sub(r"[\u4e00-\u9fff]+", "", t)
            t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def _filter_music_and_sfx_segments(
    segments: list[Segment],
    y_16k: np.ndarray,
    sr: int,
    allow_singing: bool = False,
) -> tuple[list[Segment], int]:
    """
    Post-ASR Audio-Event Verification Gate (Silero VAD + MIT AST AudioSet):
    Rejects any Whisper segment whose underlying original audio is actually BACKGROUND_MUSIC,
    SOUND_EFFECT, ENVIRONMENTAL_NOISE, SILENCE, or Singing (unless allow_singing=True).
    Never removes genuine human speech (including speech mixed with background music!).
    """
    if not segments or len(y_16k) < sr * 0.2:
        return segments, 0
    kept: list[Segment] = []
    rejected = 0
    for seg in segments:
        seg_dur = max(0.0, float(seg.end) - float(seg.start))
        # Pad tiny single-word clips (+/- 0.25s) ONLY for AST analysis so 0.15s-0.65s words ("Yes!", "Stop!", "Wait!")
        # are never unfairly rejected by AST's 10-second zero-padded mel spectrogram!
        pad_s = 0.25 if seg_dur < 0.75 else 0.0
        s_i = max(0, int((seg.start - pad_s) * sr))
        e_i = min(len(y_16k), int((seg.end + pad_s) * sr))
        clip = y_16k[s_i:e_i]
        if len(clip) < int(sr * 0.08):
            rejected += 1
            continue
        evt = classify_audio_window(clip, sr, allow_singing=allow_singing)
        seg.audio_event_class = evt["event_class"]
        if not evt["should_transcribe"]:
            # Protect genuine speech (short single words OR speech mixed with background music/SFX/phone ring)
            # while STILL strictly rejecting pure instrumental music hallucinations (sp < 0.08 & mus >= 0.55) & singing!
            is_short_valid_word = (
                seg_dur <= 1.2
                and seg.confidence >= 0.52
                and evt["music_prob"] < 0.50
                and not evt["is_singing"]
                and (evt["vad_speech_ratio"] >= 0.12 or evt["speech_prob"] >= 0.08)
            )
            is_speech_over_bgm_or_sfx = (
                seg.confidence >= 0.72
                and seg_dur >= 1.2
                and evt["music_prob"] < 0.45
                and not evt["is_singing"]
                and evt["vad_speech_ratio"] >= 0.35
                and evt["speech_prob"] >= 0.10
                and len(_normalize_for_dedupe(seg.original_text)) >= 6
            )
            if is_short_valid_word or is_speech_over_bgm_or_sfx:
                seg.audio_event_class = EVT_HUMAN_SPEECH
                kept.append(seg)
            else:
                log.info(
                    "Filtered non-speech Whisper segment #%d [%.2f-%.2fs] class=%s (sp=%.2f, mus=%.2f, sfx=%.2f, sing=%.2f): '%s'",
                    seg.id,
                    seg.start,
                    seg.end,
                    evt["event_class"],
                    evt["speech_prob"],
                    evt["music_prob"],
                    evt["sfx_prob"],
                    evt["singing_prob"],
                    (seg.original_text or "")[:50],
                )
                rejected += 1
            continue
        kept.append(seg)
    for idx, s in enumerate(kept, start=1):
        s.id = idx
    return kept, rejected


def _refine_segment_word_timestamps(segments: list[Segment]) -> list[Segment]:
    """
    Tighten segment [start, end] onto Whisper's real DTW word-level timestamps (never equal division!)
    and prevent artificial subtitle overlap between consecutive non-overlapping segments.
    """
    ordered = sorted(segments, key=lambda s: (s.start, s.end))
    for seg in ordered:
        if seg.words:
            w_starts = [float(w["start"]) for w in seg.words if w.get("start") is not None]
            w_ends = [float(w["end"]) for w in seg.words if w.get("end") is not None]
            if w_starts and w_ends:
                ws = min(w_starts)
                we = max(w_ends)
                if we > ws + 0.08:
                    if ws > seg.start and ws - seg.start <= 1.5:
                        seg.start = round(max(seg.start, ws - 0.03), 2)
                    if we < seg.end and seg.end - we <= 1.5:
                        seg.end = round(min(seg.end, we + 0.05), 2)
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        if a.end > b.start and (a.end - b.start) <= 0.25 and not a.overlap_detected:
            mid = round(0.5 * (a.end + b.start), 2)
            a.end = max(a.start + 0.1, mid)
            b.start = min(b.end - 0.1, mid)
    return ordered


def prepare_transcription_audio(
    original_16k_wav: str | Path,
    vocals_wav: str | Path | None,
    isolation_mode: str,
    has_heavy_bgm: bool,
    out_wav: str | Path,
) -> str:
    """
    Standard vs Advanced Speech Isolation for ASR analysis ONLY:
      - Standard mode: returns untouched original_16k.wav (fastest).
      - Advanced mode: when heavy BGM is mixed with speech and neural vocal stem exists,
        creates a gentle speech-preserving blend (72% isolated vocals + 28% original)
        so background music is attenuated ~10 dB without distorting consonants or quiet speech.
        Original audio & stems remain 100% untouched for final video mixing!
    """
    orig_p = Path(original_16k_wav)
    if (isolation_mode or "standard").lower() != "advanced" or not has_heavy_bgm or not vocals_wav or not Path(vocals_wav).exists():
        return str(orig_p)
    try:
        y_o, sr_o = sf.read(str(orig_p), dtype="float32")
        y_v, sr_v = sf.read(str(vocals_wav), dtype="float32")
        if y_o.ndim > 1:
            y_o = np.mean(y_o, axis=1)
        if y_v.ndim > 1:
            y_v = np.mean(y_v, axis=1)
        if sr_o != 16000:
            y_o = soxr.resample(y_o, sr_o, 16000, quality="LQ").astype(np.float32)
        if sr_v != 16000:
            y_v = soxr.resample(y_v, sr_v, 16000, quality="LQ").astype(np.float32)
        n = min(len(y_o), len(y_v))
        if n < 1600:
            return str(orig_p)
        blended = (0.72 * y_v[:n] + 0.28 * y_o[:n]).astype(np.float32)
        blended = np.clip(blended, -0.98, 0.98)
        out_p = Path(out_wav)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_p), blended, 16000)
        log.info("Prepared Advanced speech-isolated ASR track (%s, %.1fs)", out_p.name, n / 16000.0)
        return str(out_p)
    except Exception as exc:
        log.warning("Advanced speech isolation blend skipped (%s); using original 16k WAV.", exc)
        return str(orig_p)


def _pass2_refine_segments(
    model,
    y_16k: np.ndarray,
    sr: int,
    segments: list[Segment],
    detected_lang: str,
    whisper_lang: str | None,
    noise_floor_db: float,
    mode: str,
    cancel_check: Callable[[], bool] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    allow_singing: bool = False,
) -> tuple[list[Segment], dict[str, int]]:
    """
    Pass 2 Intelligent Refinement:
      A. Re-decodes low-confidence or very-fast segments with padded context & beam=5 (vad=False)
      B. Scans silence gaps (>1.2s) containing active speech energy to recover missed rapid utterances
         (or marks missing_speech_warning if unclear — never fabricates text!)
    """
    if mode == "fast" or not segments:
        return segments, {"refined_segments": 0, "recovered_gaps": 0, "flagged_review": sum(1 for s in segments if s.needs_review)}

    lang_hint = whisper_lang or (detected_lang.split("-")[0] if detected_lang else None)
    refined_count = 0
    recovered_count = 0

    # A. Refine lowest-confidence / very_fast / unclear segments (scaled to video length, never touching user edits!)
    cand_indices = [
        i for i, s in enumerate(segments)
        if not s.user_edited_orig
        and (
            s.confidence < (0.76 if mode == "high_accuracy" else 0.68)
            or (s.speed_label == "very_fast" and s.confidence < 0.84)
            or (s.incomplete_sentence and s.confidence < 0.78)
            or bool(s.unclear_words)
        )
    ]
    # Prioritize the WORST confidence segments across the whole video instead of only the first few minutes!
    cand_indices.sort(key=lambda i: (segments[i].confidence, -len(segments[i].unclear_words)))
    max_ref = min(90, max(24, len(segments) // 6)) if mode == "high_accuracy" else min(40, max(12, len(segments) // 14))
    cand_indices = cand_indices[:max_ref]

    for idx_pos, idx in enumerate(cand_indices):
        if cancel_check and cancel_check():
            break
        seg = segments[idx]
        pad = 0.35
        w_start = max(0.0, seg.start - pad)
        w_end = min(len(y_16k) / float(sr), seg.end + pad)
        if w_end - w_start < 0.35:
            continue
        clip = y_16k[int(w_start * sr) : int(w_end * sr)]

        try:
            # Never pass prev_prompt into Pass 2 — prevents Whisper repeating the previous sentence!
            gen, _ = _decode_window(model, clip, lang_hint, mode="high_accuracy", use_vad=True, initial_prompt="")
            raws = list(gen)
            if not raws:
                continue
            merged_txt = _clean_stutter_repetition(
                " ".join(re.sub(r"\s+", " ", (r.text or "").strip()) for r in raws if (r.text or "").strip()).strip()
            )
            if not merged_txt or _is_hallucination_or_garbage(merged_txt, w_end - w_start):
                continue
            # Also reject if Pass 2 accidentally echoed the previous segment verbatim
            if idx > 0 and _normalize_for_dedupe(merged_txt) == _normalize_for_dedupe(segments[idx - 1].original_text):
                continue
            avg_lp = float(np.mean([float(getattr(r, "avg_logprob", -0.5) or -0.5) for r in raws]))
            no_sp = float(np.mean([float(getattr(r, "no_speech_prob", 0.0) or 0.0) for r in raws]))
            new_conf = round(max(0.05, min(0.99, math.exp(max(-3.0, avg_lp)))), 2)

            # Linguistic & length sanity guard: never accept Pass 2 if it drops >60% of text,
            # explodes >2.6x, or switches to an unrelated garbage script!
            orig_len = max(1, len(seg.original_text.strip()))
            len_ratio = len(merged_txt) / float(orig_len)
            orig_has_kh = bool(re.search(r"[\u1780-\u17FF]", seg.original_text))
            new_has_kh = bool(re.search(r"[\u1780-\u17FF]", merged_txt))
            orig_has_dev = bool(re.search(r"[\u0900-\u097F]", seg.original_text))
            new_has_dev = bool(re.search(r"[\u0900-\u097F]", merged_txt))
            script_ok = (not orig_has_kh or new_has_kh) and (not orig_has_dev or new_has_dev)
            len_ok = 0.40 <= len_ratio <= 2.60

            # Accept Pass 2 refinement only when genuinely clearer, non-hallucinated & linguistically consistent
            if no_sp < 0.65 and script_ok and len_ok and new_conf > seg.confidence + 0.05:
                seg.original_text = merged_txt
                seg.source_text_hash = compute_text_hash(merged_txt)
                seg.confidence = new_conf
                seg.incomplete_sentence = _is_incomplete_sentence(merged_txt)
                seg.speech_speed_wps, seg.speed_label = _compute_speech_speed(merged_txt, seg.end - seg.start)
                seg.refined_pass2 = True
                seg.unclear_flag = bool(new_conf < 0.65)
                _assign_confidence_indicators(seg)
                refined_count += 1
            elif seg.confidence < 0.65:
                # Still low confidence after Pass 2: do NOT invent words — explicitly flag unclear for manual review
                seg.unclear_flag = True
                seg.needs_review = True
        except Exception as exc:
            log.debug("Pass 2 segment #%d refine skipped: %s", seg.id, exc)

        if progress_cb:
            progress_cb(76.0 + ((idx_pos + 1) / max(1, len(cand_indices))) * 10.0, f"Pass 2 refining segment {idx_pos+1}/{len(cand_indices)}...")

    # B. Scan ALL suspicious gaps >= 0.85s (catches quiet speech, short single-word turns & scene edges!)
    total_dur = len(y_16k) / float(sr)
    gaps: list[tuple[float, float, int]] = []
    prev_t = 0.0
    for i, s in enumerate(segments):
        if s.start - prev_t >= 0.85:
            gaps.append((prev_t, s.start, i))
        prev_t = max(prev_t, s.end)
    if total_dur - prev_t >= 0.85:
        gaps.append((prev_t, total_dur, len(segments)))

    # Robust non-zero noise floor (ignores digital zero padding at -120dB!)
    hop_g = int(sr * 0.05)
    n_gfr = max(1, len(y_16k) // hop_g)
    g_rms_all = np.sqrt(np.mean(y_16k[: n_gfr * hop_g].reshape(n_gfr, hop_g) ** 2, axis=1) + 1e-12)
    g_db_all = 20.0 * np.log10(g_rms_all)
    nz_db = g_db_all[g_db_all > -90.0]
    eff_nf = float(np.percentile(nz_db, 10)) if len(nz_db) else max(noise_floor_db, -55.0)
    speech_thresh_db = max(eff_nf + 6.0, -48.0)

    # Filter to gaps that genuinely contain >= 0.25s of active/quiet speech energy
    active_gaps: list[tuple[float, float, int, float]] = []
    for g_start, g_end, neighbor_idx in gaps:
        i0 = max(0, int(g_start / 0.05))
        i1 = min(len(g_db_all), int(g_end / 0.05))
        if i1 <= i0:
            continue
        act_sec = float(np.sum(g_db_all[i0:i1] > speech_thresh_db) * 0.05)
        if act_sec >= 0.25:
            active_gaps.append((g_start, g_end, neighbor_idx, act_sec))

    active_gaps.sort(key=lambda x: x[3], reverse=True)
    max_gaps = max(75, int(total_dur / 35.0))

    recovered_segs: list[Segment] = []
    checked_gaps = 0

    for g_start, g_end, neighbor_idx, _act_sec in active_gaps[:max_gaps]:
        if cancel_check and cancel_check():
            break
        checked_gaps += 1
        # Add +/-0.20s boundary context pad so short words right at scene/gap edges are never clipped!
        pad_s = max(0.0, g_start - 0.20)
        pad_e = min(total_dur, g_end + 0.20)
        sub_wins: list[tuple[float, float]] = []
        pos_w = pad_s
        while pos_w < pad_e:
            end_w = min(pad_e, pos_w + 30.0)
            sub_wins.append((pos_w, end_w))
            if end_w >= pad_e:
                break
            pos_w = end_w - 2.0

        found_valid = False
        for sw_s, sw_e in sub_wins:
            if cancel_check and cancel_check():
                break
            clip = y_16k[int(sw_s * sr) : int(sw_e * sr)]
            if len(clip) < int(sr * 0.35):
                continue
            # Local quiet-speech lift ONLY on this isolated gap slice so whispered lines inside loud movies recover cleanly!
            clip_rms = float(np.sqrt(np.mean(clip * clip) + 1e-12))
            if 0.003 <= clip_rms < 0.075:
                clip = np.clip(clip * min(4.0, 0.11 / clip_rms), -0.96, 0.96).astype(np.float32)
            # CRITICAL MUSIC/SFX GATE BEFORE PASS-2 GAP RECOVERY:
            # Never feed pure instrumental music, SFX, noise, or singing into use_vad=False!
            gap_evt = classify_audio_window(clip, sr, allow_singing=allow_singing)
            if not gap_evt["should_transcribe"]:
                # Allow Pass-2 gap decode when clear non-Khmer speech is mixed with BGM (sp >= 0.25, vad >= 0.25)
                if lang_hint == "km" or not (gap_evt["speech_prob"] >= 0.25 and gap_evt["vad_speech_ratio"] >= 0.25 and not gap_evt["is_singing"]):
                    continue
            try:
                gen, _ = _decode_window(model, clip, lang_hint, mode="high_accuracy", use_vad=False, initial_prompt="")
                raws = list(gen)
                for r in raws:
                    seg_new = _extract_raw_to_segment(r, 0, detected_lang, sw_s, y_16k, sr, eff_nf, refined_pass2=True)
                    if seg_new and seg_new.confidence >= 0.45 and len(_normalize_for_dedupe(seg_new.original_text)) >= 1:
                        # Immediately split any long recovered gap blob (>8.5s) at real word pauses!
                        split_new = _split_long_asr_segments([seg_new], y_16k, sr, eff_nf, max_dur_sec=8.5)
                        for sn in split_new:
                            sn_dur = max(0.05, float(sn.end) - float(sn.start))
                            sn_norm = _normalize_for_dedupe(sn.original_text)
                            # 1. Reject physically impossible micro-burst hallucinations (e.g. 27 chars in 0.16s!)
                            cjk_n = len(re.findall(r"[\u4e00-\u9fff]", sn.original_text or ""))
                            if (cjk_n > 0 and (cjk_n / sn_dur) > 22.0) or (len(sn_norm) >= 10 and (len(sn_norm) / sn_dur) > 52.0):
                                continue
                            # 2. Never duplicate a segment contained inside or overlapping an existing Pass 1 segment!
                            ov_exist = any(
                                (min(ex.end, sn.end) - max(ex.start, sn.start)) >= min(0.22, sn_dur * 0.45)
                                for ex in (segments + recovered_segs)
                            )
                            if ov_exist:
                                continue
                            # 3. Never insert a prefix/suffix echo duplicate of an adjacent existing segment (<= 2.5s away)!
                            echo_exist = any(
                                abs(sn.start - ex.end) <= 2.5 or abs(ex.start - sn.end) <= 2.5
                                for ex in (segments + recovered_segs)
                                if len(sn_norm) >= 6 and (
                                    sn_norm in _normalize_for_dedupe(ex.original_text)
                                    or _normalize_for_dedupe(ex.original_text) in sn_norm
                                )
                            )
                            if not echo_exist:
                                recovered_segs.append(sn)
                                recovered_count += 1
                                found_valid = True
            except Exception as exc:
                log.debug("Pass 2 gap check %.1f-%.1fs skipped: %s", sw_s, sw_e, exc)

        if not found_valid and neighbor_idx < len(segments):
            # Do NOT fabricate words — flag for manual review!
            segments[neighbor_idx].missing_speech_warning = True
            _assign_confidence_indicators(segments[neighbor_idx])

    if recovered_segs:
        segments = _dedupe_overlapping_segments(segments + recovered_segs)

    stats = {
        "refined_segments": refined_count,
        "recovered_gaps": recovered_count,
        "flagged_review": sum(1 for s in segments if s.needs_review),
    }
    return segments, stats


# ---------------------------------------------------------------------------
# Main Two-Pass Transcription API & Range Re-Transcription
# ---------------------------------------------------------------------------
def _clean_story_prompt(story_context: str) -> str:
    """
    Extract clean story vocabulary / glossary terms for Whisper initial_prompt.
    CRITICAL: Rejects purely numeric or tiny non-word filenames (like '1221' or 'VID_001')
    because injecting numeric prompts into Whisper poisons timestamp tokens & drops chunks!
    """
    raw = (story_context or "").strip()
    if not raw:
        return ""
    # Strip hashtags, resolution/codec tags, file extensions & noise
    t = re.sub(r"#\S+", " ", raw)
    t = re.sub(r"\b(?:1080p|720p|480p|2160p|4k|h264|h265|hevc|mp4|mkv|avi|mov|webm)\b", " ", t, flags=re.I)
    t = re.sub(r"[_\-\[\]\(\)|]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # Must contain at least 4 real alphabetic / CJK / Khmer letters (NEVER pass '1221'!)
    letters = re.findall(r"[A-Za-z\u4e00-\u9fff\u1780-\u17FF]", t)
    if len(letters) < 4:
        return ""
    return t[:140]


def transcribe_audio(
    audio_wav_path: str | Path,
    source_language: str,
    model_id: str,
    settings: AppSettings,
    mode: str = "balanced",  # fast | balanced | high_accuracy
    story_context: str = "",
    allow_singing: bool = False,
    vad_config: dict[str, Any] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[Segment], str, str]:
    """
    Smart Multi-Pass High-Recall Transcription Engine:
      - Preprocesses a separate copy of the audio (normalize, quiet-speech boost, denoise)
      - Uses configurable VAD sensitivity, min speech duration, silence & padding
      - Respects explicit source_language (or auto-detects when 'auto')
      - Uses overlapping speech-boundary chunking with partial boundary word recovery
      - Runs Pass 1 + Pass 2 refinement & missed-speech gap recovery
    Returns: (segments, detected_language_code, device_used)
    """
    eff_mode = mode if mode in ("fast", "balanced", "high_accuracy") else (settings.processing_profile or "balanced")
    if eff_mode == "high_quality":
        eff_mode = "high_accuracy"
    _t_perf = perf_monitor.start_stage("transcription", f"Whisper {model_id} ({eff_mode})")
    eff_vad = {
        "threshold": getattr(settings, "vad_threshold", 0.24),
        "min_speech_duration_ms": getattr(settings, "vad_min_speech_ms", 100),
        "min_silence_duration_ms": getattr(settings, "vad_min_silence_ms", 200),
        "speech_pad_ms": getattr(settings, "vad_speech_pad_ms", 320),
        "low_volume_boost": getattr(settings, "vad_low_volume_boost", True),
    }
    if vad_config:
        eff_vad.update({k: v for k, v in vad_config.items() if v is not None})

    if progress_cb:
        progress_cb(4.0, "Preprocessing audio (normalize, quiet-speech boost, denoise)...")

    y_16k, sr, prep_report = preprocess_audio_for_transcription(
        audio_wav_path,
        apply_denoise=(eff_mode != "fast"),
        speech_enhance=False,
        low_volume_boost=bool(eff_vad.get("low_volume_boost", True)),
    )
    total_dur = len(y_16k) / float(sr) if sr > 0 else 1.0
    noise_floor_db = float(prep_report.get("noise_floor_db", -50.0))

    lang_entry = LANGUAGES.get(source_language, LANGUAGES["auto"])
    whisper_lang = lang_entry["whisper"] if isinstance(lang_entry["whisper"], str) else None

    # Auto-route explicit Khmer speech through the fine-tuned Khmer CTranslate2 Whisper specialist
    # (cuts Khmer CER from ~100% on generic large-v3-turbo down to ~10-20%!)
    eff_model_id = model_id
    if whisper_lang == "km" and model_id != "whisper-khmer":
        eff_model_id = "whisper-khmer"
        log.info("Khmer source language selected — routing ASR to fine-tuned Khmer specialist '%s'.", eff_model_id)

    if progress_cb:
        progress_cb(9.0, f"Loading Whisper ({eff_model_id}, mode={eff_mode})...")

    try:
        model, device_used = get_whisper_model(eff_model_id, settings, force_cpu=False)
    except Exception as km_err:
        if eff_model_id != model_id:
            log.warning("Khmer specialist model unavailable (%s); falling back to '%s'.", km_err, model_id)
            eff_model_id = model_id
            model, device_used = get_whisper_model(eff_model_id, settings, force_cpu=False)
        else:
            raise
    chunks = _plan_smart_chunks(y_16k, sr, chunk_sec=55.0, overlap_sec=4.0)

    update_model_status("whisper", True, eff_model_id, device_used, "transcribing")
    all_segments: list[Segment] = []
    detected_lang = whisper_lang or "en"
    explicit_lang = whisper_lang is not None
    story_prompt = _clean_story_prompt(story_context)
    story_has_cjk = bool(re.search(r"[\u4e00-\u9fff]", story_prompt))
    story_has_khmer = bool(re.search(r"[\u1780-\u17FF]", story_prompt))

    try:
        for c_idx, (c_start, c_end) in enumerate(chunks):
            if cancel_check and cancel_check():
                raise RuntimeError("Transcription cancelled by user.")

            clip = y_16k[int(c_start * sr) : int(c_end * sr)]
            use_vad = bool(settings.whisper_vad_filter)
            # In auto-detect mode on multi-chunk videos, allow per-chunk language detection
            # so bilingual/code-switched videos aren't locked to the wrong language!
            chunk_lang_arg = whisper_lang if explicit_lang else None
            # Only inject story vocabulary prompt when its script matches the BASE video language
            # (fixes 'zh-CN' != 'zh' bug that injected mismatched prompts & wiped out chunks!)
            det_base = (detected_lang or "").lower().split("-")[0]
            eff_prompt = ""
            if story_prompt:
                if explicit_lang:
                    if (whisper_lang == "zh" and story_has_cjk) or (whisper_lang == "km" and story_has_khmer) or (whisper_lang not in ("zh", "km") and not story_has_cjk and not story_has_khmer):
                        eff_prompt = story_prompt
                elif c_idx > 0:
                    if (det_base == "zh" and story_has_cjk) or (det_base == "km" and story_has_khmer) or (det_base not in ("zh", "km") and not story_has_cjk and not story_has_khmer):
                        eff_prompt = story_prompt
                elif story_has_cjk or story_has_khmer:
                    eff_prompt = story_prompt
            try:
                seg_gen, info = _decode_window(model, clip, chunk_lang_arg, eff_mode, use_vad=use_vad, initial_prompt=eff_prompt, vad_config=eff_vad)
                raw_list = []
                for raw in seg_gen:
                    if cancel_check and cancel_check():
                        raise RuntimeError("Transcription cancelled by user.")
                    raw_list.append(raw)
                    if progress_cb and total_dur > 0:
                        abs_t = c_start + float(raw.end)
                        pct = min(74.0, 12.0 + (abs_t / total_dur) * 62.0)
                        progress_cb(round(pct, 1), f"Pass 1 ({eff_mode}): {abs_t:.1f}s / {total_dur:.1f}s")
            except Exception as err:
                err_l = str(err).lower()
                if any(k in err_l for k in ("cublas", "cuda", "cudnn", "out of memory")):
                    log.warning("Whisper CUDA runtime failure (%s); retrying on CPU", err)
                    model, device_used = get_whisper_model(model_id, settings, force_cpu=True)
                    seg_gen, info = _decode_window(model, clip, chunk_lang_arg, eff_mode, use_vad=use_vad, initial_prompt="")
                    raw_list = list(seg_gen)
                elif "onnx" in err_l or "silero" in err_l or "vad" in err_l:
                    log.warning("VAD unavailable (%s); retrying with vad_filter=False", err)
                    seg_gen, info = _decode_window(model, clip, chunk_lang_arg, eff_mode, use_vad=False, initial_prompt="")
                    raw_list = list(seg_gen)
                else:
                    raise

            chunk_dl = whisper_lang if explicit_lang else (getattr(info, "language", None) or "en")
            chunk_lang_code = "zh-CN" if chunk_dl == "zh" else chunk_dl
            if c_idx == 0:
                detected_lang = chunk_lang_code

            # PER-CHUNK MISSING-SPEECH SAFETY GUARD:
            # Measure actual active speech energy inside this chunk; if VAD/prompt caused >55% speech loss,
            # immediately re-decode WITHOUT VAD & WITHOUT initial_prompt and keep the richer hypothesis!
            hop_c = int(sr * 0.05)
            n_cfr = max(1, len(clip) // hop_c)
            c_rms = np.sqrt(np.mean(clip[: n_cfr * hop_c].reshape(n_cfr, hop_c) ** 2, axis=1) + 1e-12)
            c_db = 20.0 * np.log10(c_rms)
            c_nz = c_db[c_db > -90.0]
            c_nf = float(np.percentile(c_nz, 10)) if len(c_nz) else -55.0
            active_chunk_sec = float(np.sum(c_db > max(c_nf + 7.5, -42.0)) * 0.05)
            covered_chunk_sec = sum(max(0.0, float(r.end) - float(r.start)) for r in raw_list)
            if active_chunk_sec >= 4.0 and covered_chunk_sec < active_chunk_sec * 0.45:
                chunk_evt = classify_audio_window(clip, sr, allow_singing=allow_singing)
                if chunk_evt["should_transcribe"]:
                    log.warning(
                        "Chunk #%d [%.1f-%.1fs] low ASR coverage (%.1fs/%.1fs active, sp=%.2f); re-decoding cleanly with vad=False, prompt=''",
                        c_idx,
                        c_start,
                        c_end,
                        covered_chunk_sec,
                        active_chunk_sec,
                        chunk_evt["speech_prob"],
                    )
                    try:
                        retry_lang = whisper_lang if explicit_lang else (chunk_dl if chunk_dl else None)
                        seg_gen2, _ = _decode_window(model, clip, retry_lang, eff_mode, use_vad=False, initial_prompt="")
                        raw_list2 = list(seg_gen2)
                        cov2 = sum(max(0.0, float(r.end) - float(r.start)) for r in raw_list2)
                        if cov2 > covered_chunk_sec * 1.15 or len(raw_list2) > len(raw_list):
                            raw_list = raw_list2
                    except Exception as exc2:
                        log.debug("Chunk #%d safety re-decode skipped: %s", c_idx, exc2)

            for raw in raw_list:
                seg_obj = _extract_raw_to_segment(raw, len(all_segments) + 1, chunk_lang_code, c_start, y_16k, sr, noise_floor_db)
                if seg_obj:
                    all_segments.append(seg_obj)

        segments = _split_long_asr_segments(all_segments, y_16k, sr, noise_floor_db, max_dur_sec=8.5)
        segments = _dedupe_overlapping_segments(segments)
        segments = _consolidate_broken_fragments(segments, y_16k, sr, noise_floor_db)

        # PASS 2: Intelligent Refinement & Missed-Speech Gap Recovery (gated by AST Speech vs Music/SFX!)
        if eff_mode in ("balanced", "high_accuracy") and segments:
            if progress_cb:
                progress_cb(75.0, "Pass 2: Refining fast speech, low-confidence lines & missed gaps...")
            segments, p2_stats = _pass2_refine_segments(
                model=model,
                y_16k=y_16k,
                sr=sr,
                segments=segments,
                detected_lang=detected_lang,
                whisper_lang=whisper_lang if explicit_lang else None,
                noise_floor_db=noise_floor_db,
                mode=eff_mode,
                cancel_check=cancel_check,
                progress_cb=progress_cb,
                allow_singing=allow_singing,
            )
            segments = _split_long_asr_segments(segments, y_16k, sr, noise_floor_db, max_dur_sec=8.5)
            segments = _dedupe_overlapping_segments(segments)
            segments = _consolidate_broken_fragments(segments, y_16k, sr, noise_floor_db)
            log.info("Pass 2 refinement (%s): %s", eff_mode, p2_stats)

        # Post-ASR Audio Event Filter: strip any hallucinated music, SFX, noise, or singing segments!
        segments, filtered_non_speech = _filter_music_and_sfx_segments(segments, y_16k, sr, allow_singing=allow_singing)
        if filtered_non_speech:
            log.info("Audio Event Gate removed %d non-speech/music/SFX segment(s).", filtered_non_speech)

        # Khmer cleanup, per-segment language detection (km / en / zh-CN / km-en / zh-en) & word-boundary alignment!
        for seg in segments:
            seg.original_text = _clean_khmer_and_mixed_transcript(seg.original_text, seg.original_language, source_language)
            seg_lang = detect_segment_language(seg.original_text, detected_lang, source_language)
            seg.original_language = seg_lang
            seg.detected_segment_lang = seg_lang
            seg.source_text_hash = compute_text_hash(seg.original_text)
        segments = _refine_segment_word_timestamps(segments)
    finally:
        update_model_status("whisper", True, model_id, device_used, "ready")

    if progress_cb:
        progress_cb(96.0, f"Detected {len(segments)} segments ({detected_lang}, mode={eff_mode})")

    # Stage 9: Compare final transcript against original audio (QC: missing speech, duplicates, language mismatch)
    verify_transcript_against_audio(segments, y_16k, sr, noise_floor_db, detected_lang, source_language)
    perf_monitor.finish_stage("transcription", _t_perf, media_sec=total_dur, items=len(segments))

    return segments, detected_lang, device_used


def verify_transcript_against_audio(
    segments: list[Segment],
    y_16k: np.ndarray,
    sr: int,
    noise_floor_db: float,
    detected_lang: str,
    explicit_source_lang: str = "auto",
) -> dict[str, Any]:
    """
    Stage 9 Transcription Quality Control & Audio Comparison:
      1. Scans full original audio against transcript timestamps for un-transcribed active speech gaps
      2. Detects duplicate adjacent/near transcripts (flags only, never silently deletes!)
      3. Detects language/script mismatches (incorrect language detection warnings)
      4. Counts low-confidence / unclear segments honestly (never pretends 100% accuracy!)
    """
    total_dur = len(y_16k) / float(sr) if (sr > 0 and len(y_16k) > 0) else 0.0
    ordered = sorted(segments or [], key=lambda s: (s.start, s.id))

    missing_regions: list[dict[str, float]] = []
    duplicate_ids: list[int] = []
    lang_warning_ids: list[int] = []
    low_conf_ids: list[int] = []

    # 1. Compare transcript coverage against original audio energy
    if total_dur > 0.5 and len(y_16k) > 0:
        prev_t = 0.0
        for idx, seg in enumerate(ordered):
            gap_len = seg.start - prev_t
            if gap_len >= 1.1:
                clip = y_16k[int(prev_t * sr) : int(seg.start * sr)]
                if len(clip) >= int(sr * 0.4):
                    rms = float(np.sqrt(np.mean(clip**2) + 1e-12))
                    g_db = 20.0 * math.log10(rms)
                    if (g_db - noise_floor_db) >= 10.5 and g_db > -38.0:
                        missing_regions.append({"start": round(prev_t, 2), "end": round(seg.start, 2), "snr_db": round(g_db - noise_floor_db, 1)})
                        seg.missing_speech_warning = True
                        seg.needs_review = True
            prev_t = max(prev_t, seg.end)
        if total_dur - prev_t >= 1.2:
            clip = y_16k[int(prev_t * sr) : int(total_dur * sr)]
            if len(clip) >= int(sr * 0.4):
                rms = float(np.sqrt(np.mean(clip**2) + 1e-12))
                g_db = 20.0 * math.log10(rms)
                if (g_db - noise_floor_db) >= 10.5 and g_db > -38.0:
                    missing_regions.append({"start": round(prev_t, 2), "end": round(total_dur, 2), "snr_db": round(g_db - noise_floor_db, 1)})

    # 2. Duplicate transcript & language/script mismatch checks
    base_lang = (detected_lang or "en").lower().split("-")[0]
    exp_base = (explicit_source_lang or "auto").lower().split("-")[0]
    prev_norm = ""
    for seg in ordered:
        seg.duplicate_transcript_warning = False
        seg.language_warning = ""
        txt = (seg.original_text or "").strip()
        norm = _normalize_for_dedupe(txt)

        if seg.confidence < 0.70 or seg.unclear_flag:
            low_conf_ids.append(seg.id)

        if norm and prev_norm and len(norm) >= 4 and norm == prev_norm:
            seg.duplicate_transcript_warning = True
            seg.needs_review = True
            duplicate_ids.append(seg.id)
        prev_norm = norm

        # Script vs detected/explicit language mismatch warning
        if len(norm) >= 4:
            n_kh = len(re.findall(r"[\u1780-\u17FF]", norm))
            n_zh = len(re.findall(r"[\u4e00-\u9fff]", norm))
            n_lat = len(re.findall(r"[a-z]", norm))
            tot_ch = max(1, len(norm))
            check_lang = exp_base if exp_base != "auto" else base_lang
            if check_lang == "km" and n_kh / tot_ch < 0.20 and (n_lat / tot_ch > 0.50 or n_zh / tot_ch > 0.40):
                seg.language_warning = f"Expected Khmer script but transcribed non-Khmer text (lang={detected_lang})"
            elif check_lang == "zh" and n_zh / tot_ch < 0.20 and (n_lat / tot_ch > 0.55 or n_kh / tot_ch > 0.40):
                seg.language_warning = f"Expected Chinese script but transcribed non-Chinese text (lang={detected_lang})"
            elif check_lang == "en" and (n_zh / tot_ch > 0.45 or n_kh / tot_ch > 0.45):
                seg.language_warning = f"Detected English but segment contains non-Latin script"
            if seg.language_warning:
                seg.needs_review = True
                lang_warning_ids.append(seg.id)

        _assign_confidence_indicators(seg)

    return {
        "total_segments": len(ordered),
        "detected_language": detected_lang,
        "explicit_language": explicit_source_lang,
        "missing_speech_regions": missing_regions[:30],
        "missing_speech_count": len(missing_regions),
        "duplicate_transcript_ids": duplicate_ids[:30],
        "language_warning_ids": lang_warning_ids[:30],
        "low_confidence_ids": low_conf_ids[:50],
        "avg_confidence": round(sum(s.confidence for s in ordered) / max(1, len(ordered)), 3),
    }


def transcribe_audio_range(
    audio_wav_path: str | Path,
    start_sec: float,
    end_sec: float,
    source_language: str,
    model_id: str,
    settings: AppSettings,
    initial_prompt: str = "",
) -> list[Segment]:
    """Re-transcribe a selected time range [start_sec, end_sec] in High Accuracy mode."""
    y_16k, sr, prep_report = preprocess_audio_for_transcription(audio_wav_path, apply_denoise=True, speech_enhance=True)
    total = len(y_16k) / float(sr)
    s_t = max(0.0, float(start_sec))
    e_t = min(total, max(s_t + 0.3, float(end_sec)))
    clip = y_16k[int(s_t * sr) : int(e_t * sr)]

    lang_entry = LANGUAGES.get(source_language, LANGUAGES["auto"])
    whisper_lang = lang_entry["whisper"] if isinstance(lang_entry["whisper"], str) else None
    model, _ = get_whisper_model(model_id, settings, force_cpu=False)

    gen, info = _decode_window(model, clip, whisper_lang, mode="high_accuracy", use_vad=False, initial_prompt=initial_prompt)
    dl = whisper_lang or getattr(info, "language", None) or "en"
    detected_lang = "zh-CN" if dl == "zh" else dl
    noise_floor_db = float(prep_report.get("noise_floor_db", -50.0))

    out: list[Segment] = []
    for raw in gen:
        seg = _extract_raw_to_segment(raw, len(out) + 1, detected_lang, s_t, y_16k, sr, noise_floor_db, refined_pass2=True)
        if seg:
            out.append(seg)
    return _dedupe_overlapping_segments(out)


def recheck_unclear_segments(
    audio_wav_path: str | Path,
    segments: list[Segment],
    source_language: str,
    model_id: str,
    settings: AppSettings,
    story_context: str = "",
    segment_ids: list[int] | None = None,
    respect_user_edits: bool = True,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[Segment], dict[str, int]]:
    """
    Targeted High-Accuracy Recheck Pass for unclear, low-confidence, or user-selected segments.
      - Never overwrites user_edited_orig when respect_user_edits=True
      - Never invents words when speech remains unclear; keeps unclear_flag=True & needs_review=True
    """
    if not segments:
        return segments, {"checked": 0, "improved": 0, "still_unclear": 0, "skipped_edited": 0}

    y_16k, sr, prep_report = preprocess_audio_for_transcription(audio_wav_path, apply_denoise=True, speech_enhance=True)
    total_dur = len(y_16k) / float(sr) if sr > 0 else 0.0
    noise_floor_db = float(prep_report.get("noise_floor_db", -50.0))

    lang_entry = LANGUAGES.get(source_language, LANGUAGES["auto"])
    whisper_lang = lang_entry["whisper"] if isinstance(lang_entry["whisper"], str) else None
    model, _ = get_whisper_model(model_id, settings, force_cpu=False)
    story_prompt = _clean_story_prompt(story_context)

    id_set = set(segment_ids) if segment_ids else None
    targets: list[Segment] = []
    skipped_edited = 0
    for s in segments:
        if id_set is not None:
            if s.id not in id_set:
                continue
        else:
            if not (s.unclear_flag or s.needs_review or s.confidence < 0.72 or s.confidence_color in ("yellow", "red") or bool(s.unclear_words)):
                continue
        if respect_user_edits and s.user_edited_orig:
            skipped_edited += 1
            continue
        targets.append(s)

    improved = 0
    still_unclear = 0
    total = max(1, len(targets))

    for i, seg in enumerate(targets):
        if cancel_check and cancel_check():
            raise RuntimeError("Recheck cancelled by user.")
        pad = 0.40
        w_start = max(0.0, seg.start - pad)
        w_end = min(total_dur, seg.end + pad)
        if w_end - w_start < 0.35:
            continue
        clip = y_16k[int(w_start * sr) : int(w_end * sr)]

        try:
            gen, _ = _decode_window(model, clip, whisper_lang, mode="high_accuracy", use_vad=False, initial_prompt=story_prompt)
            raws = list(gen)
            merged_txt = _clean_stutter_repetition(
                " ".join(re.sub(r"\s+", " ", (r.text or "").strip()) for r in raws if (r.text or "").strip()).strip()
            )
            if raws and merged_txt and not _is_hallucination_or_garbage(merged_txt, w_end - w_start):
                avg_lp = float(np.mean([float(getattr(r, "avg_logprob", -0.5) or -0.5) for r in raws]))
                no_sp = float(np.mean([float(getattr(r, "no_speech_prob", 0.0) or 0.0) for r in raws]))
                new_conf = round(max(0.05, min(0.99, math.exp(max(-3.0, avg_lp)))), 2)
                if no_sp < 0.65 and (new_conf >= seg.confidence or id_set is not None):
                    seg.original_text = merged_txt
                    seg.source_text_hash = compute_text_hash(merged_txt)
                    seg.confidence = new_conf
                    seg.incomplete_sentence = _is_incomplete_sentence(merged_txt)
                    seg.speech_speed_wps, seg.speed_label = _compute_speech_speed(merged_txt, seg.end - seg.start)
                    seg.audio_quality = _local_audio_quality(y_16k, sr, seg.start, seg.end, noise_floor_db)
                    seg.refined_pass2 = True
                    seg.unclear_flag = bool(new_conf < 0.65)
                    _assign_confidence_indicators(seg)
                    improved += 1
                else:
                    seg.unclear_flag = True
                    seg.needs_review = True
                    still_unclear += 1
            else:
                seg.unclear_flag = True
                seg.needs_review = True
                still_unclear += 1
        except Exception as exc:
            log.debug("Recheck segment #%d error: %s", seg.id, exc)
            seg.unclear_flag = True
            still_unclear += 1

        if progress_cb:
            progress_cb(round(((i + 1) / total) * 100.0, 1), f"Rechecked {i + 1}/{len(targets)} unclear segment(s)...")

    return segments, {
        "checked": len(targets),
        "improved": improved,
        "still_unclear": still_unclear,
        "skipped_edited": skipped_edited,
    }


def _compute_vad_speech_regions(
    y: np.ndarray,
    sr: int,
    frame_ms: float = 30.0,
    min_speech_sec: float = 0.25,
    merge_gap_sec: float = 0.35,
) -> tuple[list[tuple[float, float]], float, float, float]:
    """
    Lightweight, deterministic energy-based VAD over original audio for real audio validation.
    Returns (speech_regions, total_vad_speech_sec, noise_floor_db, speech_rms_db).
    Never uses digital zero frames (-120 dB) as noise floor!
    """
    if sr <= 0 or len(y) == 0:
        return [], 0.0, -55.0, -55.0
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    n_frames = len(y) // frame_len
    if n_frames <= 0:
        return [], 0.0, -55.0, -55.0

    trimmed = y[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    non_zero_db = db[db > -80.0]
    noise_floor_db = float(np.percentile(non_zero_db, 15)) if len(non_zero_db) > 10 else -55.0
    noise_floor_db = max(-62.0, min(-28.0, noise_floor_db))
    speech_thresh_db = max(-42.0, min(-22.0, noise_floor_db + 9.0))

    active = db >= speech_thresh_db
    regions: list[tuple[float, float]] = []
    in_seg = False
    seg_start = 0.0
    step_s = frame_len / float(sr)
    for i, is_act in enumerate(active):
        t = i * step_s
        if is_act and not in_seg:
            in_seg = True
            seg_start = t
        elif not is_act and in_seg:
            in_seg = False
            if t - seg_start >= min_speech_sec:
                if regions and (seg_start - regions[-1][1]) <= merge_gap_sec:
                    regions[-1] = (regions[-1][0], t)
                else:
                    regions.append((seg_start, t))
    if in_seg:
        t_end = n_frames * step_s
        if t_end - seg_start >= min_speech_sec:
            if regions and (seg_start - regions[-1][1]) <= merge_gap_sec:
                regions[-1] = (regions[-1][0], t_end)
            else:
                regions.append((seg_start, t_end))

    total_vad_sec = round(sum(max(0.0, e - s) for s, e in regions), 2)
    speech_rms_db = float(np.percentile(db[active], 50)) if np.any(active) else noise_floor_db
    return regions, total_vad_sec, round(noise_floor_db, 1), round(speech_rms_db, 1)


def build_audio_validation_report(
    project: Any,
    audio_wav_path: str | Path | None = None,
    processing_errors: list[str] | None = None,
) -> dict[str, Any]:
    """
    Pre-Translation Verification Stage & Real Audio Validation Debugging Report.

    Persists for every segment (BUG 3):
      - segment_id, start_time, end_time, original_transcript, asr_confidence,
        speaker_id, voice_classification, classification_confidence, verification_status

    Computes and saves all 10 real audio debugging metrics (BUG 4):
      1. original_audio_duration_sec
      2. audio_sample_rate_hz
      3. vad_speech_duration_sec
      4. total_detected_speech_segments
      5. total_asr_segments
      6. suspicious_speech_gaps_count (+ suspicious_speech_gaps details)
      7. low_confidence_segments_count (+ low_confidence_segment_ids)
      8. speaker_classification_results
      9. unknown_speakers_count
     10. processing_errors
    """
    import json

    errors: list[str] = list(processing_errors or [])
    orig_dur = float(getattr(getattr(project, "video", None), "duration", 0.0) or 0.0)
    sample_rate = int(getattr(getattr(project, "video", None), "audio_sample_rate", 0) or 0)
    y_audio = np.zeros(0, dtype=np.float32)

    if audio_wav_path and Path(str(audio_wav_path)).exists():
        try:
            y_raw, sr_read = sf.read(str(audio_wav_path), dtype="float32", always_2d=False)
            if y_raw.ndim > 1:
                y_raw = np.mean(y_raw, axis=1)
            y_audio = np.asarray(y_raw, dtype=np.float32)
            sample_rate = int(sr_read)
            if sr_read > 0 and len(y_audio) > 0:
                orig_dur = round(len(y_audio) / float(sr_read), 2)
        except Exception as exc:
            errors.append(f"Failed to read audio file '{audio_wav_path}': {exc}")

    vad_regions, vad_speech_dur, noise_floor_db, speech_rms_db = _compute_vad_speech_regions(y_audio, sample_rate)

    # Compare transcript against real original audio energy to catch suspicious speech gaps
    qc_verify = verify_transcript_against_audio(
        project.segments,
        y_audio,
        sample_rate if sample_rate > 0 else 16000,
        noise_floor_db=noise_floor_db,
        detected_lang=getattr(project, "detected_language", "") or getattr(project, "source_language", "auto"),
        explicit_source_lang=getattr(project, "source_language", "auto"),
    )

    spk_map = {s.speaker_id: s for s in (project.speakers or [])}
    segment_verifications: list[dict[str, Any]] = []
    low_conf_ids: list[int] = []
    verified_count = 0
    needs_review_count = 0

    for seg in project.segments:
        spk = spk_map.get(seg.speaker_id)
        v_cls = (spk.gender if spk else "uncertain") or "uncertain"
        if v_cls == "unknown":
            v_cls = "uncertain"
        cls_conf = round(float(spk.gender_confidence if spk else 0.0), 3)
        asr_conf = round(float(seg.confidence or 0.0), 3)

        is_low_asr = bool(asr_conf < 0.70 or seg.unclear_flag or seg.confidence_color in ("yellow", "red"))
        is_uncertain_spk = bool(v_cls in ("uncertain", "unknown"))
        if is_low_asr:
            low_conf_ids.append(seg.id)
            seg.needs_review = True

        if is_low_asr and is_uncertain_spk:
            v_status = "needs_review"
        elif is_uncertain_spk:
            v_status = "uncertain_speaker"
            seg.needs_review = True
        elif is_low_asr or seg.missing_speech_warning or seg.duplicate_transcript_warning or bool(seg.language_warning):
            v_status = "low_confidence" if is_low_asr else "needs_review"
            seg.needs_review = True
        else:
            v_status = "verified"

        seg.voice_classification = v_cls
        seg.classification_confidence = cls_conf
        seg.verification_status = v_status

        if v_status == "verified":
            verified_count += 1
        else:
            needs_review_count += 1

        if seg.error_message:
            errors.append(f"Segment #{seg.id}: {seg.error_message}")

        segment_verifications.append({
            "segment_id": seg.id,
            "start_time": round(float(seg.start), 3),
            "end_time": round(float(seg.end), 3),
            "original_transcript": seg.original_text,
            "asr_confidence": asr_conf,
            "speaker_id": seg.speaker_id,
            "voice_classification": v_cls,
            "classification_confidence": cls_conf,
            "verification_status": v_status,
        })

    # Speaker classification summary (Metric #8 & #9)
    speaker_results: list[dict[str, Any]] = []
    unknown_speakers_count = 0
    for spk in (project.speakers or []):
        eff_g = (spk.gender or "uncertain").lower()
        if eff_g in ("uncertain", "unknown"):
            unknown_speakers_count += 1
        vc = spk.voice_characteristics or {}
        speaker_results.append({
            "speaker_id": spk.speaker_id,
            "display_name": spk.display_name,
            "detected_gender": spk.detected_gender,
            "effective_gender": eff_g,
            "manual_override": bool(spk.manual_override),
            "confidence": round(float(spk.gender_confidence or 0.0), 3),
            "confidence_level": spk.confidence_level,
            "avg_pitch_hz": round(float(spk.avg_pitch_hz or 0.0), 1),
            "f0_p25_hz": vc.get("f0_p25_hz", 0.0),
            "lpc_f3_hz": vc.get("lpc_f3_hz", 0.0),
            "low_hi_f0_ratio": vc.get("low_hi_f0_ratio", 0.0),
            "segment_count": spk.segment_count,
            "total_duration_sec": round(float(spk.total_duration or 0.0), 2),
            "assigned_character": spk.assigned_character_name or "",
            "assignment_status": spk.assignment_status,
        })

    transcribed_dur = round(sum(max(0.0, float(s.end) - float(s.start)) for s in project.segments), 2)
    speech_coverage_pct = round(min(100.0, (transcribed_dur / max(0.2, vad_speech_dur)) * 100.0), 1) if vad_speech_dur > 0 else 0.0
    snr_db = round(speech_rms_db - noise_floor_db, 1)
    audio_quality_warning = ""
    if snr_db < 8.0 and len(y_audio) > 0:
        audio_quality_warning = f"Low speech-to-noise ratio ({snr_db} dB); transcription reliability may be reduced — review low-confidence lines."
    elif len(qc_verify.get("missing_speech_regions", [])) > 0:
        audio_quality_warning = f"{len(qc_verify['missing_speech_regions'])} suspicious active-speech gap(s) detected — inspect or re-transcribe flagged intervals."

    suspicious_gaps = qc_verify.get("missing_speech_regions", [])

    # Build 6-category Completeness Timeline (Part 3):
    # detected_speech | silence | background_audio | overlapping_dialogue | uncertain_speech | manually_verified
    completeness_timeline: list[dict[str, Any]] = []
    if orig_dur > 0.1:
        n_bins = min(240, max(24, int(round(orig_dur * 2.0))))
        bin_w = orig_dur / float(n_bins)
        segs_ord = sorted(project.segments or [], key=lambda s: (s.start, s.id))
        for b in range(n_bins):
            t0 = round(b * bin_w, 2)
            t1 = round((b + 1) * bin_w, 2)
            mid = 0.5 * (t0 + t1)
            hit = [s for s in segs_ord if s.start <= mid <= s.end]
            if hit:
                if len(hit) > 1 or any(s.overlap_detected for s in hit):
                    cat = "overlapping_dialogue"
                elif all(getattr(s, "manually_verified", False) or s.user_edited_orig for s in hit):
                    cat = "manually_verified"
                elif any(s.unclear_flag or s.confidence < 0.70 or s.needs_review for s in hit):
                    cat = "uncertain_speech"
                else:
                    cat = "detected_speech"
            else:
                in_vad = any(vs <= mid <= ve for vs, ve in vad_regions)
                in_gap = any(float(g["start"]) <= mid <= float(g["end"]) for g in suspicious_gaps)
                if in_gap:
                    cat = "uncertain_speech"
                elif in_vad:
                    cat = "background_audio"
                else:
                    cat = "silence"
            if completeness_timeline and completeness_timeline[-1]["category"] == cat:
                completeness_timeline[-1]["end"] = t1
            else:
                completeness_timeline.append({"start": t0, "end": t1, "category": cat})

    overlapping_segments_count = sum(1 for s in (project.segments or []) if s.overlap_detected)
    manually_verified_count = sum(1 for s in (project.segments or []) if getattr(s, "manually_verified", False) or s.user_edited_orig)
    verification_status_overall = (
        "verified"
        if (len(suspicious_gaps) == 0 and len(low_conf_ids) == 0 and len(project.segments or []) > 0)
        else "needs_review"
    )

    suspicious_gaps = qc_verify.get("missing_speech_regions", [])
    report: dict[str, Any] = {
        # Exact 10 required debugging metrics (BUG 4) + Part 3 Completeness Dashboard
        "original_audio_duration_sec": orig_dur,
        "audio_sample_rate_hz": sample_rate,
        "vad_speech_duration_sec": vad_speech_dur,
        "total_detected_speech_segments": len(vad_regions),
        "total_asr_segments": len(project.segments),
        "detected_speakers_count": len(project.speakers or []),
        "overlapping_segments_count": overlapping_segments_count,
        "manually_verified_count": manually_verified_count,
        "verification_status": verification_status_overall,
        "completeness_timeline": completeness_timeline,
        "suspicious_speech_gaps_count": len(suspicious_gaps),
        "suspicious_speech_gaps": suspicious_gaps,
        "low_confidence_segments_count": len(low_conf_ids),
        "low_confidence_segment_ids": low_conf_ids[:100],
        "speaker_classification_results": speaker_results,
        "unknown_speakers_count": unknown_speakers_count,
        "processing_errors": errors[:50],
        # Additional audio health & pre-translation verification summary
        "transcribed_speech_duration_sec": transcribed_dur,
        "speech_coverage_pct": speech_coverage_pct,
        "noise_floor_db": noise_floor_db,
        "speech_rms_db": speech_rms_db,
        "estimated_snr_db": snr_db,
        "audio_quality_warning": audio_quality_warning,
        "avg_asr_confidence": qc_verify.get("avg_confidence", 0.0),
        "duplicate_transcript_ids": qc_verify.get("duplicate_transcript_ids", []),
        "language_warning_ids": qc_verify.get("language_warning_ids", []),
        "verified_segments_count": verified_count,
        "needs_review_segments_count": needs_review_count,
        "segment_verifications": segment_verifications,
    }

    # Attach compact summary to project.transcription_qc & persist full JSON report on disk
    project.transcription_qc = {k: v for k, v in report.items() if k != "segment_verifications"}
    proj_dir = getattr(project, "project_dir", "")
    if proj_dir:
        try:
            rep_path = Path(proj_dir) / "audio" / "audio_validation_report.json"
            rep_path.parent.mkdir(parents=True, exist_ok=True)
            rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            log.warning("Could not write audio_validation_report.json: %s", exc)

    return report


# ---------------------------------------------------------------------------
# Targeted Transcription Scan & Repair (Section 3 of Master Prompt)
# ---------------------------------------------------------------------------
def _tokenize_for_diff(text: str) -> list[str]:
    """Tokenize multilingual text (Latin words, Khmer syllables/clusters, CJK chars) for readable word diffs."""
    t = (text or "").strip()
    if not t:
        return []
    # Match Latin/digit words, CJK single chars, Khmer runs separated by spaces or punctuation
    if re.search(r"[\u4e00-\u9fff]", t) and " " not in t:
        return [ch for ch in t if ch.strip()]
    return re.findall(r"[A-Za-z0-9']+|\S+", t)


def compute_transcript_word_diff(old_text: str, new_text: str) -> list[dict[str, str]]:
    """
    Compare previous transcript against newly scanned transcript and return highlighted diff chunks:
      [{"op": "equal"|"delete"|"insert", "text": "..."}]
    """
    import difflib

    a = _tokenize_for_diff(old_text)
    b = _tokenize_for_diff(new_text)
    sm = difflib.SequenceMatcher(None, a, b)
    joiner = "" if (re.search(r"[\u4e00-\u9fff]", (old_text or "") + (new_text or "")) and " " not in (old_text or "")) else " "
    out: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            txt = joiner.join(a[i1:i2]).strip()
            if txt:
                out.append({"op": "equal", "text": txt})
        elif tag == "delete":
            txt = joiner.join(a[i1:i2]).strip()
            if txt:
                out.append({"op": "delete", "text": txt})
        elif tag == "insert":
            txt = joiner.join(b[j1:j2]).strip()
            if txt:
                out.append({"op": "insert", "text": txt})
        elif tag == "replace":
            d_txt = joiner.join(a[i1:i2]).strip()
            i_txt = joiner.join(b[j1:j2]).strip()
            if d_txt:
                out.append({"op": "delete", "text": d_txt})
            if i_txt:
                out.append({"op": "insert", "text": i_txt})
    return out


def _read_audio_slice_16k(audio_wav_path: str | Path, start_sec: float, end_sec: float) -> tuple[np.ndarray, float]:
    """
    Seek directly inside audio_wav_path and extract ONLY [start_sec, end_sec] as 16kHz mono float32
    so targeted scan NEVER decodes or reprocesses the full video!
    Returns (clip_16k, total_audio_duration_sec).
    """
    with sf.SoundFile(str(audio_wav_path)) as f:
        sr = int(f.samplerate)
        total_frames = int(len(f))
        total_dur = total_frames / float(max(1, sr))
        s_t = max(0.0, float(start_sec))
        e_t = min(total_dur, max(s_t + 0.15, float(end_sec)))
        s_fr = max(0, min(total_frames, int(round(s_t * sr))))
        n_fr = max(1, min(total_frames - s_fr, int(round((e_t - s_t) * sr))))
        f.seek(s_fr)
        data = f.read(frames=n_fr, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1).astype(np.float32)
    else:
        data = np.asarray(data, dtype=np.float32)
    if sr != 16000 and len(data) > 0:
        data = soxr.resample(data, sr, 16000, quality="HQ").astype(np.float32)
    # Gentle local peak normalization ONLY on quiet targeted slices so whispered words recover cleanly
    if len(data) > 0:
        rms = float(np.sqrt(np.mean(data * data) + 1e-12))
        if 0.002 <= rms < 0.07:
            data = np.clip(data * min(3.8, 0.10 / rms), -0.96, 0.96).astype(np.float32)
    return data, total_dur


def targeted_scan_transcription(
    audio_wav_path: str | Path,
    segments: list[Segment],
    scan_mode: str,
    source_language: str,
    model_id: str,
    settings: AppSettings,
    segment_id: int | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    context_margin_sec: float = 0.45,
    story_context: str = "",
    allow_singing: bool = False,
    respect_verified: bool = True,
) -> dict[str, Any]:
    """
    Targeted Transcription Scan & Repair — NEVER reprocesses the entire video!
    Supports 4 modes:
      - 'selected_segment': re-scan ONLY segment_id (±context_margin_sec)
      - 'all_unclear': re-scan ONLY unclear / low-confidence / flagged segments
      - 'missing_speech': scan ONLY active-speech gaps missing from transcript
      - 'custom_range': re-scan ONLY [start_sec, end_sec] (±context_margin_sec)

    Returns non-destructive comparison candidates with word-level diffs and timestamps
    so the user can inspect and Accept, Reject, or Restore Previous!
    """
    mode = (scan_mode or "selected_segment").strip().lower()
    if mode not in ("selected_segment", "all_unclear", "missing_speech", "custom_range"):
        raise ValueError(f"Unsupported scan_mode '{scan_mode}'.")

    margin = max(0.10, min(1.50, float(context_margin_sec or 0.45)))
    lang_entry = LANGUAGES.get(source_language, LANGUAGES["auto"])
    whisper_lang = lang_entry["whisper"] if isinstance(lang_entry["whisper"], str) else None
    eff_model_id = "whisper-khmer" if (whisper_lang == "km" and model_id != "whisper-khmer") else model_id
    try:
        model, device_used = get_whisper_model(eff_model_id, settings, force_cpu=False)
    except Exception:
        eff_model_id = model_id
        model, device_used = get_whisper_model(eff_model_id, settings, force_cpu=False)

    story_prompt = _clean_story_prompt(story_context)
    ordered = sorted(segments or [], key=lambda s: (s.start, s.id))

    with sf.SoundFile(str(audio_wav_path)) as f_meta:
        total_dur = len(f_meta) / float(max(1, f_meta.samplerate))

    candidates: list[dict[str, Any]] = []
    skipped_protected_ids: list[int] = []
    scanned_slices = 0
    total_scanned_sec = 0.0

    def _decode_slice(w_s: float, w_e: float, orig_s: float, orig_e: float) -> tuple[str, float, float, float, str]:
        nonlocal scanned_slices, total_scanned_sec
        clip, _ = _read_audio_slice_16k(audio_wav_path, w_s, w_e)
        if len(clip) < 1600:
            return "", orig_s, orig_e, 0.0, "empty_slice"
        scanned_slices += 1
        total_scanned_sec += len(clip) / 16000.0
        evt = classify_audio_window(clip, 16000, allow_singing=allow_singing)
        if not evt["should_transcribe"] and evt["music_prob"] >= 0.65 and evt["speech_prob"] < 0.08:
            return "", orig_s, orig_e, 0.0, f"non_speech:{evt['event_class']}"

        gen, info = _decode_window(model, clip, whisper_lang, mode="high_accuracy", use_vad=False, initial_prompt=story_prompt)
        raws = list(gen)
        if not raws:
            return "", orig_s, orig_e, 0.0, "no_speech_detected"

        # Keep words/segments whose midpoint falls inside [orig_s - 0.15, orig_e + 0.15] so margin context doesn't bleed neighbor lines!
        kept_texts: list[str] = []
        kept_starts: list[float] = []
        kept_ends: list[float] = []
        lps: list[float] = []
        for r in raws:
            abs_s = w_s + float(r.start)
            abs_e = w_s + float(r.end)
            words = list(getattr(r, "words", None) or [])
            if words and (orig_e - orig_s) < (w_e - w_s) - 0.15:
                in_words = []
                for w in words:
                    ws = w_s + float(getattr(w, "start", r.start))
                    we = w_s + float(getattr(w, "end", r.end))
                    mid = 0.5 * (ws + we)
                    if (orig_s - 0.14) <= mid <= (orig_e + 0.14):
                        in_words.append((ws, we, str(getattr(w, "word", "") or "")))
                if in_words:
                    kept_starts.append(in_words[0][0])
                    kept_ends.append(in_words[-1][1])
                    kept_texts.append("".join(x[2] for x in in_words).strip())
                    lps.append(float(getattr(r, "avg_logprob", -0.5) or -0.5))
                    continue
            mid_r = 0.5 * (abs_s + abs_e)
            if (orig_s - 0.18) <= mid_r <= (orig_e + 0.18) or (abs_s <= orig_e and abs_e >= orig_s):
                txt_r = re.sub(r"\s+", " ", (r.text or "").strip())
                if txt_r:
                    kept_texts.append(txt_r)
                    kept_starts.append(max(orig_s - 0.15, abs_s))
                    kept_ends.append(min(orig_e + 0.15, abs_e))
                    lps.append(float(getattr(r, "avg_logprob", -0.5) or -0.5))

        merged = _clean_stutter_repetition(" ".join(kept_texts).strip())
        dl = whisper_lang or getattr(info, "language", None) or "en"
        det_lang = "zh-CN" if dl == "zh" else dl
        merged = _clean_khmer_and_mixed_transcript(merged, det_lang, source_language)
        if not merged or _is_hallucination_or_garbage(merged, max(0.3, orig_e - orig_s)):
            return "", orig_s, orig_e, 0.0, "filtered_hallucination"

        avg_lp = float(np.mean(lps)) if lps else -0.55
        conf = round(max(0.05, min(0.99, math.exp(max(-3.0, avg_lp)))), 2)
        ns = round(min(kept_starts), 2) if kept_starts else round(orig_s, 2)
        ne = round(max(kept_ends), 2) if kept_ends else round(orig_e, 2)
        if ne <= ns + 0.08:
            ns, ne = round(orig_s, 2), round(orig_e, 2)
        return merged, ns, ne, conf, "ok"

    # 1. SELECTED SEGMENT or ALL UNCLEAR
    if mode in ("selected_segment", "all_unclear"):
        targets: list[Segment] = []
        if mode == "selected_segment":
            if segment_id is None:
                raise ValueError("segment_id is required for selected_segment scan.")
            targets = [s for s in ordered if s.id == int(segment_id)]
        else:
            for s in ordered:
                if s.unclear_flag or s.needs_review or s.confidence < 0.72 or s.confidence_color in ("yellow", "red") or bool(s.unclear_words) or s.missing_speech_warning:
                    if respect_verified and (getattr(s, "manually_verified", False) or s.user_edited_orig):
                        skipped_protected_ids.append(s.id)
                        continue
                    targets.append(s)
            targets = targets[:40]

        for seg in targets:
            is_protected = bool(getattr(seg, "manually_verified", False) or seg.user_edited_orig)
            w_s = max(0.0, seg.start - margin)
            w_e = min(total_dur, seg.end + margin)
            new_txt, ns, ne, new_conf, status_note = _decode_slice(w_s, w_e, seg.start, seg.end)
            old_txt = (seg.original_text or "").strip()
            changed = bool(new_txt and (_normalize_for_dedupe(new_txt) != _normalize_for_dedupe(old_txt) or abs(ns - seg.start) >= 0.08 or abs(ne - seg.end) >= 0.08))
            candidates.append({
                "candidate_id": f"upd_{seg.id}",
                "action": "update",
                "segment_id": seg.id,
                "old_text": old_txt,
                "new_text": new_txt or old_txt,
                "old_start": round(seg.start, 2),
                "old_end": round(seg.end, 2),
                "new_start": ns if new_txt else round(seg.start, 2),
                "new_end": ne if new_txt else round(seg.end, 2),
                "confidence_before": round(float(seg.confidence or 0.0), 2),
                "confidence_after": new_conf if new_txt else round(float(seg.confidence or 0.0), 2),
                "word_diff": compute_transcript_word_diff(old_txt, new_txt or old_txt),
                "changed": changed,
                "status_note": status_note,
                "protected_by_user": is_protected,
                "preserved_speaker_id": seg.speaker_id,
                "preserved_translation_approved": bool(getattr(seg, "translation_approved", False)),
                "has_repair_history": bool(getattr(seg, "repair_history", [])),
            })

    # 2. MISSING SPEECH ONLY (scans ONLY un-transcribed active-speech gaps!)
    elif mode == "missing_speech":
        gaps: list[tuple[float, float]] = []
        prev_t = 0.0
        for s in ordered:
            if s.start - prev_t >= 0.85:
                gaps.append((prev_t, s.start))
            prev_t = max(prev_t, s.end)
        if total_dur - prev_t >= 0.85:
            gaps.append((prev_t, total_dur))

        for g_idx, (gs, ge) in enumerate(gaps[:35]):
            # Fast energy check on just this gap slice before touching Whisper!
            slice_clip, _ = _read_audio_slice_16k(audio_wav_path, gs, ge)
            if len(slice_clip) < 3200:
                continue
            rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(slice_clip * slice_clip) + 1e-12)))
            if rms_db < -46.0:
                continue
            w_s = max(0.0, gs - min(margin, 0.25))
            w_e = min(total_dur, ge + min(margin, 0.25))
            new_txt, ns, ne, new_conf, status_note = _decode_slice(w_s, w_e, gs, ge)
            if new_txt and new_conf >= 0.45:
                # Pick nearest existing speaker as default suggestion
                nearest_spk = "SPEAKER_0001"
                if ordered:
                    nearest = min(ordered, key=lambda s: min(abs(s.end - ns), abs(s.start - ne)))
                    nearest_spk = nearest.speaker_id
                candidates.append({
                    "candidate_id": f"ins_{g_idx}_{int(ns*100)}",
                    "action": "insert",
                    "segment_id": None,
                    "old_text": "",
                    "new_text": new_txt,
                    "old_start": round(gs, 2),
                    "old_end": round(ge, 2),
                    "new_start": max(round(gs, 2), ns),
                    "new_end": min(round(ge, 2), ne) if ne > gs + 0.15 else round(ge, 2),
                    "confidence_before": 0.0,
                    "confidence_after": new_conf,
                    "word_diff": compute_transcript_word_diff("", new_txt),
                    "changed": True,
                    "status_note": status_note,
                    "protected_by_user": False,
                    "preserved_speaker_id": nearest_spk,
                    "preserved_translation_approved": False,
                    "has_repair_history": False,
                })

    # 3. CUSTOM TIME RANGE
    elif mode == "custom_range":
        if start_sec is None or end_sec is None or float(end_sec) <= float(start_sec) + 0.15:
            raise ValueError("Valid start_sec and end_sec (end > start + 0.15s) are required for custom_range scan.")
        cs = max(0.0, float(start_sec))
        ce = min(total_dur, float(end_sec))
        w_s = max(0.0, cs - margin)
        w_e = min(total_dur, ce + margin)
        overlapping = [s for s in ordered if s.end > cs + 0.05 and s.start < ce - 0.05]
        new_txt, ns, ne, new_conf, status_note = _decode_slice(w_s, w_e, cs, ce)
        if len(overlapping) == 1:
            seg = overlapping[0]
            old_txt = (seg.original_text or "").strip()
            candidates.append({
                "candidate_id": f"upd_{seg.id}",
                "action": "update",
                "segment_id": seg.id,
                "old_text": old_txt,
                "new_text": new_txt or old_txt,
                "old_start": round(seg.start, 2),
                "old_end": round(seg.end, 2),
                "new_start": ns if new_txt else round(seg.start, 2),
                "new_end": ne if new_txt else round(seg.end, 2),
                "confidence_before": round(float(seg.confidence or 0.0), 2),
                "confidence_after": new_conf if new_txt else round(float(seg.confidence or 0.0), 2),
                "word_diff": compute_transcript_word_diff(old_txt, new_txt or old_txt),
                "changed": bool(new_txt and _normalize_for_dedupe(new_txt) != _normalize_for_dedupe(old_txt)),
                "status_note": status_note,
                "protected_by_user": bool(getattr(seg, "manually_verified", False) or seg.user_edited_orig),
                "preserved_speaker_id": seg.speaker_id,
                "preserved_translation_approved": bool(getattr(seg, "translation_approved", False)),
                "has_repair_history": bool(getattr(seg, "repair_history", [])),
            })
        elif new_txt:
            nearest_spk = overlapping[0].speaker_id if overlapping else (ordered[0].speaker_id if ordered else "SPEAKER_0001")
            old_joined = " ".join(s.original_text for s in overlapping).strip()
            candidates.append({
                "candidate_id": f"ins_range_{int(cs*100)}",
                "action": "insert",
                "segment_id": overlapping[0].id if overlapping else None,
                "old_text": old_joined,
                "new_text": new_txt,
                "old_start": round(cs, 2),
                "old_end": round(ce, 2),
                "new_start": round(max(cs, ns), 2),
                "new_end": round(min(ce, ne) if ne > cs + 0.15 else ce, 2),
                "confidence_before": round(float(overlapping[0].confidence), 2) if overlapping else 0.0,
                "confidence_after": new_conf,
                "word_diff": compute_transcript_word_diff(old_joined, new_txt),
                "changed": True,
                "status_note": status_note,
                "protected_by_user": any(getattr(s, "manually_verified", False) or s.user_edited_orig for s in overlapping),
                "preserved_speaker_id": nearest_spk,
                "preserved_translation_approved": any(getattr(s, "translation_approved", False) for s in overlapping),
                "has_repair_history": False,
            })

    return {
        "scan_mode": mode,
        "model_used": eff_model_id,
        "device_used": device_used,
        "context_margin_sec": margin,
        "scanned_slices": scanned_slices,
        "total_audio_scanned_sec": round(total_scanned_sec, 2),
        "total_video_duration_sec": round(total_dur, 2),
        "candidates": candidates,
        "skipped_protected_ids": skipped_protected_ids,
    }


def apply_targeted_repair(
    project: Any,
    repairs: list[dict[str, Any]],
    decision: str = "accept",
    force_overwrite_verified: bool = False,
) -> dict[str, Any]:
    """
    Apply user decision ('accept' | 'reject' | 'restore') for Targeted Transcription Repair:
      - Preserves verified/user-edited segments unless force_overwrite_verified=True
      - Preserves existing speaker assignments & approved translations
      - Records full undoable repair_history on each segment!
    """
    import time as _time

    dec = (decision or "accept").strip().lower()
    if dec == "reject":
        return {"decision": "reject", "updated_ids": [], "inserted_ids": [], "restored_ids": [], "skipped_protected_ids": []}

    seg_map = {s.id: s for s in (project.segments or [])}
    updated_ids: list[int] = []
    inserted_ids: list[int] = []
    restored_ids: list[int] = []
    skipped_protected_ids: list[int] = []

    if dec == "restore":
        for item in repairs or []:
            sid = item.get("segment_id")
            if sid is None or int(sid) not in seg_map:
                continue
            seg = seg_map[int(sid)]
            hist = list(getattr(seg, "repair_history", []) or [])
            if not hist:
                continue
            prev = hist.pop()
            seg.repair_history = hist
            seg.original_text = str(prev.get("original_text", seg.original_text))
            seg.start = round(float(prev.get("start", seg.start)), 2)
            seg.end = round(float(prev.get("end", seg.end)), 2)
            seg.confidence = round(float(prev.get("confidence", seg.confidence)), 2)
            seg.source_text_hash = compute_text_hash(seg.original_text)
            seg.unclear_flag = bool(seg.confidence < 0.65)
            _assign_confidence_indicators(seg)
            restored_ids.append(seg.id)
        return {
            "decision": "restore",
            "updated_ids": [],
            "inserted_ids": [],
            "restored_ids": restored_ids,
            "skipped_protected_ids": [],
        }

    # decision == 'accept'
    next_id = max((s.id for s in (project.segments or [])), default=0) + 1
    for item in repairs or []:
        action = str(item.get("action") or "update").lower()
        new_text = str(item.get("new_text") or "").strip()
        if not new_text:
            continue
        if action == "update" and item.get("segment_id") is not None and int(item["segment_id"]) in seg_map:
            seg = seg_map[int(item["segment_id"])]
            if not force_overwrite_verified and (getattr(seg, "manually_verified", False) or seg.user_edited_orig):
                skipped_protected_ids.append(seg.id)
                continue
            # Push snapshot to repair_history BEFORE modifying
            hist = list(getattr(seg, "repair_history", []) or [])
            hist.append({
                "original_text": seg.original_text,
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "confidence": round(float(seg.confidence or 0.0), 2),
                "repaired_at": round(_time.time(), 2),
            })
            seg.repair_history = hist[-15:]
            seg.original_text = new_text
            if item.get("new_start") is not None and item.get("new_end") is not None:
                ns = round(float(item["new_start"]), 2)
                ne = round(float(item["new_end"]), 2)
                if ne > ns + 0.08:
                    seg.start = ns
                    seg.end = ne
            if item.get("confidence_after") is not None:
                seg.confidence = round(max(0.05, min(0.99, float(item["confidence_after"]))), 2)
            seg.source_text_hash = compute_text_hash(seg.original_text)
            seg.refined_pass2 = True
            seg.missing_speech_warning = False
            seg.unclear_flag = bool(seg.confidence < 0.65)
            seg.needs_review = bool(seg.confidence < 0.70)
            _assign_confidence_indicators(seg)
            # Strictly preserve seg.speaker_id and seg.translated_text / seg.translation_approved!
            updated_ids.append(seg.id)
        elif action == "insert":
            ns = round(float(item.get("new_start", item.get("old_start", 0.0))), 2)
            ne = round(float(item.get("new_end", item.get("old_end", ns + 1.0))), 2)
            if ne <= ns + 0.08:
                ne = round(ns + 0.6, 2)
            new_seg = Segment(
                id=next_id,
                start=ns,
                end=ne,
                speaker_id=str(item.get("preserved_speaker_id") or "SPEAKER_0001"),
                original_language=getattr(project, "detected_language", "") or getattr(project, "source_language", "auto"),
                original_text=new_text,
                confidence=round(float(item.get("confidence_after", 0.78)), 2),
                source_text_hash=compute_text_hash(new_text),
                refined_pass2=True,
                status="transcribed",
            )
            _assign_confidence_indicators(new_seg)
            project.segments.append(new_seg)
            inserted_ids.append(next_id)
            next_id += 1

    if inserted_ids:
        project.segments.sort(key=lambda s: (s.start, s.id))
        for idx, s in enumerate(project.segments, start=1):
            s.id = idx

    return {
        "decision": "accept",
        "updated_ids": updated_ids,
        "inserted_ids": inserted_ids,
        "restored_ids": [],
        "skipped_protected_ids": skipped_protected_ids,
    }


def smart_resegment_subtitles(
    segments: list[Segment],
    max_gap_sec: float = 0.42,
    max_merged_dur_sec: float = 7.2,
    max_merged_chars: int = 120,
) -> list[Segment]:
    """
    Smart Sentence & Subtitle Segmentation (Requirement #6):
      - Merges mid-sentence fragments ONLY when consecutive boxes share the EXACT same speaker_id,
        have a short natural pause (<= max_gap_sec), are non-overlapping, and the first box lacks
        terminal sentence punctuation (or is an orphan <= 2-word fragment).
      - STRICTLY respects speaker changes — NEVER combines two different speakers into one subtitle box!
      - Keeps every subtitle box coherent, readable (<= max_merged_dur_sec, <= max_merged_chars),
        and strictly chronological while preserving word timestamps.
    """
    if len(segments) < 2:
        return segments

    ordered = sorted(segments, key=lambda s: (s.start, s.id))
    term_re = re.compile(r"[.!?។៕。！？…\"'”’)\]]\s*$")
    merged: list[Segment] = [ordered[0]]

    for nxt in ordered[1:]:
        cur = merged[-1]
        cur_txt = (cur.original_text or "").strip()
        nxt_txt = (nxt.original_text or "").strip()
        gap = float(nxt.start) - float(cur.end)
        combined_dur = float(nxt.end) - float(cur.start)

        same_speaker = (cur.speaker_id == nxt.speaker_id) and (not cur.overlap_detected) and (not nxt.overlap_detected)
        no_terminal = bool(cur_txt) and not term_re.search(cur_txt)
        nxt_is_orphan = len(nxt_txt) <= 8 and (float(nxt.end) - float(nxt.start)) <= 0.65
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", cur_txt + nxt_txt))
        joiner = "" if has_cjk else " "
        comb_txt = f"{cur_txt}{joiner}{nxt_txt}".strip()

        if (
            same_speaker
            and -0.08 <= gap <= max_gap_sec
            and (no_terminal or nxt_is_orphan)
            and combined_dur <= max_merged_dur_sec
            and len(comb_txt) <= max_merged_chars
            and not cur.user_edited_orig
            and not nxt.user_edited_orig
        ):
            cur.end = max(cur.end, nxt.end)
            cur.original_text = comb_txt
            cur.source_text_hash = compute_text_hash(comb_txt)
            cur.words = list(cur.words or []) + list(nxt.words or [])
            cur.confidence = round((cur.confidence + nxt.confidence) * 0.5, 2)
            cur.incomplete_sentence = _is_incomplete_sentence(comb_txt)
            cur.speech_speed_wps, cur.speed_label = _compute_speech_speed(comb_txt, max(0.2, cur.end - cur.start))
            _assign_confidence_indicators(cur)
        else:
            merged.append(nxt)

    for idx, s in enumerate(merged, start=1):
        s.id = idx
    return merged
