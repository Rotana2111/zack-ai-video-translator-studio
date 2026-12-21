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

from studio.cache_manager import compute_text_hash
from studio.config import LANGUAGES, WHISPER_MODELS
from studio.hardware import update_model_status
from studio.logging_utils import get_logger
from studio.models import AppSettings, Segment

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


def _choose_device_and_compute(settings: AppSettings, force_cpu: bool = False) -> tuple[str, str]:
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
        if compute == "auto":
            compute = "int8_float16"
        return "cuda", compute

    return "cpu", "int8"


def get_whisper_model(model_id: str, settings: AppSettings, force_cpu: bool = False):
    """Load and cache Faster-Whisper model without redundant reloads."""
    global _CACHED_MODEL, _CACHED_KEY
    from faster_whisper import WhisperModel

    repo = _resolve_whisper_repo(model_id)
    device, compute_type = _choose_device_and_compute(settings, force_cpu=force_cpu)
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
        try:
            log.info("Loading Whisper model '%s' (repo=%s, device=%s, compute=%s)", model_id, repo, device, compute_type)
            model = WhisperModel(repo, device=device, compute_type=compute_type, download_root=cache_dir)
            _CACHED_MODEL = model
            _CACHED_KEY = key
            update_model_status("whisper", True, model_id, device, "ready")
            return model, device
        except Exception as exc:
            if device == "cuda":
                log.warning("CUDA Whisper load failed (%s), falling back to CPU int8", exc)
                model = WhisperModel(repo, device="cpu", compute_type="int8", download_root=cache_dir)
                _CACHED_MODEL = model
                _CACHED_KEY = (repo, "cpu", "int8")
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


# ---------------------------------------------------------------------------
# Advanced Audio Preprocessing (Separate Copy for ASR — Never Alters Original!)
# ---------------------------------------------------------------------------
def preprocess_audio_for_transcription(
    audio_wav_path: str | Path,
    apply_denoise: bool = True,
    speech_enhance: bool = False,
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

    # 4. Gentle RMS normalization (-18 dBFS) with transparent peak limiting
    active_mask = np.abs(y_16k) > 0.005
    active_rms = float(np.sqrt(np.mean(y_16k[active_mask] ** 2))) if np.any(active_mask) else float(np.sqrt(np.mean(y_16k**2)))
    if active_rms > 1e-4:
        gain = min(4.0, max(0.35, 0.125 / active_rms))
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

    # 1. Single-character or 2-character runaway loop (e.g., 嘟嘟嘟嘟嘟嘟, 啊啊啊啊啊啊, 哈哈哈哈哈哈)
    if re.search(r"(.)\1{4,}", norm) or re.search(r"(.{2})\1{3,}", norm):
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
):
    """Build tuned Faster-Whisper decoding parameters optimized for accuracy & zero loops."""
    if mode == "fast":
        kwargs: dict[str, Any] = {
            "language": whisper_lang,
            "beam_size": 2,
            "best_of": 2,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.62,
            "compression_ratio_threshold": 2.2,
            "vad_filter": use_vad,
            "word_timestamps": True,
        }
        vad_params = {
            "threshold": 0.34,
            "min_speech_duration_ms": 140,
            "min_silence_duration_ms": 260,
            "speech_pad_ms": 280,
            "max_speech_duration_s": 14,
        }
    elif mode == "high_accuracy":
        kwargs = {
            "language": whisper_lang,
            "beam_size": 5,
            "best_of": 5,
            "temperature": (0.0, 0.2, 0.4),
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.56,
            "log_prob_threshold": -1.25,
            "compression_ratio_threshold": 2.25,
            "vad_filter": use_vad,
            "word_timestamps": True,
        }
        vad_params = {
            "threshold": 0.22,
            "min_speech_duration_ms": 120,
            "min_silence_duration_ms": 190,
            "speech_pad_ms": 340,
            "max_speech_duration_s": 15,
        }
    else:
        # balanced (fast + studio accuracy on GPU/CPU, sensitive to quiet/short speech)
        kwargs = {
            "language": whisper_lang,
            "beam_size": 5,
            "best_of": 5,
            "temperature": (0.0, 0.2),
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.58,
            "compression_ratio_threshold": 2.2,
            "vad_filter": use_vad,
            "word_timestamps": True,
        }
        vad_params = {
            "threshold": 0.28,
            "min_speech_duration_ms": 130,
            "min_silence_duration_ms": 220,
            "speech_pad_ms": 300,
            "max_speech_duration_s": 15,
        }

    if use_vad:
        kwargs["vad_parameters"] = vad_params
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt[-160:]

    # Low-resource SE-Asian scripts (Khmer/Lao/Burmese) naturally have lower Whisper logprobs,
    # higher UTF-8 byte compression ratios, and can fall into vowel-repetition loops (ាាាា...) on turbo.
    if whisper_lang in ("km", "lo", "my"):
        kwargs["log_prob_threshold"] = -2.2
        kwargs["compression_ratio_threshold"] = 2.8
        kwargs["no_speech_threshold"] = 0.72
        kwargs["no_repeat_ngram_size"] = 3

    # Suppress Whisper stutter loops & silence hallucinations cleanly (with graceful fallback on older faster-whisper)
    kwargs["repetition_penalty"] = 1.08
    kwargs["hallucination_silence_threshold"] = 1.2
    try:
        return model.transcribe(audio_slice, **kwargs)
    except TypeError:
        kwargs.pop("repetition_penalty", None)
        kwargs.pop("hallucination_silence_threshold", None)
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

            # Accept Pass 2 refinement only when genuinely clearer and non-hallucinated
            if no_sp < 0.65 and new_conf > seg.confidence + 0.05:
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

    # B. Scan gaps > 1.2s for active speech energy missed by VAD in Pass 1
    total_dur = len(y_16k) / float(sr)
    gaps: list[tuple[float, float, int]] = []
    prev_t = 0.0
    for i, s in enumerate(segments):
        if s.start - prev_t >= 1.25:
            gaps.append((prev_t, s.start, i))
        prev_t = max(prev_t, s.end)
    if total_dur - prev_t >= 1.25:
        gaps.append((prev_t, total_dur, len(segments)))

    recovered_segs: list[Segment] = []
    max_gaps = 12 if mode == "high_accuracy" else 5
    checked_gaps = 0

    for g_start, g_end, neighbor_idx in gaps:
        if checked_gaps >= max_gaps or (cancel_check and cancel_check()):
            break
        clip = y_16k[int(g_start * sr) : int(g_end * sr)]
        if len(clip) < int(sr * 0.45):
            continue
        # Check if gap actually contains speech-band energy (>11dB above noise floor)
        gap_rms = float(np.sqrt(np.mean(clip**2) + 1e-12))
        gap_db = 20.0 * math.log10(gap_rms)
        if gap_db - noise_floor_db < 11.5:
            continue

        checked_gaps += 1
        try:
            gen, _ = _decode_window(model, clip, lang_hint, mode="high_accuracy", use_vad=True, initial_prompt="")
            raws = list(gen)
            found_valid = False
            for r in raws:
                seg_new = _extract_raw_to_segment(r, 0, detected_lang, g_start, y_16k, sr, noise_floor_db, refined_pass2=True)
                if seg_new and seg_new.confidence >= 0.52 and len(_normalize_for_dedupe(seg_new.original_text)) >= 2:
                    recovered_segs.append(seg_new)
                    recovered_count += 1
                    found_valid = True
            if not found_valid and neighbor_idx < len(segments):
                # Do NOT fabricate words — flag for manual review!
                segments[neighbor_idx].missing_speech_warning = True
                _assign_confidence_indicators(segments[neighbor_idx])
        except Exception as exc:
            log.debug("Pass 2 gap check %.1f-%.1fs skipped: %s", g_start, g_end, exc)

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
    """Extract clean story title / character names / glossary terms for Whisper initial_prompt."""
    raw = (story_context or "").strip()
    if not raw:
        return ""
    # Strip hashtags, resolution/codec tags, file extensions & noise
    t = re.sub(r"#\S+", " ", raw)
    t = re.sub(r"\b(?:1080p|720p|480p|2160p|4k|h264|h265|hevc|mp4|mkv|avi|mov|webm)\b", " ", t, flags=re.I)
    t = re.sub(r"[_\-\[\]\(\)|]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t[:140]


def transcribe_audio(
    audio_wav_path: str | Path,
    source_language: str,
    model_id: str,
    settings: AppSettings,
    mode: str = "balanced",  # fast | balanced | high_accuracy
    story_context: str = "",
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[Segment], str, str]:
    """
    Smart Two-Pass Transcription Engine:
      - Preprocesses a separate copy of the audio (normalize, noise suppress, speech enhance)
      - Respects explicit source_language (or auto-detects when 'auto')
      - Uses overlapping speech-boundary chunking on long recordings (>90s)
      - Runs Pass 1 + Pass 2 refinement & missed-speech gap recovery
    Returns: (segments, detected_language_code, device_used)
    """
    eff_mode = mode if mode in ("fast", "balanced", "high_accuracy") else (settings.processing_profile or "balanced")

    if progress_cb:
        progress_cb(4.0, "Preprocessing audio (normalize, denoise, speech clarity)...")

    y_16k, sr, prep_report = preprocess_audio_for_transcription(
        audio_wav_path,
        apply_denoise=(eff_mode != "fast"),
        speech_enhance=False,
    )
    total_dur = len(y_16k) / float(sr) if sr > 0 else 1.0
    noise_floor_db = float(prep_report.get("noise_floor_db", -50.0))

    lang_entry = LANGUAGES.get(source_language, LANGUAGES["auto"])
    whisper_lang = lang_entry["whisper"] if isinstance(lang_entry["whisper"], str) else None

    if progress_cb:
        progress_cb(9.0, f"Loading Whisper ({model_id}, mode={eff_mode})...")

    model, device_used = get_whisper_model(model_id, settings, force_cpu=False)
    chunks = _plan_smart_chunks(y_16k, sr, chunk_sec=55.0, overlap_sec=4.0)

    update_model_status("whisper", True, model_id, device_used, "transcribing")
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
            # Only inject story vocabulary prompt when its script matches the video language
            # (prevents biasing English videos with CJK prompt or vice versa!)
            eff_prompt = ""
            if story_prompt:
                if explicit_lang:
                    if (whisper_lang == "zh" and story_has_cjk) or (whisper_lang == "km" and story_has_khmer) or (whisper_lang not in ("zh", "km") and not story_has_cjk and not story_has_khmer):
                        eff_prompt = story_prompt
                elif c_idx > 0:
                    if (detected_lang == "zh" and story_has_cjk) or (detected_lang == "km" and story_has_khmer) or (detected_lang not in ("zh", "km") and not story_has_cjk and not story_has_khmer):
                        eff_prompt = story_prompt
                elif story_has_cjk or story_has_khmer:
                    eff_prompt = story_prompt
            try:
                seg_gen, info = _decode_window(model, clip, chunk_lang_arg, eff_mode, use_vad=use_vad, initial_prompt=eff_prompt)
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

            for raw in raw_list:
                seg_obj = _extract_raw_to_segment(raw, len(all_segments) + 1, chunk_lang_code, c_start, y_16k, sr, noise_floor_db)
                if seg_obj:
                    all_segments.append(seg_obj)

        segments = _dedupe_overlapping_segments(all_segments)
        segments = _consolidate_broken_fragments(segments, y_16k, sr, noise_floor_db)

        # PASS 2: Intelligent Refinement & Missed-Speech Gap Recovery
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
            )
            segments = _consolidate_broken_fragments(segments, y_16k, sr, noise_floor_db)
            log.info("Pass 2 refinement (%s): %s", eff_mode, p2_stats)
    finally:
        update_model_status("whisper", True, model_id, device_used, "ready")

    if progress_cb:
        progress_cb(96.0, f"Detected {len(segments)} segments ({detected_lang}, mode={eff_mode})")

    # Stage 9: Compare final transcript against original audio (QC: missing speech, duplicates, language mismatch)
    verify_transcript_against_audio(segments, y_16k, sr, noise_floor_db, detected_lang, source_language)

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
