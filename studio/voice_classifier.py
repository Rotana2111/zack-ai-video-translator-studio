"""
Dedicated Pretrained Neural Voice-Characteristic Classifier Module.

Model:
  - `audeering/wav2vec2-large-robust-24-ft-age-gender` (audEERING GmbH, CC-BY-4.0)
  - Pretrained Wav2Vec2-Large-Robust fine-tuned on 70,000+ real multilingual speakers
    across noisy/real-world datasets (MSP-Podcast, Mozilla Common Voice, TIMIT,
    VoxCeleb2, Switchboard).
  - Outputs calibrated `(female, male, child)` softmax probabilities + estimated vocal age
    directly from raw 16 kHz mono audio waveforms.

Strict Architectural Rules:
  - NEVER uses transcript text, subtitles, or sentence meaning.
  - NEVER uses ECAPA-TDNN speaker embeddings alone as a gender classifier.
  - Always gates input through Silero VAD (excluding silence, music & SFX).
  - Aggregates probabilities across multiple clean speech segments (targeting 5-10s+).
  - Outputs exact internal classifications:
      MASCULINE_SOUNDING | FEMININE_SOUNDING | UNKNOWN
  - Never forces a classification when probabilities are close or speech is insufficient.
  - Flags conflicting individual segments without reclassifying a stable speaker.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn as nn

from studio.config import STUDIO_DATA_DIR
from studio.hardware import update_model_status
from studio.logging_utils import get_logger
from studio.model_manager import model_manager
from studio.voice_analyzer import (
    analyze_speech_acoustics,
    classify_voice_characteristics,
    denoise_speech_gentle,
    extract_vad_speech_audio,
)

log = get_logger("voice_classifier")

VOICE_CLASSIFIER_HF_REPO = "audeering/wav2vec2-large-robust-24-ft-age-gender"
VOICE_CLASSIFIER_MODEL_DIR = STUDIO_DATA_DIR / "models" / "wav2vec2_age_gender"
VOICE_CLASSIFIER_VERSION = "wav2vec2-large-robust-age-gender-v1"

# Internal canonical classification labels
LABEL_MASCULINE = "MASCULINE_SOUNDING"
LABEL_FEMININE = "FEMININE_SOUNDING"
LABEL_UNKNOWN = "UNKNOWN"

_MODEL_LOCK = threading.Lock()
_PROCESSOR: Any = None
_MODEL: Any = None
_DEVICE: str = "cpu"
_LOAD_FAILED: bool = False

# Calibrated decision thresholds (validated across Khmer, English, Chinese, noisy, BGM,
# high-pitched male, deep female, and real TV multi-speaker clips):
MIN_USABLE_SPEECH_SEC = 1.0          # Below 1.0s clean VAD speech -> UNKNOWN (never guess!)
MIN_DECISION_PROB = 0.62             # Winning class probability must be >= 0.62
MIN_PROB_MARGIN = 0.25               # |P(M) - P(F)| must be >= 0.25 (never force close calls!)
CHILD_ABSTAIN_PROB = 0.55            # Strong child voice -> UNKNOWN (never force adult M/F!)
SEGMENT_CONFLICT_PROB = 0.82         # Flag single segment if it contradicts speaker with >= 82%


def label_to_gender_code(label: str) -> str:
    """Map canonical classification label to internal SpeakerProfile.gender code."""
    u = (label or "").upper()
    if u == LABEL_MASCULINE:
        return "male"
    if u == LABEL_FEMININE:
        return "female"
    return "uncertain"


def gender_code_to_label(gender: str) -> str:
    g = (gender or "").lower()
    if g == "male":
        return LABEL_MASCULINE
    if g == "female":
        return LABEL_FEMININE
    return LABEL_UNKNOWN


def label_to_display_name(label: str) -> str:
    u = (label or "").upper()
    if u == LABEL_MASCULINE:
        return "Masculine-sounding"
    if u == LABEL_FEMININE:
        return "Feminine-sounding"
    return "Unknown"


# ---------------------------------------------------------------------------
# Pretrained audEERING Wav2Vec2 Age+Gender Model (transformers 5.x compatible)
# ---------------------------------------------------------------------------
class _ModelHead(nn.Module):
    def __init__(self, config, num_labels: int):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.out_proj(x)


def _build_age_gender_model_class():
    from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

    class AudEeringAgeGenderModel(Wav2Vec2PreTrainedModel):
        """Official audEERING Wav2Vec2-Large-Robust age & gender classifier (transformers 5.x compatible)."""

        def __init__(self, config):
            super().__init__(config)
            self.config = config
            self.wav2vec2 = Wav2Vec2Model(config)
            self.age = _ModelHead(config, 1)
            self.gender = _ModelHead(config, 3)  # Softmax order: [0=female, 1=male, 2=child]
            self.post_init()

        def forward(self, input_values: torch.Tensor):
            outputs = self.wav2vec2(input_values)
            hidden = torch.mean(outputs[0], dim=1)
            age_out = self.age(hidden)
            gender_probs = torch.softmax(self.gender(hidden), dim=1)
            return age_out, gender_probs

    return AudEeringAgeGenderModel


def get_voice_classifier_model() -> tuple[Any | None, Any | None, str]:
    """
    Lazy singleton loader for `audeering/wav2vec2-large-robust-24-ft-age-gender`.
    Loads 100% offline from `studio_data/models/wav2vec2_age_gender` once cached.
    """
    global _PROCESSOR, _MODEL, _DEVICE, _LOAD_FAILED
    if _MODEL is not None and _PROCESSOR is not None:
        return _PROCESSOR, _MODEL, _DEVICE
    if _LOAD_FAILED:
        return None, None, "cpu"

    with _MODEL_LOCK:
        if _MODEL is not None and _PROCESSOR is not None:
            return _PROCESSOR, _MODEL, _DEVICE
        if _LOAD_FAILED:
            return None, None, "cpu"
        try:
            from transformers import Wav2Vec2Processor

            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            if dev.startswith("cuda"):
                model_manager.prepare_vram_for("wav2vec2", keep_keys=("ecapa",))
            has_local = (VOICE_CLASSIFIER_MODEL_DIR / "config.json").exists() and (
                (VOICE_CLASSIFIER_MODEL_DIR / "model.safetensors").exists()
                or (VOICE_CLASSIFIER_MODEL_DIR / "pytorch_model.bin").exists()
            )
            src = str(VOICE_CLASSIFIER_MODEL_DIR) if has_local else VOICE_CLASSIFIER_HF_REPO
            t0 = time.time()
            proc = Wav2Vec2Processor.from_pretrained(src, local_files_only=has_local)
            model_cls = _build_age_gender_model_class()
            mdl = model_cls.from_pretrained(src, local_files_only=has_local).to(dev).eval()

            if not has_local:
                try:
                    VOICE_CLASSIFIER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
                    proc.save_pretrained(str(VOICE_CLASSIFIER_MODEL_DIR))
                    mdl.save_pretrained(str(VOICE_CLASSIFIER_MODEL_DIR))
                except Exception as save_exc:
                    log.debug("Could not persist local copy of Wav2Vec2 age-gender model: %s", save_exc)

            _PROCESSOR = proc
            _MODEL = mdl
            _DEVICE = dev
            load_s = time.time() - t0
            model_manager.mark_loaded("wav2vec2", load_s)
            update_model_status("wav2vec2", True, "Wav2Vec2-AgeGender", dev, "ready")
            log.info(
                "Loaded neural voice-characteristic classifier %s on %s in %.2fs (offline=%s)",
                VOICE_CLASSIFIER_HF_REPO,
                dev,
                load_s,
                has_local,
            )
            return _PROCESSOR, _MODEL, _DEVICE
        except Exception as exc:
            log.warning("Pretrained Wav2Vec2 voice classifier unavailable (%s); acoustic fallback active.", exc)
            _LOAD_FAILED = True
            return None, None, "cpu"


def unload_voice_classifier() -> None:
    """Release Wav2Vec2 Age/Gender classifier from GPU VRAM."""
    global _PROCESSOR, _MODEL
    with _MODEL_LOCK:
        if _MODEL is not None or _PROCESSOR is not None:
            _MODEL = None
            _PROCESSOR = None
            update_model_status("wav2vec2", False, None, None, "idle")


model_manager.register_unloader("wav2vec2", unload_voice_classifier)


def predict_neural_clip(y_16k: np.ndarray, sr: int = 16000) -> dict[str, Any] | None:
    """
    Run `audeering/wav2vec2-large-robust-24-ft-age-gender` on one 16 kHz mono speech clip.
    Returns calibrated {masculine_prob, feminine_prob, child_prob, estimated_age, model_name, device}.
    """
    if len(y_16k) < int(sr * 0.25):
        return None
    proc, mdl, dev = get_voice_classifier_model()
    if proc is None or mdl is None:
        return None
    try:
        if sr != 16000:
            y_in = soxr.resample(y_16k, sr, 16000, quality="LQ").astype(np.float32)
        else:
            y_in = y_16k.astype(np.float32)

        # Normalize peak gently so quiet recordings (-24 dB) match training distribution without clipping
        peak = float(np.max(np.abs(y_in)))
        if peak < 1e-4:
            return None
        y_in = (y_in / max(peak, 1e-5)) * 0.85

        # Cap single forward window at 12s to keep VRAM low & inference sub-50ms
        if len(y_in) > 16000 * 12:
            y_in = y_in[: 16000 * 12]

        inp = proc(y_in, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            age_t, gender_t = mdl(inp)
        probs = gender_t[0].detach().cpu().numpy()
        # audEERING canonical softmax indices: 0 = female, 1 = male, 2 = child
        p_fem = float(probs[0])
        p_masc = float(probs[1])
        p_child = float(probs[2])
        age_years = round(max(3.0, min(95.0, float(age_t[0, 0].item() * 100.0))), 1)
        return {
            "masculine_prob": round(p_masc, 4),
            "feminine_prob": round(p_fem, 4),
            "child_prob": round(p_child, 4),
            "estimated_age": age_years,
            "model_name": VOICE_CLASSIFIER_HF_REPO,
            "model_version": VOICE_CLASSIFIER_VERSION,
            "device": dev,
        }
    except Exception as exc:
        log.warning("Wav2Vec2 voice classifier inference error: %s", exc)
        return None


def _decide_from_probabilities(
    p_masc: float,
    p_fem: float,
    p_child: float,
    usable_speech_sec: float,
    min_speech_sec: float = MIN_USABLE_SPEECH_SEC,
) -> tuple[str, float, str, str]:
    """
    Convert calibrated (masculine_prob, feminine_prob, child_prob) + usable speech duration
    into (final_classification, confidence_0_to_1, confidence_level, reason).
    """
    if usable_speech_sec < min_speech_sec:
        return (
            LABEL_UNKNOWN,
            round(max(0.30, min(0.50, max(p_masc, p_fem) * 0.55)), 2),
            "low",
            f"Insufficient clean speech ({usable_speech_sec:.2f}s < {min_speech_sec:.1f}s minimum) — manual selection required.",
        )

    if p_child >= CHILD_ABSTAIN_PROB and p_child > max(p_masc, p_fem):
        return (
            LABEL_UNKNOWN,
            round(max(0.35, min(0.55, 1.0 - p_child * 0.5)), 2),
            "low",
            f"Child-like vocal characteristics detected (child_prob={p_child:.2f}) — confirm voice manually.",
        )

    margin = abs(p_masc - p_fem)
    top_p = max(p_masc, p_fem)

    if top_p < MIN_DECISION_PROB or margin < MIN_PROB_MARGIN:
        return (
            LABEL_UNKNOWN,
            round(max(0.35, min(0.58, top_p)), 2),
            "low",
            f"Close/ambiguous probabilities (P(M)={p_masc:.2f}, P(F)={p_fem:.2f}, P(C)={p_child:.2f}) — manual selection required.",
        )

    label = LABEL_MASCULINE if p_masc > p_fem else LABEL_FEMININE
    # Confidence reflects actual calibrated probability (bounded cleanly to 0.62..0.99)
    conf = round(max(0.62, min(0.99, top_p)), 2)
    level = "high" if (conf >= 0.80 and margin >= 0.45) else "medium"
    reason = (
        f"Neural Wav2Vec2 + acoustic aggregation over {usable_speech_sec:.1f}s clean speech "
        f"(P(M)={p_masc:.2f}, P(F)={p_fem:.2f}, P(C)={p_child:.2f})."
    )
    return label, conf, level, reason


# ---------------------------------------------------------------------------
# Multi-Segment Speaker-Level Classification (Targeting 5-10s+ Clean Speech)
# ---------------------------------------------------------------------------
def classify_speaker_audio_segments(
    y_16k: np.ndarray,
    sr: int,
    segments: list[Any],
    max_segments: int = 16,
    target_speech_sec: float = 12.0,
) -> dict[str, Any]:
    """
    Speaker-level multi-segment classification pipeline:
      1. Selects clean, non-overlapping speech segments first (targeting 5-10s+ usable speech).
      2. Gates every segment through Silero VAD (excluding silence & background music).
      3. Runs pretrained `audeering/wav2vec2-large-robust-24-ft-age-gender` on EVERY clean segment
         AND on a pooled multi-segment clean waveform (up to 12s).
      4. Aggregates duration- & SNR-weighted probabilities across segments to produce ONE
         stable speaker-level classification (MASCULINE_SOUNDING | FEMININE_SOUNDING | UNKNOWN).
      5. Detects individual conflicting segments and flags them for review WITHOUT changing
         the speaker's stable classification!
    """
    t0 = time.perf_counter()
    if sr != 16000 and len(y_16k) > 0:
        y_16k = soxr.resample(y_16k, sr, 16000, quality="LQ").astype(np.float32)
        sr = 16000

    # Sort segments: non-overlapping first, longer clean segments first (up to target speech budget)
    ordered = sorted(
        segments,
        key=lambda s: (
            1 if getattr(s, "overlap_detected", False) else 0,
            -(float(getattr(s, "end", 0.0)) - float(getattr(s, "start", 0.0))),
        ),
    )

    seg_records: list[dict[str, Any]] = []
    clean_clips: list[np.ndarray] = []
    ac_stats_list: list[dict[str, Any]] = []
    usable_speech_sec = 0.0
    model_used = VOICE_CLASSIFIER_HF_REPO
    model_ver = VOICE_CLASSIFIER_VERSION
    dev_used = "cpu"

    for seg in ordered:
        if len(seg_records) >= max_segments and usable_speech_sec >= target_speech_sec:
            break
        s_t = float(getattr(seg, "start", 0.0))
        e_t = float(getattr(seg, "end", 0.0))
        seg_id = int(getattr(seg, "id", len(seg_records) + 1))
        s_i = max(0, int(s_t * sr))
        e_i = min(len(y_16k), int(e_t * sr))
        raw = y_16k[s_i:e_i]
        if len(raw) < int(sr * 0.25):
            continue

        _, st, speech_clip = analyze_speech_acoustics(raw, sr, use_vad=True, apply_denoise_if_noisy=True)
        if not st.get("is_speech") or speech_clip is None or len(speech_clip) < int(sr * 0.25):
            continue

        vad_dur = float(st.get("vad_speech_sec", len(speech_clip) / float(sr)))
        snr_db = float(st.get("snr_db", 10.0))
        pred = predict_neural_clip(speech_clip, sr)

        ac_stats_list.append(st)
        clean_clips.append(speech_clip)
        usable_speech_sec += vad_dur

        if pred is not None:
            model_used = pred["model_name"]
            model_ver = pred["model_version"]
            dev_used = pred["device"]
            # Weight longer & cleaner segments higher in speaker-level probability aggregation
            w = min(6.0, max(0.3, vad_dur)) * (1.2 if snr_db >= 12.0 else 0.85)
            seg_records.append({
                "segment_id": seg_id,
                "start": round(s_t, 2),
                "end": round(e_t, 2),
                "usable_speech_sec": round(vad_dur, 2),
                "snr_db": round(snr_db, 1),
                "masculine_prob": pred["masculine_prob"],
                "feminine_prob": pred["feminine_prob"],
                "child_prob": pred["child_prob"],
                "estimated_age": pred["estimated_age"],
                "weight": w,
            })

    # Also run a pooled long-window pass (up to 12s concatenated clean speech) for cross-segment context!
    pooled_pred = None
    if clean_clips:
        pooled_wav = np.concatenate(clean_clips)[: sr * 12].astype(np.float32)
        if len(pooled_wav) >= int(sr * 0.5):
            pooled_pred = predict_neural_clip(pooled_wav, sr)

    # Aggregate probabilities across all analyzed segments + pooled long window
    if seg_records:
        total_w = sum(r["weight"] for r in seg_records)
        seg_pm = sum(r["masculine_prob"] * r["weight"] for r in seg_records) / max(total_w, 1e-6)
        seg_pf = sum(r["feminine_prob"] * r["weight"] for r in seg_records) / max(total_w, 1e-6)
        seg_pc = sum(r["child_prob"] * r["weight"] for r in seg_records) / max(total_w, 1e-6)
        est_age = float(np.median([r["estimated_age"] for r in seg_records]))

        if pooled_pred is not None:
            # Fuse 65% multi-segment weighted mean + 35% pooled long-window probability
            p_masc = 0.65 * seg_pm + 0.35 * pooled_pred["masculine_prob"]
            p_fem = 0.65 * seg_pf + 0.35 * pooled_pred["feminine_prob"]
            p_child = 0.65 * seg_pc + 0.35 * pooled_pred["child_prob"]
            est_age = 0.65 * est_age + 0.35 * pooled_pred["estimated_age"]
        else:
            p_masc, p_fem, p_child = seg_pm, seg_pf, seg_pc

        # Normalize softly so p_masc + p_fem + p_child == 1.0
        s_tot = max(1e-6, p_masc + p_fem + p_child)
        p_masc, p_fem, p_child = p_masc / s_tot, p_fem / s_tot, p_child / s_tot

        final_cls, conf, lvl, reason = _decide_from_probabilities(p_masc, p_fem, p_child, usable_speech_sec)
    elif pooled_pred is not None:
        p_masc = pooled_pred["masculine_prob"]
        p_fem = pooled_pred["feminine_prob"]
        p_child = pooled_pred["child_prob"]
        est_age = pooled_pred["estimated_age"]
        model_used = pooled_pred["model_name"]
        model_ver = pooled_pred["model_version"]
        dev_used = pooled_pred["device"]
        final_cls, conf, lvl, reason = _decide_from_probabilities(p_masc, p_fem, p_child, usable_speech_sec)
    else:
        # Honest fallback ONLY when Wav2Vec2 is unavailable or no valid speech was detected
        model_used = "acoustic_multi_feature_fallback"
        model_ver = "acoustic-v2-fallback"
        dev_used = "cpu"
        est_age = 30.0
        if ac_stats_list:
            fb = classify_voice_characteristics(
                [s["f0_med"] for s in ac_stats_list if s["f0_med"] > 0],
                [s["centroid"] for s in ac_stats_list if s["centroid"] > 0],
                total_duration=usable_speech_sec,
                vtl_ratios=[s["vtl_ratio"] for s in ac_stats_list if s["vtl_ratio"] > 0],
                lpc_f3_values=[s["formant_f3"] for s in ac_stats_list if s["formant_f3"] > 0],
                f0_p25_values=[s["f0_p25"] for s in ac_stats_list if s["f0_p25"] > 0],
                low_hi_f0_values=[s["low_hi_f0"] for s in ac_stats_list if s["low_hi_f0"] >= 0],
                formant_f1_values=[s["formant_f1"] for s in ac_stats_list if s["formant_f1"] > 0],
                formant_f2_values=[s["formant_f2"] for s in ac_stats_list if s["formant_f2"] > 0],
                vtl_cm_values=[s["vtl_cm"] for s in ac_stats_list if s["vtl_cm"] > 0],
                hnr_values=[s["hnr_db"] for s in ac_stats_list],
                h1_h2_values=[s["h1_h2_db"] for s in ac_stats_list if s["f0_med"] > 0],
            )
            final_cls = gender_code_to_label(fb["gender"])
            conf = fb["confidence"]
            lvl = fb["confidence_level"]
            reason = fb["reason"]
            p_masc = conf if final_cls == LABEL_MASCULINE else (1.0 - conf if final_cls == LABEL_FEMININE else 0.5)
            p_fem = conf if final_cls == LABEL_FEMININE else (1.0 - conf if final_cls == LABEL_MASCULINE else 0.5)
            p_child = 0.0
        else:
            final_cls, conf, lvl = LABEL_UNKNOWN, 0.40, "low"
            p_masc, p_fem, p_child = 0.0, 0.0, 0.0
            reason = "No clean human speech segments detected (silence / music / noise)."

    # Detect conflicting individual segments WITHOUT changing the speaker's stable classification!
    conflicting_segment_ids: list[int] = []
    if final_cls in (LABEL_MASCULINE, LABEL_FEMININE):
        for r in seg_records:
            if final_cls == LABEL_MASCULINE and r["feminine_prob"] >= SEGMENT_CONFLICT_PROB and r["usable_speech_sec"] >= 0.8:
                conflicting_segment_ids.append(r["segment_id"])
                r["conflict_with_speaker"] = True
            elif final_cls == LABEL_FEMININE and r["masculine_prob"] >= SEGMENT_CONFLICT_PROB and r["usable_speech_sec"] >= 0.8:
                conflicting_segment_ids.append(r["segment_id"])
                r["conflict_with_speaker"] = True
            else:
                r["conflict_with_speaker"] = False

    # Summarize acoustic features across clean segments
    def _med(key: str, default: float = 0.0, positive_only: bool = True) -> float:
        vals = [float(s.get(key, 0.0)) for s in ac_stats_list if (not positive_only or float(s.get(key, 0.0)) > 0.0)]
        return round(float(np.median(vals)), 2) if vals else default

    f0_p10 = _med("f0_p10")
    f0_p25 = _med("f0_p25")
    f0_p50 = _med("f0_med")
    f0_p75 = _med("f0_p75")
    f0_p90 = _med("f0_p90")
    f0_iqr = _med("f0_iqr")
    f1_hz = _med("formant_f1")
    f2_hz = _med("formant_f2")
    f3_hz = _med("formant_f3")
    vtl_cm = _med("vtl_cm")
    hnr_db = _med("hnr_db", positive_only=False)
    h1_h2_db = _med("h1_h2_db", positive_only=False)
    cent_hz = _med("centroid", default=1500.0)
    snr_db = _med("snr_db", positive_only=False)
    lh_vals = [float(s.get("low_hi_f0", -1.0)) for s in ac_stats_list if float(s.get("low_hi_f0", -1.0)) >= 0.0]
    low_hi_f0 = round(float(np.median(lh_vals)), 4) if lh_vals else 0.0

    # Derive age-like vocal profile from neural estimated age + acoustics
    if p_child >= 0.45 or est_age < 17.0:
        age_profile = "child_like"
    elif est_age < 28.0:
        age_profile = "youthful"
    elif est_age >= 50.0:
        age_profile = "mature"
    else:
        age_profile = "adult"

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
    return {
        "final_classification": final_cls,
        "gender": label_to_gender_code(final_cls),
        "voice_profile": label_to_display_name(final_cls),
        "masculine_prob": round(float(p_masc), 4),
        "feminine_prob": round(float(p_fem), 4),
        "child_prob": round(float(p_child), 4),
        "confidence": conf,
        "confidence_pct": int(round(conf * 100)),
        "confidence_level": lvl,
        "estimated_age": round(float(est_age), 1),
        "vocal_age_profile": age_profile,
        "usable_speech_sec": round(usable_speech_sec, 2),
        "analyzed_segment_count": len(seg_records),
        "conflicting_segment_ids": conflicting_segment_ids,
        "segment_predictions": [{k: v for k, v in r.items() if k != "weight"} for r in seg_records],
        "model_name": model_used,
        "model_version": model_ver,
        "device": dev_used,
        "processing_time_ms": elapsed_ms,
        "reason": reason,
        "pitch_distribution": {
            "p10_hz": f0_p10,
            "p25_hz": f0_p25,
            "median_hz": f0_p50,
            "p75_hz": f0_p75,
            "p90_hz": f0_p90,
            "iqr_hz": f0_iqr,
        },
        "acoustic_features": {
            "f0_median_hz": f0_p50,
            "f0_p25_hz": f0_p25,
            "formant_f1_hz": f1_hz,
            "formant_f2_hz": f2_hz,
            "formant_f3_hz": f3_hz,
            "vtl_cm": vtl_cm,
            "low_hi_f0_ratio": low_hi_f0,
            "hnr_db": hnr_db,
            "h1_h2_db": h1_h2_db,
            "spectral_centroid_hz": cent_hz,
            "snr_db": snr_db,
        },
    }


# ---------------------------------------------------------------------------
# Diagnostic Single-File Analyzer (For Uploaded Audio Testing Interface)
# ---------------------------------------------------------------------------
def diagnose_audio_file(
    audio_path: str | Path,
    expected_label: str = "",
) -> dict[str, Any]:
    """
    Full diagnostic inspection of an uploaded audio file:
      - Waveform envelope peaks (220 bins)
      - Silero VAD detected speech segments with per-segment neural probabilities
      - Pitch distribution (percentiles + histogram)
      - Full acoustic feature summary (F0, F1/F2/F3, VTL, HNR, H1-H2, SNR, centroid)
      - Masculine / Feminine / Child probabilities & Final Classification
      - Model name, version, device & processing time (ms)
      - Optional comparison against manually verified label
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    t0 = time.perf_counter()
    y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    orig_sr = int(sr)
    total_dur = round(len(y) / float(sr), 2) if sr > 0 else 0.0
    if sr != 16000 and len(y) > 0:
        y_16k = soxr.resample(y, sr, 16000, quality="LQ").astype(np.float32)
    else:
        y_16k = y.astype(np.float32)

    # 1. Waveform peaks for UI visualization (220 bins)
    n_bins = 220
    if len(y_16k) >= n_bins:
        trimmed = y_16k[: (len(y_16k) // n_bins) * n_bins].reshape(n_bins, -1)
        peaks = np.max(np.abs(trimmed), axis=1)
        p_max = float(np.max(peaks)) or 1.0
        waveform_peaks = [round(float(v / p_max), 3) for v in peaks]
    else:
        waveform_peaks = [0.0] * n_bins

    # 2. Detect Silero VAD speech segments on normalized waveform
    peak = float(np.max(np.abs(y_16k))) or 1.0
    y_norm = (y_16k / peak) * 0.85
    vad_spans = []
    try:
        raw_spans = get_speech_timestamps(
            y_norm,
            VadOptions(threshold=0.30, min_speech_duration_ms=150, min_silence_duration_ms=250, speech_pad_ms=60),
        )
        for idx, sp in enumerate(raw_spans or [], start=1):
            st_s = round(int(sp["start"]) / 16000.0, 2)
            en_s = round(int(sp["end"]) / 16000.0, 2)
            if en_s - st_s >= 0.25:
                vad_spans.append({"id": idx, "start": st_s, "end": en_s})
    except Exception:
        pass

    # Merge tiny spans or split very long single span (> 10s) into ~6s windows for segment-level inspection
    eval_segments: list[Any] = []
    class _SegStub:
        def __init__(self, sid, s, e):
            self.id = sid
            self.start = s
            self.end = e
            self.overlap_detected = False

    if not vad_spans and total_dur >= 0.3:
        vad_spans = [{"id": 1, "start": 0.0, "end": total_dur}]

    for sp in vad_spans:
        s_t, e_t = sp["start"], sp["end"]
        if e_t - s_t <= 8.0:
            eval_segments.append(_SegStub(len(eval_segments) + 1, s_t, e_t))
        else:
            cur = s_t
            while cur < e_t - 0.5:
                nxt = min(e_t, cur + 6.0)
                eval_segments.append(_SegStub(len(eval_segments) + 1, round(cur, 2), round(nxt, 2)))
                cur = nxt

    res = classify_speaker_audio_segments(y_16k, 16000, eval_segments, max_segments=16, target_speech_sec=15.0)

    # 3. Compute pitch histogram across clean speech for diagnostic chart
    pitch_hist: list[dict[str, Any]] = []
    try:
        speech_y, _, _, _ = extract_vad_speech_audio(y_16k, 16000)
        if len(speech_y) >= 2048:
            f0_tr = librosa.yin(speech_y[: 16000 * 15], fmin=65, fmax=380, sr=16000, frame_length=2048, hop_length=256)
            valid_f0 = f0_tr[(f0_tr >= 68) & (f0_tr <= 375)]
            if len(valid_f0) >= 3:
                edges = [65, 100, 130, 160, 190, 220, 260, 310, 380]
                counts, _ = np.histogram(valid_f0, bins=edges)
                tot = max(1, int(np.sum(counts)))
                for b0, b1, c in zip(edges[:-1], edges[1:], counts):
                    pitch_hist.append({"range_hz": f"{b0}-{b1}", "count": int(c), "pct": round(float(c) * 100.0 / tot, 1)})
    except Exception:
        pass

    res["original_duration_sec"] = total_dur
    res["original_sample_rate_hz"] = orig_sr
    res["waveform_peaks"] = waveform_peaks
    res["detected_speech_segments"] = res["segment_predictions"]
    res["pitch_histogram"] = pitch_hist
    res["processing_time_ms"] = int(round((time.perf_counter() - t0) * 1000.0))

    # Optional manual ground-truth verification
    exp_norm = (expected_label or "").strip().upper()
    if exp_norm in ("MALE", "M", "MASCULINE"):
        exp_norm = LABEL_MASCULINE
    elif exp_norm in ("FEMALE", "F", "FEMININE"):
        exp_norm = LABEL_FEMININE
    elif exp_norm in ("UNCERTAIN", "UNKNOWN"):
        exp_norm = LABEL_UNKNOWN

    if exp_norm in (LABEL_MASCULINE, LABEL_FEMININE, LABEL_UNKNOWN):
        res["expected_label"] = exp_norm
        res["verification_match"] = bool(res["final_classification"] == exp_norm)
    else:
        res["expected_label"] = ""
        res["verification_match"] = None

    return res


# ---------------------------------------------------------------------------
# Separate Isolated Voice Classification Cache (<project_dir>/cache/voice_classification_cache.json)
# ---------------------------------------------------------------------------
def save_voice_classification_cache(
    project_dir: str | Path | None,
    project_id: str,
    video_fingerprint: str,
    audio_fingerprint: str,
    speaker_classifications: dict[str, dict[str, Any]],
) -> None:
    """Persist voice classification strictly isolated from embeddings, transcription, and TTS."""
    if not project_dir:
        return
    try:
        cpath = Path(project_dir) / "cache" / "voice_classification_cache.json"
        cpath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": VOICE_CLASSIFIER_VERSION,
            "project_id": project_id,
            "video_fingerprint": video_fingerprint,
            "audio_fingerprint": audio_fingerprint,
            "model_name": VOICE_CLASSIFIER_HF_REPO,
            "speakers": speaker_classifications,
        }
        cpath.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        log.debug("Failed saving voice_classification_cache.json: %s", exc)


def invalidate_voice_classification_cache(project_dir: str | Path | None) -> bool:
    """Invalidate ONLY voice classification cache so Force Re-Analyze recomputes cleanly from original audio."""
    if not project_dir:
        return False
    cpath = Path(project_dir) / "cache" / "voice_classification_cache.json"
    if cpath.exists():
        cpath.unlink(missing_ok=True)
        return True
    return False
