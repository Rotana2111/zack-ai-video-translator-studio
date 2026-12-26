"""
Advanced Speech vs Non-Speech Audio Event Classification Engine.

Combines:
  1. Silero VAD ONNX (`faster_whisper.vad`, MIT License) — millisecond speech onset/offset detection.
  2. MIT Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`, BSD-3-Clause,
     527 AudioSet classes) — pretrained neural discrimination of Speech, Music, Singing,
     Sound Effects, Environmental Noise, and Silence.

Classifies any audio segment/timeline region into 7 canonical categories:
  - HUMAN_SPEECH
  - BACKGROUND_MUSIC
  - SOUND_EFFECT
  - ENVIRONMENTAL_NOISE
  - SILENCE
  - OVERLAPPING_SPEECH
  - UNCERTAIN

Prevents background music, instrumental intros, sound effects, noise, and singing (unless
explicitly enabled) from ever generating hallucinated Whisper subtitles while preserving
100% of original BGM & SFX for the final video mix.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch

from studio.config import STUDIO_DATA_DIR
from studio.hardware import update_model_status
from studio.logging_utils import get_logger
from studio.model_manager import model_manager

log = get_logger("audio_events")

AST_HF_REPO = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_LOCAL_DIR = STUDIO_DATA_DIR / "models" / "ast_audioset"
AUDIO_EVENT_SCHEMA_VERSION = "ast_silero_v1"

# Canonical 7-class audio event labels
EVT_HUMAN_SPEECH = "HUMAN_SPEECH"
EVT_BACKGROUND_MUSIC = "BACKGROUND_MUSIC"
EVT_SOUND_EFFECT = "SOUND_EFFECT"
EVT_ENVIRONMENTAL_NOISE = "ENVIRONMENTAL_NOISE"
EVT_SILENCE = "SILENCE"
EVT_OVERLAPPING_SPEECH = "OVERLAPPING_SPEECH"
EVT_UNCERTAIN = "UNCERTAIN"

_AST_LOCK = threading.Lock()
_AST_FE: Any = None
_AST_MODEL: Any = None
_AST_DEVICE: str = "cpu"
_AST_LOAD_FAILED: bool = False
_AST_IDX_GROUPS: dict[str, list[int]] = {}

# Curated AudioSet label keywords for each acoustic ontology bucket
_SPEECH_LABELS = {
    "speech", "male speech, man speaking", "female speech, woman speaking",
    "child speech, kid speaking", "conversation", "narration, monologue",
    "babbling", "whispering", "shout", "yell", "screaming",
}
_OVERLAP_LABELS = {"conversation", "chatter", "hubbub, speech noise, speech babble"}
_SINGING_LABELS = {
    "singing", "choir", "chant", "rapping", "humming", "vocal music",
    "child singing", "female singing", "male singing", "a capella", "opera", "yodeling",
}
_MUSIC_LABELS = {
    "music", "musical instrument", "background music", "theme music", "soundtrack music",
    "jingle (music)", "orchestra", "piano", "guitar", "acoustic guitar", "electric guitar",
    "drum", "drum kit", "violin, fiddle", "cello", "flute", "trumpet", "saxophone",
    "synthesizer", "pop music", "rock music", "hip hop music", "classical music",
    "electronic music", "jazz", "traditional music", "folk music", "lullaby",
    "wedding music", "happy music", "sad music", "exciting music", "scary music",
    "brass instrument", "bowed string instrument", "plucked string instrument",
    "keyboard (musical)", "percussion", "bell", "chime", "gong",
}
_SFX_LABELS = {
    "sound effect", "applause", "laughter", "chuckle, chortle", "giggle", "cheering",
    "clapping", "explosion", "gunshot, gunfire", "fireworks", "door", "knock", "slam",
    "telephone", "telephone bell ringing", "ringtone", "alarm", "siren", "horn",
    "vehicle", "car", "engine", "motorcycle", "train", "aircraft", "helicopter",
    "camera", "single-lens reflex camera", "shutter", "chink, clink", "glass", "shatter",
    "biting", "chewing, mastication", "crunch", "squish", "crack", "scrape", "scratch",
    "footsteps", "water", "splash, splatter", "drip", "pouring", "dog", "bark", "cat",
    "bird", "animal", "domestic animals, pets", "sine wave", "dial tone", "busy signal",
    "chirp tone", "beep, bleep", "click", "tick", "whoosh, swoosh, swish", "thump, thud",
    "cough", "sneeze", "throat clearing", "sigh", "gasp", "snort", "crying, sobbing",
}
_NOISE_LABELS = {
    "noise", "white noise", "pink noise", "static", "hum", "buzz", "hiss",
    "wind", "wind noise (microphone)", "rain", "thunder", "crowd", "traffic noise, roadway noise",
    "air conditioning", "mechanical fan", "vacuum cleaner", "power tool", "mains hum",
    "radio", "television", "environmental noise", "outside, urban or manmade", "outside, rural or natural",
}


def _build_index_groups(id2label: dict[int, str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {
        "speech": [],
        "overlap": [],
        "singing": [],
        "music": [],
        "sfx": [],
        "noise": [],
        "silence": [],
    }
    for idx_k, raw_lbl in id2label.items():
        idx = int(idx_k)
        lbl = str(raw_lbl).strip().lower()
        if lbl in _SPEECH_LABELS:
            groups["speech"].append(idx)
        if lbl in _OVERLAP_LABELS:
            groups["overlap"].append(idx)
        if lbl in _SINGING_LABELS or "singing" in lbl:
            groups["singing"].append(idx)
        if lbl in _MUSIC_LABELS or "music" in lbl:
            groups["music"].append(idx)
        if lbl in _SFX_LABELS:
            groups["sfx"].append(idx)
        if lbl in _NOISE_LABELS or "noise" in lbl:
            groups["noise"].append(idx)
        if lbl == "silence":
            groups["silence"].append(idx)
    return groups


def get_ast_model() -> tuple[Any | None, Any | None, str]:
    """
    Lazy singleton loader for MIT AST AudioSet 527-class classifier.
    Loads 100% offline from `studio_data/models/ast_audioset` once cached.
    """
    global _AST_FE, _AST_MODEL, _AST_DEVICE, _AST_LOAD_FAILED, _AST_IDX_GROUPS
    if _AST_MODEL is not None and _AST_FE is not None:
        return _AST_FE, _AST_MODEL, _AST_DEVICE
    if _AST_LOAD_FAILED:
        return None, None, "cpu"

    with _AST_LOCK:
        if _AST_MODEL is not None and _AST_FE is not None:
            return _AST_FE, _AST_MODEL, _AST_DEVICE
        if _AST_LOAD_FAILED:
            return None, None, "cpu"
        try:
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            if dev.startswith("cuda"):
                model_manager.prepare_vram_for("ast", keep_keys=("whisper",))
            has_local = (AST_LOCAL_DIR / "config.json").exists() and (
                (AST_LOCAL_DIR / "model.safetensors").exists()
                or (AST_LOCAL_DIR / "pytorch_model.bin").exists()
            )
            src = str(AST_LOCAL_DIR) if has_local else AST_HF_REPO
            t0 = time.time()
            fe = AutoFeatureExtractor.from_pretrained(src, local_files_only=has_local)
            mdl = AutoModelForAudioClassification.from_pretrained(src, local_files_only=has_local).to(dev).eval()
            if not has_local:
                try:
                    AST_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
                    fe.save_pretrained(str(AST_LOCAL_DIR))
                    mdl.save_pretrained(str(AST_LOCAL_DIR))
                except Exception as exc_s:
                    log.debug("Could not persist AST model locally: %s", exc_s)
            _AST_FE = fe
            _AST_MODEL = mdl
            _AST_DEVICE = dev
            _AST_IDX_GROUPS = _build_index_groups(mdl.config.id2label)
            load_s = time.time() - t0
            model_manager.mark_loaded("ast", load_s)
            update_model_status("ast", True, "MIT-AST-AudioSet", dev, "ready")
            log.info("Loaded MIT AST AudioSet classifier on %s in %.2fs (offline=%s)", dev, load_s, has_local)
            return _AST_FE, _AST_MODEL, _AST_DEVICE
        except Exception as exc:
            log.warning("MIT AST AudioSet classifier unavailable (%s); using Silero VAD fallback.", exc)
            _AST_LOAD_FAILED = True
            return None, None, "cpu"


def unload_ast_model() -> None:
    """Release MIT AST AudioSet model from GPU VRAM."""
    global _AST_FE, _AST_MODEL
    with _AST_LOCK:
        if _AST_MODEL is not None or _AST_FE is not None:
            _AST_MODEL = None
            _AST_FE = None
            update_model_status("ast", False, None, None, "idle")


model_manager.register_unloader("ast", unload_ast_model)


def _silero_vad_speech_ratio(y_16k: np.ndarray) -> tuple[float, float, list[dict[str, int]]]:
    """Run bundled Silero VAD ONNX and return (vad_speech_sec, vad_speech_ratio, spans)."""
    total_sec = len(y_16k) / 16000.0
    if total_sec < 0.08 or len(y_16k) < 1280:
        return 0.0, 0.0, []
    peak = float(np.max(np.abs(y_16k)))
    if peak < 1e-4:
        return 0.0, 0.0, []
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        y_norm = (y_16k / max(peak, 1e-5) * 0.85).astype(np.float32)
        spans = get_speech_timestamps(
            y_norm,
            VadOptions(threshold=0.28, min_speech_duration_ms=100, min_silence_duration_ms=180, speech_pad_ms=50),
        )
        if not spans:
            return 0.0, 0.0, []
        sp_sec = sum(max(0, int(sp["end"]) - int(sp["start"])) for sp in spans) / 16000.0
        return round(sp_sec, 3), round(min(1.0, sp_sec / max(total_sec, 1e-4)), 3), spans
    except Exception:
        return total_sec, 1.0, []


def classify_audio_window(
    y_16k: np.ndarray,
    sr: int = 16000,
    allow_singing: bool = False,
) -> dict[str, Any]:
    """
    Classify one audio segment into one of the 7 canonical classes:
      HUMAN_SPEECH | BACKGROUND_MUSIC | SOUND_EFFECT | ENVIRONMENTAL_NOISE |
      SILENCE | OVERLAPPING_SPEECH | UNCERTAIN

    Returns dict with:
      event_class, should_transcribe, has_background_music, is_singing,
      speech_prob, music_prob, singing_prob, sfx_prob, noise_prob,
      vad_speech_sec, vad_speech_ratio, rms_db, top_events.
    """
    if sr != 16000 and len(y_16k) > 0:
        y_16k = soxr.resample(y_16k, sr, 16000, quality="LQ").astype(np.float32)
        sr = 16000
    dur = len(y_16k) / 16000.0 if len(y_16k) > 0 else 0.0
    if dur < 0.08:
        return {
            "event_class": EVT_SILENCE,
            "should_transcribe": False,
            "has_background_music": False,
            "is_singing": False,
            "speech_prob": 0.0,
            "music_prob": 0.0,
            "singing_prob": 0.0,
            "sfx_prob": 0.0,
            "noise_prob": 0.0,
            "vad_speech_sec": 0.0,
            "vad_speech_ratio": 0.0,
            "rms_db": -90.0,
            "top_events": [],
        }

    rms = float(np.sqrt(np.mean(y_16k.astype(np.float32) ** 2) + 1e-12))
    rms_db = round(20.0 * math.log10(max(rms, 1e-6)), 1)
    if rms_db < -52.0:
        return {
            "event_class": EVT_SILENCE,
            "should_transcribe": False,
            "has_background_music": False,
            "is_singing": False,
            "speech_prob": 0.0,
            "music_prob": 0.0,
            "singing_prob": 0.0,
            "sfx_prob": 0.0,
            "noise_prob": 0.0,
            "vad_speech_sec": 0.0,
            "vad_speech_ratio": 0.0,
            "rms_db": rms_db,
            "top_events": [("Silence", 1.0)],
        }

    vad_sec, vad_ratio, _ = _silero_vad_speech_ratio(y_16k)
    fe, mdl, dev = get_ast_model()

    if fe is None or mdl is None:
        # Clean Silero-VAD fallback when AST checkpoint is unavailable
        is_sp = vad_sec >= 0.15 and vad_ratio >= 0.12
        return {
            "event_class": EVT_HUMAN_SPEECH if is_sp else EVT_UNCERTAIN,
            "should_transcribe": is_sp,
            "has_background_music": False,
            "is_singing": False,
            "speech_prob": vad_ratio,
            "music_prob": 0.0,
            "singing_prob": 0.0,
            "sfx_prob": 0.0,
            "noise_prob": 0.0,
            "vad_speech_sec": vad_sec,
            "vad_speech_ratio": vad_ratio,
            "rms_db": rms_db,
            "top_events": [],
        }

    # Normalize gently so quiet speech (-24 dB) gets accurate AudioSet spectrogram features!
    peak = float(np.max(np.abs(y_16k))) or 1.0
    y_in = (y_16k[: 16000 * 10] / max(peak, 1e-5) * 0.85).astype(np.float32)
    inp = fe(y_in, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
    with torch.no_grad():
        logits = mdl(inp).logits[0]
        probs = torch.sigmoid(logits).detach().cpu().numpy()

    def _gmax(key: str) -> float:
        idxs = _AST_IDX_GROUPS.get(key) or []
        return float(np.max(probs[idxs])) if idxs else 0.0

    sp_p = _gmax("speech")
    ov_p = _gmax("overlap")
    sing_p = _gmax("singing")
    mus_p = _gmax("music")
    sfx_p = _gmax("sfx")
    noi_p = _gmax("noise")
    sil_p = _gmax("silence")

    top_idx = np.argsort(probs)[::-1][:5]
    top_events = [(str(mdl.config.id2label[int(i)]), round(float(probs[int(i)]), 3)) for i in top_idx]

    has_bgm = bool(mus_p >= 0.25)
    is_singing = bool(sing_p >= 0.28 and sing_p >= sp_p * 0.72)

    # Decision hierarchy:
    # 1. Singing (rejected unless user explicitly enables singing transcription!)
    if is_singing and not allow_singing:
        evt = EVT_BACKGROUND_MUSIC
        should_tr = False
    # 2. Pure Silence
    elif sil_p >= 0.55 and sp_p < 0.12 and vad_sec < 0.12:
        evt = EVT_SILENCE
        should_tr = False
    # 3. Genuine Human Speech (including speech mixed with background music!)
    elif sp_p >= 0.24 or (sp_p >= 0.14 and vad_ratio >= 0.35 and mus_p < 0.65 and sfx_p < 0.55):
        if ov_p >= 0.28 and sp_p >= 0.40:
            evt = EVT_OVERLAPPING_SPEECH
        else:
            evt = EVT_HUMAN_SPEECH
        should_tr = True
    # 4. Singing explicitly enabled by user -> allow transcription
    elif is_singing and allow_singing:
        evt = EVT_HUMAN_SPEECH
        should_tr = True
    # 5. Pure Background Music / Instrumental
    elif mus_p >= 0.22 and mus_p >= max(sfx_p, noi_p) * 0.85:
        evt = EVT_BACKGROUND_MUSIC
        should_tr = False
    # 6. Pure Sound Effects (applause, laughter, camera, chewing, impact, tones, etc.)
    elif sfx_p >= 0.20 and sfx_p >= noi_p:
        evt = EVT_SOUND_EFFECT
        should_tr = False
    # 7. Environmental Noise (static, white noise, wind, rain, traffic, hum)
    elif noi_p >= 0.20:
        evt = EVT_ENVIRONMENTAL_NOISE
        should_tr = False
    # 8. Very low speech & no VAD speech -> non-speech / silence
    elif vad_sec < 0.12 and sp_p < 0.12:
        evt = EVT_SILENCE if rms_db < -40.0 else EVT_SOUND_EFFECT
        should_tr = False
    else:
        # Borderline uncertain: transcribe only if Silero VAD saw sustained speech (>= 0.35s)
        evt = EVT_UNCERTAIN
        should_tr = bool(vad_sec >= 0.35 and sp_p >= 0.12)

    return {
        "event_class": evt,
        "should_transcribe": should_tr,
        "has_background_music": has_bgm,
        "is_singing": is_singing,
        "speech_prob": round(sp_p, 3),
        "music_prob": round(mus_p, 3),
        "singing_prob": round(sing_p, 3),
        "sfx_prob": round(sfx_p, 3),
        "noise_prob": round(noi_p, 3),
        "vad_speech_sec": vad_sec,
        "vad_speech_ratio": vad_ratio,
        "rms_db": rms_db,
        "top_events": top_events,
    }


def analyze_audio_event_timeline(
    audio_wav_path: str | Path,
    allow_singing: bool = False,
    window_sec: float = 4.0,
    project_id: str = "",
    project_dir: str | Path | None = None,
    video_fingerprint: str = "",
    audio_fingerprint: str = "",
    force_reanalyze: bool = False,
) -> dict[str, Any]:
    """
    Scan an audio track and classify every timeline interval into:
      HUMAN_SPEECH | BACKGROUND_MUSIC | SOUND_EFFECT | ENVIRONMENTAL_NOISE |
      SILENCE | OVERLAPPING_SPEECH | UNCERTAIN

    Caches result strictly inside `<project_dir>/cache/speech_detection_cache.json`
    keyed by `(project_id, video_fingerprint, audio_fingerprint, allow_singing)`.
    """
    cache_file = (Path(project_dir) / "cache" / "speech_detection_cache.json") if project_dir else None
    if cache_file and cache_file.exists() and not force_reanalyze:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                cached.get("schema_version") == AUDIO_EVENT_SCHEMA_VERSION
                and cached.get("project_id") == project_id
                and cached.get("video_fingerprint") == video_fingerprint
                and cached.get("audio_fingerprint") == audio_fingerprint
                and bool(cached.get("allow_singing", False)) == bool(allow_singing)
            ):
                return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    y, sr = sf.read(str(audio_wav_path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != 16000 and len(y) > 0:
        y_16k = soxr.resample(y, sr, 16000, quality="LQ").astype(np.float32)
    else:
        y_16k = y.astype(np.float32)

    total_dur = round(len(y_16k) / 16000.0, 2)
    # Adaptive window step: 3s for clips <= 5 min, 6s for long movies so scan finishes in seconds!
    step = min(window_sec, 3.0) if total_dur <= 300.0 else 6.0

    regions: list[dict[str, Any]] = []
    class_durations: dict[str, float] = {
        EVT_HUMAN_SPEECH: 0.0,
        EVT_OVERLAPPING_SPEECH: 0.0,
        EVT_BACKGROUND_MUSIC: 0.0,
        EVT_SOUND_EFFECT: 0.0,
        EVT_ENVIRONMENTAL_NOISE: 0.0,
        EVT_SILENCE: 0.0,
        EVT_UNCERTAIN: 0.0,
    }
    mixed_bgm_speech_sec = 0.0
    singing_sec = 0.0

    cur = 0.0
    while cur < total_dur - 0.15:
        nxt = min(total_dur, cur + step)
        clip = y_16k[int(cur * 16000) : int(nxt * 16000)]
        info = classify_audio_window(clip, 16000, allow_singing=allow_singing)
        d_win = round(nxt - cur, 2)
        cls_name = info["event_class"]
        class_durations[cls_name] = round(class_durations.get(cls_name, 0.0) + d_win, 2)
        if info["should_transcribe"] and info["has_background_music"]:
            mixed_bgm_speech_sec += d_win
        if info["is_singing"]:
            singing_sec += d_win

        # Merge adjacent regions of the same class for compact timeline storage
        if regions and regions[-1]["event_class"] == cls_name and abs(regions[-1]["end"] - cur) < 0.05:
            regions[-1]["end"] = round(nxt, 2)
            regions[-1]["speech_prob"] = round(max(regions[-1]["speech_prob"], info["speech_prob"]), 3)
            regions[-1]["music_prob"] = round(max(regions[-1]["music_prob"], info["music_prob"]), 3)
        else:
            regions.append({
                "start": round(cur, 2),
                "end": round(nxt, 2),
                "event_class": cls_name,
                "should_transcribe": info["should_transcribe"],
                "has_background_music": info["has_background_music"],
                "is_singing": info["is_singing"],
                "speech_prob": info["speech_prob"],
                "music_prob": info["music_prob"],
                "sfx_prob": info["sfx_prob"],
            })
        cur = nxt

    speech_total = round(class_durations[EVT_HUMAN_SPEECH] + class_durations[EVT_OVERLAPPING_SPEECH], 2)
    report: dict[str, Any] = {
        "schema_version": AUDIO_EVENT_SCHEMA_VERSION,
        "project_id": project_id,
        "video_fingerprint": video_fingerprint,
        "audio_fingerprint": audio_fingerprint,
        "allow_singing": bool(allow_singing),
        "model_name": AST_HF_REPO,
        "total_duration_sec": total_dur,
        "processing_time_ms": int(round((time.perf_counter() - t0) * 1000.0)),
        "class_durations_sec": class_durations,
        "speech_total_sec": speech_total,
        "speech_with_bgm_sec": round(mixed_bgm_speech_sec, 2),
        "singing_sec": round(singing_sec, 2),
        "has_heavy_bgm": bool(mixed_bgm_speech_sec >= max(4.0, speech_total * 0.35)),
        "regions": regions,
    }

    if cache_file:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            log.debug("Failed writing speech_detection_cache.json: %s", exc)

    return report


def invalidate_speech_detection_cache(project_dir: str | Path | None) -> bool:
    if not project_dir:
        return False
    p = Path(project_dir) / "cache" / "speech_detection_cache.json"
    if p.exists():
        p.unlink(missing_ok=True)
        return True
    return False
