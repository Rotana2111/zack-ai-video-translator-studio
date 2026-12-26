"""
Multi-Engine AI Voice Synthesis Manager:
  - PRIMARY ENGINE: Standard Neural TTS Engine (Edge-TTS — fast, stable, consistent multilingual voices)
  - SECONDARY ENGINE: VoxCPM2 (reference-audio voice cloning & controllable voice design)

Every synthesis task uses an immutable speaker-specific AssignmentResolution from
`studio.assignment_manager` — zero silent engine swapping, zero silent speaker fallback,
strict gender & reference validation, and complete per-segment debug audit logging.
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import os
import re
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
import soxr

from studio.assignment_manager import (
    AssignmentResolution,
    record_generation_log,
    resolve_and_validate_segment,
    set_engine_runtime_state,
    sync_speaker_character_fields,
)
from studio.emotion_engine import get_emotion_prosody
from studio.cache_manager import (
    CACHE_SCHEMA_VERSION,
    compute_file_fingerprint,
    compute_text_hash,
    make_cache_key,
)
from studio.config import CACHE_DIR, FALLBACK_VOICE_POOLS, LANGUAGES, VOICE_CHARACTERS
from studio.hardware import check_hf_model_cached, recommend_hardware_config, update_model_status
from studio.logging_utils import get_logger
from studio.media_engine import probe_audio_duration_exact, run_ffmpeg_simple, unload_demucs_model
from studio.models import AppSettings, Project, Segment, SpeakerProfile, VoiceTemplate
from studio.transcription_engine import unload_whisper_model

log = get_logger("voice")

_VOX_LOCK = threading.Lock()
_VOX_MODEL = None
_VOX_DEVICE: str | None = None
_VOX_MODEL_ID: str | None = None
_VOX_LAST_ERROR: str | None = None
_VOX_PROMPT_CACHE: dict[tuple[str, str, float], Any] = {}


def _optimize_voxcpm2_vram(model, device: str, max_kv_len: int = 1024) -> None:
    """
    Reclaim ~680 MB of wasted VRAM on 6GB-8GB GPUs by shrinking VoxCPM2's default
    8192-token StaticKVCache down to 1024 tokens (>45s per chunk) and enabling TF32 TensorCores.
    Prevents Windows WDDM Shared-GPU-Memory swapping (which slows generation 15x-30x!).
    """
    try:
        import torch
        from voxcpm.modules.minicpm4.cache import StaticKVCache

        if device == "cuda" and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        tts = getattr(model, "tts_model", None)
        if tts is None:
            return
        for lm_name in ("base_lm", "residual_lm"):
            lm = getattr(tts, lm_name, None)
            old = getattr(lm, "kv_cache", None)
            if old is not None and getattr(old, "max_length", 0) > max_kv_len:
                c = old.kv_cache
                lm.kv_cache = StaticKVCache(
                    num_layers=old.num_layers,
                    num_kv_heads=c.shape[3],
                    dim_kv_head=c.shape[5],
                    batch_size=c.shape[2],
                    device=c.device,
                    dtype=c.dtype,
                    max_length=max_kv_len,
                )
        gc.collect()
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            alloc = round(torch.cuda.memory_allocated() / (1024**2), 1)
            log.info("VoxCPM2 compact KV-cache (%d tokens) active — VRAM allocated: %.1f MB", max_kv_len, alloc)
    except Exception as exc:
        log.debug("Compact KV-cache optimization skipped: %s", exc)


def clear_voxcpm2_prompt_cache() -> None:
    """Clear in-memory VoxCPM2 reference prompt cache (called on project switch/cache clear)."""
    with _VOX_LOCK:
        _VOX_PROMPT_CACHE.clear()


def _get_or_build_prompt_cache(model, ref_wav: str | None, prompt_wav: str | None, prompt_text: str | None):
    """Cache AudioVAE-encoded speaker reference keyed by cryptographic file fingerprint (no hash collisions!)."""
    tts = getattr(model, "tts_model", None)
    if tts is None or not hasattr(tts, "build_prompt_cache"):
        return None
    if not ref_wav and not prompt_wav:
        return None

    key_wav = ref_wav or prompt_wav or ""
    fp = compute_file_fingerprint(key_wav) if (key_wav and os.path.exists(key_wav)) else ""
    cache_key = (str(ref_wav or ""), str(prompt_wav or "") + "|" + str(prompt_text or ""), fp)
    if cache_key in _VOX_PROMPT_CACHE:
        return _VOX_PROMPT_CACHE[cache_key]

    # Trim reference WAV to <= 5.5s inside isolated temp dir keyed by SHA-256 fingerprint
    use_ref = ref_wav
    tmp_trim: Path | None = None
    if ref_wav and os.path.exists(ref_wav):
        try:
            info = sf.info(ref_wav)
            if info.duration > 5.8:
                y, sr = sf.read(ref_wav, dtype="float32")
                ref_p = Path(ref_wav)
                # Prefer sibling project temp/ folder over global CACHE_DIR
                proj_temp = ref_p.parent.parent / "temp" if ref_p.parent.name == "voices" else CACHE_DIR
                tmp_trim = proj_temp / f"vox_ref_trim_{fp[:16] or 'ref'}.wav"
                tmp_trim.parent.mkdir(parents=True, exist_ok=True)
                sf.write(str(tmp_trim), y[: int(sr * 5.5)], sr)
                use_ref = str(tmp_trim)
        except Exception:
            pass

    import torch

    with torch.inference_mode():
        if prompt_wav and prompt_text:
            pc = tts.build_prompt_cache(prompt_text=prompt_text, prompt_wav_path=prompt_wav, reference_wav_path=use_ref)
        else:
            pc = tts.build_prompt_cache(prompt_text=None, prompt_wav_path=None, reference_wav_path=use_ref)

    if len(_VOX_PROMPT_CACHE) >= 16:
        _VOX_PROMPT_CACHE.pop(next(iter(_VOX_PROMPT_CACHE)))
    _VOX_PROMPT_CACHE[cache_key] = pc
    return pc


def _run_async(coro):
    warnings.filterwarnings("ignore", category=ResourceWarning)
    loop = asyncio.new_event_loop()
    loop.set_exception_handler(
        lambda l, ctx: None
        if isinstance(ctx.get("exception"), (ConnectionResetError, OSError))
        else l.default_exception_handler(ctx)
    )
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _configure_torchaudio_soundfile() -> None:
    """No-op on modern torchaudio (dispatcher enabled by default); avoids deprecation warnings."""
    return None


def get_voxcpm2_model(settings: AppSettings, force_cpu: bool = False):
    """Load and cache openbmb/VoxCPM2 safely with 6GB VRAM management on Windows."""
    global _VOX_MODEL, _VOX_DEVICE, _VOX_MODEL_ID, _VOX_LAST_ERROR

    try:
        import torch
        from voxcpm import VoxCPM
    except ImportError as exc:
        _VOX_LAST_ERROR = f"VoxCPM2 package/PyTorch not installed in this environment: {exc}"
        raise RuntimeError(_VOX_LAST_ERROR) from exc

    _configure_torchaudio_soundfile()

    model_id = settings.voxcpm2_model_id or "openbmb/VoxCPM2"
    want_device = "cpu" if force_cpu else settings.voxcpm2_device
    if want_device == "auto":
        want_device = "cuda" if torch.cuda.is_available() else "cpu"
    elif want_device == "cuda" and not torch.cuda.is_available():
        want_device = "cpu"

    with _VOX_LOCK:
        if _VOX_MODEL is not None and _VOX_MODEL_ID == model_id and _VOX_DEVICE == want_device:
            return _VOX_MODEL, _VOX_DEVICE

        # Free Whisper VRAM on 6GB-8GB GPUs before loading 2B VoxCPM2
        rec = recommend_hardware_config()
        if rec.get("unload_whisper_before_voxcpm2", True):
            unload_whisper_model()
        unload_demucs_model()

        if _VOX_MODEL is not None:
            _VOX_MODEL = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        cache_dir = settings.model_storage_dir.strip() or None
        # Disable torch.compile on Windows to prevent Triton crashes & extra VRAM spikes
        use_optimize = False if os.name == "nt" else bool(settings.voxcpm2_optimize)
        load_denoiser = bool(settings.voxcpm2_load_denoiser)

        update_model_status("voxcpm2", False, model_id, want_device, "loading")
        log.info(
            "Loading VoxCPM2 (%s) on device=%s, optimize=%s, denoiser=%s",
            model_id,
            want_device,
            use_optimize,
            load_denoiser,
        )

        is_cached = check_hf_model_cached(model_id, cache_dir or "")["cached"]

        def _try_load(dev: str):
            kwargs: dict[str, Any] = {
                "load_denoiser": load_denoiser,
                "optimize": use_optimize,
                "local_files_only": is_cached,
            }
            if cache_dir:
                kwargs["cache_dir"] = cache_dir
            # Pass device if supported by installed voxcpm version
            try:
                return VoxCPM.from_pretrained(model_id, device=dev, **kwargs)
            except TypeError:
                kwargs.pop("local_files_only", None)
                return VoxCPM.from_pretrained(model_id, **kwargs)

        try:
            model = _try_load(want_device)
            _optimize_voxcpm2_vram(model, want_device, max_kv_len=1024)
            _VOX_PROMPT_CACHE.clear()
            _VOX_MODEL = model
            _VOX_DEVICE = want_device
            _VOX_MODEL_ID = model_id
            _VOX_LAST_ERROR = None
            update_model_status("voxcpm2", True, model_id, want_device, "ready")
            return model, want_device
        except Exception as exc:
            err_msg = str(exc)
            if want_device == "cuda" and ("out of memory" in err_msg.lower() or "cuda" in err_msg.lower()):
                log.warning("VoxCPM2 CUDA load failed (%s); retrying on CPU", err_msg)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                model = _try_load("cpu")
                _VOX_MODEL = model
                _VOX_DEVICE = "cpu"
                _VOX_MODEL_ID = model_id
                _VOX_LAST_ERROR = None
                update_model_status("voxcpm2", True, model_id, "cpu", "ready")
                return model, "cpu"
            _VOX_LAST_ERROR = err_msg
            update_model_status("voxcpm2", False, model_id, None, "error")
            raise


def unload_voxcpm2_model() -> None:
    global _VOX_MODEL, _VOX_DEVICE, _VOX_MODEL_ID
    with _VOX_LOCK:
        if _VOX_MODEL is not None:
            log.info("Unloading VoxCPM2 model from memory/VRAM")
            _VOX_MODEL = None
            _VOX_DEVICE = None
            _VOX_MODEL_ID = None
            _VOX_PROMPT_CACHE.clear()
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            update_model_status("voxcpm2", False, None, None, "idle")


try:
    from studio.model_manager import model_manager as _mm_vox

    _mm_vox.register_unloader("voxcpm2", unload_voxcpm2_model)
except Exception:
    pass


def split_long_speech_text(text: str, max_chars: int = 180) -> list[str]:
    """
    Split long-form text at natural sentence/clause boundaries so VoxCPM2 generates
    consistently without losing timbre or hitting context/VRAM limits.
    """
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_chars:
        return [clean] if clean else []

    # Split on English, Chinese, Khmer, and general sentence terminators
    parts = re.split(r"(?<=[.!?។៕。！？;؛])\s*", clean)
    chunks: list[str] = []
    buf = ""
    for part in parts:
        p = part.strip()
        if not p:
            continue
        if len(buf) + len(p) + 1 <= max_chars:
            buf = f"{buf} {p}".strip()
        else:
            if buf:
                chunks.append(buf)
            if len(p) <= max_chars:
                buf = p
            else:
                # Clause split on commas/spaces for very long unbroken clauses
                sub_parts = re.split(r"(?<=[,،、])\s*", p)
                sub_buf = ""
                for sp in sub_parts:
                    if len(sub_buf) + len(sp) + 1 <= max_chars:
                        sub_buf = f"{sub_buf} {sp}".strip()
                    else:
                        if sub_buf:
                            chunks.append(sub_buf)
                        sub_buf = sp
                buf = sub_buf
    if buf:
        chunks.append(buf)
    return chunks


def _crossfade_concat(arrays: list[np.ndarray], sr: int, fade_ms: int = 30) -> np.ndarray:
    if not arrays:
        return np.zeros(0, dtype=np.float32)
    if len(arrays) == 1:
        return arrays[0].astype(np.float32)

    fade_n = max(1, int(sr * fade_ms / 1000.0))
    out = arrays[0].astype(np.float32)
    for nxt in arrays[1:]:
        nxt_f = nxt.astype(np.float32)
        f = min(fade_n, len(out) // 3, len(nxt_f) // 3)
        if f > 8:
            t = np.linspace(0.0, np.pi * 0.5, f, dtype=np.float32)
            out_tail = out[-f:] * np.cos(t) + nxt_f[:f] * np.sin(t)
            out = np.concatenate([out[:-f], out_tail, nxt_f[f:]])
        else:
            out = np.concatenate([out, nxt_f])
    return out


_DEFAULT_STYLE_PROMPTS = {
    "natural clear female voice, expressive conversational tone",
    "natural clear male voice, expressive conversational tone",
}

# Language-specific natural TTS pacing & pronunciation caps
# Prevents slurred/rushed neural voices (especially Khmer & Chinese above +12%)
_LANGUAGE_TTS_PROFILES: dict[str, dict[str, float | int]] = {
    "km": {"min_rate": -4, "max_rate": 12, "chars_per_sec": 13.5},
    "en": {"min_rate": -6, "max_rate": 14, "chars_per_sec": 14.8},
    "zh": {"min_rate": -5, "max_rate": 12, "chars_per_sec": 4.6},
    "zh-cn": {"min_rate": -5, "max_rate": 12, "chars_per_sec": 4.6},
    "zh-tw": {"min_rate": -5, "max_rate": 12, "chars_per_sec": 4.6},
    "th": {"min_rate": -4, "max_rate": 12, "chars_per_sec": 13.5},
    "vi": {"min_rate": -5, "max_rate": 13, "chars_per_sec": 14.0},
    "ja": {"min_rate": -5, "max_rate": 12, "chars_per_sec": 5.5},
    "ko": {"min_rate": -5, "max_rate": 12, "chars_per_sec": 6.0},
}


def _prepare_tts_text(text: str, lang: str = "km") -> str:
    """
    Language-aware pronunciation cleanup right before TTS synthesis.
    Ensures smooth pauses, clean consonants/vowels, and no markup/invisible-char glitches.
    """
    t = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", text or "")
    t = re.sub(r"[<>\"&|]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return ""

    base = (lang or "km").lower().split("-")[0]
    if base == "km":
        # Clean punctuation spacing so Khmer neural TTS takes natural micro-pauses
        t = t.replace("...", ", ")
        t = re.sub(r"\s*[/;]\s*", ", ", t)
        t = re.sub(r"\s*,\s*", ", ", t)
        t = re.sub(r"([!?])\s*។", r"\1", t)
        t = re.sub(r"។\s*។+", "។", t)
    elif base == "en":
        t = re.sub(r"\s*—\s*|\s*--\s*", ", ", t)
        t = re.sub(r"\.{3,}", "...", t)
    elif base == "zh":
        t = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", t)
    return re.sub(r"\s+", " ", t).strip()


def _build_segment_wav_path(
    voices_dir: Path,
    seg: Segment,
    resolution: AssignmentResolution,
    text: str,
    rate_pct: int,
    target_language: str = "km",
    video_fingerprint: str = "",
    audio_fingerprint: str = "",
) -> tuple[Path, str]:
    """
    Generate a unique 9-field cache-keyed WAV filename per segment strictly bound to:
      (project_id, video_fp, audio_fp, segment_id, source_text_hash,
       target_language, tts_engine, voice_profile_id, model_version).
    Guarantees old cached audio from another project or stale run can NEVER be inserted!
    """
    spk_safe = re.sub(r"[^A-Za-z0-9_-]", "", resolution.speaker_id or "SPK")[:16] or "SPK"
    proj_safe = re.sub(r"[^A-Za-z0-9]", "", resolution.project_id or "proj")[:8] or "proj"
    ck = make_cache_key(
        project_id=resolution.project_id,
        video_fingerprint=video_fingerprint,
        audio_fingerprint=audio_fingerprint,
        segment_id=seg.id,
        source_text=text,
        target_language=target_language,
        tts_engine=resolution.selected_engine,
        voice_profile_id=resolution.character_id or resolution.edge_voice_id or resolution.speaker_id,
        model_version=f"{CACHE_SCHEMA_VERSION}|r{rate_pct}|p{resolution.pitch_shift_hz}|{resolution.voxcpm_mode}",
    )
    key_hash = ck.to_hash()
    return voices_dir / f"seg_{seg.id:04d}_{proj_safe}_{spk_safe}_{key_hash[:10]}.wav", key_hash


def _compute_adaptive_edge_rate(
    text: str,
    seg: Segment | None,
    base_rate: int = 0,
    target_language: str = "km",
) -> int:
    """
    Return the speaker's clean configured baseline speaking rate WITHOUT guessing from
    character count! Timing-based rate adjustments are ONLY performed after measuring
    the actual decoded audio duration via probe_audio_duration_exact() in autofit_engine.
    """
    prof = _LANGUAGE_TTS_PROFILES.get((target_language or "km").lower()) or _LANGUAGE_TTS_PROFILES.get(
        (target_language or "km").lower().split("-")[0],
        {"min_rate": -5, "max_rate": 13, "chars_per_sec": 14.0},
    )
    min_r = int(prof["min_rate"])
    max_r = int(prof["max_rate"])
    return max(min_r, min(max_r, int(base_rate or 0)))


def _synthesize_with_voxcpm2(
    text: str,
    speaker: SpeakerProfile,
    out_wav: Path,
    settings: AppSettings,
    template: VoiceTemplate | None = None,
    resolution: AssignmentResolution | None = None,
) -> tuple[Path, str]:
    """Generate natural multilingual cloned/designed speech via SECONDARY VoxCPM2 engine."""
    set_engine_runtime_state("voxcpm2", "loading")
    try:
        model, device_used = get_voxcpm2_model(settings)
    except Exception as exc:
        set_engine_runtime_state("voxcpm2", "failed", str(exc))
        raise

    update_model_status("voxcpm2", True, settings.voxcpm2_model_id, device_used, "synthesizing")
    set_engine_runtime_state("voxcpm2", "processing")

    if resolution is not None:
        ref_wav = resolution.voice_reference_path or None
        ref_text = resolution.voice_reference_text or ""
        vox_mode = resolution.voxcpm_mode or "clone"
        style_prompt = resolution.voxcpm_style_prompt or ""
        cfg_val = float(resolution.cfg_value)
        steps = int(resolution.inference_timesteps)
        eff_gender = resolution.speaker_gender
    else:
        ref_wav = (template.reference_audio_path if template and template.reference_audio_path else speaker.reference_audio_path)
        ref_text = (template.reference_text if template and template.reference_text else speaker.reference_text) or ""
        vox_mode = template.voxcpm_mode if template else speaker.voxcpm_mode
        style_prompt = (template.style_prompt if template and template.style_prompt else speaker.voxcpm_style_prompt) or ""
        cfg_val = float(template.cfg_value if template else settings.voxcpm2_cfg_value)
        steps = int(template.inference_timesteps if template else settings.voxcpm2_inference_timesteps)
        eff_gender = speaker.gender

    has_ref = bool(ref_wav and os.path.exists(ref_wav))
    cleaned_text = _prepare_tts_text(text, "en")
    chunks = split_long_speech_text(cleaned_text, max_chars=180)
    if not chunks:
        set_engine_runtime_state("voxcpm2", "ready")
        raise ValueError("Empty text for VoxCPM2 synthesis")

    generated_arrays: list[np.ndarray] = []
    sample_rate = int(getattr(getattr(model, "tts_model", None), "sample_rate", 48000))

    try:
        for chunk in chunks:
            gen_text = chunk
            gen_kwargs: dict[str, Any] = {
                "cfg_value": cfg_val,
                "inference_timesteps": steps,
                "normalize": False,
                "denoise": False,
            }

            if vox_mode == "ultimate_clone" and has_ref and ref_text.strip():
                gen_kwargs["reference_wav_path"] = ref_wav
                gen_kwargs["prompt_wav_path"] = ref_wav
                gen_kwargs["prompt_text"] = ref_text.strip()
            elif vox_mode in ("clone", "ultimate_clone") and has_ref:
                gen_kwargs["reference_wav_path"] = ref_wav
                sp_clean = style_prompt.strip()
                if sp_clean and sp_clean.lower() not in _DEFAULT_STYLE_PROMPTS:
                    gen_text = f"({sp_clean}) {chunk}"
            else:
                desc = style_prompt.strip() or (
                    "natural clear female voice, warm conversational tone"
                    if eff_gender == "female"
                    else "natural clear male voice, warm conversational tone"
                )
                gen_text = f"({desc}) {chunk}"

            def _call_generate(mdl, txt, kw):
                import torch

                tts = getattr(mdl, "tts_model", None)
                est_max_len = max(45, min(320, int(len(txt) * 2.2) + 40))
                if tts is not None and hasattr(tts, "generate_with_prompt_cache"):
                    pc = _get_or_build_prompt_cache(
                        mdl,
                        ref_wav=kw.get("reference_wav_path"),
                        prompt_wav=kw.get("prompt_wav_path"),
                        prompt_text=kw.get("prompt_text"),
                    )
                    with torch.inference_mode():
                        wav_t, _, _ = tts.generate_with_prompt_cache(
                            target_text=txt,
                            prompt_cache=pc,
                            min_len=2,
                            max_len=est_max_len,
                            inference_timesteps=int(kw.get("inference_timesteps", 4)),
                            cfg_value=float(kw.get("cfg_value", 2.0)),
                            retry_badcase=False,
                        )
                        return wav_t.squeeze(0).cpu().numpy()

                with torch.inference_mode():
                    try:
                        return mdl.generate(text=txt, retry_badcase=False, max_len=est_max_len, **kw)
                    except TypeError:
                        minimal = {
                            "text": txt,
                            "cfg_value": kw.get("cfg_value", 2.0),
                            "inference_timesteps": kw.get("inference_timesteps", 4),
                        }
                        for opt_k in ("reference_wav_path", "prompt_wav_path", "prompt_text"):
                            if opt_k in kw:
                                minimal[opt_k] = kw[opt_k]
                        return mdl.generate(**minimal)

            try:
                wav = _call_generate(model, gen_text, gen_kwargs)
            except RuntimeError as err:
                if "out of memory" in str(err).lower() and device_used == "cuda":
                    log.warning("VoxCPM2 CUDA OOM during generation; switching VoxCPM2 to CPU")
                    model, device_used = get_voxcpm2_model(settings, force_cpu=True)
                    wav = _call_generate(model, gen_text, gen_kwargs)
                else:
                    raise

            arr = np.asarray(wav, dtype=np.float32).squeeze()
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            generated_arrays.append(arr)

        full_audio = _crossfade_concat(generated_arrays, sample_rate, fade_ms=30)
        peak = float(np.max(np.abs(full_audio))) if len(full_audio) else 0.0
        if peak > 0.01:
            full_audio = (full_audio / peak) * 0.88
        # Gentle 6ms edge fade to eliminate start/end clicks
        f_edge = min(int(sample_rate * 0.006), len(full_audio) // 6)
        if f_edge > 4:
            full_audio[:f_edge] *= np.linspace(0.0, 1.0, f_edge, dtype=np.float32)
            full_audio[-f_edge:] *= np.linspace(1.0, 0.0, f_edge, dtype=np.float32)

        target_sr = int(settings.audio_sample_rate or 24000)
        if sample_rate != target_sr and len(full_audio) > 0:
            full_audio = soxr.resample(full_audio, sample_rate, target_sr, quality="HQ").astype(np.float32)

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), full_audio, target_sr)

        set_engine_runtime_state("voxcpm2", "ready")
        return out_wav, f"voxcpm2 ({device_used}, {vox_mode})"
    except Exception as exc:
        set_engine_runtime_state("voxcpm2", "failed", str(exc))
        raise
    finally:
        if device_used == "cuda":
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
        update_model_status("voxcpm2", True, settings.voxcpm2_model_id, device_used, "ready")


# ---------------------------------------------------------------------------
# Compatible Fallback Engine (Edge-TTS, strictly gender-matched)
# ---------------------------------------------------------------------------
def _resolve_script_safe_edge_voice(text: str, preferred_voice: str, gender: str) -> str:
    is_female = gender == "female"
    has_khmer = bool(re.search(r"[\u1780-\u17FF]", text))
    has_chinese = bool(re.search(r"[\u4e00-\u9fff]", text))
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    has_latin = bool(re.search(r"[A-Za-z]", text))

    if has_devanagari and not preferred_voice.startswith("hi-"):
        return "hi-IN-SwaraNeural" if is_female else "hi-IN-MadhurNeural"
    if preferred_voice.startswith("km-KH"):
        if has_chinese and not has_khmer:
            return "zh-CN-XiaoxiaoNeural" if is_female else "zh-CN-YunxiNeural"
        if has_latin and not has_khmer:
            return "en-US-JennyNeural" if is_female else "en-US-GuyNeural"
    elif preferred_voice.startswith(("en-", "de-")):
        if has_khmer:
            return "km-KH-SreymomNeural" if is_female else "km-KH-PisethNeural"
        if has_chinese and not has_latin:
            return "zh-CN-XiaoxiaoNeural" if is_female else "zh-CN-YunxiNeural"
    elif preferred_voice.startswith("zh-"):
        if has_khmer:
            return "km-KH-SreymomNeural" if is_female else "km-KH-PisethNeural"
    return preferred_voice


async def _edge_tts_save(text: str, voice_id: str, rate_pct: int, pitch_hz: int, out_mp3: Path) -> bool:
    import edge_tts

    clean = re.sub(r"[<>\"&]", " ", text).strip()
    if not clean:
        return False
    rate_str = f"{int(rate_pct):+d}%"
    pitch_str = f"{int(pitch_hz):+d}Hz"
    backoffs = (0.6, 1.3, 2.4, 3.8, 5.0)
    for attempt in range(1, 6):
        cand = clean
        # On later retries, strip tricky symbols/punctuation that can trigger Edge-TTS NoAudioReceived
        if attempt >= 4:
            cand = re.sub(r"[#*_~`^\\/\[\]{}()|]+", " ", cand)
            cand = re.sub(r"\s+", " ", cand).strip() or clean
        try:
            comm = edge_tts.Communicate(cand, voice_id, rate=rate_str, pitch=pitch_str)
            await asyncio.wait_for(comm.save(str(out_mp3)), timeout=35.0)
            if out_mp3.exists() and out_mp3.stat().st_size > 120:
                return True
        except Exception:
            out_mp3.unlink(missing_ok=True)
            if attempt < 5:
                await asyncio.sleep(backoffs[attempt - 1] + (attempt * 0.17))
    return False


def _synthesize_with_edge_tts(
    text: str,
    speaker: SpeakerProfile,
    target_language: str,
    out_wav: Path,
    settings: AppSettings,
    template: VoiceTemplate | None = None,
    seg: Segment | None = None,
    resolution: AssignmentResolution | None = None,
) -> tuple[Path, str]:
    """Generate fast, stable, consistent multilingual speech via PRIMARY Standard Neural TTS (Edge-TTS)."""
    set_engine_runtime_state("edge_tts", "processing")
    try:
        if resolution is not None:
            eff_gender = resolution.speaker_gender
            base_voice_id = resolution.edge_voice_id
            pitch_hz = resolution.pitch_shift_hz
            base_rate = resolution.rate_percent
        else:
            sync_speaker_character_fields(speaker, target_language)
            eff_gender = speaker.gender if speaker.gender in ("female", "male") else "male"
            pool_g = "female" if eff_gender == "female" else "male"
            base_voice_id = (
                (template.fallback_voice_id if template and template.fallback_voice_id else speaker.fallback_voice_id)
                or FALLBACK_VOICE_POOLS.get(target_language, FALLBACK_VOICE_POOLS["en"])[pool_g][0]["id"]
            )
            pitch_hz = int(speaker.pitch_shift_hz or 0)
            base_rate = int(speaker.rate_percent or 0)

        clean_text = _prepare_tts_text(text, target_language)
        if not clean_text:
            raise ValueError("Empty text after TTS pronunciation cleanup")
        voice_id = _resolve_script_safe_edge_voice(clean_text, str(base_voice_id), eff_gender)
        adaptive_rate = _compute_adaptive_edge_rate(clean_text, seg, base_rate, target_language)
        # Subtle, non-exaggerated emotional prosody modulation when segment emotion confidence >= 0.65
        if seg is not None and getattr(seg, "emotion", "neutral") != "neutral":
            ep = get_emotion_prosody(seg.emotion, getattr(seg, "emotion_confidence", 0.5))
            pitch_hz = max(-12, min(12, int(pitch_hz) + int(ep.get("pitch_hz", 0))))
            adaptive_rate = max(-12, min(14, int(adaptive_rate) + int(ep.get("rate_pct", 0))))

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp3 = out_wav.with_suffix(".edge.mp3")
        ok = _run_async(_edge_tts_save(clean_text, voice_id, adaptive_rate, pitch_hz, tmp_mp3))
        if not ok:
            raise RuntimeError(f"Standard TTS (Edge-TTS) failed synthesizing with voice {voice_id}")

        target_sr = int(settings.audio_sample_rate or 24000)
        run_ffmpeg_simple(
            ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", str(target_sr), "-ac", "1", str(out_wav)],
            "Standard TTS wav decode failed",
        )
        tmp_mp3.unlink(missing_ok=True)
        if seg is not None:
            seg.applied_tts_rate_pct = int(adaptive_rate)
        set_engine_runtime_state("edge_tts", "ready")
        return out_wav, f"edge_tts ({voice_id})"
    except Exception as exc:
        set_engine_runtime_state("edge_tts", "failed", str(exc))
        raise


# ---------------------------------------------------------------------------
# Unified Multi-Engine Voice Synthesis Entry Points (No Silent Engine Swapping!)
# ---------------------------------------------------------------------------
def _effective_dubbing_text(seg: Segment) -> str:
    """Return Shortened Dubbing Translation when enabled for this segment, else Full/Translated/Original text."""
    if getattr(seg, "use_shortened_for_dub", False):
        short_t = (getattr(seg, "shortened_dubbing_translation", "") or "").strip()
        if short_t:
            return short_t
    return (seg.translated_text or seg.original_text or "").strip()


def synthesize_segment_voice(
    seg: Segment,
    speaker: SpeakerProfile,
    target_language: str,
    voices_dir: Path,
    settings: AppSettings,
    template: VoiceTemplate | None = None,
    project: Project | None = None,
    resolution: AssignmentResolution | None = None,
) -> tuple[Path, float, str]:
    """
    Synthesize a single segment strictly using its validated AssignmentResolution.
    PRIMARY: Standard Neural TTS (edge_tts)
    SECONDARY: VoxCPM2 (voxcpm2)
    Never silently swaps engines or genders if validation or the selected engine fails!
    """
    text = _effective_dubbing_text(seg)
    if not text:
        raise ValueError(f"Segment {seg.id} has no text to synthesize.")

    t0 = time.time()
    if resolution is None:
        sync_speaker_character_fields(speaker, target_language)
        eff_proj = project or Project(
            id="standalone",
            name="standalone",
            project_dir=str(voices_dir.parent),
            target_language=target_language,
            default_tts_engine=settings.default_tts_engine or "edge_tts",
            speakers=[speaker],
            segments=[seg],
        )
        tpl_map = {template.id: template} if template else {}
        resolution = resolve_and_validate_segment(eff_proj, seg, settings, tpl_map)

    if not resolution.valid:
        seg.status = "error"
        seg.validation_status = resolution.validation_status
        seg.error_message = resolution.error_message
        seg.selection_reason = resolution.selection_reason
        if project is not None:
            record_generation_log(
                project.project_dir,
                resolution,
                generation_status="blocked",
                processing_time_ms=int((time.time() - t0) * 1000),
                error_message=resolution.error_message,
            )
        raise RuntimeError(resolution.error_message)

    old_wav_path = seg.voice_audio_path
    clean_preview = _prepare_tts_text(text, target_language)
    est_rate = (
        0
        if resolution.selected_engine == "voxcpm2"
        else _compute_adaptive_edge_rate(clean_preview, seg, resolution.rate_percent, target_language)
    )
    vid_fp = project.video_fingerprint if project else ""
    aud_fp = project.audio_fingerprint if project else ""
    out_wav, ck_hash = _build_segment_wav_path(
        voices_dir,
        seg,
        resolution,
        clean_preview,
        est_rate,
        target_language=target_language,
        video_fingerprint=vid_fp,
        audio_fingerprint=aud_fp,
    )
    seg.source_text_hash = compute_text_hash(text)
    seg.cache_key = ck_hash
    seg.voice_cache_key = ck_hash
    try:
        if resolution.selected_engine == "voxcpm2":
            _, engine_used = _synthesize_with_voxcpm2(text, speaker, out_wav, settings, template, resolution=resolution)
            seg.applied_tts_rate_pct = 0
        else:
            _, engine_used = _synthesize_with_edge_tts(text, speaker, target_language, out_wav, settings, template, seg=seg, resolution=resolution)
    except Exception as exc:
        elapsed_ms = int((time.time() - t0) * 1000)
        seg.status = "error"
        seg.validation_status = resolution.validation_status
        seg.error_message = f"{resolution.selected_engine} failed (no silent engine switch): {exc}"
        seg.selection_reason = resolution.selection_reason
        seg.generation_time_ms = elapsed_ms
        if project is not None:
            record_generation_log(
                project.project_dir,
                resolution,
                generation_status="failed",
                processing_time_ms=elapsed_ms,
                error_message=seg.error_message,
            )
        raise RuntimeError(seg.error_message) from exc

    duration = round(float(probe_audio_duration_exact(out_wav)), 4)
    elapsed_ms = int((time.time() - t0) * 1000)

    seg.voice_audio_path = str(out_wav)
    seg.voice_duration = duration
    seg.voice_engine_used = engine_used
    seg.character_id_used = resolution.character_id or "direct_clone"
    seg.voice_assignment = f"{resolution.selected_engine}:{resolution.character_id or resolution.speaker_id}"
    seg.validation_status = "ok"
    seg.generation_time_ms = elapsed_ms
    seg.selection_reason = resolution.selection_reason
    seg.autofit_audio_path = None
    seg.autofit_adjusted_duration = duration
    seg.autofit_applied_speed = 1.0
    seg.actual_playback_speed = 1.0
    seg.autofit_steps_applied = []
    seg.autofit_text_hash = compute_text_hash(text)
    seg.status = "voiced"
    seg.error_message = None

    # Clean up stale previous WAV for this segment if filename changed
    if old_wav_path and old_wav_path != str(out_wav):
        try:
            old_p = Path(old_wav_path)
            if old_p.exists() and old_p.parent.resolve() == voices_dir.resolve():
                old_p.unlink(missing_ok=True)
        except Exception:
            pass

    if project is not None:
        record_generation_log(
            project.project_dir,
            resolution,
            generation_status="voiced",
            processing_time_ms=elapsed_ms,
            engine_detail=engine_used,
        )
    return out_wav, duration, engine_used


def synthesize_speaker_preview(
    speaker: SpeakerProfile,
    sample_text: str,
    target_language: str,
    preview_wav: Path,
    settings: AppSettings,
    template: VoiceTemplate | None = None,
) -> tuple[Path, str]:
    sync_speaker_character_fields(speaker, target_language)
    want_engine = (
        (template.engine if template and template.engine else None)
        or speaker.voice_engine
        or settings.default_tts_engine
        or "edge_tts"
    )
    if want_engine == "voxcpm2":
        return _synthesize_with_voxcpm2(sample_text, speaker, preview_wav, settings, template)
    return _synthesize_with_edge_tts(sample_text, speaker, target_language, preview_wav, settings, template)


async def _edge_tts_batch_parallel(
    tasks: list[tuple[Segment, AssignmentResolution, Path, int, str]],
    target_sr: int,
    max_concurrent: int = 8,
    on_one_done: Callable[[int], None] | None = None,
) -> dict[int, tuple[Path, float, str, int, int] | Exception]:
    """
    Synthesize up to 8 PRIMARY Standard TTS (Edge-TTS) segments concurrently.
    Each task receives its own immutable speaker-specific AssignmentResolution so
    concurrent workers can NEVER overwrite another speaker's voice settings!
    """
    sem = asyncio.Semaphore(max_concurrent)
    results: dict[int, tuple[Path, float, str, int, int] | Exception] = {}
    set_engine_runtime_state("edge_tts", "processing")

    async def _run_one(seg: Segment, res: AssignmentResolution, out_wav: Path, adaptive_rate: int, clean_text: str):
        async with sem:
            t0 = time.time()
            try:
                if not clean_text:
                    raise ValueError(f"Segment {seg.id} has empty text after cleanup")
                voice_id = _resolve_script_safe_edge_voice(clean_text, res.edge_voice_id, res.speaker_gender)
                eff_pitch = int(res.pitch_shift_hz)
                eff_rate = int(adaptive_rate)
                if getattr(seg, "emotion", "neutral") != "neutral":
                    ep = get_emotion_prosody(seg.emotion, getattr(seg, "emotion_confidence", 0.5))
                    eff_pitch = max(-12, min(12, eff_pitch + int(ep.get("pitch_hz", 0))))
                    eff_rate = max(-12, min(14, eff_rate + int(ep.get("rate_pct", 0))))
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                tmp_mp3 = out_wav.with_suffix(".edge.mp3")
                ok = await _edge_tts_save(clean_text, voice_id, eff_rate, eff_pitch, tmp_mp3)
                if not ok:
                    raise RuntimeError(f"Standard TTS failed synthesizing with voice {voice_id}")
                await asyncio.to_thread(
                    run_ffmpeg_simple,
                    ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", str(target_sr), "-ac", "1", str(out_wav)],
                    "Standard TTS wav decode failed",
                )
                tmp_mp3.unlink(missing_ok=True)
                dur = round(float(probe_audio_duration_exact(out_wav)), 4)
                ms = int((time.time() - t0) * 1000)
                results[seg.id] = (out_wav, dur, f"edge_tts ({voice_id}) [primary]", ms, adaptive_rate)
            except Exception as exc:
                results[seg.id] = exc
            finally:
                if on_one_done:
                    on_one_done(seg.id)

    await asyncio.gather(*(_run_one(seg, res, wav, rt, txt) for seg, res, wav, rt, txt in tasks))
    set_engine_runtime_state("edge_tts", "ready")
    return results


def build_speaker_from_character(
    char_id: str,
    voice_engine: str | None = None,
    fallback_lang: str = "km",
) -> SpeakerProfile:
    """Create a SpeakerProfile from SQLite Voice Character Library (PRIMARY default: edge_tts)."""
    from studio.voice_library import get_character, list_characters, mark_character_used

    char = get_character(char_id) if char_id else None
    if not char:
        pool = list_characters(language=fallback_lang)
        char = pool[0] if pool else VOICE_CHARACTERS[0]
    else:
        mark_character_used(char_id)

    has_ref = bool(char.get("reference_audio_path") and os.path.exists(str(char.get("reference_audio_path"))))
    eng = voice_engine or str(char.get("engine") or "edge_tts")
    vmode = str(char.get("voxcpm_mode") or ("clone" if has_ref else "voice_design"))

    return SpeakerProfile(
        speaker_id="SINGLE_VOICE",
        display_name=str(char["name"]),
        detected_gender=str(char["gender"]),
        gender=str(char["gender"]),
        gender_confidence=1.0,
        reference_audio_path=str(char.get("reference_audio_path") or "") or None,
        reference_text=str(char.get("reference_text") or ""),
        voice_engine=eng,
        voxcpm_mode=vmode,
        voxcpm_style_prompt=str(char.get("voxcpm_prompt") or ""),
        voice_character_id=str(char["id"]),
        assigned_character_name=str(char["name"]),
        fallback_voice_id=str(char.get("edge_voice_id") or ""),
        pitch_shift_hz=int(char.get("pitch_hz", char.get("pitch", 0))),
        rate_percent=int(char.get("rate_percent", char.get("rate", 0))),
    )


def synthesize_character_preview(
    char_id: str,
    settings: AppSettings,
    engine: str | None = None,
    custom_text: str = "",
    force_regen: bool = False,
) -> tuple[Path, str, str, bool]:
    """
    Audition any Voice Character from the SQLite Voice Library with disk caching.
    Defaults to PRIMARY Standard TTS (edge_tts) unless VoxCPM2 is explicitly requested.
    """
    from studio.voice_library import VOICE_PREVIEWS_DIR, get_character, mark_character_used, update_character

    char = get_character(char_id)
    if not char:
        raise ValueError(f"Unknown voice character: {char_id}")

    sample = (custom_text or "").strip() or str(char.get("sample_text") or "Hello, this is a voice preview.")
    use_default_sample = not (custom_text or "").strip()
    safe_eng = "voxcpm2" if (engine or settings.default_tts_engine or "edge_tts") == "voxcpm2" else "edge_tts"

    VOICE_PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    if use_default_sample:
        out_wav = VOICE_PREVIEWS_DIR / f"{char_id}_{safe_eng}.wav"
        if not force_regen and out_wav.exists() and out_wav.stat().st_size > 1500:
            mark_character_used(char_id)
            return out_wav, f"{safe_eng} (cached)", sample, True
    else:
        out_wav = VOICE_PREVIEWS_DIR / f"{char_id}_{safe_eng}_custom.wav"

    spk = build_speaker_from_character(char_id, voice_engine=safe_eng, fallback_lang=str(char["language"]))
    eff_settings = settings.model_copy(
        update={
            "voxcpm2_cfg_value": float(char.get("consistency") or settings.voxcpm2_cfg_value),
            "voxcpm2_inference_timesteps": int(char.get("quality_steps") or settings.voxcpm2_inference_timesteps),
        }
    )
    wav_path, engine_used = synthesize_speaker_preview(spk, sample, str(char["language"]), out_wav, eff_settings, None)
    update_character(char_id, {"preview_audio_path": str(wav_path)})
    mark_character_used(char_id)
    return wav_path, engine_used, sample, False


def synthesize_all_segments(
    segments: list[Segment],
    speakers: list[SpeakerProfile],
    target_language: str,
    voices_dir: Path,
    settings: AppSettings,
    templates_map: dict[str, VoiceTemplate],
    only_missing: bool = False,
    voice_mode: str = "multi",
    single_voice_speaker: SpeakerProfile | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    project: Project | None = None,
    force_rebuild: bool = False,
) -> tuple[list[Segment], dict[str, Any]]:
    """
    Authoritative Multi-Engine Batch Voice Generation:
      1. Validates EVERY segment via Central Speaker Assignment Manager before generation.
      2. Smart Voice Cache: skips regenerating unchanged segments when cache key matches & WAV exists (unless force_rebuild=True).
      3. Invalid/unassigned/incompatible segments are STOPPED with clear error (never silently guessed!).
      4. Routes PRIMARY Standard TTS (edge_tts) tasks into fast parallel batch (zero GPU VRAM needed).
      5. Routes SECONDARY VoxCPM2 tasks sequentially with GPU VRAM protection & reference caching.
      6. Never silently switches engines on failure; logs complete per-segment audit trace.
    """
    from studio.model_manager import get_profile_config, model_manager
    from studio.perf_monitor import perf_monitor

    _t_perf = perf_monitor.start_stage("voice_generation", f"Synthesize {len(segments)} segments ({target_language})")
    eff_proj = project or Project(
        id="batch",
        name="batch",
        project_dir=str(voices_dir.parent),
        target_language=target_language,
        voice_mode=voice_mode,
        default_tts_engine=settings.default_tts_engine or "edge_tts",
        speakers=speakers,
        segments=segments,
    )
    spk_map = {s.speaker_id: s for s in speakers}

    primary_count = 0
    vox_count = 0
    cached_reused = 0
    err_count = 0
    blocked_count = 0

    pending_edge: list[tuple[Segment, AssignmentResolution, Path, int, str]] = []
    pending_vox: list[tuple[Segment, SpeakerProfile, VoiceTemplate | None, AssignmentResolution]] = []
    seen_seg_ids: set[int] = set()

    for seg in segments:
        # Guard against accidentally duplicating the same segment ID in a single generation batch
        if seg.id in seen_seg_ids:
            log.warning("Skipping duplicate segment ID #%d during voice synthesis", seg.id)
            continue
        seen_seg_ids.add(seg.id)
        if (
            only_missing
            and not force_rebuild
            and seg.voice_audio_path
            and os.path.exists(seg.voice_audio_path)
            and os.path.getsize(seg.voice_audio_path) > 128
            and seg.status == "voiced"
        ):
            cached_reused += 1
            continue
        res = resolve_and_validate_segment(
            eff_proj,
            seg,
            settings,
            templates_map,
            single_voice_speaker=single_voice_speaker if voice_mode == "single" else None,
        )
        if not res.valid:
            seg.status = "error"
            seg.validation_status = res.validation_status
            seg.error_message = res.error_message
            seg.selection_reason = res.selection_reason
            seg.character_id_used = res.character_id or None
            blocked_count += 1
            err_count += 1
            record_generation_log(
                eff_proj.project_dir,
                res,
                generation_status="blocked",
                processing_time_ms=0,
                error_message=res.error_message,
            )
            continue

        raw_txt = _effective_dubbing_text(seg)
        clean_txt = _prepare_tts_text(raw_txt, target_language)
        adaptive_rate = 0 if res.selected_engine == "voxcpm2" else _compute_adaptive_edge_rate(clean_txt, seg, res.rate_percent, target_language)
        out_wav, ck_hash = _build_segment_wav_path(
            voices_dir,
            seg,
            res,
            clean_txt,
            adaptive_rate,
            target_language=target_language,
            video_fingerprint=eff_proj.video_fingerprint,
            audio_fingerprint=eff_proj.audio_fingerprint,
        )
        # Smart Voice Cache hit: skip regenerating unchanged segment audio!
        if (
            not force_rebuild
            and seg.voice_audio_path
            and os.path.exists(seg.voice_audio_path)
            and os.path.getsize(seg.voice_audio_path) > 256
            and (seg.voice_cache_key == ck_hash or seg.cache_key == ck_hash)
            and seg.status == "voiced"
        ):
            cached_reused += 1
            continue

        if res.selected_engine == "voxcpm2":
            spk = single_voice_speaker if (voice_mode == "single" and single_voice_speaker) else spk_map[res.speaker_id]
            tpl = templates_map.get(spk.voice_template_id) if spk.voice_template_id else None
            pending_vox.append((seg, spk, tpl, res))
        else:
            seg.source_text_hash = compute_text_hash(raw_txt)
            seg.cache_key = ck_hash
            seg.voice_cache_key = ck_hash
            pending_edge.append((seg, res, out_wav, adaptive_rate, clean_txt))

    total = max(1, len(pending_edge) + len(pending_vox))
    done = 0

    # 1. PRIMARY ENGINE: Fast parallel batch for all Standard Neural TTS segments
    # Profile-aware concurrency (Fast=10, Balanced=8, High Quality=6; gentle cap on huge 100+ line videos)
    if pending_edge:
        prof_conc = int(get_profile_config(getattr(settings, "processing_profile", "balanced")).get("tts_concurrency", 8))
        batch_conc = min(prof_conc, 6) if len(pending_edge) > 80 else prof_conc
        if progress_cb:
            progress_cb(5.0, f"Primary Standard TTS: generating {len(pending_edge)} segments in parallel...")
        target_sr = int(settings.audio_sample_rate or 24000)

        def _on_edge_done(_seg_id: int):
            nonlocal done
            done += 1
            if progress_cb:
                progress_cb(round((done / total) * 100.0, 1), f"Standard TTS (Primary): {done}/{total} clips ready")

        edge_res = _run_async(_edge_tts_batch_parallel(pending_edge, target_sr, batch_conc, _on_edge_done))

        # Automatic calm recovery sweeps so large 1000+ line batches never finish with 1084/1085 due to a transient socket drop!
        for retry_idx, (cooldown_sec, retry_conc) in enumerate(((1.5, 2), (3.0, 1)), start=1):
            failed_tasks = [
                item
                for item in pending_edge
                if isinstance(edge_res.get(item[0].id), Exception) or edge_res.get(item[0].id) is None
            ]
            if not failed_tasks or (cancel_check and cancel_check()):
                break
            log.info(
                "Standard TTS recovery pass %d/2: calmly retrying %d failed segment(s) (conc=%d)...",
                retry_idx,
                len(failed_tasks),
                retry_conc,
            )
            if progress_cb:
                progress_cb(
                    min(99.0, round((done / total) * 100.0, 1)),
                    f"Retrying {len(failed_tasks)} missed line(s) calmly (recovery pass {retry_idx}/2)...",
                )
            time.sleep(cooldown_sec)
            retry_res = _run_async(_edge_tts_batch_parallel(failed_tasks, target_sr, retry_conc, None))
            for sid, outcome in retry_res.items():
                if not isinstance(outcome, Exception) and outcome is not None:
                    edge_res[sid] = outcome

        for seg, res, _, _, _ in pending_edge:
            outcome = edge_res.get(seg.id)
            if isinstance(outcome, Exception) or outcome is None:
                err_msg = f"edge_tts failed: {outcome}"
                seg.status = "error"
                seg.validation_status = res.validation_status
                seg.error_message = err_msg
                seg.selection_reason = res.selection_reason
                err_count += 1
                record_generation_log(
                    eff_proj.project_dir,
                    res,
                    generation_status="failed",
                    processing_time_ms=0,
                    error_message=err_msg,
                )
            else:
                wav_path, dur, engine_tag, elapsed_ms, applied_rate = outcome
                seg.voice_audio_path = str(wav_path)
                seg.voice_duration = dur
                seg.voice_engine_used = engine_tag
                seg.character_id_used = res.character_id or "standard"
                seg.voice_assignment = f"edge_tts:{res.character_id or res.speaker_id}"
                seg.validation_status = "ok"
                seg.generation_time_ms = elapsed_ms
                seg.applied_tts_rate_pct = int(applied_rate)
                seg.selection_reason = res.selection_reason
                seg.autofit_audio_path = None
                seg.autofit_adjusted_duration = dur
                seg.autofit_applied_speed = 1.0
                seg.autofit_steps_applied = []
                seg.autofit_text_hash = compute_text_hash((seg.translated_text or seg.original_text or "").strip())
                seg.status = "voiced"
                seg.error_message = None
                primary_count += 1
                record_generation_log(
                    eff_proj.project_dir,
                    res,
                    generation_status="voiced",
                    processing_time_ms=elapsed_ms,
                    engine_detail=engine_tag,
                )

    # 2. SECONDARY ENGINE: Sequential GPU-safe VoxCPM2 cloning/design (only loaded when actually requested!)
    if pending_vox:
        model_manager.prepare_vram_for("voxcpm2", keep_keys=())
        cache_info = check_hf_model_cached(settings.voxcpm2_model_id or "openbmb/VoxCPM2", settings.model_storage_dir)
        if not cache_info["cached"] and progress_cb:
            progress_cb(
                round((done / total) * 100.0, 1),
                "Downloading Secondary VoxCPM2 model (~4.7GB, one-time)...",
            )
        elif progress_cb:
            progress_cb(round((done / total) * 100.0, 1), "Loading Secondary VoxCPM2 onto GPU...")

        for seg, spk, tpl, res in pending_vox:
            if cancel_check and cancel_check():
                raise RuntimeError("Voice generation cancelled by user.")
            seg.status = "synthesizing"
            seg.error_message = None
            if progress_cb:
                progress_cb(round((done / total) * 100.0, 1), f"VoxCPM2 (Secondary): {done + 1}/{total} ({res.speaker_name})")
            try:
                synthesize_segment_voice(
                    seg, spk, target_language, voices_dir, settings, tpl, project=eff_proj, resolution=res
                )
                vox_count += 1
            except Exception as exc:
                err_count += 1
                log.error("Segment #%d VoxCPM2 synthesis error: %s", seg.id, exc)
            done += 1

    # Prune stale/orphaned segment WAVs when regenerating full project so no old clips linger
    if not only_missing and voices_dir.exists():
        active_paths = {
            str(Path(s.voice_audio_path).resolve())
            for s in segments
            if s.voice_audio_path and os.path.exists(s.voice_audio_path)
        }
        for stale in voices_dir.glob("seg_*.wav"):
            try:
                if str(stale.resolve()) not in active_paths:
                    stale.unlink(missing_ok=True)
            except Exception:
                pass

    if progress_cb:
        progress_cb(
            100.0,
            f"Voice generation complete: {primary_count} Standard TTS (Primary), {vox_count} VoxCPM2 (Secondary), {err_count} errors ({blocked_count} validation blocked).",
        )

    gen_audio_sec = sum(float(s.voice_duration or 0.0) for s in segments if s.voice_duration)
    perf_monitor.record_cache("voice_generation", hits=cached_reused, misses=primary_count + vox_count)
    perf_monitor.finish_stage("voice_generation", _t_perf, media_sec=gen_audio_sec, items=primary_count + vox_count + cached_reused)

    return segments, {
        "primary_segments": primary_count,
        "fallback_segments": primary_count,  # legacy key preserved for existing callers
        "voxcpm2_segments": vox_count,
        "cached_reused": cached_reused,
        "errors": err_count,
        "blocked": blocked_count,
    }


# ---------------------------------------------------------------------------
# Packaged Voice Preview Before Replacement, Restore Previous & Smart Cache (Sec 7)
# ---------------------------------------------------------------------------
def preview_candidate_segment_voice(
    project: Project,
    seg: Segment,
    settings: AppSettings,
    templates_map: dict[str, VoiceTemplate],
    text_override: str | None = None,
) -> dict[str, Any]:
    """
    Generate a NEW candidate voice clip for `seg` into `voices/cand_seg_{id}.wav`
    WITHOUT replacing the currently active `seg.voice_audio_path`, so the user can
    listen and compare BEFORE choosing Replace Current or Keep Previous!
    """
    voices_dir = Path(project.project_dir) / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)

    single_spk = (
        build_speaker_from_character(
            project.single_voice_character_id,
            voice_engine=project.default_tts_engine or settings.default_tts_engine or "edge_tts",
            fallback_lang=project.target_language,
        )
        if project.voice_mode == "single"
        else None
    )
    res = resolve_and_validate_segment(project, seg, settings, templates_map, single_voice_speaker=single_spk)
    if not res.valid:
        raise RuntimeError(res.error_message)

    spk_map = {s.speaker_id: s for s in project.speakers}
    spk = single_spk if (project.voice_mode == "single" and single_spk) else spk_map[res.speaker_id]
    tpl = templates_map.get(spk.voice_template_id) if spk.voice_template_id else None

    cand_text = (text_override or "").strip() or _effective_dubbing_text(seg)
    if not cand_text:
        raise ValueError(f"Segment #{seg.id} has no text to synthesize.")

    cand_wav = voices_dir / f"cand_seg_{seg.id}_{int(time.time() * 1000) % 100000}.wav"
    if res.selected_engine == "voxcpm2":
        _, engine_used = _synthesize_with_voxcpm2(cand_text, spk, cand_wav, settings, tpl, resolution=res)
    else:
        _, engine_used = _synthesize_with_edge_tts(cand_text, spk, project.target_language, cand_wav, settings, tpl, seg=seg, resolution=res)

    cand_dur = round(float(probe_audio_duration_exact(cand_wav)), 4)
    # Remove any older unused candidate file for this segment
    if seg.candidate_voice_audio_path and seg.candidate_voice_audio_path != str(cand_wav):
        try:
            old_c = Path(seg.candidate_voice_audio_path)
            if old_c.exists() and old_c.parent.resolve() == voices_dir.resolve():
                old_c.unlink(missing_ok=True)
        except Exception:
            pass

    seg.candidate_voice_audio_path = str(cand_wav)
    return {
        "segment_id": seg.id,
        "candidate_audio_path": str(cand_wav),
        "candidate_filename": cand_wav.name,
        "candidate_duration": cand_dur,
        "current_duration": round(float(seg.voice_duration or 0.0), 4),
        "has_current_audio": bool(seg.voice_audio_path and os.path.exists(seg.voice_audio_path)),
        "has_previous_audio": bool(seg.previous_voice_audio_path and os.path.exists(seg.previous_voice_audio_path)),
        "engine_used": engine_used,
        "text_used": cand_text,
    }


def apply_candidate_segment_voice(
    project: Project,
    seg: Segment,
    action: str = "replace",
) -> dict[str, Any]:
    """
    Finalize a candidate voice preview:
      - 'replace': backs up current voice_audio_path -> previous_voice_audio_path and promotes candidate!
      - 'keep_current': discards candidate WAV and preserves current audio untouched!
      - 'restore_previous': restores previous_voice_audio_path back as active voice!
    """
    import shutil

    act = (action or "replace").strip().lower()
    voices_dir = Path(project.project_dir) / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)

    if act == "keep_current":
        if seg.candidate_voice_audio_path:
            try:
                Path(seg.candidate_voice_audio_path).unlink(missing_ok=True)
            except Exception:
                pass
            seg.candidate_voice_audio_path = None
        return {
            "action": "keep_current",
            "segment_id": seg.id,
            "voice_audio_path": seg.voice_audio_path,
            "voice_duration": seg.voice_duration,
        }

    if act == "restore_previous":
        prev_p = Path(seg.previous_voice_audio_path) if seg.previous_voice_audio_path else None
        if not prev_p or not prev_p.exists():
            raise ValueError(f"Segment #{seg.id} has no previous voice audio to restore.")
        restored_wav = voices_dir / f"seg_{seg.id}_restored_{int(time.time()) % 100000}.wav"
        shutil.copyfile(prev_p, restored_wav)
        dur = round(float(probe_audio_duration_exact(restored_wav)), 4)
        seg.voice_audio_path = str(restored_wav)
        seg.voice_duration = dur
        seg.autofit_audio_path = None
        seg.autofit_adjusted_duration = dur
        seg.autofit_applied_speed = 1.0
        seg.actual_playback_speed = 1.0
        seg.status = "voiced"
        return {
            "action": "restore_previous",
            "segment_id": seg.id,
            "voice_audio_path": str(restored_wav),
            "voice_duration": dur,
        }

    # act == "replace"
    cand_p = Path(seg.candidate_voice_audio_path) if seg.candidate_voice_audio_path else None
    if not cand_p or not cand_p.exists():
        raise ValueError(f"Segment #{seg.id} has no preview candidate audio to apply.")

    # Save backup of current voice before replacing
    if seg.voice_audio_path and os.path.exists(seg.voice_audio_path):
        prev_bak = voices_dir / f"prev_seg_{seg.id}.wav"
        try:
            shutil.copyfile(seg.voice_audio_path, prev_bak)
            seg.previous_voice_audio_path = str(prev_bak)
        except Exception:
            pass

    promoted_wav = voices_dir / f"seg_{seg.id}_approved_{int(time.time()) % 100000}.wav"
    shutil.move(str(cand_p), str(promoted_wav))
    dur = round(float(probe_audio_duration_exact(promoted_wav)), 4)
    seg.voice_audio_path = str(promoted_wav)
    seg.voice_duration = dur
    seg.candidate_voice_audio_path = None
    seg.autofit_audio_path = None
    seg.autofit_adjusted_duration = dur
    seg.autofit_applied_speed = 1.0
    seg.actual_playback_speed = 1.0
    seg.voice_approved = True
    seg.status = "voiced"
    seg.error_message = None
    return {
        "action": "replace",
        "segment_id": seg.id,
        "voice_audio_path": str(promoted_wav),
        "previous_voice_audio_path": seg.previous_voice_audio_path,
        "voice_duration": dur,
    }


def clear_selected_voice_cache(
    project: Project,
    segment_ids: list[int] | None = None,
) -> dict[str, Any]:
    """
    Clear generated voice & autofit WAV cache ONLY for selected segments (or all when segment_ids is None).
    Never deletes original video, transcript, translation, or unselected segments!
    """
    id_set = set(int(x) for x in segment_ids) if segment_ids else None
    cleared_ids: list[int] = []
    removed_files = 0
    freed_bytes = 0

    for seg in project.segments:
        if id_set is not None and seg.id not in id_set:
            continue
        for attr in ("voice_audio_path", "autofit_audio_path", "candidate_voice_audio_path"):
            p_str = getattr(seg, attr, None)
            if p_str and os.path.exists(p_str):
                try:
                    freed_bytes += os.path.getsize(p_str)
                    os.remove(p_str)
                    removed_files += 1
                except OSError:
                    pass
            setattr(seg, attr, None)
        seg.voice_duration = 0.0
        seg.autofit_adjusted_duration = 0.0
        seg.autofit_applied_speed = 1.0
        seg.actual_playback_speed = 1.0
        seg.cache_key = ""
        seg.voice_cache_key = ""
        seg.autofit_text_hash = ""
        seg.voice_approved = False
        if seg.status in ("voiced", "error"):
            seg.status = "translated" if (seg.translated_text or "").strip() else "transcribed"
        cleared_ids.append(seg.id)

    return {
        "cleared_segment_ids": cleared_ids,
        "cleared_count": len(cleared_ids),
        "removed_files": removed_files,
        "freed_bytes": freed_bytes,
    }


def regenerate_failed_segments(
    project: Project,
    settings: AppSettings,
    templates_map: dict[str, VoiceTemplate],
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Regenerate ONLY failed or missing-audio segments, preserving all valid voices."""
    failed = [
        s for s in project.segments
        if s.status == "error" or not (s.voice_audio_path and os.path.exists(s.voice_audio_path) and os.path.getsize(s.voice_audio_path) > 128)
    ]
    if not failed:
        return {"targeted": 0, "recovered": 0, "still_failed": 0}

    voices_dir = Path(project.project_dir) / "voices"
    single_spk = (
        build_speaker_from_character(
            project.single_voice_character_id,
            voice_engine=project.default_tts_engine or settings.default_tts_engine or "edge_tts",
            fallback_lang=project.target_language,
        )
        if project.voice_mode == "single"
        else None
    )
    _, summary = synthesize_all_segments(
        failed,
        project.speakers,
        project.target_language,
        voices_dir,
        settings,
        templates_map,
        only_missing=False,
        voice_mode=project.voice_mode,
        single_voice_speaker=single_spk,
        progress_cb=progress_cb,
        project=project,
        force_rebuild=True,
    )
    recovered = sum(1 for s in failed if s.status == "voiced" and s.voice_audio_path and os.path.exists(s.voice_audio_path))
    return {
        "targeted": len(failed),
        "recovered": recovered,
        "still_failed": len(failed) - recovered,
        "summary": summary,
    }
