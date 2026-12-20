"""
Primary AI Voice Engine (VoxCPM2) with Voice Cloning, Voice Design, Long-Form Chunking,
6GB VRAM Safety, Reusable Voice Templates, and Explicit Compatible Fallback (Edge-TTS).
"""

from __future__ import annotations

import asyncio
import gc
import os
import re
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
import soxr

from studio.config import CACHE_DIR, FALLBACK_VOICE_POOLS, LANGUAGES, VOICE_CHARACTERS, VOICE_CHARACTERS_BY_ID
from studio.hardware import check_hf_model_cached, recommend_hardware_config, update_model_status
from studio.logging_utils import get_logger
from studio.media_engine import run_ffmpeg_simple
from studio.models import AppSettings, Segment, SpeakerProfile, VoiceTemplate
from studio.media_engine import unload_demucs_model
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


def _get_or_build_prompt_cache(model, ref_wav: str | None, prompt_wav: str | None, prompt_text: str | None):
    """Cache AudioVAE-encoded speaker reference ONCE per speaker so 20+ lines never re-encode the same WAV."""
    tts = getattr(model, "tts_model", None)
    if tts is None or not hasattr(tts, "build_prompt_cache"):
        return None
    if not ref_wav and not prompt_wav:
        return None

    key_wav = ref_wav or prompt_wav or ""
    mtime = os.path.getmtime(key_wav) if os.path.exists(key_wav) else 0.0
    cache_key = (str(ref_wav or ""), str(prompt_wav or "") + "|" + str(prompt_text or ""), mtime)
    if cache_key in _VOX_PROMPT_CACHE:
        return _VOX_PROMPT_CACHE[cache_key]

    # Trim reference WAV to <= 5.5s for faster attention prefix without hurting clone identity
    use_ref = ref_wav
    tmp_trim: Path | None = None
    if ref_wav and os.path.exists(ref_wav):
        try:
            info = sf.info(ref_wav)
            if info.duration > 5.8:
                y, sr = sf.read(ref_wav, dtype="float32")
                tmp_trim = CACHE_DIR / f"vox_ref_trim_{abs(hash(ref_wav)) % 100000}.wav"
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


def _compute_adaptive_edge_rate(text: str, seg: Segment | None, base_rate: int = 0) -> int:
    """
    Gently adapt native neural speaking rate (+0% to +16% or -6%) so translated dialogue
    fits the script duration organically before any post time-stretching is needed.
    """
    if seg is None or seg.end <= seg.start:
        return int(base_rate)
    slot = max(0.4, seg.end - seg.start)
    # Estimate natural spoken duration based on script density (CJK/Khmer/Latin)
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return int(base_rate)
    cjk_count = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", clean))
    khmer_count = len(re.findall(r"[\u1780-\u17FF]", clean))
    if cjk_count > len(clean) * 0.4:
        est_sec = max(0.45, len(clean) / 4.8)
    elif khmer_count > len(clean) * 0.4:
        est_sec = max(0.55, len(clean) / 14.5)
    else:
        est_sec = max(0.5, len(clean) / 15.0)

    ratio = est_sec / slot
    delta = 0
    if ratio > 1.18:
        delta = min(16, int(round((ratio - 1.05) * 28)))
    elif ratio < 0.65 and slot > 2.2:
        delta = -5
    return max(-15, min(22, int(base_rate) + delta))


def _synthesize_with_voxcpm2(
    text: str,
    speaker: SpeakerProfile,
    out_wav: Path,
    settings: AppSettings,
    template: VoiceTemplate | None = None,
) -> tuple[Path, str]:
    """Generate natural multilingual cloned/designed speech via VoxCPM2."""
    model, device_used = get_voxcpm2_model(settings)
    update_model_status("voxcpm2", True, settings.voxcpm2_model_id, device_used, "synthesizing")

    ref_wav = (template.reference_audio_path if template and template.reference_audio_path else speaker.reference_audio_path)
    ref_text = (template.reference_text if template and template.reference_text else speaker.reference_text) or ""
    vox_mode = template.voxcpm_mode if template else speaker.voxcpm_mode
    style_prompt = (template.style_prompt if template and template.style_prompt else speaker.voxcpm_style_prompt) or ""
    cfg_val = float(template.cfg_value if template else settings.voxcpm2_cfg_value)
    steps = int(template.inference_timesteps if template else settings.voxcpm2_inference_timesteps)

    has_ref = bool(ref_wav and os.path.exists(ref_wav))
    chunks = split_long_speech_text(text, max_chars=180)
    if not chunks:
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
                # Only prepend style cue if user customized it beyond generic default (preserves natural multilingual cloning!)
                sp_clean = style_prompt.strip()
                if sp_clean and sp_clean.lower() not in _DEFAULT_STYLE_PROMPTS:
                    gen_text = f"({sp_clean}) {chunk}"
            else:
                # Voice Design mode using natural-language gender/style prompt
                desc = style_prompt.strip() or (
                    "natural clear female voice, warm conversational tone"
                    if speaker.gender == "female"
                    else "natural clear male voice, warm conversational tone"
                )
                gen_text = f"({desc}) {chunk}"

            def _call_generate(mdl, txt, kw):
                import torch

                tts = getattr(mdl, "tts_model", None)
                # Fast path: reuse cached speaker prompt embedding + disable wasteful 4x retry loops + tight max_len!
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
            full_audio = (full_audio / peak) * 0.92

        # Fast in-memory C-based soxr resample (avoids spawning FFmpeg subprocess per segment!)
        target_sr = int(settings.audio_sample_rate or 24000)
        if sample_rate != target_sr and len(full_audio) > 0:
            full_audio = soxr.resample(full_audio, sample_rate, target_sr, quality="HQ").astype(np.float32)

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_wav), full_audio, target_sr)

        return out_wav, f"voxcpm2 ({device_used}, {vox_mode})"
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
    has_latin = bool(re.search(r"[A-Za-z]", text))

    if preferred_voice.startswith("km-KH"):
        if has_chinese and not has_khmer:
            return "zh-CN-XiaoxiaoNeural" if is_female else "zh-CN-YunxiNeural"
        if has_latin and not has_khmer:
            return "en-US-JennyNeural" if is_female else "en-US-GuyNeural"
    elif preferred_voice.startswith("en-"):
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
    for attempt in range(1, 4):
        try:
            comm = edge_tts.Communicate(clean, voice_id, rate=rate_str, pitch=pitch_str)
            await comm.save(str(out_mp3))
            if out_mp3.exists() and out_mp3.stat().st_size > 120:
                return True
        except Exception:
            await asyncio.sleep(0.5 * attempt)
    return False


def _synthesize_with_edge_tts(
    text: str,
    speaker: SpeakerProfile,
    target_language: str,
    out_wav: Path,
    settings: AppSettings,
    template: VoiceTemplate | None = None,
    seg: Segment | None = None,
) -> tuple[Path, str]:
    fallback_id = (
        (template.fallback_voice_id if template and template.fallback_voice_id else speaker.fallback_voice_id)
        or FALLBACK_VOICE_POOLS.get(target_language, FALLBACK_VOICE_POOLS["en"])[speaker.gender][0]["id"]
    )
    voice_id = _resolve_script_safe_edge_voice(text, str(fallback_id), speaker.gender)
    adaptive_rate = _compute_adaptive_edge_rate(text, seg, speaker.rate_percent)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_wav.with_suffix(".edge.mp3")
    ok = _run_async(_edge_tts_save(text, voice_id, adaptive_rate, speaker.pitch_shift_hz, tmp_mp3))
    if not ok:
        raise RuntimeError(f"Edge-TTS failed synthesizing with voice {voice_id}")

    target_sr = int(settings.audio_sample_rate or 24000)
    run_ffmpeg_simple(
        ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", str(target_sr), "-ac", "1", str(out_wav)],
        "Edge-TTS wav decode failed",
    )
    tmp_mp3.unlink(missing_ok=True)
    return out_wav, f"edge_tts ({voice_id})"


# ---------------------------------------------------------------------------
# Unified Voice Synthesis Entry Points
# ---------------------------------------------------------------------------
def synthesize_segment_voice(
    seg: Segment,
    speaker: SpeakerProfile,
    target_language: str,
    voices_dir: Path,
    settings: AppSettings,
    template: VoiceTemplate | None = None,
) -> tuple[Path, float, str]:
    """
    Synthesize a single segment using VoxCPM2 as primary engine.
    If VoxCPM2 does not support a language or fails, falls back cleanly ONLY when
    configured (`voxcpm2_allow_fallback=True`) and explicitly reports the fallback reason.
    """
    text = (seg.translated_text or seg.original_text or "").strip()
    if not text:
        raise ValueError(f"Segment {seg.id} has no text to synthesize.")

    out_wav = voices_dir / f"seg_{seg.id:04d}.wav"
    want_engine = template.engine if template else (speaker.voice_engine or settings.voxcpm2_prefer_engine)
    lang_vox_ok = bool(LANGUAGES.get(target_language, {}).get("voxcpm2", True))

    engine_used = ""
    if want_engine == "voxcpm2" and lang_vox_ok:
        try:
            _, engine_used = _synthesize_with_voxcpm2(text, speaker, out_wav, settings, template)
        except Exception as exc:
            log.warning("VoxCPM2 synthesis failed for segment %d: %s", seg.id, exc)
            if not settings.voxcpm2_allow_fallback:
                raise RuntimeError(f"VoxCPM2 failed (fallback disabled): {exc}") from exc
            _, fb_tag = _synthesize_with_edge_tts(text, speaker, target_language, out_wav, settings, template, seg=seg)
            engine_used = f"{fb_tag} [fallback: VoxCPM2 unavailable]"
    else:
        _, fb_tag = _synthesize_with_edge_tts(text, speaker, target_language, out_wav, settings, template, seg=seg)
        reason = "language unsupported by VoxCPM2" if (want_engine == "voxcpm2" and not lang_vox_ok) else "selected"
        engine_used = f"{fb_tag} [{reason}]"

    info = sf.info(str(out_wav))
    duration = round(float(info.duration), 3)
    return out_wav, duration, engine_used


def synthesize_speaker_preview(
    speaker: SpeakerProfile,
    sample_text: str,
    target_language: str,
    preview_wav: Path,
    settings: AppSettings,
    template: VoiceTemplate | None = None,
) -> tuple[Path, str]:
    dummy_seg = Segment(id=0, speaker_id=speaker.speaker_id, start=0.0, end=3.0, translated_text=sample_text)
    want_engine = template.engine if template else (speaker.voice_engine or settings.voxcpm2_prefer_engine)
    if want_engine == "voxcpm2":
        try:
            return _synthesize_with_voxcpm2(sample_text, speaker, preview_wav, settings, template)
        except Exception as exc:
            if not settings.voxcpm2_allow_fallback:
                raise
            path, fb_tag = _synthesize_with_edge_tts(sample_text, speaker, target_language, preview_wav, settings, template)
            return path, f"{fb_tag} [fallback: {str(exc)[:60]}]"
    return _synthesize_with_edge_tts(sample_text, speaker, target_language, preview_wav, settings, template)


async def _edge_tts_batch_parallel(
    tasks: list[tuple[Segment, SpeakerProfile, VoiceTemplate | None, Path]],
    target_language: str,
    target_sr: int,
    max_concurrent: int = 8,
    on_one_done: Callable[[int], None] | None = None,
) -> dict[int, tuple[Path, float, str] | Exception]:
    """Synthesize up to 8 Edge-TTS segments concurrently in a single event loop (8x faster!)."""
    sem = asyncio.Semaphore(max_concurrent)
    results: dict[int, tuple[Path, float, str] | Exception] = {}

    async def _run_one(seg: Segment, spk: SpeakerProfile, tpl: VoiceTemplate | None, out_wav: Path):
        async with sem:
            try:
                text = (seg.translated_text or seg.original_text or "").strip()
                fallback_id = (
                    (tpl.fallback_voice_id if tpl and tpl.fallback_voice_id else spk.fallback_voice_id)
                    or FALLBACK_VOICE_POOLS.get(target_language, FALLBACK_VOICE_POOLS["en"])[spk.gender][0]["id"]
                )
                voice_id = _resolve_script_safe_edge_voice(text, str(fallback_id), spk.gender)
                adaptive_rate = _compute_adaptive_edge_rate(text, seg, spk.rate_percent)
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                tmp_mp3 = out_wav.with_suffix(".edge.mp3")
                ok = await _edge_tts_save(text, voice_id, adaptive_rate, spk.pitch_shift_hz, tmp_mp3)
                if not ok:
                    raise RuntimeError(f"Edge-TTS failed synthesizing with voice {voice_id}")
                # Decode mp3 -> wav in threadpool so event loop never blocks
                await asyncio.to_thread(
                    run_ffmpeg_simple,
                    ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", str(target_sr), "-ac", "1", str(out_wav)],
                    "Edge-TTS wav decode failed",
                )
                tmp_mp3.unlink(missing_ok=True)
                dur = round(float(sf.info(str(out_wav)).duration), 3)
                results[seg.id] = (out_wav, dur, f"edge_tts ({voice_id}) [parallel]")
            except Exception as exc:
                results[seg.id] = exc
            finally:
                if on_one_done:
                    on_one_done(seg.id)

    await asyncio.gather(*(_run_one(seg, spk, tpl, wav) for seg, spk, tpl, wav in tasks))
    return results


def build_speaker_from_character(
    char_id: str,
    voice_engine: str | None = None,
    fallback_lang: str = "km",
) -> SpeakerProfile:
    """Create a SpeakerProfile from SQLite Voice Character Library (with static fallback)."""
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
    Returns (wav_path, engine_used, text_spoken, from_cache).
    """
    from studio.voice_library import VOICE_PREVIEWS_DIR, get_character, mark_character_used, update_character

    char = get_character(char_id)
    if not char:
        raise ValueError(f"Unknown voice character: {char_id}")

    sample = (custom_text or "").strip() or str(char.get("sample_text") or "Hello, this is a voice preview.")
    use_default_sample = not (custom_text or "").strip()
    safe_eng = "voxcpm2" if (engine or char.get("engine")) == "voxcpm2" else "edge_tts"

    VOICE_PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)
    if use_default_sample:
        out_wav = VOICE_PREVIEWS_DIR / f"{char_id}_{safe_eng}.wav"
        if not force_regen and out_wav.exists() and out_wav.stat().st_size > 1500:
            mark_character_used(char_id)
            return out_wav, f"{safe_eng} (cached)", sample, True
    else:
        out_wav = VOICE_PREVIEWS_DIR / f"{char_id}_{safe_eng}_custom.wav"

    spk = build_speaker_from_character(char_id, voice_engine=safe_eng, fallback_lang=str(char["language"]))
    # Respect character-specific VoxCPM2 consistency & quality_steps during preview!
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
) -> tuple[list[Segment], dict[str, Any]]:
    spk_map = {s.speaker_id: s for s in speakers}
    default_spk = speakers[0] if speakers else SpeakerProfile(speaker_id="SPEAKER_01", display_name="Speaker 1")

    vox_count = 0
    fb_count = 0
    err_count = 0

    pending_vox: list[tuple[Segment, SpeakerProfile, VoiceTemplate | None]] = []
    pending_edge: list[tuple[Segment, SpeakerProfile, VoiceTemplate | None, Path]] = []
    lang_vox_ok = bool(LANGUAGES.get(target_language, {}).get("voxcpm2", True))

    use_single = voice_mode == "single" and single_voice_speaker is not None

    for seg in segments:
        if only_missing and seg.voice_audio_path and os.path.exists(seg.voice_audio_path) and seg.status == "voiced":
            continue
        if use_single:
            spk = single_voice_speaker
            tpl = None
        else:
            spk = spk_map.get(seg.speaker_id, default_spk)
            tpl = templates_map.get(spk.voice_template_id) if spk.voice_template_id else None
        want_engine = tpl.engine if tpl else (spk.voice_engine or settings.voxcpm2_prefer_engine)
        if want_engine == "voxcpm2" and lang_vox_ok:
            pending_vox.append((seg, spk, tpl))
        else:
            pending_edge.append((seg, spk, tpl, voices_dir / f"seg_{seg.id:04d}.wav"))

    total = max(1, len(pending_vox) + len(pending_edge))
    done = 0

    # 1. Fast parallel batch for all Edge-TTS segments (8x faster!)
    if pending_edge:
        if progress_cb:
            progress_cb(5.0, f"Synthesizing {len(pending_edge)} neural voice segments in parallel...")
        target_sr = int(settings.audio_sample_rate or 24000)

        def _on_edge_done(_seg_id: int):
            nonlocal done
            done += 1
            if progress_cb:
                progress_cb(round((done / total) * 100.0, 1), f"Generated {done}/{total} voice clips (parallel)")

        edge_res = _run_async(_edge_tts_batch_parallel(pending_edge, target_language, target_sr, 8, _on_edge_done))
        for seg, spk, _, _ in pending_edge:
            outcome = edge_res.get(seg.id)
            if isinstance(outcome, Exception) or outcome is None:
                seg.status = "error"
                seg.error_message = str(outcome)
                err_count += 1
            else:
                wav_path, dur, engine_tag = outcome
                seg.voice_audio_path = str(wav_path)
                seg.voice_duration = dur
                seg.voice_engine_used = engine_tag
                seg.voice_assignment = f"{spk.voice_engine}:{spk.speaker_id}"
                seg.status = "voiced"
                seg.error_message = None
                fb_count += 1

    # 2. Sequential GPU-safe VoxCPM2 generation (with explicit download notice if model isn't cached yet)
    if pending_vox:
        cache_info = check_hf_model_cached(settings.voxcpm2_model_id or "openbmb/VoxCPM2", settings.model_storage_dir)
        if not cache_info["cached"] and progress_cb:
            progress_cb(
                round((done / total) * 100.0, 1),
                "Downloading VoxCPM2 weights (~4.7GB, one-time) — please wait...",
            )
        elif progress_cb:
            progress_cb(round((done / total) * 100.0, 1), "Loading VoxCPM2 onto GPU...")

        for seg, spk, tpl in pending_vox:
            if cancel_check and cancel_check():
                raise RuntimeError("Voice generation cancelled by user.")
            seg.status = "synthesizing"
            seg.error_message = None
            if progress_cb:
                progress_cb(round((done / total) * 100.0, 1), f"VoxCPM2 cloning {done + 1}/{total} ({spk.display_name})")
            try:
                wav_path, dur, engine_tag = synthesize_segment_voice(seg, spk, target_language, voices_dir, settings, tpl)
                seg.voice_audio_path = str(wav_path)
                seg.voice_duration = dur
                seg.voice_engine_used = engine_tag
                seg.voice_assignment = f"{spk.voice_engine}:{spk.speaker_id}"
                seg.status = "voiced"
                if engine_tag.startswith("voxcpm2"):
                    vox_count += 1
                else:
                    fb_count += 1
            except Exception as exc:
                seg.status = "error"
                seg.error_message = str(exc)
                err_count += 1
                log.error("Segment %d voice synthesis error: %s", seg.id, exc)
            done += 1

    if progress_cb:
        progress_cb(100.0, f"Voice generation done: {vox_count} VoxCPM2, {fb_count} fallback, {err_count} errors.")

    return segments, {"voxcpm2_segments": vox_count, "fallback_segments": fb_count, "errors": err_count}
