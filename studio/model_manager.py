"""
Intelligent AI Model Lifecycle Manager, VRAM Guard & 3 Processing Profiles.

Responsibilities:
  1. Prevents loading multiple heavy GPU models simultaneously on 6GB-8GB GPUs (e.g. RTX 4050)
     by automatically unloading idle models in LRU order before allocating VRAM.
  2. Tracks real model load times, active precision modes (int8_float16 / float16 / fp32),
     and provides clean manual/automatic unloading (`release_episode_memory`, `unload_all_models`).
  3. Defines the 3 authoritative Processing Profiles (`fast`, `balanced`, `high_quality`)
     consistent across ASR, Translation, Voice Generation, Auto-Fit, and Video Rendering.
  4. Validates required/optional local models at startup with clear missing-model warnings
     and offline readiness status (NEVER silently downloads multi-GB weights without user awareness!).
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Any, Callable

from studio.config import WHISPER_MODELS
from studio.hardware import check_hf_model_cached, get_loaded_models_status, query_nvidia_smi, update_model_status
from studio.logging_utils import get_logger
from studio.models import AppSettings

log = get_logger("model_manager")

# Three Configurable Processing Profiles (Phase 3 Section 3)
PROCESSING_PROFILES: dict[str, dict[str, Any]] = {
    "fast": {
        "id": "fast",
        "label": "Fast Mode",
        "description": "Optimized inference, single-pass VAD, higher TTS concurrency, smart cache reuse.",
        "asr_mode": "fast",
        "asr_beam_size": 1,
        "run_translation_repair": False,
        "tts_concurrency": 10,
        "render_profile": "fast_preview",
        "tradeoff_note": "Skips Pass-2 ASR gap recovery & automatic translation fallback repair to maximize speed.",
    },
    "balanced": {
        "id": "balanced",
        "label": "Balanced Mode",
        "description": "Best practical speed + studio quality: 2-pass ASR, translation QA/repair, Timeline Lock.",
        "asr_mode": "balanced",
        "asr_beam_size": 3,
        "run_translation_repair": True,
        "tts_concurrency": 8,
        "render_profile": "balanced",
        "tradeoff_note": "Recommended default for daily video translation & dubbing.",
    },
    "high_quality": {
        "id": "high_quality",
        "label": "High Quality Mode",
        "description": "Maximum accuracy: beam=5 full 2-pass ASR + gap recovery, 5-level translation repair, full QC.",
        "asr_mode": "high_accuracy",
        "asr_beam_size": 5,
        "run_translation_repair": True,
        "tts_concurrency": 6,
        "render_profile": "high_quality",
        "tradeoff_note": "Prioritizes highest transcription completeness, translation QA & studio audio polish.",
    },
}

# Approximate VRAM budgets (MB) for smart eviction on 6GB-8GB GPUs
_MODEL_EST_VRAM_MB: dict[str, int] = {
    "whisper": 2400,
    "ast": 450,
    "ecapa": 380,
    "wav2vec2": 1350,
    "demucs": 1600,
    "voxcpm2": 3900,
}

# Catalog of external HuggingFace models inspected at startup (kept outside EXE!)
EXTERNAL_MODELS_CATALOG: list[dict[str, Any]] = [
    {
        "key": "whisper_turbo",
        "name": "Faster-Whisper Large-v3-Turbo (Multilingual ASR)",
        "repo_id": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "required": True,
        "approx_size_mb": 1600,
        "offline_capable": True,
    },
    {
        "key": "whisper_khmer",
        "name": "Whisper Khmer Specialist (Khmer ASR)",
        "repo_id": "PhanithLIM/whisper-small-khmer-ct2",
        "required": False,
        "approx_size_mb": 480,
        "offline_capable": True,
    },
    {
        "key": "mit_ast",
        "name": "MIT AST AudioSet (Speech vs Music/SFX Gate)",
        "repo_id": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "required": False,
        "approx_size_mb": 340,
        "offline_capable": True,
    },
    {
        "key": "ecapa_tdnn",
        "name": "SpeechBrain ECAPA-TDNN (Speaker Diarization)",
        "repo_id": "speechbrain/spkrec-ecapa-voxceleb",
        "required": False,
        "approx_size_mb": 90,
        "offline_capable": True,
    },
    {
        "key": "wav2vec2_gender",
        "name": "Wav2Vec2 Age/Gender Voice Classifier",
        "repo_id": "audeering/wav2vec2-large-robust-24-ft-age-gender",
        "required": False,
        "approx_size_mb": 1200,
        "offline_capable": True,
    },
    {
        "key": "voxcpm2",
        "name": "VoxCPM2 (Secondary Voice Cloning TTS)",
        "repo_id": "openbmb/VoxCPM2",
        "required": False,
        "approx_size_mb": 4500,
        "offline_capable": True,
    },
]


def normalize_profile_key(profile: str | None) -> str:
    p = (profile or "balanced").strip().lower()
    if p in ("high_accuracy", "high_quality", "quality"):
        return "high_quality"
    if p == "fast":
        return "fast"
    return "balanced"


def get_profile_config(profile: str | None) -> dict[str, Any]:
    return dict(PROCESSING_PROFILES[normalize_profile_key(profile)])


class IntelligentModelManager:
    """Central VRAM-aware coordinator for loading, tracking, and unloading AI models safely."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._unloaders: dict[str, Callable[[], None]] = {}
        self._last_used: dict[str, float] = {}
        self._load_times_sec: dict[str, float] = {}

    def register_unloader(self, model_key: str, fn: Callable[[], None]) -> None:
        with self._lock:
            self._unloaders[model_key] = fn

    def mark_loaded(self, model_key: str, load_sec: float = 0.0) -> None:
        with self._lock:
            self._last_used[model_key] = time.time()
            if load_sec > 0:
                self._load_times_sec[model_key] = round(float(load_sec), 3)

    def _get_free_vram_mb(self) -> tuple[float, float]:
        """Return (free_vram_mb, total_vram_mb) using torch.cuda or nvidia-smi."""
        try:
            import torch

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                return round(free_b / (1024 * 1024), 1), round(total_b / (1024 * 1024), 1)
        except Exception:
            pass
        gpu = query_nvidia_smi()
        if gpu and gpu.get("available"):
            return float(gpu.get("vram_free_mb", 0.0)), float(gpu.get("vram_total_mb", 0.0))
        return 0.0, 0.0

    def _cuda_gc(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def prepare_vram_for(
        self,
        target_key: str,
        keep_keys: tuple[str, ...] = (),
        safety_headroom_mb: int = 1600,
    ) -> list[str]:
        """
        Ensure sufficient free GPU VRAM BEFORE loading `target_key`.
        Automatically unloads least-recently-used idle GPU models (never unloading `target_key` or `keep_keys`).
        On <= 8GB GPUs, keeps >= 1.6GB safety headroom so multi-model pipelines never hit OOM.
        Returns list of unloaded model keys.
        """
        free_mb, total_mb = self._get_free_vram_mb()
        if total_mb <= 0:
            return []

        eff_headroom = max(safety_headroom_mb, 1800) if total_mb <= 8500 else safety_headroom_mb
        needed_mb = _MODEL_EST_VRAM_MB.get(target_key, 1200) + eff_headroom
        if free_mb >= needed_mb:
            return []

        # On 6-8GB GPUs, evict other loaded heavy GPU models in LRU order until headroom is safe
        unloaded: list[str] = []
        protected = {target_key, *keep_keys}
        with self._lock:
            candidates = sorted(
                [k for k in self._unloaders.keys() if k not in protected],
                key=lambda k: self._last_used.get(k, 0.0),
            )
            unloader_map = {k: self._unloaders[k] for k in candidates}

        for k in candidates:
            fn = unloader_map.get(k)
            if not fn:
                continue
            try:
                fn()
                unloaded.append(k)
            except Exception as exc:
                log.debug("Model unloader '%s' warning: %s", k, exc)
            self._cuda_gc()
            free_now, _ = self._get_free_vram_mb()
            if free_now >= needed_mb:
                break

        if unloaded:
            free_after, _ = self._get_free_vram_mb()
            log.info(
                "VRAM Guard for '%s': unloaded %s (free VRAM %.0f MB -> %.0f MB / %.0f MB)",
                target_key,
                unloaded,
                free_mb,
                free_after,
                total_mb,
            )
        return unloaded

    def release_episode_memory(self, keep_whisper: bool = True) -> list[str]:
        """
        Release intermediate heavy models (Wav2Vec2, ECAPA, AST, Demucs) between multi-episode runs
        while optionally keeping Whisper warm if VRAM permits!
        """
        _, total_mb = self._get_free_vram_mb()
        keep = ("whisper",) if (keep_whisper and total_mb >= 5500) else ()
        unloaded: list[str] = []
        with self._lock:
            items = [(k, fn) for k, fn in self._unloaders.items() if k not in keep]
        for k, fn in items:
            try:
                fn()
                unloaded.append(k)
            except Exception:
                pass
        self._cuda_gc()
        return unloaded

    def unload_all_models(self) -> list[str]:
        unloaded: list[str] = []
        with self._lock:
            items = list(self._unloaders.items())
        for k, fn in items:
            try:
                fn()
                unloaded.append(k)
            except Exception:
                pass
        self._cuda_gc()
        return unloaded

    def validate_local_models(self, settings: AppSettings) -> dict[str, Any]:
        """
        Validate external AI models at startup or from Settings without triggering downloads.
        Provides clear missing-model warnings & offline readiness info.
        """
        custom_dir = (settings.model_storage_dir or "").strip()
        items: list[dict[str, Any]] = []
        warnings: list[str] = []
        ready_count = 0

        for entry in EXTERNAL_MODELS_CATALOG:
            info = check_hf_model_cached(entry["repo_id"], custom_dir)
            cached = bool(info.get("cached"))
            if cached:
                ready_count += 1
            elif entry["required"]:
                warnings.append(
                    f"Required model '{entry['name']}' is not downloaded locally yet (~{entry['approx_size_mb']} MB). "
                    f"Configure a local model folder in Settings or connect once to download on demand."
                )
            items.append({
                "key": entry["key"],
                "name": entry["name"],
                "repo_id": entry["repo_id"],
                "required": entry["required"],
                "cached": cached,
                "partial": bool(info.get("partial")),
                "size_mb": info.get("size_mb", 0.0),
                "approx_size_mb": entry["approx_size_mb"],
                "path": info.get("path", ""),
                "offline_ready": cached and entry["offline_capable"],
            })

        free_mb, total_mb = self._get_free_vram_mb()
        return {
            "model_storage_dir": custom_dir or "Default HuggingFace Cache (~/.cache/huggingface/hub)",
            "ready_count": ready_count,
            "total_catalog": len(items),
            "offline_ready": all(x["cached"] for x in items if x["required"]),
            "vram_free_mb": free_mb,
            "vram_total_mb": total_mb,
            "load_times_sec": dict(self._load_times_sec),
            "loaded_status": get_loaded_models_status(),
            "warnings": warnings,
            "models": items,
            "profiles": PROCESSING_PROFILES,
        }


model_manager = IntelligentModelManager()
