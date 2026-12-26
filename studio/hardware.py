"""System hardware telemetry, GPU/NVENC probing, model cache checks, and compatibility diagnostics."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from studio.config import APP_ROOT, STUDIO_DATA_DIR, WHISPER_MODELS
from studio.logging_utils import get_logger

log = get_logger("hardware")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_NVENC_CACHE: dict[str, bool] = {}
_NVENC_LOCK = threading.Lock()
_LOADED_MODELS_STATE: dict[str, dict[str, Any]] = {
    "whisper": {"loaded": False, "model": None, "device": None, "status": "idle"},
    "voxcpm2": {"loaded": False, "model": None, "device": None, "status": "idle"},
    "demucs": {"loaded": False, "model": None, "device": None, "status": "idle"},
}
_MODELS_LOCK = threading.Lock()


def update_model_status(key: str, loaded: bool, model: str | None = None, device: str | None = None, status: str = "idle") -> None:
    with _MODELS_LOCK:
        _LOADED_MODELS_STATE[key] = {
            "loaded": loaded,
            "model": model,
            "device": device,
            "status": status,
        }


def get_loaded_models_status() -> dict[str, dict[str, Any]]:
    with _MODELS_LOCK:
        return {k: dict(v) for k, v in _LOADED_MODELS_STATE.items()}


def query_nvidia_smi() -> dict[str, Any] | None:
    """Query NVIDIA GPU telemetry via nvidia-smi (does not require torch to be loaded)."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
            creationflags=_NO_WINDOW,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None
        first_line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            return None
        used_mb = float(parts[2])
        free_mb = float(parts[3])
        total_mb = float(parts[4])
        util = float(parts[1]) if parts[1].replace(".", "", 1).isdigit() else 0.0
        temp = float(parts[5]) if len(parts) > 5 and parts[5].replace(".", "", 1).isdigit() else 0.0
        driver = parts[6] if len(parts) > 6 else ""
        return {
            "available": True,
            "name": parts[0],
            "utilization_percent": round(util, 1),
            "vram_used_mb": round(used_mb, 1),
            "vram_free_mb": round(free_mb, 1),
            "vram_total_mb": round(total_mb, 1),
            "vram_used_percent": round((used_mb / total_mb) * 100.0, 1) if total_mb > 0 else 0.0,
            "temperature_c": round(temp, 1),
            "driver_version": driver,
        }
    except Exception as exc:
        log.debug("nvidia-smi query failed: %s", exc)
        return None


def probe_nvenc_encoder(codec: str = "h264_nvenc") -> bool:
    """Verify whether FFmpeg can actually encode with a hardware encoder (NVENC / QSV / AMF)."""
    with _NVENC_LOCK:
        if codec in _NVENC_CACHE:
            return _NVENC_CACHE[codec]

    if shutil.which("ffmpeg") is None:
        with _NVENC_LOCK:
            _NVENC_CACHE[codec] = False
        return False
    if codec.endswith("_nvenc") and query_nvidia_smi() is None:
        with _NVENC_LOCK:
            _NVENC_CACHE[codec] = False
        return False

    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.1",
                "-c:v",
                codec,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            creationflags=_NO_WINDOW,
        )
        ok = res.returncode == 0
    except Exception:
        ok = False

    with _NVENC_LOCK:
        _NVENC_CACHE[codec] = ok
    log.info("Hardware encoder probe %s: %s", codec, "AVAILABLE" if ok else "unavailable")
    return ok


def detect_best_hw_encoder(prefer_hevc: bool = False) -> str:
    """Probe NVIDIA NVENC, Intel QSV, and AMD AMF hardware encoders, falling back to CPU."""
    order = (
        ("hevc_nvenc", "hevc_qsv", "hevc_amf", "libx265")
        if prefer_hevc
        else ("h264_nvenc", "h264_qsv", "h264_amf", "libx264")
    )
    for enc in order[:-1]:
        if probe_nvenc_encoder(enc):
            return enc
    return order[-1]


def get_system_metrics(active_render_speed: str = "", queue_count: int = 0) -> dict[str, Any]:
    """Return real-time CPU, RAM, GPU, VRAM, Disk, and AI model status."""
    cpu_pct = psutil.cpu_percent(interval=None)
    vm = psutil.virtual_memory()

    try:
        disk = psutil.disk_usage(str(STUDIO_DATA_DIR))
        disk_info = {
            "total_gb": round(disk.total / (1024**3), 2),
            "used_gb": round(disk.used / (1024**3), 2),
            "free_gb": round(disk.free / (1024**3), 2),
            "percent": round(disk.percent, 1),
        }
    except Exception:
        disk_info = {"total_gb": 0, "used_gb": 0, "free_gb": 0, "percent": 0}

    gpu = query_nvidia_smi() or {
        "available": False,
        "name": "No NVIDIA GPU detected (CPU Mode)",
        "utilization_percent": 0.0,
        "vram_used_mb": 0.0,
        "vram_free_mb": 0.0,
        "vram_total_mb": 0.0,
        "vram_used_percent": 0.0,
        "temperature_c": 0.0,
        "driver_version": "",
    }

    return {
        "timestamp": time.time(),
        "cpu_percent": round(cpu_pct, 1),
        "cpu_cores": psutil.cpu_count(logical=True) or 4,
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_percent": round(vm.percent, 1),
        "gpu": gpu,
        "disk": disk_info,
        "render_speed": active_render_speed,
        "queue_count": queue_count,
        "models": get_loaded_models_status(),
    }


def _find_hf_cache_dir(custom_model_dir: str = "") -> Path:
    if custom_model_dir and os.path.isdir(custom_model_dir):
        return Path(custom_model_dir)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def check_hf_model_cached(repo_id: str, custom_model_dir: str = "") -> dict[str, Any]:
    """Check if a HuggingFace repo snapshot has completed model weight files locally."""
    hub_dir = _find_hf_cache_dir(custom_model_dir)
    folder_name = "models--" + repo_id.replace("/", "--")
    repo_dir = hub_dir / folder_name
    snapshots = repo_dir / "snapshots"
    if snapshots.is_dir():
        snaps = [p for p in snapshots.iterdir() if p.is_dir()]
        if snaps:
            snap_dir = snaps[0]
            snap_size = 0
            has_weights = False
            for root, _, files in os.walk(snap_dir):
                for fn in files:
                    fp = os.path.join(root, fn)
                    try:
                        sz = os.path.getsize(fp)
                        snap_size += sz
                        if fn.endswith((".safetensors", ".bin", ".pt", ".pth", ".onnx")) and sz > 5 * 1024 * 1024:
                            has_weights = True
                    except OSError:
                        pass
            # If the snapshot folder itself already contains complete weights, ignore stale .incomplete blobs
            has_incomplete = False
            if not has_weights:
                blobs_dir = repo_dir / "blobs"
                if blobs_dir.is_dir():
                    has_incomplete = any(f.name.endswith(".incomplete") for f in blobs_dir.iterdir())
            return {
                "cached": has_weights,
                "partial": has_incomplete and not has_weights,
                "path": str(snap_dir),
                "size_mb": round(snap_size / (1024 * 1024), 1),
            }
    return {"cached": False, "partial": False, "path": "", "size_mb": 0.0}


def recommend_hardware_config() -> dict[str, Any]:
    """Automatically recommend optimal AI and rendering settings based on detected hardware."""
    gpu = query_nvidia_smi()
    vm = psutil.virtual_memory()
    ram_gb = vm.total / (1024**3)
    has_torch_cuda = False
    try:
        import torch

        has_torch_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_torch_cuda = False

    has_nvenc = probe_nvenc_encoder("h264_nvenc")

    if gpu and gpu["available"]:
        vram_gb = gpu["vram_total_mb"] / 1024.0
        if vram_gb >= 10.0:
            whisper = "large-v3"
            vox_dev = "cuda" if has_torch_cuda else "cpu"
            tier = "High-End GPU"
        elif vram_gb >= 5.5:
            whisper = "large-v3-turbo"
            vox_dev = "cuda" if has_torch_cuda else "cpu"
            tier = "Mid-Range GPU (6-8GB VRAM Optimized)"
        else:
            whisper = "small"
            vox_dev = "cpu"
            tier = "Entry GPU (4GB VRAM — CPU Voice Mode)"
        return {
            "tier": tier,
            "ai_device": "cuda" if has_torch_cuda else "cpu",
            "whisper_model": whisper,
            "whisper_compute_type": "int8_float16" if vram_gb >= 5.5 else "int8",
            "voxcpm2_device": vox_dev,
            "voxcpm2_optimize": False if os.name == "nt" else True,
            "video_encoder": "h264_nvenc" if has_nvenc else "libx264",
            "unload_whisper_before_voxcpm2": vram_gb < 9.5,
        }

    return {
        "tier": "CPU Only" if ram_gb >= 12 else "Low-Memory CPU",
        "ai_device": "cpu",
        "whisper_model": "small" if ram_gb >= 12 else "base",
        "whisper_compute_type": "int8",
        "voxcpm2_device": "cpu",
        "voxcpm2_optimize": False,
        "video_encoder": "libx264",
        "unload_whisper_before_voxcpm2": True,
    }


def run_system_diagnostics(custom_model_dir: str = "") -> dict[str, Any]:
    """Comprehensive diagnostic check to confirm whether the PC can run all required AI models."""
    checks: list[dict[str, Any]] = []

    # 1. Python version
    py_ver = platform.python_version()
    py_ok = sys.version_info >= (3, 10)
    checks.append({
        "name": "Python Runtime",
        "status": "ok" if py_ok else "warn",
        "detail": f"Python {py_ver} ({platform.architecture()[0]})",
        "advice": "" if py_ok else "Python 3.10-3.12 recommended for VoxCPM2 & PyTorch.",
    })

    # 2. FFmpeg & FFprobe
    ffmpeg_path = shutil.which("ffmpeg")
    ffprobe_path = shutil.which("ffprobe")
    ffmpeg_ver = ""
    has_rubberband = False
    if ffmpeg_path:
        try:
            r = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=4, creationflags=_NO_WINDOW)
            first = r.stdout.splitlines()[0] if r.stdout else ""
            ffmpeg_ver = first
            has_rubberband = "--enable-librubberband" in r.stdout
        except Exception:
            pass
    checks.append({
        "name": "FFmpeg & FFprobe",
        "status": "ok" if (ffmpeg_path and ffprobe_path) else "error",
        "detail": ffmpeg_ver or "Not found in PATH",
        "advice": "" if ffmpeg_path else "Install FFmpeg: winget install Gyan.FFmpeg",
    })

    # 3. GPU & CUDA
    gpu = query_nvidia_smi()
    torch_info = "Not installed"
    torch_cuda = False
    try:
        import torch

        torch_cuda = bool(torch.cuda.is_available())
        torch_info = f"PyTorch {torch.__version__} (CUDA {'available: ' + torch.cuda.get_device_name(0) if torch_cuda else 'not available'})"
    except Exception:
        pass

    checks.append({
        "name": "NVIDIA GPU & PyTorch CUDA",
        "status": "ok" if (gpu and torch_cuda) else ("warn" if gpu else "warn"),
        "detail": f"{gpu['name']} ({gpu['vram_total_mb']:.0f} MB VRAM) | {torch_info}" if gpu else f"No NVIDIA GPU | {torch_info}",
        "advice": "" if (not gpu or torch_cuda) else "Install CUDA PyTorch: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124",
    })

    # 4. Hardware Video Encoding (NVENC)
    nvenc_h264 = probe_nvenc_encoder("h264_nvenc")
    nvenc_hevc = probe_nvenc_encoder("hevc_nvenc")
    checks.append({
        "name": "GPU Video Encoding (NVENC)",
        "status": "ok" if nvenc_h264 else "info",
        "detail": f"H.264 NVENC: {'Ready' if nvenc_h264 else 'CPU fallback'} | HEVC NVENC: {'Ready' if nvenc_hevc else 'CPU fallback'}",
        "advice": "" if nvenc_h264 else "CPU libx264 encoder will be used automatically.",
    })

    # 5. Faster-Whisper & CTranslate2
    fw_ok = importlib.util.find_spec("faster_whisper") is not None
    ct2_cuda = False
    try:
        import ctranslate2

        ct2_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        pass
    checks.append({
        "name": "Speech Recognition (Faster-Whisper)",
        "status": "ok" if fw_ok else "error",
        "detail": f"Installed | CTranslate2 CUDA: {'Ready' if ct2_cuda else 'CPU mode'}",
        "advice": "" if fw_ok else "Install: pip install faster-whisper",
    })

    # 6. VoxCPM2 Package & Model Cache
    vox_pkg = importlib.util.find_spec("voxcpm") is not None
    vox_cache = check_hf_model_cached("openbmb/VoxCPM2", custom_model_dir)
    checks.append({
        "name": "VoxCPM2 Voice Cloning Engine",
        "status": "ok" if (vox_pkg and vox_cache["cached"]) else ("warn" if vox_pkg or vox_cache["cached"] else "warn"),
        "detail": f"Package: {'Installed' if vox_pkg else 'Missing'} | Model Cache: {'Cached (' + str(vox_cache['size_mb']) + ' MB)' if vox_cache['cached'] else 'Will download on first use'}",
        "advice": "" if vox_pkg else "Install VoxCPM2: pip install voxcpm (Python 3.10-3.12 + PyTorch required)",
    })

    # 7. Compatible Fallback TTS (Edge-TTS)
    edge_ok = importlib.util.find_spec("edge_tts") is not None
    checks.append({
        "name": "Fallback Voice Engine (Edge-TTS)",
        "status": "ok" if edge_ok else "warn",
        "detail": "Ready (Multilingual Neural Fallback)" if edge_ok else "Not installed",
        "advice": "" if edge_ok else "Install: pip install edge-tts",
    })

    # 8. Stem Separation (Demucs + FFmpeg fallback)
    demucs_ok = importlib.util.find_spec("demucs") is not None
    checks.append({
        "name": "Audio Stem Separation (Vocals/BGM)",
        "status": "ok" if demucs_ok else "info",
        "detail": "Demucs AI Separator Ready" if demucs_ok else "FFmpeg Studio Spectral Separator Active (Demucs optional)",
        "advice": "" if demucs_ok else "Optional: pip install demucs for AI vocal separation.",
    })

    # 9. Pitch-Preserving Time Stretch (librubberband)
    checks.append({
        "name": "Voice Sync Time-Stretch Engine",
        "status": "ok",
        "detail": "FFmpeg librubberband (Pitch-Preserving)" if has_rubberband else "FFmpeg atempo",
        "advice": "",
    })

    # 10. Desktop WebView2
    webview_ok = importlib.util.find_spec("webview") is not None
    checks.append({
        "name": "Desktop Window Shell (pywebview)",
        "status": "ok" if webview_ok else "info",
        "detail": "Native Windows Desktop Window Ready" if webview_ok else "Browser Mode Fallback",
        "advice": "" if webview_ok else "Install: pip install pywebview",
    })

    # Cached models inventory
    models_inventory = [
        {
            "id": "openbmb/VoxCPM2",
            "name": "VoxCPM2 (Primary AI Voice Cloning — 30 Languages)",
            "type": "voice",
            **check_hf_model_cached("openbmb/VoxCPM2", custom_model_dir),
        }
    ]
    for wm in WHISPER_MODELS:
        repo = str(wm.get("hf_repo") or f"Systran/faster-whisper-{wm['id']}")
        models_inventory.append({
            "id": repo,
            "model_key": wm["id"],
            "name": wm["label"],
            "type": "whisper",
            **check_hf_model_cached(repo, custom_model_dir),
        })

    return {
        "system": {
            "os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "python": py_ver,
            "app_root": str(APP_ROOT),
            "ram_gb": round(psutil.virtual_memory().total / (1024**3), 1),
        },
        "recommendation": recommend_hardware_config(),
        "checks": checks,
        "models": models_inventory,
    }
