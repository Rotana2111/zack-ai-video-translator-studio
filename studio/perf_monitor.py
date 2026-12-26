"""
Real-Time Performance Monitoring & Telemetry Engine.

Tracks 100% real measured metrics (NEVER invented or hardcoded):
  - Current active processing stage, elapsed time, and measured ETA
  - Separate per-stage performance stats for:
      transcription | diarization | translation | voice_generation | audio_processing | video_rendering
  - Real-Time Factor (RTF = processing_sec / media_sec) & items/sec
  - Real cache hit rate (hits / (hits + misses)) per stage and overall
  - Live CPU %, RAM GB, GPU %, VRAM MB/%, loaded AI models, and recent errors
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any

from studio.hardware import get_system_metrics

TRACKED_STAGES = (
    "transcription",
    "diarization",
    "translation",
    "voice_generation",
    "audio_processing",
    "video_rendering",
)


class PerformanceMonitor:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_stage: str = "idle"
        self._active_label: str = ""
        self._active_started_at: float = 0.0
        self._active_progress_pct: float = 0.0
        self._stages: dict[str, dict[str, Any]] = {
            st: {
                "runs": 0,
                "last_elapsed_sec": 0.0,
                "total_elapsed_sec": 0.0,
                "last_media_sec": 0.0,
                "last_rtf": 0.0,
                "last_items": 0,
                "last_speed_label": "",
                "peak_vram_mb": 0.0,
                "last_updated": 0.0,
            }
            for st in TRACKED_STAGES
        }
        self._cache: dict[str, dict[str, int]] = {
            "transcription": {"hits": 0, "misses": 0},
            "translation": {"hits": 0, "misses": 0},
            "voice_generation": {"hits": 0, "misses": 0},
        }
        self._errors: deque[dict[str, Any]] = deque(maxlen=40)

    def start_stage(self, stage: str, label: str = "") -> float:
        now = time.perf_counter()
        with self._lock:
            self._active_stage = stage
            self._active_label = label or stage
            self._active_started_at = now
            self._active_progress_pct = 0.0
        return now

    def update_stage_progress(self, progress_pct: float, label: str = "") -> None:
        with self._lock:
            self._active_progress_pct = max(0.0, min(100.0, float(progress_pct)))
            if label:
                self._active_label = label

    def finish_stage(
        self,
        stage: str,
        started_at: float,
        media_sec: float = 0.0,
        items: int = 0,
        speed_label: str = "",
        vram_mb: float = 0.0,
    ) -> dict[str, Any]:
        elapsed = max(0.001, time.perf_counter() - float(started_at))
        rtf = round(elapsed / float(media_sec), 3) if media_sec > 0.05 else 0.0
        eff_speed = speed_label
        if not eff_speed:
            if media_sec > 0.05:
                eff_speed = f"{round(media_sec / elapsed, 2)}x realtime (RTF {rtf})"
            elif items > 0:
                eff_speed = f"{round(items / elapsed, 1)} items/s"
            else:
                eff_speed = f"{elapsed:.2f}s"

        with self._lock:
            if stage not in self._stages:
                self._stages[stage] = {
                    "runs": 0,
                    "last_elapsed_sec": 0.0,
                    "total_elapsed_sec": 0.0,
                    "last_media_sec": 0.0,
                    "last_rtf": 0.0,
                    "last_items": 0,
                    "last_speed_label": "",
                    "peak_vram_mb": 0.0,
                    "last_updated": 0.0,
                }
            rec = self._stages[stage]
            rec["runs"] += 1
            rec["last_elapsed_sec"] = round(elapsed, 3)
            rec["total_elapsed_sec"] = round(rec["total_elapsed_sec"] + elapsed, 3)
            rec["last_media_sec"] = round(float(media_sec), 2)
            rec["last_rtf"] = rtf
            rec["last_items"] = int(items)
            rec["last_speed_label"] = eff_speed
            if vram_mb > rec["peak_vram_mb"]:
                rec["peak_vram_mb"] = round(float(vram_mb), 1)
            rec["last_updated"] = round(time.time(), 2)
            if self._active_stage == stage:
                self._active_stage = "idle"
                self._active_label = ""
                self._active_started_at = 0.0
                self._active_progress_pct = 100.0
            return dict(rec)

    def record_cache(self, stage: str, hits: int = 0, misses: int = 0) -> None:
        with self._lock:
            bucket = self._cache.setdefault(stage, {"hits": 0, "misses": 0})
            bucket["hits"] += max(0, int(hits))
            bucket["misses"] += max(0, int(misses))

    def record_error(self, stage: str, message: str) -> None:
        with self._lock:
            self._errors.appendleft({
                "timestamp": round(time.time(), 2),
                "stage": stage,
                "message": str(message)[:300],
            })

    def reset(self) -> None:
        with self._lock:
            for st in self._stages:
                self._stages[st].update({
                    "runs": 0,
                    "last_elapsed_sec": 0.0,
                    "total_elapsed_sec": 0.0,
                    "last_media_sec": 0.0,
                    "last_rtf": 0.0,
                    "last_items": 0,
                    "last_speed_label": "",
                    "peak_vram_mb": 0.0,
                    "last_updated": 0.0,
                })
            for k in self._cache:
                self._cache[k] = {"hits": 0, "misses": 0}
            self._errors.clear()

    def get_snapshot(self) -> dict[str, Any]:
        sys_m = get_system_metrics()
        with self._lock:
            elapsed_active = round(time.perf_counter() - self._active_started_at, 2) if self._active_started_at > 0 else 0.0
            eta_sec: float | None = None
            if self._active_stage != "idle" and self._active_progress_pct >= 5.0 and elapsed_active > 0.2:
                rem_ratio = (100.0 - self._active_progress_pct) / self._active_progress_pct
                eta_sec = round(max(0.0, elapsed_active * rem_ratio), 1)

            total_hits = sum(c["hits"] for c in self._cache.values())
            total_misses = sum(c["misses"] for c in self._cache.values())
            total_lookups = total_hits + total_misses
            hit_rate = round((total_hits / float(total_lookups)) * 100.0, 1) if total_lookups > 0 else 0.0

            per_stage_cache = {}
            for k, v in self._cache.items():
                tot = v["hits"] + v["misses"]
                per_stage_cache[k] = {
                    "hits": v["hits"],
                    "misses": v["misses"],
                    "hit_rate_pct": round((v["hits"] / float(tot)) * 100.0, 1) if tot > 0 else 0.0,
                }

            return {
                "timestamp": time.time(),
                "active": {
                    "stage": self._active_stage,
                    "label": self._active_label,
                    "progress_pct": round(self._active_progress_pct, 1),
                    "elapsed_sec": elapsed_active,
                    "eta_sec": eta_sec,
                },
                "system": sys_m,
                "stages": {k: dict(v) for k, v in self._stages.items()},
                "cache": {
                    "total_hits": total_hits,
                    "total_misses": total_misses,
                    "hit_rate_pct": hit_rate,
                    "by_stage": per_stage_cache,
                },
                "errors": list(self._errors),
            }


perf_monitor = PerformanceMonitor()
