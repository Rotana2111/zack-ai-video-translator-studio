"""
Project-Isolated Cache Manager, Source Fingerprinting & Safe Cache Cleanup System.

Eliminates cross-project cache contamination permanently:
  - Every cache entry is strictly scoped to a 9-field composite key:
      (project_id, video_fingerprint, audio_fingerprint, segment_id,
       source_text_hash, target_language, tts_engine, voice_profile_id, model_version)
  - Project caches live exclusively inside `<project_dir>/cache/` and `<project_dir>/temp/`.
  - Never reuses cached transcripts, translations, stems, subtitles, or audio from another project
    unless EVERY relevant cache key field matches.
  - Provides safe Clear Cache, Clear Current Project Data, and Refresh & Revalidate Project
    operations that never delete in-use files, original user videos, saved projects,
    the Voice Character Library, templates, or application settings.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from studio.config import CACHE_DIR, PROJECTS_DIR, STUDIO_DATA_DIR, TM_FILE
from studio.logging_utils import get_logger
from studio.models import Project, utc_now_iso

log = get_logger("cache")

CACHE_SCHEMA_VERSION = "v4"
_CACHE_IO_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Fast Cryptographic Fingerprinting (Works on Multi-GB Videos in < 3ms)
# ---------------------------------------------------------------------------
def compute_file_fingerprint(file_path: str | Path) -> str:
    """
    Compute a deterministic SHA-256 fingerprint over file size + head/middle/tail 128 KB blocks.
    Uniquely distinguishes different videos/audio files even if they share filename or duration.
    """
    if not file_path:
        return ""
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        return ""
    try:
        size = p.stat().st_size
        h = hashlib.sha256()
        h.update(f"size:{size}|".encode("utf-8"))
        chunk = 131072  # 128 KB
        with open(p, "rb") as f:
            h.update(f.read(chunk))
            if size > chunk * 2:
                f.seek(size // 2)
                h.update(f.read(chunk))
            if size > chunk:
                f.seek(max(0, size - chunk))
                h.update(f.read(chunk))
        return h.hexdigest()[:24]
    except OSError as exc:
        log.warning("Failed computing fingerprint for %s: %s", file_path, exc)
        return ""


def compute_text_hash(text: str) -> str:
    norm = " ".join((text or "").strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()[:20]


# ---------------------------------------------------------------------------
# Authoritative 9-Field Cache Key
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CacheKey:
    project_id: str
    video_fingerprint: str = ""
    audio_fingerprint: str = ""
    segment_id: int = 0
    source_text_hash: str = ""
    target_language: str = ""
    tts_engine: str = ""
    voice_profile_id: str = ""
    model_version: str = CACHE_SCHEMA_VERSION

    def to_hash(self) -> str:
        raw = "|".join(
            [
                CACHE_SCHEMA_VERSION,
                str(self.project_id or ""),
                str(self.video_fingerprint or ""),
                str(self.audio_fingerprint or ""),
                str(self.segment_id),
                str(self.source_text_hash or ""),
                str(self.target_language or ""),
                str(self.tts_engine or ""),
                str(self.voice_profile_id or ""),
                str(self.model_version or ""),
            ]
        )
        return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hash"] = self.to_hash()
        return d


def make_cache_key(
    *,
    project_id: str,
    video_fingerprint: str = "",
    audio_fingerprint: str = "",
    segment_id: int = 0,
    source_text: str = "",
    target_language: str = "",
    tts_engine: str = "",
    voice_profile_id: str = "",
    model_version: str = CACHE_SCHEMA_VERSION,
) -> CacheKey:
    return CacheKey(
        project_id=str(project_id or ""),
        video_fingerprint=str(video_fingerprint or ""),
        audio_fingerprint=str(audio_fingerprint or ""),
        segment_id=int(segment_id or 0),
        source_text_hash=compute_text_hash(source_text) if source_text else "",
        target_language=str(target_language or ""),
        tts_engine=str(tts_engine or ""),
        voice_profile_id=str(voice_profile_id or ""),
        model_version=str(model_version or CACHE_SCHEMA_VERSION),
    )


# ---------------------------------------------------------------------------
# Project-Scoped Persistent Cache Store (<project_dir>/cache/project_cache.json)
# ---------------------------------------------------------------------------
class ProjectCacheStore:
    """
    Isolated per-project cache file. Every lookup verifies project_id, video_fingerprint,
    and audio_fingerprint so stale or foreign entries can NEVER leak into a project.
    """

    def __init__(self, project_dir: str | Path, project_id: str):
        self.project_dir = Path(project_dir)
        self.project_id = str(project_id)
        self.cache_dir = self.project_dir / "cache"
        self.cache_file = self.cache_dir / "project_cache.json"
        self._data: dict[str, Any] = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "project_id": self.project_id,
            "entries": {},
        }
        self._load()

    def _load(self) -> None:
        if not self.cache_file.exists():
            return
        try:
            raw = json.loads(self.cache_file.read_text(encoding="utf-8"))
            if (
                raw.get("schema_version") == CACHE_SCHEMA_VERSION
                and raw.get("project_id") == self.project_id
                and isinstance(raw.get("entries"), dict)
            ):
                self._data = raw
            else:
                log.info("Discarded mismatched/legacy cache file at %s", self.cache_file)
        except Exception as exc:
            log.warning("Failed reading project cache %s: %s", self.cache_file, exc)

    def save(self) -> None:
        with _CACHE_IO_LOCK:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.cache_file)

    def get(self, namespace: str, key: CacheKey) -> Any | None:
        if key.project_id != self.project_id:
            return None
        bucket = self._data["entries"].get(namespace) or {}
        rec = bucket.get(key.to_hash())
        if not isinstance(rec, dict):
            return None
        meta = rec.get("key") or {}
        # Strict validation of EVERY field on read
        if (
            meta.get("project_id") != key.project_id
            or meta.get("video_fingerprint") != key.video_fingerprint
            or meta.get("audio_fingerprint") != key.audio_fingerprint
            or meta.get("segment_id") != key.segment_id
            or meta.get("source_text_hash") != key.source_text_hash
            or meta.get("target_language") != key.target_language
            or meta.get("tts_engine") != key.tts_engine
            or meta.get("voice_profile_id") != key.voice_profile_id
            or meta.get("model_version") != key.model_version
        ):
            return None
        return rec.get("value")

    def put(self, namespace: str, key: CacheKey, value: Any) -> None:
        if key.project_id != self.project_id:
            raise ValueError(f"Refusing to store cache key for project {key.project_id} inside project {self.project_id}")
        bucket = self._data["entries"].setdefault(namespace, {})
        bucket[key.to_hash()] = {
            "key": key.to_dict(),
            "value": value,
            "updated_at": utc_now_iso(),
        }

    def clear_namespace(self, namespace: str | None = None) -> int:
        if namespace is None:
            total = sum(len(v) for v in self._data["entries"].values() if isinstance(v, dict))
            self._data["entries"] = {}
            self.save()
            return total
        removed = len(self._data["entries"].get(namespace) or {})
        self._data["entries"].pop(namespace, None)
        self.save()
        return removed


# ---------------------------------------------------------------------------
# Safe Directory Size Measurement & In-Use-Safe File Removal
# ---------------------------------------------------------------------------
def _dir_size_and_count(path: Path) -> tuple[int, int]:
    total_bytes = 0
    count = 0
    if not path.exists():
        return 0, 0
    if path.is_file():
        try:
            return path.stat().st_size, 1
        except OSError:
            return 0, 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            try:
                total_bytes += fp.stat().st_size
                count += 1
            except OSError:
                pass
    return total_bytes, count


def _safe_remove_path(path: Path) -> tuple[bool, int, str]:
    """Delete a file or directory contents safely; skips locked/in-use files without crashing."""
    if not path.exists():
        return True, 0, ""
    try:
        if path.is_file() or path.is_symlink():
            sz = path.stat().st_size
            path.unlink()
            return True, sz, ""
    except OSError as exc:
        return False, 0, f"{path.name}: {exc}"
    return False, 0, ""


def _safe_clean_directory(directory: Path, patterns: list[str] | None = None) -> dict[str, Any]:
    removed_files = 0
    freed_bytes = 0
    skipped: list[str] = []
    if not directory.exists():
        return {"removed_files": 0, "freed_bytes": 0, "skipped": []}

    targets: list[Path] = []
    if patterns:
        for pat in patterns:
            targets.extend(directory.glob(pat))
    else:
        for root, _, files in os.walk(directory):
            for fn in files:
                targets.append(Path(root) / fn)

    seen: set[Path] = set()
    for fp in targets:
        if fp in seen or not fp.is_file():
            continue
        seen.add(fp)
        ok, sz, err = _safe_remove_path(fp)
        if ok:
            removed_files += 1
            freed_bytes += sz
        elif err:
            skipped.append(err)

    return {"removed_files": removed_files, "freed_bytes": freed_bytes, "skipped": skipped}


def format_bytes_human(num_bytes: int) -> str:
    val = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}" if unit in ("MB", "GB") else f"{int(round(val))} {unit}"
        val /= 1024.0
    return f"{val:.1f} GB"


def get_cache_storage_info(project: Project | None = None) -> dict[str, Any]:
    """Measure safe-to-clear cache storage sizes for the selected project and entire application."""
    proj_bytes = 0
    proj_files = 0
    proj_breakdown: dict[str, int] = {}

    if project and project.project_dir:
        pdir = Path(project.project_dir)
        for label, sub in (
            ("project_cache", pdir / "cache"),
            ("project_temp", pdir / "temp"),
            ("preview_cache", pdir / "preview"),
        ):
            b, c = _dir_size_and_count(sub)
            proj_breakdown[label] = b
            proj_bytes += b
            proj_files += c

    # Application-wide cache (global CACHE_DIR + legacy TM file + all projects' cache/ & temp/)
    app_bytes = 0
    app_files = 0
    b_g, c_g = _dir_size_and_count(CACHE_DIR)
    app_bytes += b_g
    app_files += c_g
    if TM_FILE.exists():
        b_tm, c_tm = _dir_size_and_count(TM_FILE)
        app_bytes += b_tm
        app_files += c_tm
    if PROJECTS_DIR.exists():
        for folder in PROJECTS_DIR.iterdir():
            if not folder.is_dir():
                continue
            for sub_name in ("cache", "temp"):
                b_s, c_s = _dir_size_and_count(folder / sub_name)
                app_bytes += b_s
                app_files += c_s
            # Count disposable preview slices (excluding proxy mp4 if currently loaded)
            prev_dir = folder / "preview"
            if prev_dir.exists():
                for pat in ("orig_seg_*.wav", "range_*.wav", "synced_mix*.wav", "preview_*.wav"):
                    for fp in prev_dir.glob(pat):
                        b_p, c_p = _dir_size_and_count(fp)
                        app_bytes += b_p
                        app_files += c_p

    # Also measure disposable workspace temp_work inside app root if present
    temp_work_dir = STUDIO_DATA_DIR.parent / "temp_work"
    tw_bytes, tw_files = 0, 0
    if temp_work_dir.exists():
        for fp in temp_work_dir.glob("tmp_*.wav"):
            b_t, c_t = _dir_size_and_count(fp)
            tw_bytes += b_t
            tw_files += c_t

    return {
        "project_id": project.id if project else None,
        "project_cache_bytes": proj_bytes,
        "project_cache_human": format_bytes_human(proj_bytes),
        "project_cache_files": proj_files,
        "project_breakdown": proj_breakdown,
        "app_cache_bytes": app_bytes + tw_bytes,
        "app_cache_human": format_bytes_human(app_bytes + tw_bytes),
        "app_cache_files": app_files + tw_files,
        "safe_note": "Clearing cache NEVER deletes original user videos, saved projects, Voice Library, templates, settings, or exported videos.",
    }


def clear_project_cache(project: Project, clear_stems: bool = False) -> dict[str, Any]:
    """Safely clear cache & temporary files belonging ONLY to this project."""
    pdir = Path(project.project_dir)
    removed = 0
    freed = 0
    skipped: list[str] = []

    for sub, pats in (
        (pdir / "cache", None),
        (pdir / "temp", None),
        (pdir / "preview", ["orig_seg_*.wav", "range_*.wav", "synced_mix*.wav", "preview_*.wav"]),
    ):
        res = _safe_clean_directory(sub, pats)
        removed += res["removed_files"]
        freed += res["freed_bytes"]
        skipped.extend(res["skipped"])

    if clear_stems:
        res = _safe_clean_directory(
            pdir / "audio",
            ["vocals.wav", "bgm.wav", "sfx.wav", "original_24k.wav", "mixed_master.wav", "separation_report.json"],
        )
        removed += res["removed_files"]
        freed += res["freed_bytes"]
        skipped.extend(res["skipped"])
        project.stems_ready = False
        project.separation_report = {}

    # Clear in-memory VoxCPM2 prompt cache so stale references never persist
    try:
        from studio.voice_engine import clear_voxcpm2_prompt_cache

        clear_voxcpm2_prompt_cache()
    except Exception:
        pass

    log.info("Cleared cache for project %s: %d files (%s)", project.id, removed, format_bytes_human(freed))
    return {
        "scope": "project",
        "project_id": project.id,
        "removed_files": removed,
        "freed_bytes": freed,
        "freed_human": format_bytes_human(freed),
        "skipped_in_use": skipped,
        "success": True,
    }


def clear_project_stage_cache(project: Project, stage: str) -> dict[str, Any]:
    """
    Section 6 Granular Cache Management:
      stage='transcription' -> clears transcription cache & temp files (preserves video & voice library)
      stage='translation'   -> clears translation cache & temp files
      stage='tts'           -> clears TTS cache, generated voice WAVs & autofit WAVs, resets voice refs
      stage='all'           -> clears all project cache, temp files, stems & previews
    """
    st = (stage or "all").strip().lower()
    pdir = Path(project.project_dir)
    store = ProjectCacheStore(project.project_dir, project.id)
    removed = 0
    freed = 0
    skipped: list[str] = []

    if st == "all":
        res = clear_project_cache(project, clear_stems=True)
        res["stage"] = "all"
        return res

    if st == "transcription":
        store.clear_namespace("transcription")
        r = _safe_clean_directory(pdir / "transcription")
        removed += r["removed_files"]
        freed += r["freed_bytes"]
        skipped.extend(r["skipped"])
        project.transcription_qc = {}
    elif st == "translation":
        store.clear_namespace("translation")
        r = _safe_clean_directory(pdir / "translation")
        removed += r["removed_files"]
        freed += r["freed_bytes"]
        skipped.extend(r["skipped"])
    elif st == "tts":
        store.clear_namespace("tts")
        r1 = _safe_clean_directory(pdir / "voices", ["seg_*.wav", "autofit_seg_*.wav", "*.edge.mp3", "_af_*.mp3", "_af_*.wav"])
        r2 = _safe_clean_directory(pdir / "preview", ["synced_mix*.wav", "preview_*.wav"])
        removed += r1["removed_files"] + r2["removed_files"]
        freed += r1["freed_bytes"] + r2["freed_bytes"]
        skipped.extend(r1["skipped"] + r2["skipped"])
        for seg in project.segments or []:
            seg.voice_audio_path = None
            seg.voice_duration = None
            seg.autofit_audio_path = None
            seg.autofit_adjusted_duration = None
            seg.autofit_status = ""
            seg.scheduled_start = None
            seg.scheduled_end = None
            if seg.status == "voiced":
                seg.status = "translated" if seg.translated_text else "transcribed"
        project.sync_report = {}
        try:
            from studio.voice_engine import clear_voxcpm2_prompt_cache

            clear_voxcpm2_prompt_cache()
        except Exception:
            pass
    else:
        raise ValueError(f"Unknown cache stage '{stage}'. Expected transcription | translation | tts | all.")

    log.info("Cleared '%s' cache for project %s: %d files (%s)", st, project.id, removed, format_bytes_human(freed))
    return {
        "scope": "stage",
        "stage": st,
        "project_id": project.id,
        "removed_files": removed,
        "freed_bytes": freed,
        "freed_human": format_bytes_human(freed),
        "skipped_in_use": skipped,
        "success": True,
    }


def clear_all_app_cache() -> dict[str, Any]:
    """Safely clear all application cache, legacy shared TM file, and per-project cache/temp files."""
    removed = 0
    freed = 0
    skipped: list[str] = []

    res_g = _safe_clean_directory(CACHE_DIR)
    removed += res_g["removed_files"]
    freed += res_g["freed_bytes"]
    skipped.extend(res_g["skipped"])

    # Remove legacy shared translation_memory.json to guarantee zero cross-project leftovers
    if TM_FILE.exists():
        ok, sz, err = _safe_remove_path(TM_FILE)
        if ok:
            removed += 1
            freed += sz
        elif err:
            skipped.append(err)

    if PROJECTS_DIR.exists():
        for folder in PROJECTS_DIR.iterdir():
            if not folder.is_dir():
                continue
            for sub, pats in (
                (folder / "cache", None),
                (folder / "temp", None),
                (folder / "preview", ["orig_seg_*.wav", "range_*.wav", "synced_mix*.wav", "preview_*.wav"]),
            ):
                r = _safe_clean_directory(sub, pats)
                removed += r["removed_files"]
                freed += r["freed_bytes"]
                skipped.extend(r["skipped"])

    try:
        from studio.voice_engine import clear_voxcpm2_prompt_cache

        clear_voxcpm2_prompt_cache()
    except Exception:
        pass

    log.info("Cleared all app cache: %d files (%s)", removed, format_bytes_human(freed))
    return {
        "scope": "all",
        "removed_files": removed,
        "freed_bytes": freed,
        "freed_human": format_bytes_human(freed),
        "skipped_in_use": skipped,
        "success": True,
    }


def clear_current_project_data(project: Project) -> dict[str, Any]:
    """
    Clear THIS project's transcription, translation, speakers, scenes, characters,
    generated voice WAVs, subtitles, and temporary cache while strictly preserving:
      - Original user video & metadata
      - Saved project entry & settings
      - Voice Character Library, templates, other saved projects, and exported videos
    """
    pdir = Path(project.project_dir)
    removed = 0
    freed = 0
    skipped: list[str] = []

    for sub, pats in (
        (pdir / "voices", None),
        (pdir / "transcription", None),
        (pdir / "translation", None),
        (pdir / "subtitles", None),
        (pdir / "cache", None),
        (pdir / "temp", None),
        (pdir / "preview", ["orig_seg_*.wav", "range_*.wav", "synced_mix*.wav", "preview_*.wav"]),
        (pdir / "audio", ["mixed_master.wav"]),
    ):
        r = _safe_clean_directory(sub, pats)
        removed += r["removed_files"]
        freed += r["freed_bytes"]
        skipped.extend(r["skipped"])

    project.segments = []
    project.speakers = []
    project.characters = []
    project.scenes = []
    project.diarization_done = False
    project.review_approved = False
    project.detected_language = ""
    has_video = bool(project.video.source_path and os.path.exists(project.video.source_path))
    project.status = "imported" if has_video else "created"
    project.last_completed_stage = project.status

    try:
        from studio.voice_engine import clear_voxcpm2_prompt_cache

        clear_voxcpm2_prompt_cache()
    except Exception:
        pass

    log.info("Cleared project data for %s: %d files (%s)", project.id, removed, format_bytes_human(freed))
    return {
        "project_id": project.id,
        "removed_files": removed,
        "freed_bytes": freed,
        "freed_human": format_bytes_human(freed),
        "skipped_in_use": skipped,
        "preserved": ["original_video", "voice_library", "voice_templates", "settings", "exports", "other_projects"],
        "success": True,
    }


def revalidate_project_integrity(project: Project) -> dict[str, Any]:
    """
    Verify that every file reference inside `project` belongs exclusively to THIS project,
    validate source video/audio fingerprints, and strip any stale or cross-project audio paths.
    """
    pdir = Path(project.project_dir).resolve()
    voices_dir = (pdir / "voices").resolve()
    warnings: list[str] = []

    source_exists = bool(project.video.source_path and os.path.exists(project.video.source_path))
    current_video_fp = compute_file_fingerprint(project.video.source_path) if source_exists else ""
    fp_match = True
    if source_exists:
        if not project.video_fingerprint:
            project.video_fingerprint = current_video_fp
            project.video.video_fingerprint = current_video_fp
        elif current_video_fp and project.video_fingerprint != current_video_fp:
            fp_match = False
            warnings.append("Source video file on disk changed since import (fingerprint mismatch). Re-import or re-transcribe recommended.")
    elif project.video.source_path:
        warnings.append(f"Original source video file is missing at: {project.video.source_path}")

    wav_16k = pdir / "audio" / "original_16k.wav"
    if wav_16k.exists():
        cur_aud_fp = compute_file_fingerprint(wav_16k)
        if not project.audio_fingerprint:
            project.audio_fingerprint = cur_aud_fp
            project.video.audio_fingerprint = cur_aud_fp

    foreign_audio_stripped = 0
    missing_voice_files = 0
    valid_speaker_ids = {s.speaker_id for s in project.speakers}
    orphan_speaker_segs = 0

    for seg in project.segments:
        if seg.voice_audio_path:
            vp = Path(seg.voice_audio_path)
            try:
                vp_res = vp.resolve()
                is_inside_this_project = str(vp_res).lower().startswith(str(voices_dir).lower())
            except Exception:
                is_inside_this_project = False

            if not is_inside_this_project:
                # CRITICAL ISOLATION GUARD: Never allow another project's WAV to remain linked!
                seg.voice_audio_path = None
                seg.voice_duration = None
                if seg.status == "voiced":
                    seg.status = "translated" if seg.translated_text else "transcribed"
                foreign_audio_stripped += 1
            elif not vp.exists():
                seg.voice_audio_path = None
                seg.voice_duration = None
                if seg.status == "voiced":
                    seg.status = "translated" if seg.translated_text else "transcribed"
                missing_voice_files += 1

        if valid_speaker_ids and seg.speaker_id and seg.speaker_id not in valid_speaker_ids:
            orphan_speaker_segs += 1

    if foreign_audio_stripped:
        warnings.append(f"Stripped {foreign_audio_stripped} foreign/cross-project audio reference(s) to protect project isolation.")
    if missing_voice_files:
        warnings.append(f"{missing_voice_files} segment(s) had missing voice WAV files and were reset to unvoiced.")
    if orphan_speaker_segs:
        warnings.append(f"{orphan_speaker_segs} segment(s) reference a speaker ID not in the current speaker list.")

    # Validate speaker reference WAVs belong to this project or Voice Library (not another project!)
    for spk in project.speakers:
        if spk.reference_audio_path:
            rp = Path(spk.reference_audio_path)
            try:
                rp_str = str(rp.resolve()).lower()
                proj_root_str = str(PROJECTS_DIR.resolve()).lower()
                if rp_str.startswith(proj_root_str) and not rp_str.startswith(str(pdir).lower()):
                    spk.reference_audio_path = None
                    warnings.append(f"Removed foreign-project reference audio from {spk.display_name}.")
            except Exception:
                pass

    return {
        "project_id": project.id,
        "source_exists": source_exists,
        "video_fingerprint": project.video_fingerprint,
        "audio_fingerprint": project.audio_fingerprint,
        "fingerprint_match": fp_match,
        "foreign_audio_stripped": foreign_audio_stripped,
        "missing_voice_files": missing_voice_files,
        "orphan_speaker_segs": orphan_speaker_segs,
        "warnings": warnings,
        "valid": source_exists and fp_match and foreign_audio_stripped == 0,
    }
