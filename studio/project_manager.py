"""Project management, clean directory structure, auto-save, resume, settings, and voice templates."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from studio.config import (
    DEFAULT_EXPORTS_DIR,
    PROJECTS_DIR,
    SETTINGS_FILE,
    TEMPLATES_DIR,
)
from studio.hardware import recommend_hardware_config
from studio.logging_utils import get_logger
from studio.models import (
    AppSettings,
    ExportRecord,
    Project,
    VoiceTemplate,
    utc_now_iso,
)

log = get_logger("projects")

PROJECT_SUBFOLDERS = (
    "source",
    "transcription",
    "translation",
    "voices",
    "audio",
    "subtitles",
    "preview",
    "exports",
    "project_data",
    "cache",
    "temp",
)


def sanitize_folder_name(name: str) -> str:
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (name or "Untitled_Project").strip())
    clean = re.sub(r"\s+", "_", clean).strip("._")
    return (clean or "Untitled_Project")[:64]


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Application Settings
# ---------------------------------------------------------------------------
def load_settings() -> AppSettings:
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return AppSettings.model_validate(raw)
        except Exception as exc:
            log.warning("Failed loading settings.json, resetting defaults: %s", exc)

    rec = recommend_hardware_config()
    settings = AppSettings(
        whisper_model=rec["whisper_model"],
        ai_device=rec["ai_device"],
        whisper_compute_type=rec["whisper_compute_type"],
        voxcpm2_device=rec["voxcpm2_device"],
        voxcpm2_optimize=rec["voxcpm2_optimize"],
        default_encoder=rec["video_encoder"],
        default_output_dir=str(DEFAULT_EXPORTS_DIR),
    )
    save_settings(settings)
    return settings


def save_settings(settings: AppSettings) -> AppSettings:
    _atomic_write_json(SETTINGS_FILE, settings.model_dump())
    return settings


# ---------------------------------------------------------------------------
# Project Folder Structure & Persistence
# ---------------------------------------------------------------------------
def ensure_project_folders(project_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    project_dir.mkdir(parents=True, exist_ok=True)
    for sub in PROJECT_SUBFOLDERS:
        p = project_dir / sub
        p.mkdir(parents=True, exist_ok=True)
        paths[sub] = p
    return paths


def create_project(
    name: str,
    source_language: str = "auto",
    target_language: str = "km",
    whisper_model: str | None = None,
    translation_style: str = "movie_dubbing",
    output_dir: str = "",
) -> Project:
    settings = load_settings()
    proj_id = uuid.uuid4().hex[:12]
    safe_name = sanitize_folder_name(name)
    folder_name = f"{safe_name}_{proj_id[:6]}"
    proj_dir = PROJECTS_DIR / folder_name
    ensure_project_folders(proj_dir)

    project = Project(
        id=proj_id,
        name=name.strip() or "Untitled Project",
        project_dir=str(proj_dir),
        source_language=source_language,
        target_language=target_language,
        whisper_model=whisper_model or settings.whisper_model,
        translation_style=translation_style,
    )
    project.render.profile = settings.default_render_profile
    project.render.resolution = settings.default_resolution
    project.render.fps = settings.default_fps
    project.render.video_codec = settings.default_encoder
    project.render.output_dir = output_dir or str(proj_dir / "exports")
    project.audio_mix.dub_voice_volume = settings.default_voice_volume

    save_project(project)
    log.info("Created project '%s' (%s) at %s", project.name, project.id, proj_dir)
    return project


def save_project(project: Project, autosave_backup: bool = True) -> Project:
    """Persist full project state AND save transcription & translation files separately."""
    proj_dir = Path(project.project_dir)
    folders = ensure_project_folders(proj_dir)
    project.updated_at = utc_now_iso()

    data = project.model_dump()
    main_file = folders["project_data"] / "project.json"
    if autosave_backup and main_file.exists():
        try:
            shutil.copyfile(main_file, folders["project_data"] / "autosave_backup.json")
        except OSError:
            pass

    _atomic_write_json(main_file, data)

    # Save transcription and translation separately as required
    transcription_payload = {
        "project_id": project.id,
        "detected_language": project.detected_language,
        "whisper_model": project.whisper_model,
        "updated_at": project.updated_at,
        "segments": [
            {
                "id": s.id,
                "speaker_id": s.speaker_id,
                "start": s.start,
                "end": s.end,
                "original_language": s.original_language,
                "original_text": s.original_text,
                "confidence": s.confidence,
                "incomplete_sentence": s.incomplete_sentence,
                "user_edited_orig": s.user_edited_orig,
            }
            for s in project.segments
        ],
    }
    _atomic_write_json(folders["transcription"] / "transcription.json", transcription_payload)

    translation_payload = {
        "project_id": project.id,
        "source_language": project.detected_language or project.source_language,
        "target_language": project.target_language,
        "translation_style": project.translation_style,
        "glossary": project.glossary,
        "updated_at": project.updated_at,
        "segments": [
            {
                "id": s.id,
                "speaker_id": s.speaker_id,
                "start": s.start,
                "end": s.end,
                "original_text": s.original_text,
                "translated_text": s.translated_text,
                "user_edited_trans": s.user_edited_trans,
                "voice_assignment": s.voice_assignment,
                "status": s.status,
            }
            for s in project.segments
        ],
    }
    _atomic_write_json(folders["translation"] / "translation.json", translation_payload)

    # Save source reference metadata without duplicating multi-GB source videos
    if project.video.source_path:
        _atomic_write_json(
            folders["source"] / "source_reference.json",
            project.video.model_dump(),
        )

    return project


def load_project(project_id: str) -> Project | None:
    if not PROJECTS_DIR.exists():
        return None
    for folder in PROJECTS_DIR.iterdir():
        if not folder.is_dir():
            continue
        main_file = folder / "project_data" / "project.json"
        backup_file = folder / "project_data" / "autosave_backup.json"
        for candidate in (main_file, backup_file):
            if candidate.exists():
                try:
                    with open(candidate, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    if raw.get("id") == project_id:
                        proj = Project.model_validate(raw)
                        proj.project_dir = str(folder)
                        return proj
                except Exception as exc:
                    log.warning("Corrupted project file %s: %s", candidate, exc)
    return None


def list_projects() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if not PROJECTS_DIR.exists():
        return results

    for folder in PROJECTS_DIR.iterdir():
        if not folder.is_dir():
            continue
        main_file = folder / "project_data" / "project.json"
        if not main_file.exists():
            continue
        try:
            with open(main_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
            results.append({
                "id": raw.get("id"),
                "name": raw.get("name", folder.name),
                "project_dir": str(folder),
                "created_at": raw.get("created_at", ""),
                "updated_at": raw.get("updated_at", ""),
                "status": raw.get("status", "created"),
                "last_completed_stage": raw.get("last_completed_stage", "created"),
                "source_language": raw.get("source_language", "auto"),
                "detected_language": raw.get("detected_language", ""),
                "target_language": raw.get("target_language", "km"),
                "segment_count": len(raw.get("segments", [])),
                "speaker_count": len(raw.get("speakers", [])),
                "export_count": len(raw.get("exports", [])),
                "video_filename": (raw.get("video") or {}).get("filename", ""),
                "video_duration": (raw.get("video") or {}).get("duration", 0.0),
                "can_resume": raw.get("status") not in ("rendered", "created"),
            })
        except Exception as exc:
            log.warning("Skipping unreadable project %s: %s", folder, exc)

    results.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    return results


def delete_project(project_id: str) -> bool:
    proj = load_project(project_id)
    if not proj:
        return False
    proj_dir = Path(proj.project_dir)
    if proj_dir.exists() and proj_dir.parent == PROJECTS_DIR:
        shutil.rmtree(proj_dir, ignore_errors=True)
        log.info("Deleted project %s (%s)", proj.name, project_id)
        return True
    return False


def get_dashboard_summary() -> dict[str, Any]:
    projects = list_projects()
    templates = list_voice_templates()
    recent_exports: list[dict[str, Any]] = []
    total_processed = 0

    for p_meta in projects:
        if p_meta["status"] in ("rendered", "voiced", "translated"):
            total_processed += 1
        full = load_project(p_meta["id"])
        if full:
            for exp in full.exports:
                recent_exports.append({
                    **exp.model_dump(),
                    "project_id": full.id,
                    "project_name": full.name,
                    "exists": os.path.exists(exp.path),
                })

    recent_exports.sort(key=lambda x: x.get("created_at", ""), reverse=True)

    return {
        "total_projects": len(projects),
        "total_processed_videos": total_processed,
        "total_voice_templates": len(templates),
        "total_exports": len(recent_exports),
        "recent_projects": projects[:8],
        "recent_exports": recent_exports[:10],
        "saved_templates": [t.model_dump() for t in templates[:6]],
    }


def register_export(project: Project, export_path: str, fmt: str, profile: str) -> ExportRecord:
    p = Path(export_path)
    rec = ExportRecord(
        id=uuid.uuid4().hex[:10],
        filename=p.name,
        path=str(p),
        format=fmt.lower(),
        size_bytes=p.stat().st_size if p.exists() else 0,
        profile=profile,
    )
    project.exports.insert(0, rec)
    project.exports = project.exports[:50]
    save_project(project)
    return rec


# ---------------------------------------------------------------------------
# Voice Templates Library
# ---------------------------------------------------------------------------
def _templates_index_path() -> Path:
    return TEMPLATES_DIR / "templates.json"


def list_voice_templates() -> list[VoiceTemplate]:
    idx = _templates_index_path()
    if not idx.exists():
        return []
    try:
        with open(idx, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [VoiceTemplate.model_validate(item) for item in raw]
    except Exception as exc:
        log.warning("Failed reading voice templates: %s", exc)
        return []


def save_voice_template(
    name: str,
    gender: str,
    language: str = "km",
    engine: str = "voxcpm2",
    voxcpm_mode: str = "clone",
    source_reference_audio: str | None = None,
    reference_text: str = "",
    style_prompt: str = "",
    cfg_value: float = 2.0,
    inference_timesteps: int = 10,
    fallback_voice_id: str = "",
    notes: str = "",
) -> VoiceTemplate:
    templates = list_voice_templates()
    tpl_id = f"vt_{uuid.uuid4().hex[:10]}"
    stored_ref: str | None = None

    if source_reference_audio and os.path.exists(source_reference_audio):
        ext = Path(source_reference_audio).suffix.lower() or ".wav"
        dest = TEMPLATES_DIR / f"{tpl_id}_ref{ext}"
        shutil.copyfile(source_reference_audio, dest)
        stored_ref = str(dest)

    tpl = VoiceTemplate(
        id=tpl_id,
        name=name.strip() or f"Voice {tpl_id[-4:]}",
        gender="female" if gender == "female" else "male",
        language=language,
        engine=engine,
        voxcpm_mode=voxcpm_mode,
        reference_audio_path=stored_ref,
        reference_text=reference_text.strip(),
        style_prompt=style_prompt.strip(),
        cfg_value=float(cfg_value),
        inference_timesteps=int(inference_timesteps),
        fallback_voice_id=fallback_voice_id,
        notes=notes.strip(),
    )
    templates.insert(0, tpl)
    _atomic_write_json(_templates_index_path(), [t.model_dump() for t in templates])
    log.info("Saved voice template '%s' (%s)", tpl.name, tpl.id)
    return tpl


def get_voice_template(template_id: str) -> VoiceTemplate | None:
    for t in list_voice_templates():
        if t.id == template_id:
            return t
    return None


def delete_voice_template(template_id: str) -> bool:
    templates = list_voice_templates()
    kept = []
    removed: VoiceTemplate | None = None
    for t in templates:
        if t.id == template_id:
            removed = t
        else:
            kept.append(t)
    if not removed:
        return False
    if removed.reference_audio_path and os.path.exists(removed.reference_audio_path):
        try:
            os.remove(removed.reference_audio_path)
        except OSError:
            pass
    _atomic_write_json(_templates_index_path(), [t.model_dump() for t in kept])
    return True


# ---------------------------------------------------------------------------
# Project Safety, Versioned Checkpoints, Crash Recovery & Backup/Restore (Sec 10)
# ---------------------------------------------------------------------------
def _checkpoints_dir(project_dir: str | Path) -> Path:
    d = Path(project_dir) / "project_data" / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_project_checkpoint(project: Project, label: str = "auto", max_keep: int = 25) -> dict[str, Any]:
    """
    Save an atomic versioned project checkpoint under `project_data/checkpoints/`.
    Preserves full segments, speakers, mix settings, episode queue state & sync metadata.
    """
    import time as _time

    cp_dir = _checkpoints_dir(project.project_dir)
    safe_lbl = re.sub(r"[^A-Za-z0-9_\-]+", "_", (label or "auto").strip())[:24] or "auto"
    stamp = _time.strftime("%Y%m%d_%H%M%S")
    cp_id = f"cp_{stamp}_{safe_lbl}_{uuid.uuid4().hex[:6]}"
    cp_path = cp_dir / f"{cp_id}.json"

    payload = {
        "checkpoint_id": cp_id,
        "label": safe_lbl,
        "created_at": utc_now_iso(),
        "project": project.model_dump(),
    }
    _atomic_write_json(cp_path, payload)

    # Trim oldest checkpoints beyond max_keep
    all_cps = sorted(cp_dir.glob("cp_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old_cp in all_cps[max_keep:]:
        try:
            old_cp.unlink(missing_ok=True)
        except OSError:
            pass

    voiced_n = sum(1 for s in project.segments if s.voice_audio_path and os.path.exists(s.voice_audio_path))
    return {
        "checkpoint_id": cp_id,
        "label": safe_lbl,
        "created_at": payload["created_at"],
        "status": project.status,
        "last_completed_stage": project.last_completed_stage,
        "segment_count": len(project.segments),
        "speaker_count": len(project.speakers),
        "voiced_count": voiced_n,
        "size_bytes": cp_path.stat().st_size if cp_path.exists() else 0,
    }


def list_project_checkpoints(project: Project) -> list[dict[str, Any]]:
    cp_dir = _checkpoints_dir(project.project_dir)
    out: list[dict[str, Any]] = []
    for p in sorted(cp_dir.glob("cp_*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            with open(p, "r", encoding="utf-8") as f:
                raw = json.load(f)
            proj_raw = raw.get("project") or {}
            segs = proj_raw.get("segments") or []
            voiced_n = sum(1 for s in segs if s.get("voice_audio_path"))
            out.append({
                "checkpoint_id": raw.get("checkpoint_id", p.stem),
                "label": raw.get("label", "auto"),
                "created_at": raw.get("created_at", ""),
                "status": proj_raw.get("status", ""),
                "last_completed_stage": proj_raw.get("last_completed_stage", ""),
                "segment_count": len(segs),
                "speaker_count": len(proj_raw.get("speakers") or []),
                "voiced_count": voiced_n,
                "size_bytes": p.stat().st_size,
            })
        except Exception as exc:
            log.debug("Skipping unreadable checkpoint %s: %s", p.name, exc)
    return out


def restore_project_checkpoint(project_id: str, checkpoint_id: str) -> Project:
    """
    Restore a project cleanly from a saved checkpoint.
    Saves a `pre_restore` safety checkpoint first and NEVER deletes the original source video!
    """
    cur_proj = load_project(project_id)
    if not cur_proj:
        raise ValueError(f"Project '{project_id}' not found.")
    safe_cp = re.sub(r"[^A-Za-z0-9_\-]+", "", checkpoint_id or "")
    cp_path = _checkpoints_dir(cur_proj.project_dir) / f"{safe_cp}.json"
    if not cp_path.exists():
        raise FileNotFoundError(f"Checkpoint '{checkpoint_id}' not found.")

    # Safety backup of current state before rolling back
    save_project_checkpoint(cur_proj, label="pre_restore")

    with open(cp_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    restored = Project.model_validate(raw.get("project") or raw)
    restored.project_dir = cur_proj.project_dir
    save_project(restored)
    log.info("Restored project '%s' (%s) to checkpoint %s", restored.name, project_id, safe_cp)
    return restored


def detect_interrupted_projects() -> list[dict[str, Any]]:
    """
    Scan projects for incomplete or interrupted processing stages (crash recovery).
    """
    interrupted: list[dict[str, Any]] = []
    if not PROJECTS_DIR.exists():
        return interrupted
    in_flight_statuses = {"processing", "extracting", "transcribing", "translating", "synthesizing", "rendering", "interrupted", "paused", "failed"}
    for meta in list_projects():
        proj = load_project(meta["id"])
        if not proj:
            continue
        ep_interrupted = any(ep.status in ("processing", "paused", "failed") for ep in (proj.episodes or []))
        if proj.status in in_flight_statuses or ep_interrupted:
            cps = list_project_checkpoints(proj)
            interrupted.append({
                "project_id": proj.id,
                "project_name": proj.name,
                "status": proj.status,
                "last_completed_stage": proj.last_completed_stage,
                "updated_at": proj.updated_at,
                "segment_count": len(proj.segments),
                "has_checkpoints": len(cps) > 0,
                "latest_checkpoint": cps[0] if cps else None,
                "interrupted_episodes": sum(1 for ep in (proj.episodes or []) if ep.status in ("processing", "paused", "failed")),
            })
    return interrupted


def export_project_backup_zip(project: Project) -> Path:
    """
    Create a compact portable ZIP backup of project metadata, transcription, translation,
    subtitles, and checkpoints (excluding multi-GB source videos and replaceable temp files).
    """
    import time as _time
    import zipfile

    proj_dir = Path(project.project_dir)
    backup_dir = proj_dir / "project_data" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_folder_name(project.name)
    stamp = _time.strftime("%Y%m%d_%H%M%S")
    zip_path = backup_dir / f"{safe_name}_backup_{stamp}.zip"

    include_dirs = ("project_data", "transcription", "translation", "subtitles", "source")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in include_dirs:
            sub_dir = proj_dir / sub
            if not sub_dir.exists():
                continue
            for p in sub_dir.rglob("*"):
                if not p.is_file():
                    continue
                # Never recurse into backups folder or bundle large video files (> 25 MB)
                if "backups" in p.parts:
                    continue
                if p.stat().st_size > 25 * 1024 * 1024:
                    continue
                zf.write(p, arcname=str(p.relative_to(proj_dir)))
    return zip_path


def audit_project_assets(project: Project) -> dict[str, Any]:
    """
    V3 Asset Management, Missing-File Detection & Render History Audit.
    Inspects source video, stems, speaker refs, logo images, KOL banners, sponsor clips, and exports.
    """
    assets: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []

    def _check(category: str, label: str, path_str: str | None, required: bool = False):
        if not path_str:
            return
        p = Path(path_str)
        exists = p.exists() and p.is_file()
        sz = p.stat().st_size if exists else 0
        item = {
            "category": category,
            "label": label,
            "path": str(p),
            "exists": exists,
            "size_bytes": sz,
            "required": required,
        }
        assets.append(item)
        if not exists:
            missing.append(item)

    if project.video and project.video.source_path:
        _check("source_video", project.video.filename or "Source Video", project.video.source_path, required=True)

    folders = ensure_project_folders(Path(project.project_dir))
    for stem_name in ("original_24k.wav", "vocals.wav", "bgm.wav", "sfx.wav", "ambient.wav", "mixed_master.wav"):
        sp = folders["audio"] / stem_name
        if sp.exists():
            _check("audio_stem", stem_name, str(sp), required=False)

    for spk in (project.speakers or []):
        if spk.reference_audio_path:
            _check("speaker_ref", f"{spk.display_name} Reference", spk.reference_audio_path, required=False)

    comp = getattr(project, "compositing", None)
    if comp:
        for lg in (comp.logos or []):
            if lg.image_path:
                _check("logo", lg.label, lg.image_path, required=lg.enabled)
        for kol in (comp.kols or []):
            if kol.video_path:
                _check("kol_banner", kol.label, kol.video_path, required=kol.enabled)
        for ad in (comp.sponsors or []):
            if ad.video_path:
                _check("sponsor_ad", ad.label, ad.video_path, required=ad.enabled)

    render_history: list[dict[str, Any]] = []
    for ex in (project.exports or []):
        ep = Path(ex.path)
        ex_exists = ep.exists() and ep.is_file()
        render_history.append({
            "id": ex.id,
            "filename": ex.filename,
            "path": ex.path,
            "format": ex.format,
            "profile": ex.profile,
            "size_bytes": ep.stat().st_size if ex_exists else ex.size_bytes,
            "exists": ex_exists,
            "created_at": ex.created_at,
        })
        if not ex_exists:
            missing.append({"category": "export", "label": ex.filename, "path": ex.path, "exists": False, "size_bytes": 0, "required": False})

    # Compute project folder disk usage
    proj_bytes = 0
    for f in Path(project.project_dir).rglob("*"):
        if f.is_file():
            try:
                proj_bytes += f.stat().st_size
            except OSError:
                pass

    return {
        "project_id": project.id,
        "project_name": project.name,
        "healthy": len(missing) == 0,
        "total_assets": len(assets),
        "missing_count": len(missing),
        "missing_files": missing,
        "assets": assets,
        "render_history": render_history,
        "project_disk_bytes": proj_bytes,
        "project_disk_mb": round(proj_bytes / (1024 * 1024), 2),
    }
