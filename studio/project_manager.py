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
