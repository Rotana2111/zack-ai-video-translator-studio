"""
FastAPI backend serving the 12-section Zack AI Video Translator Studio UI,
REST APIs, Range-enabled local media streaming (zero duplication), and live telemetry.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from studio import __app_name__, __version__
from studio.assignment_manager import (
    get_tts_engines_status,
    load_generation_logs,
    resolve_and_validate_segment,
    sync_speaker_character_fields,
    validate_project_assignments,
)
from studio.audio_event_engine import analyze_audio_event_timeline, invalidate_speech_detection_cache
from studio.audio_qc import build_audio_qc_report
from studio.autofit_engine import (
    AUTOFIT_PRESETS,
    analyze_project_autofit_status,
    apply_manual_segment_speed,
    autofit_project_segments,
    compute_segment_timing_windows,
    compute_translated_waveform_peaks,
    reset_project_autofit,
    split_text_linguistically_safe,
    verify_and_repair_timeline_sync,
)
from studio.cache_manager import (
    clear_all_app_cache,
    clear_current_project_data,
    clear_project_cache,
    clear_project_stage_cache,
    get_cache_storage_info,
    revalidate_project_integrity,
)
from studio.scene_engine import (
    build_scenes_and_characters,
    merge_character_profiles,
    reassign_speaker_to_character,
    sync_character_to_speakers,
)
from studio.config import (
    BUNDLE_DIR,
    FALLBACK_VOICE_POOLS,
    LANGUAGES,
    RENDER_PROFILES,
    TRANSLATION_STYLES,
    VOICE_CHARACTERS,
    VOICE_CHARACTERS_BY_ID,
    WHISPER_MODELS,
)
from studio.hardware import get_system_metrics, recommend_hardware_config, run_system_diagnostics
from studio.logging_utils import get_logger, get_recent_logs
from studio.media_engine import (
    MediaError,
    extract_audio_slice,
    extract_audio_wav,
    extract_waveform_peaks,
    separate_stems,
    unload_demucs_model,
)
from studio.models import (
    AppSettings,
    AudioMixSettings,
    CompositingConfig,
    RenderSettings,
    Segment,
    SpeakerProfile,
    SubtitleSettings,
)
from studio.pipeline import PIPELINE
from studio.project_manager import (
    create_project,
    delete_project,
    delete_voice_template,
    detect_interrupted_projects,
    ensure_project_folders,
    export_project_backup_zip,
    get_dashboard_summary,
    get_voice_template,
    list_project_checkpoints,
    list_projects,
    list_voice_templates,
    load_project,
    load_settings,
    restore_project_checkpoint,
    save_project,
    save_project_checkpoint,
    save_settings,
    save_voice_template,
)
from studio.episode_manager import episode_queue_manager
from studio.khmer_localizer import compress_khmer_for_dubbing
from studio.speaker_engine import (
    add_manual_speaker,
    analyze_single_speaker_voice,
    assign_distinct_speaker_voices,
    build_review_summary,
    delete_speaker_profile,
    diarize_and_match_speakers,
    merge_speaker_profiles,
    reanalyze_all_speakers_voices,
    recompute_speaker_stats,
    reset_speaker_assignment,
    split_speaker_profile,
)
from studio.voice_classifier import diagnose_audio_file, invalidate_voice_classification_cache
from studio.subtitle_engine import generate_ass, generate_srt, generate_vtt, write_project_subtitles
from studio.sync_engine import build_synchronized_mix
from studio.transcription_engine import (
    apply_targeted_repair,
    build_audio_validation_report,
    recheck_unclear_segments,
    targeted_scan_transcription,
    transcribe_audio_range,
)
from studio.translation_engine import (
    get_tm_stats,
    record_user_translation_edit,
    suggest_concise_rewrite,
    verify_and_repair_translations,
)
from studio.voice_engine import (
    apply_candidate_segment_voice,
    build_speaker_from_character,
    clear_selected_voice_cache,
    preview_candidate_segment_voice,
    regenerate_failed_segments,
    synthesize_character_preview,
    synthesize_segment_voice,
    synthesize_speaker_preview,
    unload_voxcpm2_model,
)
from studio.voice_library import (
    VOICE_REFS_DIR,
    VOICE_STYLES,
    convert_and_store_reference_audio,
    create_character as vl_create_character,
    delete_character as vl_delete_character,
    duplicate_character as vl_duplicate_character,
    export_character_profile as vl_export_character,
    get_character as vl_get_character,
    get_library_collections as vl_get_collections,
    import_character_profile as vl_import_character,
    list_characters as vl_list_characters,
    mark_character_used as vl_mark_used,
    update_character as vl_update_character,
    validate_reference_audio as vl_validate_audio,
)
from studio.workspace_store import (
    PREDEFINED_LAYOUTS,
    delete_custom_layout as ws_delete_custom_layout,
    list_all_layouts as ws_list_all,
    load_workspace_state as ws_load_state,
    save_custom_layout as ws_save_custom_layout,
    save_workspace_state as ws_save_state,
)
from studio.transcription_engine import unload_whisper_model

log = get_logger("server")

_WEB_CANDIDATE = Path(__file__).resolve().parent / "web"
if not _WEB_CANDIDATE.exists():
    _WEB_CANDIDATE = BUNDLE_DIR / "studio" / "web"
WEB_DIR = _WEB_CANDIDATE

# Optional native dialog hooks injected by desktop.py (pywebview)
_NATIVE_DIALOGS: dict[str, Callable[..., Any]] = {}


def register_native_dialogs(pick_file_fn: Callable[..., Any], pick_folder_fn: Callable[..., Any]) -> None:
    _NATIVE_DIALOGS["pick_file"] = pick_file_fn
    _NATIVE_DIALOGS["pick_folder"] = pick_folder_fn


app = FastAPI(title=__app_name__, version=__version__)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request Payloads
# ---------------------------------------------------------------------------
class CreateProjectReq(BaseModel):
    name: str
    source_language: str = "auto"
    target_language: str = "km"
    whisper_model: Optional[str] = None
    translation_style: str = "movie_dubbing"
    output_dir: str = ""
    video_path: str = ""


class ImportVideoReq(BaseModel):
    video_path: str


class TranscribeReq(BaseModel):
    source_language: Optional[str] = None
    target_language: Optional[str] = None
    whisper_model: Optional[str] = None
    transcription_mode: Optional[str] = None  # fast | balanced | high_accuracy
    run_diarization: bool = True
    clean_vocals_first: bool = True
    num_speakers: Optional[int] = None
    auto_translate_after: bool = False


class TranscribeRangeReq(BaseModel):
    start_sec: float
    end_sec: float
    source_language: Optional[str] = None
    whisper_model: Optional[str] = None


class SeparateStemsReq(BaseModel):
    separation_model: str = "auto"  # auto | hdemucs_neural | spectral_hpss
    force_recompute: bool = True


class ClearWorkspaceReq(BaseModel):
    project_id: Optional[str] = None
    save_before_clear: bool = False


class TranslateReq(BaseModel):
    target_language: Optional[str] = None
    translation_style: Optional[str] = None
    glossary: Optional[dict[str, str]] = None
    force_overwrite_edited: bool = False
    segment_ids: Optional[list[int]] = None


class UpdateSegmentsReq(BaseModel):
    segments: list[Segment]


class BulkScriptReq(BaseModel):
    orig_text: str
    trans_text: str


class SplitSegmentReq(BaseModel):
    split_ratio: float = 0.5


class MergeSegmentsReq(BaseModel):
    first_id: int
    second_id: int


class UpdateSpeakersReq(BaseModel):
    speakers: list[SpeakerProfile]


class MergeSpeakersReq(BaseModel):
    source_speaker_id: str
    target_speaker_id: str


class RediarizeReq(BaseModel):
    num_speakers: Optional[int] = None


class PreviewVoiceReq(BaseModel):
    sample_text: str = ""
    engine: Optional[str] = None
    force_regen: bool = False


class CompareVoicesReq(BaseModel):
    char_a_id: str
    char_b_id: str
    sample_text: str = ""
    engine: Optional[str] = None


class ValidateAudioReq(BaseModel):
    audio_path: str


class SaveWorkspaceLayoutReq(BaseModel):
    name: str
    layout: dict[str, Any]


class ApplyCharacterReq(BaseModel):
    character_id: str
    voice_engine: Optional[str] = None


class GenerateVoicesReq(BaseModel):
    only_missing: bool = False
    speaker_id: Optional[str] = None


class PreviewMixReq(BaseModel):
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None


class RenderReq(BaseModel):
    render: Optional[RenderSettings] = None
    audio_mix: Optional[AudioMixSettings] = None
    subtitles: Optional[SubtitleSettings] = None
    auto_voice_if_missing: bool = True


class SaveTemplateFromSpeakerReq(BaseModel):
    project_id: str
    speaker_id: str
    name: str
    notes: str = ""


class CreateTemplateReq(BaseModel):
    name: str
    gender: str = "female"
    language: str = "km"
    engine: str = "voxcpm2"
    voxcpm_mode: str = "clone"
    reference_audio_path: Optional[str] = None
    reference_text: str = ""
    style_prompt: str = ""
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    fallback_voice_id: str = ""
    notes: str = ""


class ModelDownloadReq(BaseModel):
    repo_id: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _require_project(project_id: str):
    proj = load_project(project_id)
    if not proj:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    return proj


def _stream_file_range(file_path: Path, request: Request):
    """HTTP 206 Byte-Range streaming so 2GB+ videos scrub smoothly without copying."""
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Media file not found.")

    file_size = file_path.stat().st_size
    content_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(str(file_path), media_type=content_type)

    m = re.match(r"bytes=(\d+)-(\d*)", range_header)
    if not m:
        return FileResponse(str(file_path), media_type=content_type)

    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else min(file_size - 1, start + 4 * 1024 * 1024 - 1)
    end = min(end, file_size - 1)
    if start >= file_size:
        raise HTTPException(status_code=416, detail="Requested range not satisfiable.")

    length = end - start + 1

    def _iter_chunks():
        with open(file_path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    headers = {
        "Content-Range": f"bytes {start}-{end}/{file_size}",
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
    }
    return StreamingResponse(_iter_chunks(), status_code=206, headers=headers, media_type=content_type)


# ---------------------------------------------------------------------------
# Meta / Config / Dashboard / System Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/meta")
def api_meta():
    return {
        "app_name": __app_name__,
        "version": __version__,
        "languages": LANGUAGES,
        "whisper_models": WHISPER_MODELS,
        "translation_styles": TRANSLATION_STYLES,
        "render_profiles": RENDER_PROFILES,
        "fallback_voices": FALLBACK_VOICE_POOLS,
        "voice_characters": vl_list_characters(sort_by="recent"),
        "voice_styles": VOICE_STYLES,
        "has_native_dialogs": bool(_NATIVE_DIALOGS),
    }


@app.get("/api/dashboard")
def api_dashboard():
    summary = get_dashboard_summary()
    summary["active_jobs"] = PIPELINE.list_jobs()[:8]
    summary["tm_stats"] = get_tm_stats()
    return summary


@app.get("/api/system/metrics")
def api_system_metrics():
    return get_system_metrics(
        active_render_speed=PIPELINE.active_render_speed(),
        queue_count=PIPELINE.queue_count(),
    )


@app.get("/api/system/diagnostics")
def api_system_diagnostics():
    settings = load_settings()
    return run_system_diagnostics(settings.model_storage_dir)


@app.get("/api/system/logs")
def api_system_logs(limit: int = Query(120, ge=10, le=500)):
    return {"logs": get_recent_logs(limit)}


@app.post("/api/system/models/download")
def api_download_model(req: ModelDownloadReq):
    return PIPELINE.start_model_download_job(req.repo_id)


@app.post("/api/system/models/unload")
def api_unload_models():
    unload_whisper_model()
    unload_demucs_model()
    unload_voxcpm2_model()
    return {"status": "unloaded"}


@app.get("/api/dialogs/pick-video")
def api_pick_video():
    if "pick_file" in _NATIVE_DIALOGS:
        path = _NATIVE_DIALOGS["pick_file"]("video")
        return {"path": path or ""}
    # Tkinter fallback when running in browser mode on Windows desktop
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Select Source Video",
            filetypes=[("Video Files", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.ts"), ("All Files", "*.*")],
        )
        root.destroy()
        return {"path": path or ""}
    except Exception:
        return {"path": ""}


@app.get("/api/dialogs/pick-audio")
def api_pick_audio():
    if "pick_file" in _NATIVE_DIALOGS:
        path = _NATIVE_DIALOGS["pick_file"]("audio")
        return {"path": path or ""}
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askopenfilename(
            title="Select Voice Reference Audio",
            filetypes=[("Audio Files", "*.wav *.mp3 *.flac *.m4a *.ogg"), ("All Files", "*.*")],
        )
        root.destroy()
        return {"path": path or ""}
    except Exception:
        return {"path": ""}


@app.get("/api/dialogs/pick-folder")
def api_pick_folder():
    if "pick_folder" in _NATIVE_DIALOGS:
        path = _NATIVE_DIALOGS["pick_folder"]()
        return {"path": path or ""}
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        path = filedialog.askdirectory(title="Select Output Folder")
        root.destroy()
        return {"path": path or ""}
    except Exception:
        return {"path": ""}


# ---------------------------------------------------------------------------
# Settings Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/settings")
def api_get_settings():
    return load_settings().model_dump()


@app.put("/api/settings")
def api_put_settings(new_settings: AppSettings):
    saved = save_settings(new_settings)
    return saved.model_dump()


@app.post("/api/settings/auto-hardware")
def api_auto_hardware():
    rec = recommend_hardware_config()
    settings = load_settings()
    settings.ai_device = rec["ai_device"]
    settings.whisper_model = rec["whisper_model"]
    settings.whisper_compute_type = rec["whisper_compute_type"]
    settings.voxcpm2_device = rec["voxcpm2_device"]
    settings.voxcpm2_optimize = rec["voxcpm2_optimize"]
    settings.default_encoder = rec["video_encoder"]
    save_settings(settings)
    return {"recommendation": rec, "settings": settings.model_dump()}


# ---------------------------------------------------------------------------
# Project Management Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/projects")
def api_list_projects():
    return {"projects": list_projects()}


@app.post("/api/projects")
def api_create_project(req: CreateProjectReq):
    proj = create_project(
        name=req.name,
        source_language=req.source_language,
        target_language=req.target_language,
        whisper_model=req.whisper_model,
        translation_style=req.translation_style,
        output_dir=req.output_dir,
    )
    if req.video_path and os.path.exists(req.video_path):
        try:
            proj = PIPELINE.import_video_sync(proj, req.video_path)
        except MediaError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    return proj.model_dump()


@app.get("/api/projects/interrupted")
def api_detect_interrupted_projects():
    return {"interrupted": detect_interrupted_projects()}


@app.get("/api/projects/{project_id}")
def api_get_project(project_id: str):
    proj = _require_project(project_id)
    return proj.model_dump()


@app.put("/api/projects/{project_id}")
def api_update_project(project_id: str, payload: dict[str, Any]):
    proj = _require_project(project_id)
    for field in (
        "name",
        "source_language",
        "target_language",
        "whisper_model",
        "processing_profile",
        "transcription_mode",
        "speech_isolation_mode",
        "transcribe_singing",
        "translation_style",
        "auto_translation_style",
        "khmer_numeral_style",
        "vad_threshold",
        "vad_min_speech_ms",
        "vad_min_silence_ms",
        "vad_speech_pad_ms",
        "vad_low_volume_boost",
        "workflow_mode",
        "review_approved",
        "transcript_completeness_approved",
        "translation_review_approved",
        "voice_mode",
        "default_tts_engine",
        "single_voice_character_id",
        "single_voice_engine",
        "glossary",
        "notes",
    ):
        if field in payload:
            setattr(proj, field, payload[field])
    if "audio_mix" in payload:
        proj.audio_mix = AudioMixSettings.model_validate(payload["audio_mix"])
    if "subtitles" in payload:
        proj.subtitles = SubtitleSettings.model_validate(payload["subtitles"])
    if "compositing" in payload:
        proj.compositing = CompositingConfig.model_validate(payload["compositing"])
    if "render" in payload:
        proj.render = RenderSettings.model_validate(payload["render"])
    save_project(proj)
    return proj.model_dump()


@app.delete("/api/projects/{project_id}")
def api_delete_project(project_id: str):
    ok = delete_project(project_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"deleted": True}


@app.post("/api/projects/{project_id}/open-folder")
def api_open_project_folder(project_id: str, subfolder: str = Query("")):
    proj = _require_project(project_id)
    target = Path(proj.project_dir) / subfolder if subfolder else Path(proj.project_dir)
    if not target.exists():
        target = Path(proj.project_dir)
    if os.name == "nt":
        os.startfile(str(target))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(target)])
    else:
        subprocess.Popen(["xdg-open", str(target)])
    return {"opened": str(target)}


@app.post("/api/projects/{project_id}/import")
def api_import_video_path(project_id: str, req: ImportVideoReq):
    proj = _require_project(project_id)
    try:
        proj = PIPELINE.import_video_sync(proj, req.video_path)
    except MediaError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return proj.model_dump()


@app.post("/api/projects/{project_id}/upload")
async def api_upload_video(project_id: str, file: UploadFile = File(...)):
    """Upload fallback for browser drag-and-drop when native path picker isn't used."""
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", file.filename or "uploaded_video.mp4")
    dest = folders["source"] / safe_name
    with open(dest, "wb") as out:
        while True:
            chunk = await file.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    try:
        proj = PIPELINE.import_video_sync(proj, str(dest))
    except MediaError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    return proj.model_dump()


@app.get("/api/projects/{project_id}/thumbnail")
def api_get_thumbnail(project_id: str):
    proj = _require_project(project_id)
    if not proj.video.source_path or not os.path.exists(proj.video.source_path):
        raise HTTPException(status_code=404, detail="No video imported.")
    folders = ensure_project_folders(Path(proj.project_dir))
    thumb = folders["preview"] / "thumbnail.jpg"
    if not thumb.exists() or thumb.stat().st_size < 500:
        seek_t = min(1.5, max(0.0, proj.video.duration * 0.12))
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-ss", f"{seek_t:.2f}", "-i", proj.video.source_path,
                    "-vframes", "1", "-vf", "scale=480:-2", "-q:v", "4", str(thumb),
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
            )
        except Exception:
            pass
    if not thumb.exists():
        raise HTTPException(status_code=404, detail="Could not generate thumbnail.")
    return FileResponse(str(thumb), media_type="image/jpeg")


@app.get("/api/projects/{project_id}/waveform")
def api_get_waveform(project_id: str):
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    wf_json = folders["audio"] / "waveform.json"
    if not wf_json.exists() and proj.video.source_path and os.path.exists(proj.video.source_path):
        wav_16k = folders["audio"] / "original_16k.wav"
        if not wav_16k.exists():
            extract_audio_wav(proj.video.source_path, wav_16k, 16000, 1)
        return extract_waveform_peaks(wav_16k, wf_json, 700)
    if wf_json.exists():
        return json.loads(wf_json.read_text(encoding="utf-8"))
    return {"duration": proj.video.duration, "sample_rate": 16000, "peaks": []}


@app.get("/api/projects/{project_id}/waveform/translated")
def api_get_translated_waveform(project_id: str):
    """Compute real translated speech waveform peaks aligned to scheduled timeline positions."""
    proj = _require_project(project_id)
    return compute_translated_waveform_peaks(proj, num_bins=700)


# ---------------------------------------------------------------------------
# Transcription & Segment Editor Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/projects/{project_id}/transcribe")
def api_transcribe(project_id: str, req: TranscribeReq):
    proj = _require_project(project_id)
    if req.source_language is not None:
        proj.source_language = req.source_language
    if req.target_language is not None:
        proj.target_language = req.target_language
    if req.whisper_model is not None:
        proj.whisper_model = req.whisper_model
    if req.transcription_mode in ("fast", "balanced", "high_accuracy"):
        proj.transcription_mode = req.transcription_mode
        proj.processing_profile = req.transcription_mode
    save_project(proj)
    return PIPELINE.start_transcribe_job(
        project_id=project_id,
        run_diarization=req.run_diarization,
        clean_vocals_first=req.clean_vocals_first,
        num_speakers=req.num_speakers,
        auto_translate_after=req.auto_translate_after,
    )


@app.post("/api/projects/{project_id}/transcribe-range")
def api_transcribe_range(project_id: str, req: TranscribeRangeReq):
    """Re-transcribe a selected time range [start_sec, end_sec] in High Accuracy mode without resetting the project."""
    proj = _require_project(project_id)
    if req.end_sec <= req.start_sec + 0.15:
        raise HTTPException(status_code=400, detail="End time must be greater than start time.")
    folders = ensure_project_folders(Path(proj.project_dir))
    src_wav = folders["audio"] / "original_16k.wav"
    if not src_wav.exists() and proj.video.source_path:
        extract_audio_wav(proj.video.source_path, src_wav, 16000, 1)
    if not src_wav.exists():
        raise HTTPException(status_code=400, detail="Project audio missing.")

    settings = load_settings()
    prev_seg = next((s for s in reversed(proj.segments) if s.end <= req.start_sec + 0.2), None)
    new_segs = transcribe_audio_range(
        src_wav,
        start_sec=req.start_sec,
        end_sec=req.end_sec,
        source_language=req.source_language or proj.detected_language or proj.source_language,
        model_id=req.whisper_model or proj.whisper_model,
        settings=settings,
        initial_prompt=prev_seg.original_text if prev_seg else "",
    )
    if not new_segs:
        raise HTTPException(status_code=400, detail="No clear speech detected in the selected time range.")

    # Preserve segments outside [start_sec, end_sec] and keep default speaker from range
    mid_spk = next((s.speaker_id for s in proj.segments if s.end > req.start_sec and s.start < req.end_sec), proj.speakers[0].speaker_id if proj.speakers else "SPEAKER_01")
    for ns in new_segs:
        ns.speaker_id = mid_spk
    kept = [s for s in proj.segments if s.end <= req.start_sec + 0.05 or s.start >= req.end_sec - 0.05]
    merged = sorted(kept + new_segs, key=lambda x: (x.start, x.end))
    for i, s in enumerate(merged, start=1):
        s.id = i
    proj.segments = merged
    recompute_speaker_stats(proj)
    save_project(proj)
    return {"added": len(new_segs), "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/clear-transcription")
def api_clear_transcription(project_id: str):
    """Clear ONLY this project's transcription segments, speech detection cache, and transcription cache."""
    proj = _require_project(project_id)
    clear_project_stage_cache(proj, "transcription")
    invalidate_speech_detection_cache(proj.project_dir)
    proj.segments = []
    proj.detected_language = ""
    proj.audio_event_report = {}
    proj.transcription_qc = {}
    if proj.status in ("transcribed", "translated", "voiced"):
        proj.status = "imported" if proj.video.source_path else "created"
        proj.last_completed_stage = proj.status
    save_project(proj)
    return {"cleared": True, "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/audio/reanalyze")
def api_reanalyze_audio_events(project_id: str, force_reanalyze: bool = Query(True)):
    """Re-analyze original audio into 7 Speech/Music/SFX/Noise/Silence classes via Silero VAD + MIT AST."""
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    wav_16k = folders["audio"] / "original_16k.wav"
    if not wav_16k.exists() and proj.video.source_path:
        extract_audio_wav(proj.video.source_path, wav_16k, 16000, 1)
    if not wav_16k.exists():
        raise HTTPException(status_code=400, detail="Original audio not available.")
    report = analyze_audio_event_timeline(
        wav_16k,
        allow_singing=bool(proj.transcribe_singing),
        project_id=proj.id,
        project_dir=proj.project_dir,
        video_fingerprint=proj.video_fingerprint,
        audio_fingerprint=proj.audio_fingerprint,
        force_reanalyze=force_reanalyze,
    )
    proj.audio_event_report = {k: v for k, v in report.items() if k != "regions"}
    save_project(proj)
    return {"report": report, "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/segments/{seg_id}/retranscribe")
def api_retranscribe_selected_segment(project_id: str, seg_id: int):
    """Re-transcribe ONE selected segment in High Accuracy mode while preserving its timestamps & other segments."""
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    folders = ensure_project_folders(Path(proj.project_dir))
    wav_16k = folders["audio"] / "original_16k.wav"
    if not wav_16k.exists() and proj.video.source_path:
        extract_audio_wav(proj.video.source_path, wav_16k, 16000, 1)
    if not wav_16k.exists():
        raise HTTPException(status_code=400, detail="Original audio not available.")
    settings = load_settings()
    proj.segments, stats = recheck_unclear_segments(
        wav_16k,
        proj.segments,
        source_language=proj.source_language if proj.source_language != "auto" else (proj.detected_language or "auto"),
        model_id=proj.whisper_model,
        settings=settings,
        segment_ids=[seg_id],
        respect_user_edits=False,
    )
    save_project(proj)
    updated_seg = next((s for s in proj.segments if s.id == seg_id), seg)
    return {"segment": updated_seg.model_dump(), "stats": stats, "project": proj.model_dump()}


@app.get("/api/projects/{project_id}/audio/range-preview")
def api_audio_range_preview(project_id: str, start_sec: float = Query(0.0), end_sec: float = Query(5.0)):
    """Replay any selected time range [start_sec, end_sec] of the original audio."""
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    src_wav = folders["audio"] / "original_16k.wav"
    if not src_wav.exists() and proj.video.source_path:
        extract_audio_wav(proj.video.source_path, src_wav, 16000, 1)
    if not src_wav.exists():
        raise HTTPException(status_code=404, detail="Original audio not available.")
    slice_wav = folders["preview"] / f"range_{int(start_sec*10)}_{int(end_sec*10)}.wav"
    extract_audio_slice(str(src_wav), max(0.0, start_sec), max(start_sec + 0.2, end_sec), slice_wav)
    return FileResponse(str(slice_wav), media_type="audio/wav")


@app.put("/api/projects/{project_id}/segments")
def api_update_segments(project_id: str, req: UpdateSegmentsReq):
    proj = _require_project(project_id)
    old_map = {s.id: s for s in proj.segments}
    src_lang = proj.detected_language or proj.source_language

    for seg in req.segments:
        prev = old_map.get(seg.id)
        if prev:
            if seg.original_text != prev.original_text:
                seg.user_edited_orig = True
            if seg.translated_text != prev.translated_text:
                seg.user_edited_trans = True
                if seg.status == "voiced":
                    seg.status = "edited"
                record_user_translation_edit(src_lang, proj.target_language, proj.translation_style, seg.original_text, seg.translated_text)

    proj.segments = req.segments
    # Refresh speaker counts & durations
    for spk in proj.speakers:
        s_segs = [s for s in proj.segments if s.speaker_id == spk.speaker_id]
        spk.segment_count = len(s_segs)
        spk.total_duration = round(sum(max(0.0, s.end - s.start) for s in s_segs), 2)

    folders = ensure_project_folders(Path(proj.project_dir))
    write_project_subtitles(folders["subtitles"], proj.segments, proj.subtitles, proj.video.width, proj.video.height)
    save_project(proj)
    return proj.model_dump()


@app.post("/api/projects/{project_id}/bulk-script")
def api_apply_bulk_script(project_id: str, req: BulkScriptReq):
    """Preserve classic 1-to-1 numbered aligned editor compatibility!"""
    proj = _require_project(project_id)
    orig_map: dict[int, str] = {}
    for line in (req.orig_text or "").splitlines():
        m = re.match(r"^\s*(\d+)\.\s*(?:\[[0-9.]+s\s*-\s*[0-9.]+s\]\s*)?(.*)$", line.strip())
        if m:
            orig_map[int(m.group(1))] = m.group(2).strip()

    trans_map: dict[int, str] = {}
    for line in (req.trans_text or "").splitlines():
        m = re.match(r"^\s*(\d+)\.\s*(.*)$", line.strip())
        if m:
            trans_map[int(m.group(1))] = m.group(2).strip()

    src_lang = proj.detected_language or proj.source_language
    for seg in proj.segments:
        if seg.id in orig_map and orig_map[seg.id] and orig_map[seg.id] != seg.original_text:
            seg.original_text = orig_map[seg.id]
            seg.user_edited_orig = True
        if seg.id in trans_map and trans_map[seg.id] and trans_map[seg.id] != seg.translated_text:
            seg.translated_text = trans_map[seg.id]
            seg.user_edited_trans = True
            seg.status = "edited"
            record_user_translation_edit(
                src_lang,
                proj.target_language,
                proj.translation_style,
                seg.original_text,
                seg.translated_text,
                project_id=proj.id,
                project_dir=proj.project_dir,
                video_fingerprint=proj.video_fingerprint,
                audio_fingerprint=proj.audio_fingerprint,
                segment_id=seg.id,
                speaker_id=seg.speaker_id,
            )

    save_project(proj)
    return proj.model_dump()


@app.post("/api/projects/{project_id}/segments/{seg_id}/split")
def api_split_segment(project_id: str, seg_id: int, req: SplitSegmentReq):
    proj = _require_project(project_id)
    idx = next((i for i, s in enumerate(proj.segments) if s.id == seg_id), None)
    if idx is None:
        raise HTTPException(status_code=404, detail="Segment not found.")

    seg = proj.segments[idx]
    ratio = max(0.2, min(0.8, float(req.split_ratio)))
    mid_t = round(seg.start + (seg.end - seg.start) * ratio, 2)

    o1, o2 = split_text_linguistically_safe(seg.original_text, ratio=ratio)
    t1, t2 = split_text_linguistically_safe(seg.translated_text, ratio=ratio) if seg.translated_text else ("", "")

    seg1 = seg.model_copy(update={
        "end": mid_t,
        "original_text": o1,
        "translated_text": t1,
        "status": "edited",
        "voice_audio_path": None,
        "autofit_audio_path": None,
        "scheduled_start": None,
        "scheduled_end": None,
    })
    seg2 = seg.model_copy(update={
        "start": mid_t,
        "original_text": o2,
        "translated_text": t2,
        "status": "edited",
        "voice_audio_path": None,
        "autofit_audio_path": None,
        "scheduled_start": None,
        "scheduled_end": None,
    })

    proj.segments = proj.segments[:idx] + [seg1, seg2] + proj.segments[idx + 1 :]
    for new_i, s in enumerate(proj.segments, start=1):
        s.id = new_i
    save_project(proj)
    return proj.model_dump()


@app.post("/api/projects/{project_id}/segments/merge")
def api_merge_segments(project_id: str, req: MergeSegmentsReq):
    proj = _require_project(project_id)
    i1 = next((i for i, s in enumerate(proj.segments) if s.id == req.first_id), None)
    i2 = next((i for i, s in enumerate(proj.segments) if s.id == req.second_id), None)
    if i1 is None or i2 is None or i1 == i2:
        raise HTTPException(status_code=400, detail="Select two distinct segments to merge.")
    a, b = (i1, i2) if i1 < i2 else (i2, i1)
    s1, s2 = proj.segments[a], proj.segments[b]

    merged = s1.model_copy(update={
        "start": min(s1.start, s2.start),
        "end": max(s1.end, s2.end),
        "original_text": f"{s1.original_text} {s2.original_text}".strip(),
        "translated_text": f"{s1.translated_text} {s2.translated_text}".strip(),
        "confidence": round((s1.confidence + s2.confidence) / 2.0, 2),
        "status": "edited",
        "voice_audio_path": None,
    })
    new_list = [s for idx, s in enumerate(proj.segments) if idx not in (a, b)]
    new_list.insert(a, merged)
    for new_i, s in enumerate(new_list, start=1):
        s.id = new_i
    proj.segments = new_list
    save_project(proj)
    return proj.model_dump()


class ExtendWindowReq(BaseModel):
    extra_sec: Optional[float] = None  # None = auto-extend into full safe silent gap


class MoveClipReq(BaseModel):
    delta_ms: Optional[int] = None
    new_start: Optional[float] = None


class TimingLockReq(BaseModel):
    locked: Optional[bool] = None  # None = toggle


class SegmentSpeedReq(BaseModel):
    speed: float = 1.0


@app.post("/api/projects/{project_id}/segments/{seg_id}/extend-window")
def api_extend_segment_window(project_id: str, seg_id: int, req: ExtendWindowReq):
    """Safely extend a dialogue window into available silent gap without overlapping the next speaker."""
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    if seg.timing_locked:
        raise HTTPException(status_code=400, detail="Segment timing is locked. Unlock timing first.")

    if seg.original_start_locked is None:
        seg.original_start_locked = seg.start
    if seg.original_end_locked is None:
        seg.original_end_locked = seg.end

    windows = compute_segment_timing_windows(
        proj.segments,
        video_duration=proj.video.duration,
        safety_margin_ms=proj.audio_mix.autofit_safety_margin_ms,
        allow_gap_extension=True,
        global_offset_ms=proj.audio_mix.global_offset_ms,
    )
    win = windows.get(seg.id, {})
    safe_max_end = float(win.get("safe_extend_end", seg.end))
    g_off = float(proj.audio_mix.global_offset_ms or 0) / 1000.0
    max_raw_end = max(seg.end, safe_max_end - g_off - (seg.timing_offset_ms / 1000.0))

    if req.extra_sec is not None and req.extra_sec > 0:
        target_end = min(max_raw_end, round(seg.end + float(req.extra_sec), 3))
    else:
        target_end = round(max_raw_end, 3)

    added_sec = round(max(0.0, target_end - seg.end), 3)
    seg.end = target_end
    analyze_project_autofit_status(proj)
    save_project(proj)
    return {"segment": seg.model_dump(), "added_sec": added_sec, "new_end": seg.end, "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/segments/{seg_id}/move-clip")
def api_move_segment_clip(project_id: str, seg_id: int, req: MoveClipReq):
    """Move a segment's clip on the timeline (by delta_ms or exact new_start) safely inside video bounds."""
    proj = _require_project(project_id)
    ordered = sorted(proj.segments, key=lambda s: (s.start, s.id))
    idx = next((i for i, s in enumerate(ordered) if s.id == seg_id), None)
    if idx is None:
        raise HTTPException(status_code=404, detail="Segment not found.")
    seg = ordered[idx]
    if seg.timing_locked:
        raise HTTPException(status_code=400, detail="Segment timing is locked. Unlock timing first.")

    if seg.original_start_locked is None:
        seg.original_start_locked = seg.start
    if seg.original_end_locked is None:
        seg.original_end_locked = seg.end

    dur = max(0.15, seg.end - seg.start)
    vid_dur = max(float(proj.video.duration or 0.0), max((s.end for s in ordered), default=0.0))
    margin = max(0.03, float(proj.audio_mix.autofit_safety_margin_ms or 80) / 1000.0)

    if req.new_start is not None:
        desired_start = float(req.new_start)
    elif req.delta_ms is not None:
        desired_start = seg.start + (float(req.delta_ms) / 1000.0)
    else:
        desired_start = seg.start

    min_s = 0.0
    if idx > 0 and ordered[idx - 1].speaker_id == seg.speaker_id:
        min_s = max(0.0, ordered[idx - 1].end + margin)
    max_s = max(min_s, (vid_dur - dur) if vid_dur > dur else desired_start)
    if idx + 1 < len(ordered) and ordered[idx + 1].speaker_id == seg.speaker_id:
        max_s = min(max_s, max(min_s, ordered[idx + 1].start - dur - margin))

    clamped_start = round(max(min_s, min(max_s, desired_start)), 3)
    seg.start = clamped_start
    seg.end = round(clamped_start + dur, 3)
    seg.scheduled_start = clamped_start
    if seg.autofit_adjusted_duration:
        seg.scheduled_end = round(clamped_start + float(seg.autofit_adjusted_duration), 3)
    analyze_project_autofit_status(proj)
    save_project(proj)
    return {"segment": seg.model_dump(), "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/segments/{seg_id}/timing-lock")
def api_toggle_segment_timing_lock(project_id: str, seg_id: int, req: TimingLockReq):
    """Lock or unlock a segment's timing so Auto-Fit & sync scheduler never alter it."""
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    seg.timing_locked = (not seg.timing_locked) if req.locked is None else bool(req.locked)
    analyze_project_autofit_status(proj)
    save_project(proj)
    return {"segment": seg.model_dump(), "locked": seg.timing_locked, "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/segments/{seg_id}/speed")
def api_apply_segment_speed(project_id: str, seg_id: int, req: SegmentSpeedReq):
    """Adjust speaking speed for a single segment using formant-preserving Rubber Band & re-measure duration."""
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    if seg.timing_locked:
        raise HTTPException(status_code=400, detail="Segment timing is locked. Unlock timing first.")
    settings = load_settings()
    try:
        res = apply_manual_segment_speed(proj, seg, req.speed, settings)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    save_project(proj)
    return {**res, "segment": seg.model_dump(), "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/segments/{seg_id}/reset-timing")
def api_reset_segment_timing(project_id: str, seg_id: int):
    """Restore original word-aligned timestamps, unlock timing, reset speed & offset cleanly."""
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    if seg.original_start_locked is not None:
        seg.start = seg.original_start_locked
    if seg.original_end_locked is not None:
        seg.end = seg.original_end_locked
    seg.timing_offset_ms = 0
    seg.timing_locked = False
    reset_project_autofit(proj, segment_ids=[seg_id])
    save_project(proj)
    return {"segment": seg.model_dump(), "project": proj.model_dump()}


@app.get("/api/projects/{project_id}/segments/{seg_id}/orig-audio")
def api_segment_original_audio(project_id: str, seg_id: int):
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    folders = ensure_project_folders(Path(proj.project_dir))
    src_wav = folders["audio"] / "original_16k.wav"
    if not src_wav.exists() and proj.video.source_path:
        extract_audio_wav(proj.video.source_path, src_wav, 16000, 1)
    slice_wav = folders["preview"] / f"orig_seg_{seg_id:04d}.wav"
    extract_audio_slice(str(src_wav), seg.start, seg.end, slice_wav)
    return FileResponse(str(slice_wav), media_type="audio/wav")


@app.get("/api/projects/{project_id}/segments/{seg_id}/voice-audio")
def api_segment_voice_audio(project_id: str, seg_id: int):
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg or not seg.voice_audio_path or not os.path.exists(seg.voice_audio_path):
        raise HTTPException(status_code=404, detail="Generated voice clip not found. Generate voice first.")
    return FileResponse(seg.voice_audio_path, media_type="audio/wav")


@app.post("/api/projects/{project_id}/segments/{seg_id}/regenerate-voice")
def api_regenerate_segment_voice(project_id: str, seg_id: int):
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")

    settings = load_settings()
    folders = ensure_project_folders(Path(proj.project_dir))
    tpl_map = {t.id: t for t in list_voice_templates()}
    single_spk = (
        build_speaker_from_character(
            proj.single_voice_character_id,
            voice_engine=proj.single_voice_engine or proj.default_tts_engine or "edge_tts",
            fallback_lang=proj.target_language,
        )
        if proj.voice_mode == "single"
        else None
    )

    res = resolve_and_validate_segment(proj, seg, settings, tpl_map, single_voice_speaker=single_spk)
    if not res.valid:
        seg.status = "error"
        seg.validation_status = res.validation_status
        seg.error_message = res.error_message
        seg.selection_reason = res.selection_reason
        save_project(proj)
        raise HTTPException(status_code=400, detail=res.error_message)

    spk = single_spk if single_spk else next(sp for sp in proj.speakers if sp.speaker_id == seg.speaker_id)
    tpl = tpl_map.get(spk.voice_template_id) if spk.voice_template_id else None

    try:
        wav_path, dur, engine_used = synthesize_segment_voice(
            seg, spk, proj.target_language, folders["voices"], settings, tpl, project=proj, resolution=res
        )
        # Immediately run measured Auto-Fit on this segment when auto sync is enabled so badge & Adjusted audio stay fresh!
        if proj.audio_mix.sync_mode == "auto":
            autofit_project_segments(proj, settings=settings, templates_map=tpl_map, segment_ids=[seg_id])
    except Exception as exc:
        save_project(proj)
        raise HTTPException(status_code=500, detail=str(exc))

    save_project(proj)
    return {"segment": seg.model_dump(), "engine_used": engine_used, "selection_reason": res.selection_reason}


# ---------------------------------------------------------------------------
# Translation Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/projects/{project_id}/translate")
def api_translate(project_id: str, req: TranslateReq):
    proj = _require_project(project_id)
    if req.target_language:
        proj.target_language = req.target_language
        if proj.speakers:
            settings = load_settings()
            assign_distinct_speaker_voices(proj.speakers, proj.target_language, settings.voxcpm2_prefer_engine)
    if req.translation_style:
        proj.translation_style = req.translation_style
    if req.glossary is not None:
        proj.glossary = req.glossary
    save_project(proj)
    return PIPELINE.start_translate_job(
        project_id,
        force_overwrite_edited=req.force_overwrite_edited,
        segment_ids=req.segment_ids,
    )


# ---------------------------------------------------------------------------
# Speaker & Voice Studio Endpoints
# ---------------------------------------------------------------------------
@app.put("/api/projects/{project_id}/speakers")
def api_update_speakers(project_id: str, req: UpdateSpeakersReq):
    proj = _require_project(project_id)
    settings = load_settings()
    eff_default_engine = proj.default_tts_engine or settings.default_tts_engine or "edge_tts"

    old_by_id = {s.speaker_id: s for s in proj.speakers}
    proj.speakers = req.speakers
    gender_changed_ids: set[str] = set()

    for spk in proj.speakers:
        old = old_by_id.get(spk.speaker_id)
        # Support "auto" (reset to detected_gender) and "unknown" (alias for "uncertain")
        req_gender = (spk.gender or "uncertain").lower()
        reset_to_auto = False
        if req_gender == "auto":
            spk.gender = spk.detected_gender or "uncertain"
            spk.manual_override = False
            reset_to_auto = True
        elif req_gender == "unknown":
            spk.gender = "uncertain"

        gender_changed = reset_to_auto or (old is not None and old.gender != spk.gender)
        char_changed = old is not None and old.voice_character_id != spk.voice_character_id
        if gender_changed and not char_changed:
            # Gender changed by user without picking a new character -> auto-match a compatible character!
            if "(Uncertain)" in (spk.display_name or "") and spk.gender in ("female", "male", "neutral"):
                spk.display_name = spk.display_name.replace("(Uncertain)", f"({spk.gender.title()})")
            spk.voice_character_id = None
            spk.assigned_character_name = ""
            spk.fallback_voice_id = ""
            spk.pitch_shift_hz = 0
            spk.rate_percent = 0
            spk.manual_override = False
            spk.voxcpm_style_prompt = (
                "natural clear female voice, expressive conversational tone"
                if spk.gender == "female"
                else (
                    "natural clear neutral voice, balanced conversational tone"
                    if spk.gender == "neutral"
                    else "natural clear male voice, expressive conversational tone"
                )
            )
            gender_changed_ids.add(spk.speaker_id)
        else:
            spk.manual_override = not reset_to_auto
            # Authoritatively sync Edge voice ID / pitch / rate from the newly chosen Character!
            sync_speaker_character_fields(spk, proj.target_language)

    if gender_changed_ids:
        assign_distinct_speaker_voices(proj.speakers, proj.target_language, eff_default_engine, force_reassign=False)
        for spk in proj.speakers:
            if spk.speaker_id in gender_changed_ids:
                # Keep manual_override=True when user explicitly chose Male/Female/Neutral/Unknown
                spk.manual_override = spk.gender != spk.detected_gender or spk.gender in ("male", "female", "neutral")

    recompute_speaker_stats(proj)
    if proj.characters:
        build_scenes_and_characters(proj, analyze_visuals=False)
    save_project(proj)
    return proj.model_dump()


class AutoPipelineReq(BaseModel):
    mode: str = "auto_review"  # auto | auto_review
    resume: bool = True
    force_rediarize: bool = False
    num_speakers: Optional[int] = None


class AddSpeakerReq(BaseModel):
    display_name: str = ""
    gender: str = "female"
    voice_character_id: Optional[str] = None
    voice_engine: str = "edge_tts"


class SplitSpeakerReq(BaseModel):
    segment_ids: Optional[list[int]] = None


@app.get("/api/tts/engines")
def api_tts_engines():
    """Return live status of PRIMARY (Standard Edge-TTS) and SECONDARY (VoxCPM2) TTS engines."""
    return get_tts_engines_status(load_settings())


@app.get("/api/projects/{project_id}/assignments/validate")
def api_validate_assignments(project_id: str):
    """Run Central Speaker Assignment validation across every speaker & segment."""
    proj = _require_project(project_id)
    settings = load_settings()
    tpl_map = {t.id: t for t in list_voice_templates()}
    single_spk = (
        build_speaker_from_character(
            proj.single_voice_character_id,
            voice_engine=proj.single_voice_engine or proj.default_tts_engine or "edge_tts",
            fallback_lang=proj.target_language,
        )
        if proj.voice_mode == "single"
        else None
    )
    return validate_project_assignments(proj, settings, tpl_map, single_spk)


@app.get("/api/projects/{project_id}/tts-debug-log")
def api_tts_debug_log(project_id: str, limit: int = Query(250, ge=1, le=1000)):
    """Return per-segment TTS voice selection & generation debug log."""
    proj = _require_project(project_id)
    return {"project_id": proj.id, "entries": load_generation_logs(proj.project_dir, limit=limit)}


@app.get("/api/projects/{project_id}/audio-validation-report")
def api_audio_validation_report(project_id: str, recompute: bool = Query(True)):
    """Return the 10-metric Real Audio Validation & Part 3 Completeness Dashboard report."""
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    rep_file = folders["audio"] / "audio_validation_report.json"
    if not recompute and rep_file.exists():
        try:
            return json.loads(rep_file.read_text(encoding="utf-8"))
        except Exception:
            pass
    wav_16k = folders["audio"] / "original_16k.wav"
    report = build_audio_validation_report(proj, str(wav_16k) if wav_16k.exists() else None)
    save_project(proj)
    return report


@app.get("/api/projects/{project_id}/transcription-completeness")
def api_transcription_completeness(project_id: str):
    """Part 3 Speech Recognition Completeness Dashboard + 6-category audio coverage timeline."""
    return api_audio_validation_report(project_id, recompute=True)


@app.get("/api/projects/{project_id}/quality-dashboard")
def api_quality_dashboard(project_id: str):
    """
    Unified 8-Indicator Quality Assurance Panel:
      1. Speech detection status
      2. Transcription completeness warnings
      3. Low-confidence segments
      4. Possible missing dialogue
      5. Translation accuracy warnings
      6. Unnatural Khmer expression warnings
      7. Number conversion warnings
      8. Speaker identification warnings
    """
    from studio.khmer_localizer import run_translation_qa

    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    wav_16k = folders["audio"] / "original_16k.wav"
    asr_rep = build_audio_validation_report(proj, str(wav_16k) if wav_16k.exists() else None)

    spk_map = {s.speaker_id: s for s in (proj.speakers or [])}
    acc_warns: list[dict[str, Any]] = []
    kh_warns: list[dict[str, Any]] = []
    num_warns: list[dict[str, Any]] = []

    for seg in proj.segments or []:
        if not (seg.translated_text or "").strip():
            continue
        spk = spk_map.get(seg.speaker_id)
        qa = run_translation_qa(
            seg,
            target_language=proj.target_language,
            style_key=proj.translation_style,
            speaker_gender=spk.gender if spk else "uncertain",
            numeral_style=proj.khmer_numeral_style,
            glossary=proj.glossary,
        )
        seg.translation_qa_score = qa["score"]
        seg.translation_qa_warnings = qa["warnings"]
        for w in qa.get("accuracy_warnings", []):
            acc_warns.append({"segment_id": seg.id, "warning": w})
        for w in qa.get("khmer_warnings", []):
            kh_warns.append({"segment_id": seg.id, "warning": w})
        for w in qa.get("number_warnings", []):
            num_warns.append({"segment_id": seg.id, "warning": w})

    spk_warns: list[dict[str, Any]] = []
    for spk in proj.speakers or []:
        if spk.gender in ("uncertain", "unknown"):
            spk_warns.append({"speaker_id": spk.speaker_id, "warning": f"{spk.display_name}: uncertain voice presentation ({int(spk.gender_confidence*100)}%)"})
        if spk.assignment_status in ("unassigned", "incompatible"):
            spk_warns.append({"speaker_id": spk.speaker_id, "warning": f"{spk.display_name}: {spk.assignment_status}"})

    susp_gaps = asr_rep.get("suspicious_speech_gaps", [])
    low_conf = asr_rep.get("low_confidence_segment_ids", [])
    comp_warns: list[str] = []
    if len(susp_gaps) > 0:
        comp_warns.append(f"{len(susp_gaps)} possible missing active-speech interval(s) detected.")
    if len(low_conf) > 0:
        comp_warns.append(f"{len(low_conf)} low-confidence segment(s) need review.")
    if asr_rep.get("audio_quality_warning"):
        comp_warns.append(str(asr_rep["audio_quality_warning"]))

    evt = proj.audio_event_report or {}
    speech_status = "ready" if len(proj.segments or []) > 0 else "not_run"
    completeness_passed = bool(
        proj.transcript_completeness_approved
        or (len(proj.segments or []) > 0 and len(susp_gaps) == 0 and len(low_conf) == 0)
    )

    # Full 12-Metric Quality Control Dashboard (Section 9 of Master Prompt)
    total_segs = len(proj.segments or [])
    translated_segs = sum(1 for s in (proj.segments or []) if (s.translated_text or "").strip())
    voiced_segs = sum(1 for s in (proj.segments or []) if s.voice_audio_path and os.path.exists(s.voice_audio_path))
    failed_voice_ids = [s.id for s in (proj.segments or []) if s.status == "error"]
    fit_info = analyze_project_autofit_status(proj)
    fit_rows = fit_info.get("segments", [])
    overflow_items = [
        {"segment_id": r["segment_id"], "overflow_sec": r["overflow_sec"], "warning": f"Segment #{r['segment_id']} overflows by +{r['overflow_sec']}s"}
        for r in fit_rows
        if r.get("status") == "OVERFLOW"
    ]
    overlap_items = [
        {"segment_id": r["segment_id"], "warning": f"Segment #{r['segment_id']} high overlap risk ({r.get('overlap_risk')})"}
        for r in fit_rows
        if r.get("overlap_risk") == "high"
    ]
    export_exists = any(os.path.exists(e.path) for e in (proj.exports or []))
    export_status_label = "Completed" if export_exists else ("Processing" if proj.status == "rendering" else "Pending")
    trans_err_total = len(acc_warns) + len(num_warns)
    review_status_label = (
        "Completed"
        if (proj.transcript_completeness_approved and proj.translation_review_approved)
        else ("Needs Review" if (len(low_conf) > 0 or len(susp_gaps) > 0 or trans_err_total > 0 or len(spk_warns) > 0) else "Ready")
    )
    overall_status_label = (
        "Failed"
        if (len(failed_voice_ids) > 0 or proj.status == "failed")
        else (
            "Processing"
            if proj.status in ("processing", "transcribing", "translating", "synthesizing", "rendering")
            else (
                "Warning"
                if (len(overflow_items) > 0 or len(overlap_items) > 0)
                else (
                    "Needs Review"
                    if (len(low_conf) > 0 or len(susp_gaps) > 0 or trans_err_total > 0 or len(spk_warns) > 0)
                    else ("Completed" if (total_segs > 0 and voiced_segs == total_segs) else "Ready")
                )
            )
        )
    )
    save_project(proj)

    return {
        "project_id": proj.id,
        "overall_status": overall_status_label,
        "transcript_completeness_approved": bool(proj.transcript_completeness_approved),
        "translation_review_approved": bool(proj.translation_review_approved),
        "completeness_gate_passed": completeness_passed,
        # 12 Quality Control Dashboard Metrics (Section 9)
        "qc_metrics": {
            "video_duration_sec": round(float(proj.video.duration or asr_rep.get("original_audio_duration_sec", 0.0) or 0.0), 2),
            "detected_speech_segments": total_segs,
            "detected_speakers": len(proj.speakers or []),
            "transcription_completion_pct": asr_rep.get("speech_coverage_pct", 0.0),
            "unclear_segments_count": len(low_conf),
            "missing_dialogue_warnings_count": len(susp_gaps),
            "translation_errors_count": trans_err_total,
            "translation_translated_count": translated_segs,
            "translation_review_status": review_status_label,
            "voice_generation_progress_pct": round((voiced_segs / max(1, total_segs)) * 100.0, 1) if total_segs else 0.0,
            "voice_generated_count": voiced_segs,
            "voice_failed_count": len(failed_voice_ids),
            "voice_failed_segment_ids": failed_voice_ids[:50],
            "timeline_fitting_errors_count": len(overflow_items),
            "timeline_fitting_errors": overflow_items[:50],
            "audio_overlap_warnings_count": len(overlap_items),
            "audio_overlap_warnings": overlap_items[:50],
            "export_status": export_status_label,
            "export_count": len(proj.exports or []),
        },
        "speech_detection": {
            "status": speech_status,
            "vad_speech_sec": asr_rep.get("vad_speech_duration_sec", 0.0),
            "transcribed_sec": asr_rep.get("transcribed_speech_duration_sec", 0.0),
            "coverage_pct": asr_rep.get("speech_coverage_pct", 0.0),
            "event_speech_sec": evt.get("speech_total_sec", 0.0),
        },
        "transcription_completeness_warnings": comp_warns,
        "low_confidence_segments": {"count": len(low_conf), "segment_ids": low_conf[:50]},
        "possible_missing_dialogue": {"count": len(susp_gaps), "gaps": susp_gaps[:30]},
        "translation_accuracy_warnings": {"count": len(acc_warns), "items": acc_warns[:50]},
        "unnatural_khmer_warnings": {"count": len(kh_warns), "items": kh_warns[:50]},
        "number_conversion_warnings": {"count": len(num_warns), "items": num_warns[:50]},
        "speaker_identification_warnings": {"count": len(spk_warns), "items": spk_warns},
    }


class ApproveReviewReq(BaseModel):
    transcript_completeness_approved: Optional[bool] = None
    translation_review_approved: Optional[bool] = None


@app.post("/api/projects/{project_id}/approve-review")
def api_approve_review(project_id: str, req: ApproveReviewReq):
    """Independently approve Original Transcript Completeness and/or Translated Script."""
    proj = _require_project(project_id)
    if req.transcript_completeness_approved is not None:
        proj.transcript_completeness_approved = bool(req.transcript_completeness_approved)
    if req.translation_review_approved is not None:
        proj.translation_review_approved = bool(req.translation_review_approved)
    if proj.transcript_completeness_approved and proj.translation_review_approved:
        proj.review_approved = True
    save_project(proj)
    return {
        "transcript_completeness_approved": proj.transcript_completeness_approved,
        "translation_review_approved": proj.translation_review_approved,
        "project": proj.model_dump(),
    }


class VerifySegReq(BaseModel):
    verified: Optional[bool] = None


@app.post("/api/projects/{project_id}/segments/{seg_id}/verify")
def api_verify_segment(project_id: str, seg_id: int, req: VerifySegReq):
    """Mark a transcript segment as manually verified (updates Completeness Timeline)."""
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    seg.manually_verified = (not seg.manually_verified) if req.verified is None else bool(req.verified)
    if seg.manually_verified:
        seg.needs_review = False
        seg.verification_status = "verified"
    save_project(proj)
    return {"segment": seg.model_dump(), "project": proj.model_dump()}


class TranslationReviewReq(BaseModel):
    action: str = "approve"  # approve | use_alternative | restore_previous | regenerate
    custom_text: Optional[str] = None


@app.post("/api/projects/{project_id}/segments/{seg_id}/translation-review")
def api_translation_review(project_id: str, seg_id: int, req: TranslationReviewReq):
    """
    Part 1 Section 5 Khmer Translation Review Panel action:
      - approve: marks segment translation approved (with optional manual text)
      - use_alternative: swaps to alternative_translation cleanly & preserves previous in history
      - restore_previous: restores the most recent previous version from translation_history
      - regenerate: re-translates this single segment with context, number localization & QA
    """
    from studio.khmer_localizer import run_translation_qa
    from studio.translation_engine import translate_segments

    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")

    act = (req.action or "approve").strip().lower()
    spk = next((s for s in proj.speakers if s.speaker_id == seg.speaker_id), None)
    gender = spk.gender if spk else "uncertain"

    def _push_history(old_t: str) -> None:
        ot = (old_t or "").strip()
        if ot:
            hist = list(seg.translation_history or [])
            if not hist or hist[-1] != ot:
                hist.append(ot)
                seg.translation_history = hist[-8:]

    if act == "approve":
        if req.custom_text is not None and req.custom_text.strip() != seg.translated_text.strip():
            _push_history(seg.translated_text)
            seg.translated_text = req.custom_text.strip()
            seg.user_edited_trans = True
        seg.translation_approved = True
        seg.status = "translated"
    elif act == "use_alternative":
        alt = (seg.alternative_translation or "").strip()
        if not alt:
            raise HTTPException(status_code=400, detail="No alternative translation available for this segment.")
        old_t = seg.translated_text
        _push_history(old_t)
        seg.translated_text = alt
        seg.alternative_translation = old_t
        seg.user_edited_trans = True
        seg.translation_approved = True
        seg.status = "edited"
    elif act == "restore_previous":
        hist = list(seg.translation_history or [])
        if not hist:
            raise HTTPException(status_code=400, detail="No previous translation version stored for this segment.")
        prev_v = hist.pop()
        seg.translation_history = hist
        seg.translated_text = prev_v
        seg.user_edited_trans = True
        seg.status = "edited"
    elif act == "regenerate":
        settings = load_settings()
        _push_history(seg.translated_text)
        translate_segments(
            [seg],
            proj.speakers,
            source_language=proj.detected_language or proj.source_language,
            target_language=proj.target_language,
            style_key=proj.translation_style,
            glossary=proj.glossary,
            settings=settings,
            respect_user_edits=False,
            use_tm=False,
            story_context=proj.name,
            project_id=proj.id,
            project_dir=proj.project_dir,
            video_fingerprint=proj.video_fingerprint,
            audio_fingerprint=proj.audio_fingerprint,
            numeral_style=proj.khmer_numeral_style,
            auto_select_style=False,
        )
        seg.translation_approved = False
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported review action: {act}")

    qa = run_translation_qa(
        seg,
        target_language=proj.target_language,
        style_key=proj.translation_style,
        speaker_gender=gender,
        numeral_style=proj.khmer_numeral_style,
        glossary=proj.glossary,
    )
    seg.translation_qa_score = qa["score"]
    seg.translation_qa_warnings = qa["warnings"]
    if not seg.alternative_translation:
        seg.alternative_translation = qa["alternative"]
    save_project(proj)
    return {"segment": seg.model_dump(), "qa": qa, "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/auto-pipeline")
def api_auto_pipeline(project_id: str, req: AutoPipelineReq):
    _require_project(project_id)
    return PIPELINE.start_auto_pipeline_job(
        project_id,
        mode=req.mode,
        resume=req.resume,
        force_rediarize=req.force_rediarize,
        num_speakers=req.num_speakers,
    )


@app.get("/api/projects/{project_id}/review-summary")
def api_review_summary(project_id: str):
    proj = _require_project(project_id)
    summary = build_review_summary(proj)
    save_project(proj)
    return summary


@app.post("/api/projects/{project_id}/speakers/auto-match")
def api_speakers_auto_match(project_id: str, force_reassign: bool = Query(False)):
    proj = _require_project(project_id)
    settings = load_settings()
    assign_distinct_speaker_voices(
        proj.speakers,
        proj.target_language,
        preferred_engine=proj.default_tts_engine or settings.default_tts_engine or "edge_tts",
        force_reassign=force_reassign,
    )
    recompute_speaker_stats(proj)
    if proj.characters:
        build_scenes_and_characters(proj, analyze_visuals=False)
    save_project(proj)
    return proj.model_dump()


@app.post("/api/projects/{project_id}/speakers/add")
def api_add_speaker(project_id: str, req: AddSpeakerReq):
    proj = _require_project(project_id)
    spk = add_manual_speaker(
        proj,
        display_name=req.display_name,
        gender=req.gender,
        voice_character_id=req.voice_character_id,
        voice_engine=req.voice_engine,
    )
    save_project(proj)
    return {"speaker": spk.model_dump(), "project": proj.model_dump()}


@app.delete("/api/projects/{project_id}/speakers/{speaker_id}")
def api_delete_speaker(project_id: str, speaker_id: str, reassign_to: Optional[str] = Query(None)):
    proj = _require_project(project_id)
    if not delete_speaker_profile(proj, speaker_id, reassign_to_id=reassign_to):
        raise HTTPException(status_code=404, detail="Speaker not found.")
    save_project(proj)
    return proj.model_dump()


@app.post("/api/projects/{project_id}/speakers/{speaker_id}/split")
def api_split_speaker(project_id: str, speaker_id: str, req: SplitSpeakerReq):
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    vocals = folders["audio"] / "vocals.wav"
    if not vocals.exists():
        vocals = folders["audio"] / "original_16k.wav"
    new_spk = split_speaker_profile(
        proj,
        speaker_id,
        segment_ids_for_new=req.segment_ids,
        vocals_wav_path=vocals if vocals.exists() else None,
        voices_dir=folders["voices"],
    )
    if not new_spk:
        raise HTTPException(status_code=400, detail="Speaker needs at least 2 segments to split.")
    save_project(proj)
    return {"new_speaker": new_spk.model_dump(), "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/speakers/merge")
def api_merge_speakers(project_id: str, req: MergeSpeakersReq):
    proj = _require_project(project_id)
    if not merge_speaker_profiles(proj, req.source_speaker_id, req.target_speaker_id):
        raise HTTPException(status_code=400, detail="Source and target speaker must be valid and different.")
    save_project(proj)
    return proj.model_dump()


@app.post("/api/projects/{project_id}/speakers/rediarize")
def api_rediarize(project_id: str, req: RediarizeReq, force_unlock: bool = Query(False), force_reanalyze: bool = Query(True)):
    proj = _require_project(project_id)
    if not proj.segments:
        raise HTTPException(status_code=400, detail="Transcribe video first.")
    folders = ensure_project_folders(Path(proj.project_dir))
    settings = load_settings()
    if force_reanalyze:
        invalidate_voice_classification_cache(proj.project_dir)

    # Prefer untouched original_16k.wav so neural Wav2Vec2 & ECAPA-TDNN see clean natural acoustics!
    audio_src = folders["audio"] / "original_16k.wav"
    if not audio_src.exists():
        audio_src = folders["audio"] / "vocals.wav"
    if not audio_src.exists() and proj.video.source_path:
        extract_audio_wav(proj.video.source_path, audio_src, 16000, 1)

    eff_engine = proj.default_tts_engine or settings.default_tts_engine or "edge_tts"
    proj.segments, proj.speakers = diarize_and_match_speakers(
        vocals_wav_path=audio_src,
        segments=proj.segments,
        voices_dir=folders["voices"],
        target_language=proj.target_language,
        preferred_engine=eff_engine,
        num_speakers=req.num_speakers,
        existing_speakers=proj.speakers or None,
        preserve_locked=not force_unlock,
        project_id=proj.id,
        project_dir=proj.project_dir,
        video_fingerprint=proj.video_fingerprint,
        audio_fingerprint=proj.audio_fingerprint,
    )
    recompute_speaker_stats(proj)
    if proj.characters:
        build_scenes_and_characters(proj, analyze_visuals=False)
    save_project(proj)
    return proj.model_dump()


@app.post("/api/projects/{project_id}/speakers/reanalyze-voices")
def api_reanalyze_all_voices(project_id: str, force_reanalyze: bool = Query(True), force_unlock: bool = Query(False)):
    """Force-reanalyze ALL speaker voice classifications directly from the untouched original audio waveform."""
    proj = _require_project(project_id)
    if not proj.speakers:
        raise HTTPException(status_code=400, detail="No speakers detected yet.")
    folders = ensure_project_folders(Path(proj.project_dir))
    audio_src = folders["audio"] / "original_16k.wav"
    if not audio_src.exists():
        audio_src = folders["audio"] / "vocals.wav"
    if not audio_src.exists() and proj.video.source_path:
        extract_audio_wav(proj.video.source_path, audio_src, 16000, 1)
    if not audio_src.exists():
        raise HTTPException(status_code=400, detail="Original audio not available.")
    settings = load_settings()
    eff_engine = proj.default_tts_engine or settings.default_tts_engine or "edge_tts"
    results = reanalyze_all_speakers_voices(
        proj,
        audio_src,
        preferred_engine=eff_engine,
        force_reanalyze=force_reanalyze,
        force_unlock=force_unlock,
    )
    if proj.characters:
        build_scenes_and_characters(proj, analyze_visuals=False)
    save_project(proj)
    return {"results": results, "project": proj.model_dump()}


class LockSpeakerReq(BaseModel):
    locked: bool = True


@app.post("/api/projects/{project_id}/speakers/{speaker_id}/analyze")
def api_analyze_speaker(project_id: str, speaker_id: str, force_reanalyze: bool = Query(True)):
    """Run pretrained Wav2Vec2 neural + full acoustic voice analysis on one speaker."""
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    audio_src = folders["audio"] / "original_16k.wav"
    if not audio_src.exists():
        audio_src = folders["audio"] / "vocals.wav"
    if not audio_src.exists() and proj.video.source_path:
        extract_audio_wav(proj.video.source_path, audio_src, 16000, 1)
    if not audio_src.exists():
        raise HTTPException(status_code=400, detail="Original audio not available for analysis.")
    try:
        res = analyze_single_speaker_voice(proj, speaker_id, audio_src, force_reanalyze=force_reanalyze)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    save_project(proj)
    return {"result": res, "project": proj.model_dump()}


@app.post("/api/diagnostics/classify-voice-audio")
async def api_diagnostics_classify_voice_audio(
    file: UploadFile = File(...),
    expected_label: str = Query(""),
):
    """
    Diagnostic Voice Classifier Testing Interface:
    Accepts any uploaded audio/video file, normalizes to 16 kHz mono WAV, runs Silero VAD +
    pretrained `audeering/wav2vec2-large-robust-24-ft-age-gender` + full acoustic feature summary,
    and returns waveform peaks, speech segments, pitch distribution, probabilities, model metadata,
    processing time, and optional verification against a manually supplied ground-truth label.
    """
    suffix = Path(file.filename or "sample.wav").suffix.lower() or ".wav"
    with tempfile.TemporaryDirectory(prefix="diag_voice_") as td:
        raw_path = Path(td) / f"upload{suffix}"
        wav_path = Path(td) / "diag_16k.wav"
        with open(raw_path, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
        try:
            extract_audio_wav(str(raw_path), wav_path, sample_rate=16000, channels=1)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode uploaded audio: {exc}")
        report = diagnose_audio_file(wav_path, expected_label=expected_label)
        report["filename"] = file.filename or "sample.wav"
        return report


@app.post("/api/projects/{project_id}/speakers/{speaker_id}/lock")
def api_lock_speaker(project_id: str, speaker_id: str, req: LockSpeakerReq):
    """Persistently lock or unlock a speaker's confirmed voice profile & TTS assignment."""
    proj = _require_project(project_id)
    spk = next((s for s in proj.speakers if s.speaker_id == speaker_id), None)
    if not spk:
        raise HTTPException(status_code=404, detail="Speaker not found.")
    spk.locked = bool(req.locked)
    if spk.locked:
        spk.manual_override = True
        spk.needs_review = False
    for ch in (proj.characters or []):
        if spk.speaker_id in (ch.speaker_ids or []) or ch.primary_speaker_id == spk.speaker_id:
            ch.locked = spk.locked
    recompute_speaker_stats(proj)
    save_project(proj)
    return proj.model_dump()


@app.post("/api/projects/{project_id}/speakers/{speaker_id}/reset")
def api_reset_speaker(project_id: str, speaker_id: str):
    """Reset a speaker's manual override & lock back to detected voice profile and re-match Voice Library."""
    proj = _require_project(project_id)
    settings = load_settings()
    eff_engine = proj.default_tts_engine or settings.default_tts_engine or "edge_tts"
    spk = reset_speaker_assignment(proj, speaker_id, preferred_engine=eff_engine)
    if not spk:
        raise HTTPException(status_code=404, detail="Speaker not found.")
    if proj.characters:
        build_scenes_and_characters(proj, analyze_visuals=False)
    save_project(proj)
    return proj.model_dump()


@app.get("/api/projects/{project_id}/speakers/{speaker_id}/preview-original")
def api_speaker_original_sample(project_id: str, speaker_id: str):
    proj = _require_project(project_id)
    spk = next((s for s in proj.speakers if s.speaker_id == speaker_id), None)
    if not spk or not spk.reference_audio_path or not os.path.exists(spk.reference_audio_path):
        raise HTTPException(status_code=404, detail="Speaker reference audio not available.")
    return FileResponse(spk.reference_audio_path, media_type="audio/wav")


@app.post("/api/projects/{project_id}/speakers/{speaker_id}/preview-target")
def api_speaker_target_preview(project_id: str, speaker_id: str, req: PreviewVoiceReq):
    proj = _require_project(project_id)
    spk = next((s for s in proj.speakers if s.speaker_id == speaker_id), None)
    if not spk:
        raise HTTPException(status_code=404, detail="Speaker not found.")

    sample = req.sample_text.strip()
    if not sample:
        # Use first translated line spoken by this speaker
        first_seg = next((s for s in proj.segments if s.speaker_id == speaker_id and (s.translated_text or s.original_text)), None)
        if first_seg:
            sample = (first_seg.translated_text or first_seg.original_text)[:140]
        else:
            sample = "សួស្តី! នេះជាសំឡេងសាកល្បងរបស់ខ្ញុំ។" if proj.target_language == "km" else "Hello! This is my translated AI voice preview."

    folders = ensure_project_folders(Path(proj.project_dir))
    settings = load_settings()
    tpl = get_voice_template(spk.voice_template_id) if spk.voice_template_id else None
    out_wav = folders["preview"] / f"preview_{speaker_id.lower()}.wav"
    try:
        path, engine_used = synthesize_speaker_preview(spk, sample, proj.target_language, out_wav, settings, tpl)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    spk.preview_audio_path = str(path)
    save_project(proj)
    return {"audio_url": f"/api/media/stream?path={path}", "engine_used": engine_used, "sample_text": sample}


@app.post("/api/voice-characters/{char_id}/preview")
def api_preview_voice_character(char_id: str, req: PreviewVoiceReq):
    if not vl_get_character(char_id):
        raise HTTPException(status_code=404, detail=f"Voice character '{char_id}' not found.")
    settings = load_settings()
    try:
        path, engine_used, sample_text, from_cache = synthesize_character_preview(
            char_id=char_id,
            settings=settings,
            engine=req.engine,
            custom_text=req.sample_text,
            force_regen=req.force_regen,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {
        "audio_url": f"/api/media/stream?path={path}",
        "download_url": f"/api/voice-library/{char_id}/download-preview",
        "engine_used": engine_used,
        "sample_text": sample_text,
        "cached": from_cache,
        "voxcpm2_verified": engine_used.startswith("voxcpm2"),
    }


@app.post("/api/projects/{project_id}/speakers/{speaker_id}/apply-character")
def api_apply_character_to_speaker(project_id: str, speaker_id: str, req: ApplyCharacterReq):
    proj = _require_project(project_id)
    char = vl_get_character(req.character_id)
    if not char:
        raise HTTPException(status_code=404, detail=f"Voice character '{req.character_id}' not found.")
    spk = next((s for s in proj.speakers if s.speaker_id == speaker_id), None)
    if not spk:
        raise HTTPException(status_code=404, detail="Speaker not found.")

    spk.voice_character_id = str(char["id"])
    spk.assigned_character_name = str(char["name"])
    # If speaker was uncertain, confirm gender from chosen character; otherwise preserve detected presentation so mismatch warnings stay visible!
    if spk.gender == "uncertain" and char.get("gender") in ("female", "male"):
        spk.gender = str(char["gender"])
        if "(Uncertain)" in (spk.display_name or ""):
            spk.display_name = spk.display_name.replace("(Uncertain)", f"({spk.gender.title()})")
    spk.manual_override = True
    spk.fallback_voice_id = str(char.get("edge_voice_id") or spk.fallback_voice_id)
    spk.pitch_shift_hz = int(char.get("pitch_hz", 0))
    spk.rate_percent = int(char.get("rate_percent", 0))
    spk.voxcpm_style_prompt = str(char.get("voxcpm_prompt") or "")
    if char.get("reference_audio_path") and os.path.exists(str(char["reference_audio_path"])):
        spk.reference_audio_path = str(char["reference_audio_path"])
        spk.reference_text = str(char.get("reference_text") or "")
        spk.voxcpm_mode = str(char.get("voxcpm_mode") or "clone")
    if req.voice_engine in ("voxcpm2", "edge_tts"):
        spk.voice_engine = req.voice_engine
    elif char.get("engine") in ("voxcpm2", "edge_tts"):
        spk.voice_engine = str(char["engine"])
    vl_mark_used(req.character_id)
    recompute_speaker_stats(proj)
    if proj.characters:
        build_scenes_and_characters(proj, analyze_visuals=False)
    save_project(proj)
    return proj.model_dump()


# ---------------------------------------------------------------------------
# Advanced AI Voice Character Library Endpoints (SQLite)
# ---------------------------------------------------------------------------
@app.get("/api/voice-library")
def api_voice_library_list(
    search: str = Query(""),
    language: str = Query("all"),
    gender: str = Query("all"),
    collection: str = Query("all"),
    tag: str = Query(""),
    favorites_only: bool = Query(False),
    sort_by: str = Query("recent"),
):
    return {
        "characters": vl_list_characters(
            search=search,
            language=language,
            gender=gender,
            collection=collection,
            tag=tag,
            favorites_only=favorites_only,
            sort_by=sort_by,
        ),
        "collections": vl_get_collections(),
        "styles": VOICE_STYLES,
    }


@app.post("/api/voice-library")
def api_voice_library_create(payload: dict[str, Any]):
    src_audio = payload.pop("source_audio_path", None)
    try:
        char = vl_create_character(payload, source_audio_path=src_audio)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return char


@app.put("/api/voice-library/{char_id}")
def api_voice_library_update(char_id: str, payload: dict[str, Any]):
    updated = vl_update_character(char_id, payload)
    if not updated:
        raise HTTPException(status_code=404, detail="Voice character not found.")
    return updated


@app.post("/api/voice-library/{char_id}/duplicate")
def api_voice_library_duplicate(char_id: str):
    dup = vl_duplicate_character(char_id)
    if not dup:
        raise HTTPException(status_code=404, detail="Voice character not found.")
    return dup


@app.delete("/api/voice-library/{char_id}")
def api_voice_library_delete(char_id: str):
    if not vl_delete_character(char_id):
        raise HTTPException(status_code=404, detail="Voice character not found.")
    return {"deleted": True}


@app.post("/api/voice-library/upload-reference")
async def api_voice_library_upload_ref(file: UploadFile = File(...)):
    """Accept uploaded or mic-recorded reference audio, convert to 24kHz WAV, and run quality validation."""
    ext = Path(file.filename or "recording.webm").suffix.lower() or ".webm"
    raw_tmp = VOICE_REFS_DIR / f"upload_{os.urandom(5).hex()}{ext}"
    with open(raw_tmp, "wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    try:
        clean_wav = convert_and_store_reference_audio(str(raw_tmp), f"ref_{os.urandom(5).hex()}")
        report = vl_validate_audio(clean_wav)
        return {
            "reference_audio_path": str(clean_wav),
            "audio_url": f"/api/media/stream?path={clean_wav}",
            "validation": report,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Audio processing failed: {exc}")
    finally:
        raw_tmp.unlink(missing_ok=True)


@app.post("/api/voice-library/validate-audio")
def api_voice_library_validate_audio(req: ValidateAudioReq):
    if not req.audio_path or not os.path.exists(req.audio_path):
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return {"validation": vl_validate_audio(req.audio_path)}


@app.post("/api/voice-library/compare")
def api_voice_library_compare(req: CompareVoicesReq):
    settings = load_settings()
    ca = vl_get_character(req.char_a_id)
    cb = vl_get_character(req.char_b_id)
    if not ca or not cb:
        raise HTTPException(status_code=404, detail="Select two valid characters to compare.")
    text = (req.sample_text or "").strip() or str(ca.get("sample_text") or "Hello, comparing two AI voices.")
    try:
        pa, ea, _, _ = synthesize_character_preview(req.char_a_id, settings, engine=req.engine, custom_text=text, force_regen=True)
        pb, eb, _, _ = synthesize_character_preview(req.char_b_id, settings, engine=req.engine, custom_text=text, force_regen=True)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {
        "sample_text": text,
        "a": {"id": ca["id"], "name": ca["name"], "audio_url": f"/api/media/stream?path={pa}", "engine_used": ea},
        "b": {"id": cb["id"], "name": cb["name"], "audio_url": f"/api/media/stream?path={pb}", "engine_used": eb},
    }


@app.get("/api/voice-library/{char_id}/download-preview")
def api_voice_library_download_preview(char_id: str):
    c = vl_get_character(char_id)
    if not c or not c.get("preview_audio_path") or not os.path.exists(str(c["preview_audio_path"])):
        raise HTTPException(status_code=404, detail="Generate a preview first.")
    safe_n = re.sub(r"[^A-Za-z0-9._-]", "_", c["name"])
    return FileResponse(str(c["preview_audio_path"]), filename=f"{safe_n}_preview.wav", media_type="audio/wav")


@app.get("/api/voice-library/{char_id}/export")
def api_voice_library_export(char_id: str):
    bundle = vl_export_character(char_id)
    if not bundle:
        raise HTTPException(status_code=404, detail="Voice character not found.")
    return JSONResponse(
        content=bundle,
        headers={"Content-Disposition": f'attachment; filename="{char_id}_profile.json"'},
    )


@app.post("/api/voice-library/import")
def api_voice_library_import(bundle: dict[str, Any]):
    try:
        return vl_import_character(bundle)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid voice profile bundle: {exc}")


# ---------------------------------------------------------------------------
# Dynamic Desktop Workspace Layout Persistence Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/workspace/layouts")
def api_workspace_layouts():
    return ws_list_all()


@app.put("/api/workspace/state")
def api_workspace_save_state(payload: dict[str, Any]):
    cur = ws_load_state()
    if "active_layout_id" in payload:
        cur["active_layout_id"] = payload["active_layout_id"]
    if "accent_color" in payload:
        cur["accent_color"] = payload["accent_color"]
    if "ui_mode" in payload and payload["ui_mode"] in ("easy", "advanced"):
        cur["ui_mode"] = payload["ui_mode"]
    if "current_layout" in payload:
        cur["current_layout"] = payload["current_layout"]
    ws_save_state(cur)
    return ws_list_all()


@app.post("/api/workspace/layouts")
def api_workspace_save_custom(req: SaveWorkspaceLayoutReq):
    entry = ws_save_custom_layout(req.name, req.layout)
    return {"saved": entry, "workspace": ws_list_all()}


@app.delete("/api/workspace/layouts/{layout_id}")
def api_workspace_delete_custom(layout_id: str):
    if not ws_delete_custom_layout(layout_id):
        raise HTTPException(status_code=404, detail="Custom layout not found.")
    return {"deleted": True, "workspace": ws_list_all()}


@app.post("/api/workspace/reset")
def api_workspace_reset(preset_id: str = Query("default")):
    preset = PREDEFINED_LAYOUTS.get(preset_id, PREDEFINED_LAYOUTS["default"])
    cur = ws_load_state()
    cur["active_layout_id"] = preset["id"]
    cur["current_layout"] = json.loads(json.dumps(preset))
    ws_save_state(cur)
    return ws_list_all()


@app.post("/api/workspace/clear")
def api_workspace_clear(req: ClearWorkspaceReq):
    """
    Safely clear the active editing session's temporary preview files while strictly preserving:
      - All saved projects (project_data/project.json, segments, speakers)
      - Voice Character Library (voice_library.db + refs/previews)
      - Saved voice templates, application settings, workspace layouts, original videos & exported videos
    """
    removed = 0
    if req.project_id:
        proj = load_project(req.project_id)
        if proj:
            if req.save_before_clear:
                save_project(proj)
            folders = ensure_project_folders(Path(proj.project_dir))
            # Only remove disposable session preview slices (never touch exports, voices, or source!)
            for tmp_file in list(folders["preview"].glob("orig_seg_*.wav")) + list(folders["preview"].glob("range_*.wav")) + [folders["preview"] / "synced_mix_preview.wav"]:
                if tmp_file.exists():
                    try:
                        tmp_file.unlink()
                        removed += 1
                    except OSError:
                        pass
    return {
        "cleared": True,
        "removed_temp_files": removed,
        "preserved": ["saved_projects", "voice_library", "voice_templates", "settings", "workspace_layouts", "exports"],
    }


@app.post("/api/projects/{project_id}/audio/separate")
def api_separate_stems(project_id: str, req: SeparateStemsReq):
    _require_project(project_id)
    return PIPELINE.start_separate_stems_job(
        project_id,
        separation_model=req.separation_model,
        force_recompute=req.force_recompute,
    )


@app.get("/api/projects/{project_id}/audio/stems")
def api_get_audio_stems(project_id: str):
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    files = {
        "original": folders["audio"] / "original_24k.wav",
        "vocals": folders["audio"] / "vocals.wav",
        "bgm": folders["audio"] / "bgm.wav",
        "sfx": folders["audio"] / "sfx.wav",
        "ambient": folders["audio"] / "ambient.wav",
    }
    report = proj.separation_report or {}
    rep_path = folders["audio"] / "separation_report.json"
    if not report and rep_path.exists():
        try:
            report = json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:
            report = {}
    return {
        "ready": all(p.exists() for p in files.values()),
        "stems": {
            k: {
                "exists": p.exists(),
                "audio_url": f"/api/media/stream?path={p}" if p.exists() else "",
                "download_url": f"/api/projects/{project_id}/audio/stems/{k}/download" if p.exists() else "",
            }
            for k, p in files.items()
        },
        "report": report,
    }


@app.get("/api/projects/{project_id}/audio/stems/{stem_name}/download")
def api_download_stem(project_id: str, stem_name: str):
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    mapping = {
        "original": folders["audio"] / "original_24k.wav",
        "vocals": folders["audio"] / "vocals.wav",
        "bgm": folders["audio"] / "bgm.wav",
        "sfx": folders["audio"] / "sfx.wav",
        "ambient": folders["audio"] / "ambient.wav",
    }
    target = mapping.get(stem_name)
    if not target or not target.exists():
        raise HTTPException(status_code=404, detail=f"Stem '{stem_name}' not separated yet.")
    safe_n = re.sub(r"[^A-Za-z0-9._-]", "_", proj.name)
    return FileResponse(str(target), filename=f"{safe_n}_{stem_name}.wav", media_type="audio/wav")


@app.post("/api/projects/{project_id}/generate-voices")
def api_generate_voices(project_id: str, req: GenerateVoicesReq):
    _require_project(project_id)
    return PIPELINE.start_voice_generation_job(
        project_id,
        only_missing=req.only_missing,
        speaker_id=req.speaker_id,
    )


# ---------------------------------------------------------------------------
# Audio Sync & Mixer Preview Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/projects/{project_id}/audio/preview-mix")
def api_preview_audio_mix(project_id: str, req: PreviewMixReq):
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    settings = load_settings()

    if not proj.video.source_path or not os.path.exists(proj.video.source_path):
        raise HTTPException(status_code=400, detail="Source video missing.")

    stems = separate_stems(
        proj.video.source_path,
        folders["audio"],
        sample_rate=int(settings.audio_sample_rate or 24000),
        use_demucs=proj.audio_mix.use_demucs,
        expected_duration=proj.video.duration,
        separation_model=proj.audio_mix.separation_model,
    )
    proj.stems_ready = True
    if stems.get("report"):
        proj.separation_report = stems["report"]
    preview_wav = folders["preview"] / "synced_mix_preview.wav"
    _, stats = build_synchronized_mix(
        proj.segments,
        stems,
        proj.audio_mix,
        preview_wav,
        sample_rate=int(settings.audio_sample_rate or 24000),
        clip_start_sec=req.start_sec,
        clip_end_sec=req.end_sec,
        target_duration_sec=proj.video.duration,
        expected_voices_dir=folders["voices"],
    )
    save_project(proj)
    return {"audio_url": f"/api/media/stream?path={preview_wav}", "stats": stats}


@app.get("/api/projects/{project_id}/audio/qc-report")
def api_audio_qc_report(project_id: str):
    """Run Phase 7 Pre-Export Audio Quality Control analysis and return full report."""
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    settings = load_settings()
    stems = {
        "original": str(folders["audio"] / "original_24k.wav"),
        "vocals": str(folders["audio"] / "vocals.wav"),
        "bgm": str(folders["audio"] / "bgm.wav"),
        "sfx": str(folders["audio"] / "sfx.wav"),
    }
    mixed_candidate = folders["audio"] / "mixed_master.wav"
    if not mixed_candidate.exists():
        mixed_candidate = folders["preview"] / "synced_mix_preview.wav"
    return build_audio_qc_report(
        proj,
        stems=stems,
        mixed_wav_path=mixed_candidate if mixed_candidate.exists() else None,
        expected_sample_rate=int(settings.audio_sample_rate or 24000),
    )


# ---------------------------------------------------------------------------
# Project-Isolated Cache, Reset, Refresh & Scene-Aware Character Endpoints
# ---------------------------------------------------------------------------
class ClearCacheReq(BaseModel):
    scope: str = "project"  # project | all
    project_id: Optional[str] = None
    clear_stems: bool = False


class RecheckUnclearReq(BaseModel):
    segment_ids: Optional[list[int]] = None
    respect_user_edits: bool = True


class UpdateCharacterReq(BaseModel):
    display_name: Optional[str] = None
    gender: Optional[str] = None
    relationship: Optional[str] = None
    pronoun_preference: Optional[str] = None
    voice_profile_id: Optional[str] = None
    voice_engine: Optional[str] = None
    locked: Optional[bool] = None
    notes: Optional[str] = None


class MergeCharactersReq(BaseModel):
    source_character_id: str
    target_character_id: str


class ReassignSpeakerCharReq(BaseModel):
    speaker_id: str
    target_character_id: str


@app.get("/api/cache/info")
def api_cache_info(project_id: Optional[str] = Query(None)):
    """Return accurate storage size of selected project cache and application-wide cache."""
    proj = load_project(project_id) if project_id else None
    return get_cache_storage_info(proj)


@app.post("/api/cache/clear")
def api_cache_clear(req: ClearCacheReq):
    """Safely clear selected project cache or all application cache without touching user media or saved projects."""
    if req.scope == "all":
        res = clear_all_app_cache()
        res["after"] = get_cache_storage_info(load_project(req.project_id) if req.project_id else None)
        return res
    if not req.project_id:
        raise HTTPException(status_code=400, detail="project_id is required when scope='project'.")
    proj = _require_project(req.project_id)
    res = clear_project_cache(proj, clear_stems=req.clear_stems)
    save_project(proj)
    res["after"] = get_cache_storage_info(proj)
    return res


@app.post("/api/projects/{project_id}/clear-data")
def api_clear_current_project_data(project_id: str):
    """Clear current project's transcript, translation, voices, scenes & cache while preserving original video & settings."""
    proj = _require_project(project_id)
    res = clear_current_project_data(proj)
    save_project(proj)
    return {"result": res, "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/refresh")
def api_refresh_project(project_id: str):
    """Reload project cleanly from disk, revalidate source fingerprints & strip any foreign/broken audio references."""
    proj = _require_project(project_id)
    validation = revalidate_project_integrity(proj)
    save_project(proj)
    return {"project": proj.model_dump(), "validation": validation}


@app.post("/api/projects/{project_id}/transcription/recheck-unclear")
def api_recheck_unclear(project_id: str, req: RecheckUnclearReq):
    """Run Pass 2 High-Accuracy recheck on unclear/low-confidence or selected segments."""
    _require_project(project_id)
    return PIPELINE.start_recheck_unclear_job(
        project_id,
        segment_ids=req.segment_ids,
        respect_user_edits=req.respect_user_edits,
    )


@app.post("/api/projects/{project_id}/scenes/analyze")
def api_analyze_scenes(project_id: str):
    """Detect visual scene boundaries and map recurring audio speakers to stable CHARACTER_XXX identities."""
    _require_project(project_id)
    return PIPELINE.start_scene_analysis_job(project_id)


@app.put("/api/projects/{project_id}/characters/{character_id}")
def api_update_character(project_id: str, character_id: str, req: UpdateCharacterReq):
    """Edit character name, gender, voice profile, TTS engine, or Lock/Unlock state (syncs to linked speakers)."""
    proj = _require_project(project_id)
    ch = next((c for c in proj.characters if c.character_id == character_id), None)
    if not ch:
        raise HTTPException(status_code=404, detail="Character not found.")

    if req.display_name is not None and req.display_name.strip():
        ch.display_name = req.display_name.strip()
    if req.gender in ("female", "male", "uncertain"):
        ch.gender = req.gender
    if req.relationship is not None:
        ch.relationship = req.relationship.strip()
    if req.pronoun_preference is not None and req.pronoun_preference.lower() in ("auto", "male", "female", "neutral"):
        ch.pronoun_preference = req.pronoun_preference.lower()
    if req.voice_profile_id is not None:
        ch.voice_profile_id = req.voice_profile_id or None
        if ch.voice_profile_id:
            vc = vl_get_character(ch.voice_profile_id)
            if vc:
                ch.voice_profile_name = str(vc["name"])
                if ch.gender == "uncertain" and vc.get("gender") in ("female", "male"):
                    ch.gender = str(vc["gender"])
        else:
            ch.voice_profile_name = ""
    if req.voice_engine in ("edge_tts", "voxcpm2"):
        ch.voice_engine = req.voice_engine
    if req.locked is not None:
        ch.locked = bool(req.locked)
    if req.notes is not None:
        ch.notes = req.notes

    sync_character_to_speakers(proj, character_id)
    recompute_speaker_stats(proj)
    build_scenes_and_characters(proj, analyze_visuals=False)
    save_project(proj)
    updated_ch = next((c for c in proj.characters if c.character_id == character_id), ch)
    out = proj.model_dump()
    out["character"] = updated_ch.model_dump()
    return out


@app.post("/api/projects/{project_id}/characters/merge")
def api_merge_characters(project_id: str, req: MergeCharactersReq):
    proj = _require_project(project_id)
    if not merge_character_profiles(proj, req.source_character_id, req.target_character_id):
        raise HTTPException(status_code=400, detail="Select two distinct valid characters to merge.")
    recompute_speaker_stats(proj)
    save_project(proj)
    return proj.model_dump()


@app.post("/api/projects/{project_id}/characters/reassign-speaker")
def api_reassign_speaker_to_character(project_id: str, req: ReassignSpeakerCharReq):
    proj = _require_project(project_id)
    if not reassign_speaker_to_character(proj, req.speaker_id, req.target_character_id):
        raise HTTPException(status_code=400, detail="Speaker or target character not found.")
    recompute_speaker_stats(proj)
    save_project(proj)
    return proj.model_dump()


# ---------------------------------------------------------------------------
# Auto-Fit Long Khmer Speech Duration Endpoints
# ---------------------------------------------------------------------------
class AutoFitRunReq(BaseModel):
    preset: Optional[str] = None  # natural (1.05x) | balanced (1.10x) | maximum (1.15x)
    segment_ids: Optional[list[int]] = None
    safety_margin_ms: Optional[int] = None
    allow_gap_extension: Optional[bool] = None
    allow_tts_regen: Optional[bool] = None


class AutoFitResetReq(BaseModel):
    segment_ids: Optional[list[int]] = None


@app.get("/api/projects/{project_id}/autofit/status")
def api_autofit_status(project_id: str):
    """Return live per-segment duration, available timing window, speed, overflow & sync status."""
    proj = _require_project(project_id)
    report = analyze_project_autofit_status(proj)
    report["presets"] = AUTOFIT_PRESETS
    save_project(proj)
    return report


@app.post("/api/projects/{project_id}/autofit/run")
def api_autofit_run(project_id: str, req: AutoFitRunReq):
    """Start non-blocking Khmer-safe Auto-Fit Speech Duration job for all or selected segments."""
    _require_project(project_id)
    return PIPELINE.start_autofit_job(
        project_id,
        preset=req.preset,
        segment_ids=req.segment_ids,
        safety_margin_ms=req.safety_margin_ms,
        allow_gap_extension=req.allow_gap_extension,
        allow_tts_regen=req.allow_tts_regen,
    )


@app.post("/api/projects/{project_id}/autofit/reset")
def api_autofit_reset(project_id: str, req: AutoFitResetReq):
    """Reset adjusted playback speed & delete auto-fit WAVs, restoring original TTS audio."""
    proj = _require_project(project_id)
    report = reset_project_autofit(proj, segment_ids=req.segment_ids)
    save_project(proj)
    return {"report": report, "project": proj.model_dump()}


@app.get("/api/projects/{project_id}/segments/{seg_id}/autofit-audio")
def api_segment_autofit_audio(project_id: str, seg_id: int):
    """Stream the auto-fitted voice WAV (or original voice WAV if not adjusted) for preview."""
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    wav_path = seg.autofit_audio_path if (seg.autofit_audio_path and os.path.exists(seg.autofit_audio_path)) else seg.voice_audio_path
    if not wav_path or not os.path.exists(wav_path):
        raise HTTPException(status_code=404, detail="No generated voice audio found for this segment.")
    return FileResponse(str(wav_path), media_type="audio/wav")


class ApproveRewriteReq(BaseModel):
    rewritten_text: str


@app.post("/api/projects/{project_id}/segments/{seg_id}/suggest-rewrite")
def api_suggest_concise_rewrite(project_id: str, seg_id: int):
    """Generate an optional concise translation rewrite for an OVERFLOW segment (does NOT overwrite until approved!)."""
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    settings = load_settings()
    status = analyze_project_autofit_status(proj)
    row = next((r for r in status.get("segments", []) if r["segment_id"] == seg_id), None)
    avail = float(row["available_duration"]) if row else max(0.5, seg.end - seg.start)
    actual = float(row["adjusted_duration"]) if row and row["adjusted_duration"] > 0 else float(seg.voice_duration or avail)
    res = suggest_concise_rewrite(
        seg=seg,
        target_language=proj.target_language,
        available_sec=avail,
        actual_dur_sec=actual,
        settings=settings,
        story_context=f"{proj.name} {proj.notes}",
    )
    seg.ai_shortened_suggestion = res.get("suggestion", "")
    save_project(proj)
    return {
        "segment_id": seg_id,
        "current_text": seg.translated_text,
        "suggestion": res.get("suggestion", ""),
        "method": res.get("method", ""),
        "changed": bool(res.get("changed", False)),
        "available_duration": avail,
        "current_audio_duration": actual,
    }


@app.post("/api/projects/{project_id}/segments/{seg_id}/approve-rewrite")
def api_approve_concise_rewrite(project_id: str, seg_id: int, req: ApproveRewriteReq):
    """Apply user-approved shortened translation text (clears stale fitted audio so user can re-voice/re-fit cleanly)."""
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    new_txt = (req.rewritten_text or "").strip()
    if not new_txt:
        raise HTTPException(status_code=400, detail="Rewritten text cannot be empty.")
    seg.translated_text = new_txt
    seg.user_edited_trans = True
    seg.status = "edited"
    seg.ai_shortened_suggestion = ""
    seg.autofit_status = "NEEDS REVIEW"
    save_project(proj)
    return {"segment": seg.model_dump(), "project": proj.model_dump()}


class StageCacheClearReq(BaseModel):
    stage: str = "all"  # transcription | translation | tts | all


@app.post("/api/projects/{project_id}/cache/clear-stage")
def api_clear_stage_cache(project_id: str, req: StageCacheClearReq):
    """Section 6 Granular Cache Management: clear transcription, translation, tts, or all project cache safely."""
    proj = _require_project(project_id)
    try:
        res = clear_project_stage_cache(proj, req.stage)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    save_project(proj)
    return {**res, "project": proj.model_dump()}


@app.get("/api/projects/{project_id}/sync-report")
def api_get_sync_report(project_id: str):
    """Section 4 Synchronization Verification Report across all segments."""
    proj = _require_project(project_id)
    settings = load_settings()
    tpl_map = {t.id: t for t in list_voice_templates()}
    rep = verify_and_repair_timeline_sync(proj, settings=settings, templates_map=tpl_map, auto_repair=False)
    save_project(proj)
    return rep


@app.post("/api/projects/{project_id}/sync-report/repair")
def api_repair_sync_report(project_id: str):
    """Section 4 Synchronization Auto-Repair: re-synthesizes missing/corrupt clips and auto-fits overflowing/clipped audio."""
    proj = _require_project(project_id)
    settings = load_settings()
    tpl_map = {t.id: t for t in list_voice_templates()}
    rep = verify_and_repair_timeline_sync(proj, settings=settings, templates_map=tpl_map, auto_repair=True)
    save_project(proj)
    return {"report": rep, "project": proj.model_dump()}


class ReprocessSegReq(BaseModel):
    re_translate: bool = True
    re_voice: bool = True
    force_overwrite_edited: bool = False


@app.post("/api/projects/{project_id}/segments/{seg_id}/reprocess")
def api_reprocess_segment(project_id: str, seg_id: int, req: ReprocessSegReq):
    """Section 6: Reprocess a single selected segment end-to-end (translate -> voice -> measured auto-fit)."""
    from studio.translation_engine import translate_segments

    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    settings = load_settings()
    folders = ensure_project_folders(Path(proj.project_dir))
    tpl_map = {t.id: t for t in list_voice_templates()}

    if req.re_translate:
        translate_segments(
            [seg],
            proj.speakers,
            source_language=proj.detected_language or proj.source_language,
            target_language=proj.target_language,
            style_key=proj.translation_style,
            glossary=proj.glossary,
            settings=settings,
            respect_user_edits=not req.force_overwrite_edited,
            story_context=proj.name,
            project_id=proj.id,
            project_dir=proj.project_dir,
            video_fingerprint=proj.video_fingerprint,
            audio_fingerprint=proj.audio_fingerprint,
        )

    if req.re_voice:
        single_spk = (
            build_speaker_from_character(
                proj.single_voice_character_id,
                voice_engine=proj.single_voice_engine or proj.default_tts_engine or "edge_tts",
                fallback_lang=proj.target_language,
            )
            if proj.voice_mode == "single"
            else None
        )
        res = resolve_and_validate_segment(proj, seg, settings, tpl_map, single_voice_speaker=single_spk)
        if not res.valid:
            save_project(proj)
            raise HTTPException(status_code=400, detail=res.error_message)
        spk = single_spk if single_spk else next(sp for sp in proj.speakers if sp.speaker_id == seg.speaker_id)
        tpl = tpl_map.get(spk.voice_template_id) if spk.voice_template_id else None
        synthesize_segment_voice(seg, spk, proj.target_language, folders["voices"], settings, tpl, project=proj, resolution=res)
        if proj.audio_mix.sync_mode == "auto":
            autofit_project_segments(proj, settings=settings, templates_map=tpl_map, segment_ids=[seg_id])

    save_project(proj)
    return {"segment": seg.model_dump(), "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/reprocess")
def api_reprocess_entire_project(project_id: str):
    """Section 6: Clear stale project caches cleanly and re-run the full isolated pipeline."""
    proj = _require_project(project_id)
    clear_project_stage_cache(proj, "all")
    clear_current_project_data(proj)
    save_project(proj)
    return PIPELINE.start_auto_mode_job(project_id, mode=proj.workflow_mode or "auto_review", resume=False)


# ---------------------------------------------------------------------------
# Subtitles Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/projects/{project_id}/subtitles/preview")
def api_subtitle_preview(project_id: str, fmt: str = Query("srt")):
    proj = _require_project(project_id)
    f = fmt.lower()
    if f == "ass":
        content = generate_ass(proj.segments, proj.subtitles, proj.video.width or 1920, proj.video.height or 1080)
    elif f == "vtt":
        content = generate_vtt(proj.segments, proj.subtitles)
    else:
        content = generate_srt(proj.segments, proj.subtitles)
    return {"format": f, "content": content}


@app.get("/api/projects/{project_id}/subtitles/download/{fmt}")
def api_subtitle_download(project_id: str, fmt: str):
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    paths = write_project_subtitles(folders["subtitles"], proj.segments, proj.subtitles, proj.video.width, proj.video.height)
    f = fmt.lower()
    if f not in paths:
        raise HTTPException(status_code=400, detail="Format must be srt, ass, or vtt.")
    return FileResponse(paths[f], filename=f"{proj.name}_{proj.target_language}.{f}")


@app.get("/api/projects/{project_id}/subtitles/download")
def api_subtitle_download_query(project_id: str, fmt: str = Query("srt")):
    """Independent standalone SRT / ASS / VTT download via query parameter."""
    return api_subtitle_download(project_id, fmt)


# ---------------------------------------------------------------------------
# Targeted Transcription Scan & Repair (Section 3)
# ---------------------------------------------------------------------------
class TargetedScanReq(BaseModel):
    scan_mode: str = "selected_segment"  # selected_segment | all_unclear | missing_speech | custom_range
    segment_id: Optional[int] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    context_margin_sec: float = 0.45
    respect_verified: bool = True


class TargetedApplyReq(BaseModel):
    decision: str = "accept"  # accept | reject | restore
    repairs: list[dict[str, Any]] = []
    force_overwrite_verified: bool = False


@app.post("/api/projects/{project_id}/transcription/targeted-scan")
def api_targeted_transcription_scan(project_id: str, req: TargetedScanReq):
    proj = _require_project(project_id)
    settings = load_settings()
    folders = ensure_project_folders(Path(proj.project_dir))
    wav_16k = folders["audio"] / "original_16k.wav"
    wav_24k = folders["audio"] / "original_24k.wav"
    audio_path = str(wav_16k if wav_16k.exists() else (wav_24k if wav_24k.exists() else ""))
    if not audio_path or not os.path.exists(audio_path):
        raise HTTPException(status_code=400, detail="Project audio track not extracted yet.")
    try:
        res = targeted_scan_transcription(
            audio_wav_path=audio_path,
            segments=proj.segments,
            scan_mode=req.scan_mode,
            source_language=proj.detected_language or proj.source_language,
            model_id=proj.whisper_model or settings.whisper_model,
            settings=settings,
            segment_id=req.segment_id,
            start_sec=req.start_sec,
            end_sec=req.end_sec,
            context_margin_sec=req.context_margin_sec,
            story_context=proj.name,
            allow_singing=bool(proj.transcribe_singing),
            respect_verified=req.respect_verified,
        )
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/projects/{project_id}/transcription/targeted-apply")
def api_targeted_transcription_apply(project_id: str, req: TargetedApplyReq):
    proj = _require_project(project_id)
    save_project_checkpoint(proj, label="pre_asr_repair")
    res = apply_targeted_repair(
        proj,
        repairs=req.repairs,
        decision=req.decision,
        force_overwrite_verified=req.force_overwrite_verified,
    )
    save_project(proj)
    return {**res, "project": proj.model_dump()}


# ---------------------------------------------------------------------------
# Translation Verify -> Repair -> Fallback & Dual Khmer Dubbing Compression (Sec 4 & 5)
# ---------------------------------------------------------------------------
class VerifyRepairTransReq(BaseModel):
    segment_ids: Optional[list[int]] = None
    auto_compress_khmer: bool = True
    respect_user_edits: bool = True


class ToggleShortenedReq(BaseModel):
    use_shortened_for_dub: bool
    shortened_dubbing_translation: Optional[str] = None


@app.post("/api/projects/{project_id}/translation/verify-repair")
def api_verify_repair_translations(project_id: str, req: VerifyRepairTransReq):
    proj = _require_project(project_id)
    settings = load_settings()
    save_project_checkpoint(proj, label="pre_trans_repair")
    rep = verify_and_repair_translations(
        segments=proj.segments,
        speakers=proj.speakers,
        source_language=proj.detected_language or proj.source_language,
        target_language=proj.target_language,
        style_key=proj.translation_style,
        glossary=proj.glossary,
        settings=settings,
        numeral_style=proj.khmer_numeral_style,
        story_context=proj.name,
        project_id=proj.id,
        project_dir=proj.project_dir,
        segment_ids=req.segment_ids,
        auto_compress_khmer=req.auto_compress_khmer,
        respect_user_edits=req.respect_user_edits,
    )
    save_project(proj)
    return {"report": rep, "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/segments/{seg_id}/compress-khmer")
def api_compress_khmer_segment(project_id: str, seg_id: int):
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    windows = compute_segment_timing_windows(proj.segments, proj.video.duration)
    avail = float(windows.get(seg.id, {}).get("available_duration", max(0.5, seg.end - seg.start)))
    full_txt = (seg.full_translation or seg.translated_text or "").strip()
    comp = compress_khmer_for_dubbing(
        full_txt,
        orig_text=seg.original_text,
        available_sec=avail,
        numeral_style=proj.khmer_numeral_style,
        settings=load_settings(),
    )
    seg.full_translation = comp["full_translation"]
    seg.shortened_dubbing_translation = comp["shortened_dubbing_translation"]
    seg.est_full_speech_sec = comp["est_full_sec"]
    seg.est_short_speech_sec = comp["est_short_sec"]
    save_project(proj)
    return {"compression": comp, "segment": seg.model_dump(), "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/segments/{seg_id}/toggle-shortened")
def api_toggle_shortened_dub(project_id: str, seg_id: int, req: ToggleShortenedReq):
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    if req.shortened_dubbing_translation is not None:
        seg.shortened_dubbing_translation = req.shortened_dubbing_translation.strip()
    seg.use_shortened_for_dub = bool(req.use_shortened_for_dub)
    if not seg.full_translation and seg.translated_text:
        seg.full_translation = seg.translated_text
    save_project(proj)
    return {"segment": seg.model_dump(), "project": proj.model_dump()}


# ---------------------------------------------------------------------------
# Packaged Voice Candidate Preview / Apply / Restore & Selected Cache (Section 7)
# ---------------------------------------------------------------------------
class CandidatePreviewReq(BaseModel):
    text_override: Optional[str] = None


class CandidateApplyReq(BaseModel):
    action: str = "replace"  # replace | keep_current | restore_previous


class ClearSelectedVoiceCacheReq(BaseModel):
    segment_ids: Optional[list[int]] = None


@app.post("/api/projects/{project_id}/segments/{seg_id}/voice/preview-candidate")
def api_preview_candidate_voice(project_id: str, seg_id: int, req: CandidatePreviewReq):
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    settings = load_settings()
    tpl_map = {t.id: t for t in list_voice_templates()}
    try:
        res = preview_candidate_segment_voice(proj, seg, settings, tpl_map, text_override=req.text_override)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    save_project(proj)
    res["audio_url"] = f"/api/media/stream?path={res['candidate_audio_path']}"
    res["current_audio_url"] = f"/api/media/stream?path={seg.voice_audio_path}" if seg.voice_audio_path else ""
    return {**res, "segment": seg.model_dump()}


@app.post("/api/projects/{project_id}/segments/{seg_id}/voice/apply-candidate")
def api_apply_candidate_voice(project_id: str, seg_id: int, req: CandidateApplyReq):
    proj = _require_project(project_id)
    seg = next((s for s in proj.segments if s.id == seg_id), None)
    if not seg:
        raise HTTPException(status_code=404, detail="Segment not found.")
    try:
        res = apply_candidate_segment_voice(proj, seg, action=req.action)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    save_project(proj)
    return {**res, "segment": seg.model_dump(), "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/voices/regenerate-failed")
def api_regenerate_failed_voices(project_id: str):
    proj = _require_project(project_id)
    settings = load_settings()
    tpl_map = {t.id: t for t in list_voice_templates()}
    res = regenerate_failed_segments(proj, settings, tpl_map)
    save_project(proj)
    return {**res, "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/voices/clear-selected-cache")
def api_clear_selected_voice_cache(project_id: str, req: ClearSelectedVoiceCacheReq):
    proj = _require_project(project_id)
    res = clear_selected_voice_cache(proj, segment_ids=req.segment_ids)
    save_project(proj)
    return {**res, "project": proj.model_dump()}


# ---------------------------------------------------------------------------
# Multi-Episode Sequential Processing Queue (Section 8)
# ---------------------------------------------------------------------------
class AddEpisodesReq(BaseModel):
    episodes: list[dict[str, Any]]  # [{title, video_path}]


@app.get("/api/projects/{project_id}/episodes")
def api_get_episodes_queue(project_id: str):
    proj = _require_project(project_id)
    return episode_queue_manager.get_queue_status(proj)


@app.post("/api/projects/{project_id}/episodes")
def api_add_episodes(project_id: str, req: AddEpisodesReq):
    proj = _require_project(project_id)
    added = episode_queue_manager.add_episodes(proj, req.episodes)
    return {
        "added_count": len(added),
        "queue": episode_queue_manager.get_queue_status(proj),
        "project": proj.model_dump(),
    }


@app.delete("/api/projects/{project_id}/episodes/{episode_id}")
def api_remove_episode(project_id: str, episode_id: str):
    proj = _require_project(project_id)
    removed = episode_queue_manager.remove_episode(proj, episode_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Episode not found.")
    return {"removed": True, "queue": episode_queue_manager.get_queue_status(proj)}


@app.post("/api/projects/{project_id}/episodes/control/{action}")
def api_control_episode_queue(project_id: str, action: str):
    _require_project(project_id)
    act = (action or "").strip().lower()
    settings = load_settings()
    if act in ("start", "resume"):
        return episode_queue_manager.start_queue(project_id, settings)
    if act == "pause":
        return episode_queue_manager.pause_queue(project_id)
    if act == "stop":
        return episode_queue_manager.stop_queue(project_id)
    raise HTTPException(status_code=400, detail="Action must be start, pause, resume, or stop.")


@app.post("/api/projects/{project_id}/episodes/{episode_id}/retry")
def api_retry_episode(project_id: str, episode_id: str):
    _require_project(project_id)
    try:
        return episode_queue_manager.retry_episode(project_id, episode_id, load_settings())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# ---------------------------------------------------------------------------
# Project Safety: Checkpoints, Crash Recovery & Backup ZIP (Section 10)
# ---------------------------------------------------------------------------
class CreateCheckpointReq(BaseModel):
    label: str = "manual"


@app.get("/api/projects/{project_id}/checkpoints")
def api_list_checkpoints(project_id: str):
    proj = _require_project(project_id)
    return {"checkpoints": list_project_checkpoints(proj)}


@app.post("/api/projects/{project_id}/checkpoints")
def api_create_checkpoint(project_id: str, req: CreateCheckpointReq):
    proj = _require_project(project_id)
    cp = save_project_checkpoint(proj, label=req.label or "manual")
    return {"checkpoint": cp, "checkpoints": list_project_checkpoints(proj)}


@app.post("/api/projects/{project_id}/checkpoints/{checkpoint_id}/restore")
def api_restore_checkpoint(project_id: str, checkpoint_id: str):
    try:
        restored = restore_project_checkpoint(project_id, checkpoint_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"restored": True, "project": restored.model_dump(), "checkpoints": list_project_checkpoints(restored)}


@app.get("/api/projects/{project_id}/backup-zip")
def api_download_project_backup_zip(project_id: str):
    proj = _require_project(project_id)
    zip_path = export_project_backup_zip(proj)
    return FileResponse(str(zip_path), filename=zip_path.name, media_type="application/zip")


# ---------------------------------------------------------------------------
# Real-Time Performance Monitor, Model Lifecycle & 3 Processing Profiles
# ---------------------------------------------------------------------------
class ApplyProfileReq(BaseModel):
    profile: str = "balanced"  # fast | balanced | high_quality
    project_id: Optional[str] = None


@app.get("/api/performance")
def api_get_performance():
    from studio.perf_monitor import perf_monitor

    return perf_monitor.get_snapshot()


@app.post("/api/performance/reset")
def api_reset_performance():
    from studio.perf_monitor import perf_monitor

    perf_monitor.reset()
    return {"reset": True, "snapshot": perf_monitor.get_snapshot()}


@app.get("/api/models/status")
def api_get_models_status():
    from studio.model_manager import model_manager

    return model_manager.validate_local_models(load_settings())


@app.post("/api/models/unload-all")
def api_unload_all_models():
    from studio.model_manager import model_manager

    unloaded = model_manager.unload_all_models()
    return {"unloaded": unloaded, "status": model_manager.validate_local_models(load_settings())}


@app.post("/api/profiles/apply")
def api_apply_processing_profile(req: ApplyProfileReq):
    from studio.model_manager import get_profile_config, normalize_profile_key

    pkey = normalize_profile_key(req.profile)
    cfg = get_profile_config(pkey)
    settings = load_settings()
    settings.processing_profile = pkey
    settings.default_render_profile = str(cfg["render_profile"])
    save_settings(settings)

    updated_proj = None
    if req.project_id:
        proj = load_project(req.project_id)
        if proj:
            proj.processing_profile = pkey
            proj.transcription_mode = str(cfg["asr_mode"])
            proj.render.profile = str(cfg["render_profile"])
            save_project(proj)
            updated_proj = proj.model_dump()

    return {"profile": cfg, "settings": settings.model_dump(), "project": updated_proj}


# ---------------------------------------------------------------------------
# Video Compositing, Masks, Logos + Chroma Key, KOL Banners & Sponsor Mid-Rolls
# ---------------------------------------------------------------------------
class PreviewFrameReq(BaseModel):
    timestamp_sec: float = 0.0
    compositing: Optional[CompositingConfig] = None


class AutoSponsorReq(BaseModel):
    sponsors: Optional[list[dict[str, Any]]] = None


@app.get("/api/dialogs/pick-image")
def api_pick_image():
    fn = _NATIVE_DIALOGS.get("pick_file")
    if fn:
        try:
            return {"path": fn("image") or ""}
        except Exception:
            pass
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        p = filedialog.askopenfilename(filetypes=[("Image Files", "*.png *.jpg *.jpeg *.webp *.bmp"), ("All Files", "*.*")])
        root.destroy()
        return {"path": p or ""}
    except Exception:
        return {"path": ""}


@app.get("/api/projects/{project_id}/compositing")
def api_get_compositing(project_id: str):
    proj = _require_project(project_id)
    return proj.compositing.model_dump()


@app.put("/api/projects/{project_id}/compositing")
def api_update_compositing(project_id: str, cfg: CompositingConfig):
    proj = _require_project(project_id)
    proj.compositing = cfg
    save_project(proj)
    return {"compositing": proj.compositing.model_dump(), "project": proj.model_dump()}


@app.post("/api/projects/{project_id}/compositing/upload-asset")
async def api_upload_compositing_asset(
    project_id: str,
    kind: str = Query("logo"),  # logo | kol | sponsor
    file: UploadFile = File(...),
):
    proj = _require_project(project_id)
    folders = ensure_project_folders(Path(proj.project_dir))
    safe_kind = kind if kind in ("logo", "kol", "sponsor") else "logo"
    assets_dir = folders["source"] / "overlay_assets" / safe_kind
    assets_dir.mkdir(parents=True, exist_ok=True)
    orig_name = Path(file.filename or f"{safe_kind}_asset").name
    clean_name = re.sub(r"[^A-Za-z0-9._\-]+", "_", orig_name) or f"{safe_kind}.bin"
    dest = assets_dir / f"{int(__import__('time').time()) % 100000}_{clean_name}"
    with open(dest, "wb") as f_out:
        while chunk := await file.read(1024 * 1024):
            f_out.write(chunk)
    meta = {}
    if safe_kind in ("kol", "sponsor"):
        try:
            from studio.media_engine import probe_video

            vm = probe_video(str(dest))
            meta = {"duration": vm.duration, "width": vm.width, "height": vm.height, "fps": vm.fps}
        except Exception:
            pass
    return {
        "kind": safe_kind,
        "filename": dest.name,
        "path": str(dest),
        "stream_url": f"/api/media/stream?path={dest}",
        "meta": meta,
    }


@app.post("/api/projects/{project_id}/compositing/preview-frame")
def api_compositing_preview_frame(project_id: str, req: PreviewFrameReq):
    from studio.compositing_engine import render_composited_preview_frame

    proj = _require_project(project_id)
    if req.compositing is not None:
        proj.compositing = req.compositing
        save_project(proj)
    folders = ensure_project_folders(Path(proj.project_dir))
    out_png = folders["preview"] / f"comp_frame_{int(req.timestamp_sec * 100)}.png"
    try:
        render_composited_preview_frame(proj, req.timestamp_sec, out_png)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {
        "timestamp_sec": req.timestamp_sec,
        "image_path": str(out_png),
        "image_url": f"/api/media/stream?path={out_png}&_t={int(__import__('time').time() * 1000)}",
    }


@app.post("/api/projects/{project_id}/compositing/auto-sponsor-times")
def api_auto_sponsor_times(project_id: str, req: AutoSponsorReq):
    from studio.compositing_engine import compute_sponsor_schedule
    from studio.models import SponsorAd

    proj = _require_project(project_id)
    ads = [SponsorAd.model_validate(a) for a in req.sponsors] if req.sponsors is not None else proj.compositing.sponsors
    sched = compute_sponsor_schedule(ads, float(proj.video.duration or 60.0))
    return {"duration_sec": proj.video.duration, "schedule": sched}


@app.get("/api/projects/{project_id}/compositing/timeline")
def api_get_8track_timeline(project_id: str):
    from studio.compositing_engine import build_8track_timeline

    proj = _require_project(project_id)
    return build_8track_timeline(proj)


@app.get("/api/projects/{project_id}/assets/audit")
def api_audit_project_assets(project_id: str):
    from studio.project_manager import audit_project_assets

    proj = _require_project(project_id)
    return audit_project_assets(proj)


@app.get("/api/projects/{project_id}/quality-audit")
def api_project_quality_audit(project_id: str):
    from studio.translation_engine import run_project_quality_audit

    proj = _require_project(project_id)
    return run_project_quality_audit(proj)


@app.post("/api/projects/{project_id}/segments/smart-resegment")
def api_smart_resegment_subtitles(project_id: str):
    from studio.transcription_engine import smart_resegment_subtitles

    proj = _require_project(project_id)
    before_n = len(proj.segments or [])
    proj.segments = smart_resegment_subtitles(proj.segments or [])
    after_n = len(proj.segments)
    save_project(proj)
    return {"before_count": before_n, "after_count": after_n, "merged_count": max(0, before_n - after_n), "project": proj.model_dump()}


# ---------------------------------------------------------------------------
# Rendering & Export Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/projects/{project_id}/render")
def api_render(project_id: str, req: RenderReq):
    proj = _require_project(project_id)
    if req.render:
        proj.render = req.render
    if req.audio_mix:
        proj.audio_mix = req.audio_mix
    if req.subtitles:
        proj.subtitles = req.subtitles
    save_project(proj)
    return PIPELINE.start_render_job(project_id, auto_voice_if_missing=req.auto_voice_if_missing)


# ---------------------------------------------------------------------------
# Voice Templates Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/voice-templates")
def api_list_templates():
    return {"templates": [t.model_dump() for t in list_voice_templates()]}


@app.post("/api/voice-templates")
def api_create_template(req: CreateTemplateReq):
    tpl = save_voice_template(
        name=req.name,
        gender=req.gender,
        language=req.language,
        engine=req.engine,
        voxcpm_mode=req.voxcpm_mode,
        source_reference_audio=req.reference_audio_path,
        reference_text=req.reference_text,
        style_prompt=req.style_prompt,
        cfg_value=req.cfg_value,
        inference_timesteps=req.inference_timesteps,
        fallback_voice_id=req.fallback_voice_id,
        notes=req.notes,
    )
    return tpl.model_dump()


@app.post("/api/voice-templates/from-speaker")
def api_template_from_speaker(req: SaveTemplateFromSpeakerReq):
    proj = _require_project(req.project_id)
    spk = next((s for s in proj.speakers if s.speaker_id == req.speaker_id), None)
    if not spk:
        raise HTTPException(status_code=404, detail="Speaker not found.")
    settings = load_settings()
    tpl = save_voice_template(
        name=req.name or f"{proj.name} - {spk.display_name}",
        gender=spk.gender,
        language=proj.target_language,
        engine=spk.voice_engine,
        voxcpm_mode=spk.voxcpm_mode,
        source_reference_audio=spk.reference_audio_path,
        reference_text=spk.reference_text,
        style_prompt=spk.voxcpm_style_prompt,
        cfg_value=settings.voxcpm2_cfg_value,
        inference_timesteps=settings.voxcpm2_inference_timesteps,
        fallback_voice_id=spk.fallback_voice_id,
        notes=req.notes or f"Cloned from {proj.name} ({spk.speaker_id}, {spk.avg_pitch_hz}Hz)",
    )
    return tpl.model_dump()


@app.delete("/api/voice-templates/{template_id}")
def api_delete_template(template_id: str):
    if not delete_voice_template(template_id):
        raise HTTPException(status_code=404, detail="Template not found.")
    return {"deleted": True}


@app.post("/api/voice-templates/{template_id}/preview")
def api_preview_template(template_id: str, req: PreviewVoiceReq):
    tpl = get_voice_template(template_id)
    if not tpl:
        raise HTTPException(status_code=404, detail="Template not found.")
    settings = load_settings()
    sample = req.sample_text.strip() or (
        "សួស្តី! នេះជាគំរូសំឡេង AI ដែលបានរក្សាទុក។" if tpl.language == "km" else "Hello! This is a preview of this saved AI voice template."
    )
    spk = SpeakerProfile(
        speaker_id=tpl.id,
        display_name=tpl.name,
        gender=tpl.gender,
        reference_audio_path=tpl.reference_audio_path,
        reference_text=tpl.reference_text,
        voice_engine=tpl.engine,
        voxcpm_mode=tpl.voxcpm_mode,
        voxcpm_style_prompt=tpl.style_prompt,
        fallback_voice_id=tpl.fallback_voice_id,
    )
    out_wav = Path(tempfile.gettempdir()) / f"tpl_preview_{tpl.id}.wav"
    try:
        path, engine_used = synthesize_speaker_preview(spk, sample, tpl.language, out_wav, settings, tpl)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"audio_url": f"/api/media/stream?path={path}", "engine_used": engine_used}


# ---------------------------------------------------------------------------
# Jobs & Media Streaming
# ---------------------------------------------------------------------------
@app.get("/api/jobs")
def api_list_jobs(project_id: Optional[str] = Query(None)):
    return {"jobs": PIPELINE.list_jobs(project_id)}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    job = PIPELINE.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str):
    return {"cancelled": PIPELINE.cancel_job(job_id)}


@app.get("/api/media/stream")
def api_stream_media(request: Request, path: str = Query(...)):
    return _stream_file_range(Path(path), request)


# ---------------------------------------------------------------------------
# Frontend Static Files
# ---------------------------------------------------------------------------
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index():
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return PlainTextResponse("Studio web UI missing.", status_code=500)
    return FileResponse(str(index_file))
