"""
Non-blocking background pipeline & job orchestration manager.
Handles video import, transcription + diarization, translation, voice generation,
synchronized audio preview, full rendering/export, and model downloads with
real-time progress, speed, ETA, cancellation, and automatic project persistence.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from studio.audio_event_engine import analyze_audio_event_timeline
from studio.audio_qc import build_audio_qc_report, verify_exported_media_sync
from studio.autofit_engine import analyze_project_autofit_status, autofit_project_segments
from studio.cache_manager import (
    clear_current_project_data,
    compute_file_fingerprint,
)
from studio.config import WHISPER_MODELS
from studio.logging_utils import get_logger
from studio.media_engine import (
    ensure_playable_preview,
    extract_audio_wav,
    extract_waveform_peaks,
    probe_video,
    render_media_with_progress,
    separate_stems,
)
from studio.models import JobStatus, Project, utc_now_iso
from studio.project_manager import (
    ensure_project_folders,
    list_voice_templates,
    load_project,
    load_settings,
    register_export,
    save_project,
)
from studio.scene_engine import build_scenes_and_characters
from studio.speaker_engine import (
    assign_distinct_speaker_voices,
    build_review_summary,
    diarize_and_match_speakers,
    recompute_speaker_stats,
)
from studio.subtitle_engine import write_project_subtitles
from studio.sync_engine import build_synchronized_mix
from studio.transcription_engine import (
    build_audio_validation_report,
    prepare_transcription_audio,
    recheck_unclear_segments,
    transcribe_audio,
)
from studio.translation_engine import translate_segments
from studio.voice_engine import build_speaker_from_character, synthesize_all_segments

log = get_logger("pipeline")


def _build_story_context(project: Project) -> str:
    """Build clean story/scene topic context from project title, notes, and glossary terms."""
    parts = [project.name or "", project.notes or ""]
    if project.glossary:
        parts.append(" ".join(f"{k}" for k in list(project.glossary.keys())[:20]))
    return " ".join(p.strip() for p in parts if p and p.strip())[:320]


_PIPELINE_STAGE_ALIAS: dict[str, str] = {
    "audio_prep": "audio_extraction",
    "stems": "audio_extraction",
    "vad": "speech_detection",
    "speech_detection": "speech_detection",
    "transcribing": "transcription",
    "recheck": "transcription_verification",
    "transcription_verification": "transcription_verification",
    "diarizing": "speaker_detection",
    "scenes": "speaker_detection",
    "translating": "translation",
    "voicing": "voice_generation",
    "autofit": "timeline_sync",
    "syncing": "timeline_sync",
    "mixing": "audio_mixing",
    "rendering": "final_export",
    "verifying": "final_export",
}


class PipelineManager:
    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="studio_job")
        self._jobs: dict[str, JobStatus] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._project_locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()
        self._active_render_speed: str = ""

    def _get_project_lock(self, project_id: str) -> threading.Lock:
        with self._lock:
            lk = self._project_locks.get(project_id)
            if lk is None:
                lk = threading.Lock()
                self._project_locks[project_id] = lk
            return lk

    def active_render_speed(self) -> str:
        return self._active_render_speed

    def queue_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))

    def list_jobs(self, project_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._jobs.values())
        if project_id:
            items = [j for j in items if j.project_id == project_id]
        items.sort(key=lambda j: j.started_at, reverse=True)
        return [j.model_dump() for j in items[:30]]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.model_dump() if j else None

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            if ev:
                ev.set()
                return True
        return False

    def _update_job(self, job_id: str, **kwargs) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            # Never show fake 100% completion while background processing is still running!
            if "progress" in kwargs:
                want_status = kwargs.get("status", job.status)
                if want_status in ("queued", "running"):
                    kwargs["progress"] = min(99.0, max(0.0, float(kwargs["progress"])))
            prev_stage = _PIPELINE_STAGE_ALIAS.get(job.stage, job.stage)
            new_stage_raw = kwargs.get("stage", job.stage)
            new_stage = _PIPELINE_STAGE_ALIAS.get(new_stage_raw, new_stage_raw)

            if prev_stage and prev_stage != new_stage and prev_stage in job.stage_history:
                if job.stage_history[prev_stage].get("status") == "running":
                    job.stage_history[prev_stage]["status"] = "completed"
                    job.stage_history[prev_stage]["progress"] = 100.0

            for k, v in kwargs.items():
                setattr(job, k, v)

            if new_stage and new_stage not in ("queued", "starting", "completed", "cancelled", "error"):
                st_state = "failed" if job.status == "failed" else ("completed" if job.status == "completed" else "running")
                job.stage_history[new_stage] = {
                    "status": st_state,
                    "progress": round(float(job.progress or 0.0), 1),
                    "message": str(job.message or ""),
                }
            elif job.status == "completed":
                for st_rec in job.stage_history.values():
                    if st_rec.get("status") == "running":
                        st_rec["status"] = "completed"
                        st_rec["progress"] = 100.0

            msg = kwargs.get("message")
            if msg:
                ts = time.strftime("%H:%M:%S")
                entry = f"[{ts}] [{new_stage or job.stage}] {msg}"
                if not job.logs or job.logs[-1] != entry:
                    job.logs.append(entry)
                    if len(job.logs) > 80:
                        job.logs = job.logs[-80:]

    def submit_job(
        self,
        project_id: str,
        task_type: str,
        fn: Callable[[str, threading.Event], dict[str, Any]],
    ) -> dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        cancel_ev = threading.Event()
        job = JobStatus(
            job_id=job_id,
            project_id=project_id,
            task_type=task_type,
            status="queued",
            stage="queued",
            message=f"Queued {task_type}...",
        )
        with self._lock:
            self._jobs[job_id] = job
            self._cancel_flags[job_id] = cancel_ev

        def _runner():
            # Per-project isolation lock prevents simultaneous jobs on the SAME project from mixing data!
            proj_lock = self._get_project_lock(project_id)
            with proj_lock:
                self._update_job(job_id, status="running", stage="starting", progress=1.0)
                try:
                    res = fn(job_id, cancel_ev)
                    if cancel_ev.is_set():
                        self._update_job(
                            job_id,
                            status="cancelled",
                            stage="cancelled",
                            message="Cancelled by user.",
                            finished_at=utc_now_iso(),
                        )
                    else:
                        self._update_job(
                            job_id,
                            status="completed",
                            stage="completed",
                            progress=100.0,
                            eta_seconds=0.0,
                            result=res or {},
                            finished_at=utc_now_iso(),
                        )
                except Exception as exc:
                    log.exception("Job %s (%s) failed: %s", job_id, task_type, exc)
                    is_cancel = cancel_ev.is_set() or "cancelled by user" in str(exc).lower()
                    self._update_job(
                        job_id,
                        status="cancelled" if is_cancel else "failed",
                        stage="cancelled" if is_cancel else "error",
                        message=str(exc),
                        error=None if is_cancel else str(exc),
                        finished_at=utc_now_iso(),
                    )
                finally:
                    self._active_render_speed = ""

        self._executor.submit(_runner)
        return job.model_dump()

    # -----------------------------------------------------------------------
    # Stage 1: Import Video (Zero Duplication, Probe, Waveform, Playable Proxy)
    # -----------------------------------------------------------------------
    def import_video_sync(self, project: Project, video_path: str) -> Project:
        """
        Import a video into `project` with STRICT isolation:
          - Computes cryptographic source video + 16k audio fingerprints
          - Completely resets any prior segments, speakers, characters, scenes, voices,
            subtitles, cache, and temp files so old project/video data can NEVER leak!
        """
        folders = ensure_project_folders(Path(project.project_dir))
        new_video_fp = compute_file_fingerprint(video_path)

        # Wipe ALL previous video's derived artifacts (transcript, translation, voices, scenes, cache, temp, stems)
        clear_current_project_data(project)
        for stale_name in ("original_24k.wav", "original_16k.wav", "vocals.wav", "bgm.wav", "sfx.wav", "mixed_master.wav", "separation_report.json", "waveform.json"):
            stale_p = folders["audio"] / stale_name
            if stale_p.exists():
                stale_p.unlink(missing_ok=True)
        for old_proxy in folders["preview"].glob("*"):
            if old_proxy.is_file():
                old_proxy.unlink(missing_ok=True)

        meta = probe_video(video_path)
        meta.playable_path = ensure_playable_preview(meta, folders["preview"])
        meta.video_fingerprint = new_video_fp
        project.video = meta
        project.video_fingerprint = new_video_fp
        project.audio_fingerprint = ""
        project.status = "imported"
        project.last_completed_stage = "imported"
        project.stems_ready = False
        project.separation_report = {}

        # Extract lightweight 16k mono audio + waveform JSON + audio fingerprint right away
        if meta.has_audio:
            wav_16k = folders["audio"] / "original_16k.wav"
            extract_audio_wav(meta.source_path, wav_16k, sample_rate=16000, channels=1)
            aud_fp = compute_file_fingerprint(wav_16k)
            project.audio_fingerprint = aud_fp
            project.video.audio_fingerprint = aud_fp
            extract_waveform_peaks(wav_16k, folders["audio"] / "waveform.json", num_bins=700)
            project.waveform_ready = True

        save_project(project)
        return project

    # -----------------------------------------------------------------------
    # Stage 2: Transcribe + Diarize + Gender Match
    # -----------------------------------------------------------------------
    def start_transcribe_job(
        self,
        project_id: str,
        run_diarization: bool = True,
        clean_vocals_first: bool = True,
        num_speakers: int | None = None,
        auto_translate_after: bool = False,
    ) -> dict[str, Any]:
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            project = load_project(project_id)
            if not project:
                raise RuntimeError("Project not found.")
            if not project.video.source_path or not os.path.exists(project.video.source_path):
                raise RuntimeError("Import a valid video file before transcribing.")

            settings = load_settings()
            folders = ensure_project_folders(Path(project.project_dir))
            t0 = time.time()

            # Prepare stems so noisy BGM doesn't degrade Whisper or speaker embeddings
            self._update_job(job_id, stage="audio_prep", progress=5.0, message="Separating dialogue, music & SFX stems...")
            stems = separate_stems(
                project.video.source_path,
                folders["audio"],
                sample_rate=int(settings.audio_sample_rate or 24000),
                use_demucs=project.audio_mix.use_demucs,
                expected_duration=project.video.duration,
                separation_model=project.audio_mix.separation_model,
            )
            project.stems_ready = True
            if stems.get("report"):
                project.separation_report = stems["report"]

            wav_16k = folders["audio"] / "original_16k.wav"
            if not wav_16k.exists():
                extract_audio_wav(project.video.source_path, wav_16k, sample_rate=16000, channels=1)
            if not (folders["audio"] / "waveform.json").exists():
                extract_waveform_peaks(wav_16k, folders["audio"] / "waveform.json", num_bins=700)
                project.waveform_ready = True

            # Stage: Speech vs Music / SFX / Noise Detection (Silero VAD + MIT AST AudioSet)
            self._update_job(job_id, stage="speech_detection", progress=11.0, message="Classifying speech vs background music & SFX...")
            evt_report = analyze_audio_event_timeline(
                wav_16k,
                allow_singing=bool(project.transcribe_singing),
                project_id=project.id,
                project_dir=project.project_dir,
                video_fingerprint=project.video_fingerprint,
                audio_fingerprint=project.audio_fingerprint,
            )
            project.audio_event_report = {k: v for k, v in evt_report.items() if k != "regions"}

            # Standard vs Advanced Speech Isolation (for ASR analysis ONLY; original audio & stems stay untouched!)
            transcribe_src = prepare_transcription_audio(
                wav_16k,
                stems.get("vocals"),
                isolation_mode=project.speech_isolation_mode or "standard",
                has_heavy_bgm=bool(evt_report.get("has_heavy_bgm", False)),
                out_wav=folders["temp"] / "asr_isolated_16k.wav",
            )
            tr_mode = project.transcription_mode or project.processing_profile or "balanced"

            self._update_job(job_id, stage="transcribing", progress=15.0, message=f"Running Whisper ({project.whisper_model}, {tr_mode}, iso={project.speech_isolation_mode})...")
            story_ctx = _build_story_context(project)
            segments, detected_lang, device_used = transcribe_audio(
                transcribe_src,
                source_language=project.source_language,
                model_id=project.whisper_model,
                settings=settings,
                mode=tr_mode,
                story_context=story_ctx,
                allow_singing=bool(project.transcribe_singing),
                vad_config={
                    "threshold": project.vad_threshold,
                    "min_speech_duration_ms": project.vad_min_speech_ms,
                    "min_silence_duration_ms": project.vad_min_silence_ms,
                    "speech_pad_ms": project.vad_speech_pad_ms,
                    "low_volume_boost": project.vad_low_volume_boost,
                },
                progress_cb=lambda p, m: self._update_job(
                    job_id,
                    stage="transcribing",
                    progress=round(15.0 + p * 0.50, 1),
                    message=m,
                ),
                cancel_check=cancel_ev.is_set,
            )

            if not segments:
                raise RuntimeError("No clear speech was detected in this video.")

            project.detected_language = detected_lang

            # Preserve any previously user-edited segments if segment count is unchanged? No, fresh transcription starts clean
            if run_diarization:
                self._update_job(job_id, stage="diarizing", progress=68.0, message="Detecting speakers & matching Male/Female voices...")
                segments, speakers = diarize_and_match_speakers(
                    vocals_wav_path=str(wav_16k) if wav_16k.exists() else stems["vocals"],
                    segments=segments,
                    voices_dir=folders["voices"],
                    target_language=project.target_language,
                    preferred_engine=project.default_tts_engine or settings.default_tts_engine or "edge_tts",
                    num_speakers=num_speakers,
                    progress_cb=lambda p, m: self._update_job(
                        job_id,
                        stage="diarizing",
                        progress=round(68.0 + p * 0.18, 1),
                        message=m,
                    ),
                    existing_speakers=project.speakers or None,
                    preserve_locked=True,
                    project_id=project.id,
                    project_dir=project.project_dir,
                    video_fingerprint=project.video_fingerprint,
                    audio_fingerprint=project.audio_fingerprint,
                    similarity_threshold=float(getattr(project, "speaker_similarity_threshold", 0.50) or 0.50),
                    temporal_smoothing=bool(getattr(project, "speaker_temporal_smoothing", True)),
                )
                project.speakers = speakers
                project.diarization_done = True
            else:
                project.speakers = []
                project.diarization_done = False

            project.segments = segments
            recompute_speaker_stats(project)
            self._update_job(job_id, stage="transcription_verification", progress=82.0, message="Running Pre-Translation Verification & Real Audio Validation...")
            validation_report = build_audio_validation_report(project, str(wav_16k))
            self._update_job(job_id, stage="scenes", progress=85.0, message="Mapping visual scenes to speaking characters...")
            build_scenes_and_characters(project, analyze_visuals=True)
            project.status = "transcribed"
            project.last_completed_stage = "transcribed"
            save_project(project)

            trans_summary = {}
            if auto_translate_after:
                self._update_job(job_id, stage="translating", progress=88.0, message="Translating dialogue with context...")
                project.segments, trans_summary = translate_segments(
                    project.segments,
                    project.speakers,
                    source_language=project.detected_language or project.source_language,
                    target_language=project.target_language,
                    style_key=project.translation_style,
                    glossary=project.glossary,
                    settings=settings,
                    respect_user_edits=True,
                    story_context=story_ctx,
                    project_id=project.id,
                    project_dir=project.project_dir,
                    video_fingerprint=project.video_fingerprint,
                    audio_fingerprint=project.audio_fingerprint,
                    numeral_style=project.khmer_numeral_style,
                    auto_select_style=bool(project.auto_translation_style),
                    characters=project.characters,
                    progress_cb=lambda p, m: self._update_job(
                        job_id,
                        stage="translating",
                        progress=round(88.0 + p * 0.11, 1),
                        message=m,
                    ),
                    cancel_check=cancel_ev.is_set,
                )
                if trans_summary.get("style_used"):
                    project.translation_style = trans_summary["style_used"]
                project.status = "translated"
                project.last_completed_stage = "translated"
                write_project_subtitles(folders["subtitles"], project.segments, project.subtitles, project.video.width, project.video.height)
                save_project(project)

            elapsed = round(time.time() - t0, 1)
            msg = f"Completed in {elapsed}s: {len(project.segments)} segments, {len(project.speakers)} speaker(s), lang={detected_lang}, device={device_used}."
            self._update_job(job_id, message=msg)
            return {
                "segments": len(project.segments),
                "speakers": len(project.speakers),
                "detected_language": detected_lang,
                "device": device_used,
                "elapsed_sec": elapsed,
                "translation": trans_summary,
                "audio_validation": project.transcription_qc,
            }

        return self.submit_job(project_id, "transcribe", _task)

    # -----------------------------------------------------------------------
    # Stage 3: Context-Aware Translation (All or Selected Segments)
    # -----------------------------------------------------------------------
    def start_translate_job(
        self,
        project_id: str,
        force_overwrite_edited: bool = False,
        segment_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            project = load_project(project_id)
            if not project:
                raise RuntimeError("Project not found.")
            if not project.segments:
                raise RuntimeError("No transcription segments found. Run Transcription first.")

            settings = load_settings()
            folders = ensure_project_folders(Path(project.project_dir))
            story_ctx = _build_story_context(project)

            if segment_ids:
                id_set = set(segment_ids)
                subset = [s for s in project.segments if s.id in id_set]
                if not subset:
                    raise RuntimeError("No matching segments selected for translation.")
                _, summary = translate_segments(
                    subset,
                    project.speakers,
                    source_language=project.detected_language or project.source_language,
                    target_language=project.target_language,
                    style_key=project.translation_style,
                    glossary=project.glossary,
                    settings=settings,
                    respect_user_edits=not force_overwrite_edited,
                    story_context=story_ctx,
                    project_id=project.id,
                    project_dir=project.project_dir,
                    video_fingerprint=project.video_fingerprint,
                    audio_fingerprint=project.audio_fingerprint,
                    numeral_style=project.khmer_numeral_style,
                    auto_select_style=False,
                    characters=project.characters,
                    progress_cb=lambda p, m: self._update_job(job_id, stage="translating", progress=p, message=m),
                    cancel_check=cancel_ev.is_set,
                )
            else:
                project.segments, summary = translate_segments(
                    project.segments,
                    project.speakers,
                    source_language=project.detected_language or project.source_language,
                    target_language=project.target_language,
                    style_key=project.translation_style,
                    glossary=project.glossary,
                    settings=settings,
                    respect_user_edits=not force_overwrite_edited,
                    story_context=story_ctx,
                    project_id=project.id,
                    project_dir=project.project_dir,
                    video_fingerprint=project.video_fingerprint,
                    audio_fingerprint=project.audio_fingerprint,
                    numeral_style=project.khmer_numeral_style,
                    auto_select_style=bool(project.auto_translation_style),
                    characters=project.characters,
                    progress_cb=lambda p, m: self._update_job(job_id, stage="translating", progress=p, message=m),
                    cancel_check=cancel_ev.is_set,
                )
                if summary.get("style_used"):
                    project.translation_style = summary["style_used"]

            project.status = "translated"
            project.last_completed_stage = "translated"
            write_project_subtitles(folders["subtitles"], project.segments, project.subtitles, project.video.width, project.video.height)
            save_project(project)
            self._update_job(job_id, message=f"Translated {summary['translated']} lines ({summary['provider']}).")
            return summary

        return self.submit_job(project_id, "translate", _task)

    # -----------------------------------------------------------------------
    # Stage 4: Voice Generation (All, Missing, or Single Speaker)
    # -----------------------------------------------------------------------
    def start_voice_generation_job(
        self,
        project_id: str,
        only_missing: bool = False,
        speaker_id: str | None = None,
    ) -> dict[str, Any]:
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            project = load_project(project_id)
            if not project:
                raise RuntimeError("Project not found.")
            if not project.segments:
                raise RuntimeError("No segments to voice.")

            settings = load_settings()
            folders = ensure_project_folders(Path(project.project_dir))
            tpl_map = {t.id: t for t in list_voice_templates()}

            t0 = time.time()
            single_spk = (
                build_speaker_from_character(
                    project.single_voice_character_id,
                    voice_engine=project.single_voice_engine,
                    fallback_lang=project.target_language,
                )
                if project.voice_mode == "single"
                else None
            )
            target_segs = [s for s in project.segments if s.speaker_id == speaker_id] if speaker_id else project.segments
            if not target_segs:
                raise RuntimeError(f"No segments found for speaker {speaker_id}.")

            _, summary = synthesize_all_segments(
                target_segs,
                project.speakers,
                target_language=project.target_language,
                voices_dir=folders["voices"],
                settings=settings,
                templates_map=tpl_map,
                only_missing=only_missing,
                voice_mode=project.voice_mode if not speaker_id else "multi",
                single_voice_speaker=single_spk if not speaker_id else None,
                progress_cb=lambda p, m: self._update_job(job_id, stage="voicing", progress=round(p * 0.72, 1), message=m),
                cancel_check=cancel_ev.is_set,
                project=project,
            )

            project.status = "voiced"
            project.last_completed_stage = "voiced"
            # Immediately auto-fit overflowing lines right after voice generation so ALL voices match the timeline!
            if project.audio_mix.sync_mode == "auto":
                st_post = analyze_project_autofit_status(project)
                tgt_id_set = {s.id for s in target_segs}
                ov_ids = [
                    r["segment_id"]
                    for r in st_post.get("segments", [])
                    if r["segment_id"] in tgt_id_set and r["status"] == "OVERFLOW"
                ]
                if ov_ids and not cancel_ev.is_set():
                    autofit_project_segments(
                        project,
                        settings=settings,
                        templates_map=tpl_map,
                        segment_ids=ov_ids,
                        progress_cb=lambda p, m: self._update_job(job_id, stage="autofit", progress=round(72.0 + p * 0.27, 1), message=m),
                        cancel_check=cancel_ev.is_set,
                    )
            else:
                analyze_project_autofit_status(project)
            save_project(project)
            elapsed = round(time.time() - t0, 1)
            msg = (
                f"Voice generation finished in {elapsed}s: "
                f"{summary['primary_segments']} Standard TTS (Primary), {summary['voxcpm2_segments']} VoxCPM2 (Secondary), {summary['errors']} errors."
            )
            self._update_job(job_id, message=msg)
            return {**summary, "elapsed_sec": elapsed}

        return self.submit_job(project_id, "generate_voices", _task)

    # -----------------------------------------------------------------------
    # Stage 5: High-Performance Render & Multi-Format Export
    # -----------------------------------------------------------------------
    def start_render_job(self, project_id: str, auto_voice_if_missing: bool = True) -> dict[str, Any]:
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            project = load_project(project_id)
            if not project:
                raise RuntimeError("Project not found.")
            if not project.video.source_path or not os.path.exists(project.video.source_path):
                raise RuntimeError("Source video file is missing.")
            if not project.segments:
                raise RuntimeError("No segments available to render.")

            settings = load_settings()
            folders = ensure_project_folders(Path(project.project_dir))
            t0 = time.time()
            fmt = project.render.export_format.lower()

            # Subtitle-only export (instant!)
            sub_paths = write_project_subtitles(
                folders["subtitles"],
                project.segments,
                project.subtitles,
                project.video.width,
                project.video.height,
            )
            out_dir = Path(project.render.output_dir) if project.render.output_dir else folders["exports"]
            out_dir.mkdir(parents=True, exist_ok=True)
            base_stem = Path(project.video.filename or project.name).stem
            safe_stem = "".join(c if c.isalnum() or c in "._- " else "_" for c in base_stem).strip() or "output"
            stamp = time.strftime("%Y%m%d_%H%M%S")

            if fmt in ("srt", "ass", "vtt"):
                dest = out_dir / f"{safe_stem}_{project.target_language}_{stamp}.{fmt}"
                shutil.copyfile(sub_paths[fmt], dest)
                rec = register_export(project, str(dest), fmt, project.render.profile)
                self._update_job(job_id, progress=100.0, message=f"Exported {dest.name}")
                return {"export": rec.model_dump(), "subtitle_exports": [str(dest)]}

            # 1. Generate any missing or errored voice segments if requested
            missing = [
                s
                for s in project.segments
                if s.status != "voiced" or not s.voice_audio_path or not os.path.exists(s.voice_audio_path)
            ]
            if missing and auto_voice_if_missing and project.audio_mix.dub_voice_enabled:
                self._update_job(job_id, stage="voicing", progress=5.0, message=f"Generating {len(missing)} missing voice segment(s)...")
                tpl_map = {t.id: t for t in list_voice_templates()}
                single_spk = (
                    build_speaker_from_character(
                        project.single_voice_character_id,
                        voice_engine=project.single_voice_engine,
                        fallback_lang=project.target_language,
                    )
                    if project.voice_mode == "single"
                    else None
                )
                project.segments, _ = synthesize_all_segments(
                    project.segments,
                    project.speakers,
                    target_language=project.target_language,
                    voices_dir=folders["voices"],
                    settings=settings,
                    templates_map=tpl_map,
                    only_missing=True,
                    voice_mode=project.voice_mode,
                    single_voice_speaker=single_spk,
                    progress_cb=lambda p, m: self._update_job(job_id, stage="voicing", progress=round(5.0 + p * 0.35, 1), message=m),
                    cancel_check=cancel_ev.is_set,
                    project=project,
                )
                save_project(project)

            # 1B. Automatically run measured Khmer Auto-Fit before mixing when sync_mode == 'auto'
            if project.audio_mix.dub_voice_enabled and project.audio_mix.sync_mode == "auto":
                status_pre = analyze_project_autofit_status(project)
                preset_now = (project.audio_mix.autofit_preset or "timeline_lock").lower()
                need_fit_ids = [
                    r["segment_id"]
                    for r in status_pre.get("segments", [])
                    if r["status"] == "OVERFLOW"
                    and (not r.get("has_adjusted_audio") or (preset_now == "timeline_lock" and float(r.get("playback_speed") or 1.0) < 2.10))
                ]
                if need_fit_ids:
                    self._update_job(
                        job_id,
                        stage="autofit",
                        progress=38.0,
                        message=f"Auto-fitting {len(need_fit_ids)} long dialogue segment(s) to timing windows...",
                    )
                    tpl_map = {t.id: t for t in list_voice_templates()}
                    autofit_project_segments(
                        project,
                        settings=settings,
                        templates_map=tpl_map,
                        segment_ids=need_fit_ids,
                        progress_cb=lambda p, m: self._update_job(
                            job_id,
                            stage="autofit",
                            progress=round(38.0 + p * 0.10, 1),
                            message=m,
                        ),
                        cancel_check=cancel_ev.is_set,
                    )
                    save_project(project)

            # 2. Ensure cached stems exist
            self._update_job(job_id, stage="stems", progress=42.0, message="Preparing separated audio stems (cached)...")
            stems = separate_stems(
                project.video.source_path,
                folders["audio"],
                sample_rate=int(settings.audio_sample_rate or 24000),
                use_demucs=project.audio_mix.use_demucs,
                expected_duration=project.video.duration,
                separation_model=project.audio_mix.separation_model,
            )
            project.stems_ready = True
            if stems.get("report"):
                project.separation_report = stems["report"]

            # 3. Synchronize & mix 5-track audio with unified timeline scheduler & per-segment diagnostics
            self._update_job(job_id, stage="mixing", progress=50.0, message="Synchronizing voices & mixing audio tracks...")
            mixed_wav = folders["audio"] / "mixed_master.wav"
            _, sync_stats = build_synchronized_mix(
                project.segments,
                stems,
                project.audio_mix,
                mixed_wav,
                sample_rate=int(settings.audio_sample_rate or 24000),
                target_duration_sec=project.video.duration,
                expected_voices_dir=folders["voices"],
                diagnostics_json_path=folders["project_data"] / "timeline_diagnostics.json",
            )
            # Re-write subtitles AFTER unified timeline scheduling so SRT/ASS/VTT match exported audio 1:1!
            sub_paths = write_project_subtitles(
                folders["subtitles"],
                project.segments,
                project.subtitles,
                project.video.width,
                project.video.height,
            )
            qc_report = build_audio_qc_report(
                project,
                stems=stems,
                mixed_wav_path=mixed_wav,
                mix_stats=sync_stats,
                expected_sample_rate=int(settings.audio_sample_rate or 24000),
            )
            save_project(project)

            # 4. Render final video/audio
            self._update_job(job_id, stage="rendering", progress=58.0, message=f"Encoding {fmt.upper()} ({project.render.profile})...")
            dest_file = out_dir / f"{safe_stem}_{project.target_language}_{stamp}.{fmt}"

            def _on_ffmpeg_prog(pct: float, spd: str, eta: float | None):
                self._active_render_speed = spd
                overall = round(58.0 + pct * 0.40, 1)
                self._update_job(
                    job_id,
                    stage="rendering",
                    progress=overall,
                    speed=spd,
                    eta_seconds=eta,
                    message=f"Rendering {fmt.upper()}: {pct:.0f}% | {spd}",
                )

            from studio.compositing_engine import has_active_compositing, render_composited_video

            if fmt not in ("wav", "mp3") and has_active_compositing(project.compositing):
                self._update_job(job_id, stage="rendering", progress=58.0, message=f"Compositing overlays & encoding {fmt.upper()} ({project.render.profile})...")
                render_composited_video(
                    source_video=project.video.source_path,
                    mixed_audio_wav=str(mixed_wav),
                    output_path=dest_file,
                    compositing=project.compositing,
                    render_settings=project.render,
                    source_meta=project.video,
                    subtitle_ass_path=sub_paths["ass"] if project.subtitles.enabled else None,
                    burn_subtitles=bool(project.subtitles.enabled and project.subtitles.burn_into_video),
                    subtitle_srt_path=sub_paths["srt"] if (project.subtitles.enabled and not project.subtitles.burn_into_video) else None,
                    progress_cb=_on_ffmpeg_prog,
                    cancel_check=cancel_ev.is_set,
                )
            else:
                render_media_with_progress(
                    source_video=project.video.source_path,
                    mixed_audio_wav=str(mixed_wav),
                    output_path=dest_file,
                    render_settings=project.render,
                    source_meta=project.video,
                    subtitle_ass_path=sub_paths["ass"] if project.subtitles.enabled else None,
                    burn_subtitles=bool(project.subtitles.enabled and project.subtitles.burn_into_video),
                    subtitle_srt_path=sub_paths["srt"] if (project.subtitles.enabled and not project.subtitles.burn_into_video) else None,
                    progress_cb=_on_ffmpeg_prog,
                    cancel_check=cancel_ev.is_set,
                )

            # Export companion subtitle files only when user manually enabled subtitles
            sub_exports: list[str] = []
            if project.subtitles.enabled:
                for sub_ext in project.render.also_export_subtitles:
                    ext_l = sub_ext.lower()
                    if ext_l in sub_paths and os.path.exists(sub_paths[ext_l]):
                        sub_dest = out_dir / f"{dest_file.stem}.{ext_l}"
                        shutil.copyfile(sub_paths[ext_l], sub_dest)
                        sub_exports.append(str(sub_dest))

            # 5. Post-FFmpeg Export Verification: reopen actual rendered file & verify audio timeline sync!
            self._update_job(job_id, stage="verifying", progress=98.0, message="Reopening exported file to verify audio duration & sync...")
            export_verification = verify_exported_media_sync(
                dest_file,
                project,
                timeline_schedule=sync_stats.get("timeline_schedule", []),
            )
            try:
                import json as _json

                (folders["project_data"] / "export_verification.json").write_text(
                    _json.dumps(export_verification, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass

            rec = register_export(project, str(dest_file), fmt, project.render.profile)
            project.status = "rendered"
            project.last_completed_stage = "rendered"
            save_project(project)

            elapsed = round(time.time() - t0, 1)
            ver_tag = "Verified OK" if export_verification.get("passed") else f"Sync warnings: {len(export_verification.get('failures', []))}"
            self._update_job(job_id, progress=100.0, message=f"Export complete in {elapsed}s ({ver_tag}): {dest_file.name}")
            return {
                "export": rec.model_dump(),
                "subtitle_exports": sub_exports,
                "sync_stats": sync_stats,
                "qc_report": qc_report,
                "export_verification": export_verification,
                "elapsed_sec": elapsed,
            }

        return self.submit_job(project_id, "render", _task)

    # -----------------------------------------------------------------------
    # One-Click AUTO Mode & AUTO DETECT + MANUAL REVIEW (Hybrid) Pipeline
    # -----------------------------------------------------------------------
    def start_auto_pipeline_job(
        self,
        project_id: str,
        mode: str = "auto_review",  # "auto" | "auto_review"
        resume: bool = True,
        force_rediarize: bool = False,
        num_speakers: int | None = None,
    ) -> dict[str, Any]:
        """
        Orchestrate the intelligent character-detection + dubbing workflow:
          - 'auto_review' (Recommended Hybrid):
              Analyze audio -> Detect speakers & gender presentation -> Create profiles ->
              Transcribe -> Context-aware Translate -> Match Voice Library characters ->
              Generate Subtitles -> Stop cleanly at Review Screen before voice generation!
          - 'auto' (Full Automatic):
              Runs all stages above AND generates all translated voices (VoxCPM2 primary),
              builds synchronized audio mix preview, and shows Review Summary before final render.
              Never silently dubs uncertain/incompatible speakers!
        """
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            project = load_project(project_id)
            if not project:
                raise RuntimeError("Project not found.")
            if not project.video.source_path or not os.path.exists(project.video.source_path):
                raise RuntimeError("Import a valid video file first.")

            settings = load_settings()
            folders = ensure_project_folders(Path(project.project_dir))
            t0 = time.time()
            project.workflow_mode = mode if mode in ("auto", "auto_review", "manual") else "auto_review"
            save_project(project)

            # 1. Audio stems (cached when already prepared)
            self._update_job(job_id, stage="audio_prep", progress=6.0, message="Analyzing original audio & separating vocal stem...")
            stems = separate_stems(
                project.video.source_path,
                folders["audio"],
                sample_rate=int(settings.audio_sample_rate or 24000),
                use_demucs=project.audio_mix.use_demucs,
                expected_duration=project.video.duration,
                separation_model=project.audio_mix.separation_model,
            )
            project.stems_ready = True
            if stems.get("report"):
                project.separation_report = stems["report"]
            wav_16k = folders["audio"] / "original_16k.wav"
            if not wav_16k.exists():
                extract_audio_wav(project.video.source_path, wav_16k, sample_rate=16000, channels=1)
            if not (folders["audio"] / "waveform.json").exists():
                extract_waveform_peaks(wav_16k, folders["audio"] / "waveform.json", num_bins=700)
                project.waveform_ready = True

            # 2. Transcribe + Diarize (skip when resuming an already-diarized project!)
            need_transcribe = (not resume) or (not project.segments)
            need_diarize = force_rediarize or (not resume) or (not project.diarization_done) or (not project.speakers)

            if need_transcribe:
                self._update_job(job_id, stage="speech_detection", progress=11.0, message="Classifying speech vs background music & SFX...")
                evt_report = analyze_audio_event_timeline(
                    wav_16k,
                    allow_singing=bool(project.transcribe_singing),
                    project_id=project.id,
                    project_dir=project.project_dir,
                    video_fingerprint=project.video_fingerprint,
                    audio_fingerprint=project.audio_fingerprint,
                )
                project.audio_event_report = {k: v for k, v in evt_report.items() if k != "regions"}
                transcribe_src = prepare_transcription_audio(
                    wav_16k,
                    stems.get("vocals"),
                    isolation_mode=project.speech_isolation_mode or "standard",
                    has_heavy_bgm=bool(evt_report.get("has_heavy_bgm", False)),
                    out_wav=folders["temp"] / "asr_isolated_16k.wav",
                )
                tr_mode = project.transcription_mode or project.processing_profile or "balanced"
                story_ctx = _build_story_context(project)
                self._update_job(job_id, stage="transcribing", progress=14.0, message=f"Transcribing dialogue ({project.whisper_model}, {tr_mode})...")
                segments, detected_lang, _ = transcribe_audio(
                    transcribe_src,
                    source_language=project.source_language,
                    model_id=project.whisper_model,
                    settings=settings,
                    mode=tr_mode,
                    story_context=story_ctx,
                    allow_singing=bool(project.transcribe_singing),
                    vad_config={
                        "threshold": project.vad_threshold,
                        "min_speech_duration_ms": project.vad_min_speech_ms,
                        "min_silence_duration_ms": project.vad_min_silence_ms,
                        "speech_pad_ms": project.vad_speech_pad_ms,
                        "low_volume_boost": project.vad_low_volume_boost,
                    },
                    progress_cb=lambda p, m: self._update_job(job_id, stage="transcribing", progress=round(14.0 + p * 0.28, 1), message=m),
                    cancel_check=cancel_ev.is_set,
                )
                if not segments:
                    raise RuntimeError("No clear speech was detected in this video.")
                project.detected_language = detected_lang
                project.segments = segments
                need_diarize = True

            if cancel_ev.is_set():
                raise RuntimeError("Cancelled by user.")

            if need_diarize:
                self._update_job(job_id, stage="diarizing", progress=44.0, message="Detecting speaking characters & voice characteristics...")
                voc_src = str(wav_16k) if wav_16k.exists() else stems["vocals"]
                project.segments, project.speakers = diarize_and_match_speakers(
                    vocals_wav_path=voc_src,
                    segments=project.segments,
                    voices_dir=folders["voices"],
                    target_language=project.target_language,
                    preferred_engine=project.default_tts_engine or settings.default_tts_engine or "edge_tts",
                    num_speakers=num_speakers,
                    progress_cb=lambda p, m: self._update_job(job_id, stage="diarizing", progress=round(44.0 + p * 0.14, 1), message=m),
                    existing_speakers=project.speakers or None,
                    preserve_locked=True,
                    project_id=project.id,
                    project_dir=project.project_dir,
                    video_fingerprint=project.video_fingerprint,
                    audio_fingerprint=project.audio_fingerprint,
                    similarity_threshold=float(getattr(project, "speaker_similarity_threshold", 0.50) or 0.50),
                    temporal_smoothing=bool(getattr(project, "speaker_temporal_smoothing", True)),
                )
                project.diarization_done = True
                recompute_speaker_stats(project)
                self._update_job(job_id, stage="transcription_verification", progress=56.0, message="Running Pre-Translation Verification & Real Audio Validation...")
                build_audio_validation_report(project, str(wav_16k))
                build_scenes_and_characters(project, analyze_visuals=True)
                project.status = "transcribed"
                project.last_completed_stage = "transcribed"
                save_project(project)
            else:
                # Re-match unassigned speakers without discarding manual edits!
                assign_distinct_speaker_voices(
                    project.speakers,
                    project.target_language,
                    project.default_tts_engine or settings.default_tts_engine or "edge_tts",
                    force_reassign=False,
                )
                recompute_speaker_stats(project)
                if not project.scenes or not project.characters:
                    build_scenes_and_characters(project, analyze_visuals=True)
                save_project(project)

            if cancel_ev.is_set():
                raise RuntimeError("Cancelled by user.")

            # 3. Context-Aware Translation (only missing/unedited lines when resuming!)
            untranslated = [s for s in project.segments if not (s.translated_text or "").strip()]
            if untranslated or not resume:
                self._update_job(job_id, stage="translating", progress=60.0, message="Translating full conversation with story context...")
                project.segments, tr_sum_auto = translate_segments(
                    project.segments,
                    project.speakers,
                    source_language=project.detected_language or project.source_language,
                    target_language=project.target_language,
                    style_key=project.translation_style,
                    glossary=project.glossary,
                    settings=settings,
                    respect_user_edits=True,
                    story_context=_build_story_context(project),
                    project_id=project.id,
                    project_dir=project.project_dir,
                    video_fingerprint=project.video_fingerprint,
                    audio_fingerprint=project.audio_fingerprint,
                    numeral_style=project.khmer_numeral_style,
                    auto_select_style=bool(project.auto_translation_style),
                    characters=project.characters,
                    progress_cb=lambda p, m: self._update_job(job_id, stage="translating", progress=round(60.0 + p * 0.16, 1), message=m),
                    cancel_check=cancel_ev.is_set,
                )
                if tr_sum_auto.get("style_used"):
                    project.translation_style = tr_sum_auto["style_used"]
                project.status = "translated"
                project.last_completed_stage = "translated"

            write_project_subtitles(folders["subtitles"], project.segments, project.subtitles, project.video.width, project.video.height)
            recompute_speaker_stats(project)
            save_project(project)

            summary = build_review_summary(project)

            # In Hybrid (auto_review) mode, stop cleanly for user review before voice generation!
            if mode == "auto_review":
                elapsed = round(time.time() - t0, 1)
                msg = (
                    f"Detection & Translation ready for review ({elapsed}s): "
                    f"{summary['original_speakers']} speaker(s), {summary['translated_segments']} translated lines."
                )
                self._update_job(job_id, progress=100.0, message=msg)
                return {"mode": mode, "paused_for_review": True, "review_summary": summary, "elapsed_sec": elapsed}

            # In Full Auto mode: NEVER silently dub uncertain/incompatible speakers!
            if summary["uncertain_speakers"] > 0 or summary["incompatible_speakers"] > 0 or summary["unassigned_speakers"] > 0:
                elapsed = round(time.time() - t0, 1)
                msg = (
                    f"Paused for review ({elapsed}s): {summary['uncertain_speakers']} uncertain, "
                    f"{summary['unassigned_speakers']} unassigned, {summary['incompatible_speakers']} incompatible speaker(s)."
                )
                self._update_job(job_id, progress=100.0, message=msg)
                return {"mode": mode, "paused_for_review": True, "review_summary": summary, "elapsed_sec": elapsed}

            # 4. Generate Translated Voices (VoxCPM2 primary + consistent character per speaker)
            self._update_job(job_id, stage="voicing", progress=78.0, message="Generating consistent AI voices for every speaker...")
            tpl_map = {t.id: t for t in list_voice_templates()}
            single_spk = (
                build_speaker_from_character(project.single_voice_character_id, project.single_voice_engine)
                if project.voice_mode == "single"
                else None
            )
            project.segments, _ = synthesize_all_segments(
                project.segments,
                project.speakers,
                target_language=project.target_language,
                voices_dir=folders["voices"],
                settings=settings,
                templates_map=tpl_map,
                only_missing=resume,
                voice_mode=project.voice_mode,
                single_voice_speaker=single_spk,
                progress_cb=lambda p, m: self._update_job(job_id, stage="voicing", progress=round(78.0 + p * 0.16, 1), message=m),
                cancel_check=cancel_ev.is_set,
                project=project,
            )
            project.status = "voiced"
            project.last_completed_stage = "voiced"

            # 5. Synchronize dialogue on timeline & build preview mix
            self._update_job(job_id, stage="syncing", progress=95.0, message="Synchronizing translated dialogue with original timeline...")
            preview_wav = folders["preview"] / "synced_mix_preview.wav"
            build_synchronized_mix(
                project.segments,
                stems,
                project.audio_mix,
                preview_wav,
                sample_rate=int(settings.audio_sample_rate or 24000),
                target_duration_sec=project.video.duration,
                expected_voices_dir=folders["voices"],
            )
            save_project(project)
            summary = build_review_summary(project)
            elapsed = round(time.time() - t0, 1)
            msg = f"Auto pipeline completed in {elapsed}s! Ready for final review & rendering."
            self._update_job(job_id, progress=100.0, message=msg)
            return {"mode": mode, "paused_for_review": False, "review_summary": summary, "elapsed_sec": elapsed}

        return self.submit_job(project_id, f"auto_pipeline:{mode}", _task)

    # -----------------------------------------------------------------------
    # Dedicated 3-Stem Audio Separation Job (Dialogue, BGM, SFX + Quality Check)
    # -----------------------------------------------------------------------
    def start_separate_stems_job(
        self,
        project_id: str,
        separation_model: str = "auto",
        force_recompute: bool = True,
    ) -> dict[str, Any]:
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            from studio.transcription_engine import unload_whisper_model
            from studio.voice_engine import unload_voxcpm2_model

            project = load_project(project_id)
            if not project:
                raise RuntimeError("Project not found.")
            if not project.video.source_path or not os.path.exists(project.video.source_path):
                raise RuntimeError("Import a valid video first.")

            settings = load_settings()
            folders = ensure_project_folders(Path(project.project_dir))
            if separation_model == "hdemucs_neural":
                # Free GPU VRAM cleanly before neural separation on 6GB GPUs
                unload_whisper_model()
                unload_voxcpm2_model()

            self._update_job(job_id, stage="separating", progress=20.0, message=f"Separating Original Dialogue, BGM & SFX ({separation_model})...")
            stems = separate_stems(
                project.video.source_path,
                folders["audio"],
                sample_rate=int(settings.audio_sample_rate or 24000),
                use_demucs=(separation_model != "spectral_hpss"),
                force_recompute=force_recompute,
                expected_duration=project.video.duration,
                separation_model=separation_model,
            )
            project.audio_mix.separation_model = separation_model
            project.stems_ready = True
            project.separation_report = stems.get("report", {})
            save_project(project)
            self._update_job(job_id, progress=100.0, message=f"Audio separated using {stems.get('method', separation_model)}.")
            return {"method": stems.get("method"), "report": project.separation_report}

        return self.submit_job(project_id, "separate_stems", _task)

    # -----------------------------------------------------------------------
    # Targeted Recheck Unclear Segments & Visual Scene-Character Analysis Jobs
    # -----------------------------------------------------------------------
    def start_recheck_unclear_job(
        self,
        project_id: str,
        segment_ids: list[int] | None = None,
        respect_user_edits: bool = True,
    ) -> dict[str, Any]:
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            project = load_project(project_id)
            if not project:
                raise RuntimeError("Project not found.")
            if not project.segments:
                raise RuntimeError("No transcription segments to recheck.")
            settings = load_settings()
            folders = ensure_project_folders(Path(project.project_dir))
            wav_16k = folders["audio"] / "original_16k.wav"
            if not wav_16k.exists() and project.video.source_path:
                extract_audio_wav(project.video.source_path, wav_16k, 16000, 1)
            if not wav_16k.exists():
                raise RuntimeError("Original audio track is missing.")

            self._update_job(job_id, stage="recheck", progress=10.0, message="Rechecking unclear / low-confidence segments in High Accuracy mode...")
            project.segments, stats = recheck_unclear_segments(
                audio_wav_path=wav_16k,
                segments=project.segments,
                source_language=project.detected_language or project.source_language,
                model_id=project.whisper_model,
                settings=settings,
                story_context=_build_story_context(project),
                segment_ids=segment_ids,
                respect_user_edits=respect_user_edits,
                progress_cb=lambda p, m: self._update_job(job_id, stage="recheck", progress=round(10.0 + p * 0.85, 1), message=m),
                cancel_check=cancel_ev.is_set,
            )
            save_project(project)
            msg = f"Rechecked {stats['checked']} segment(s): {stats['improved']} improved, {stats['still_unclear']} still unclear (flagged for review)."
            self._update_job(job_id, progress=100.0, message=msg)
            return stats

        return self.submit_job(project_id, "recheck_unclear", _task)

    def start_scene_analysis_job(self, project_id: str) -> dict[str, Any]:
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            project = load_project(project_id)
            if not project:
                raise RuntimeError("Project not found.")
            if not project.video.source_path or not os.path.exists(project.video.source_path):
                raise RuntimeError("Import a valid video first.")
            self._update_job(job_id, stage="scenes", progress=25.0, message="Detecting visual scene boundaries & mapping stable characters...")
            scenes, chars = build_scenes_and_characters(project, analyze_visuals=True)
            save_project(project)
            msg = f"Detected {len(scenes)} scene(s) and {len(chars)} stable character identity(s)."
            self._update_job(job_id, progress=100.0, message=msg)
            return {"scenes": len(scenes), "characters": len(chars)}

        return self.submit_job(project_id, "scene_analysis", _task)

    def start_autofit_job(
        self,
        project_id: str,
        preset: str | None = None,
        segment_ids: list[int] | None = None,
        safety_margin_ms: int | None = None,
        allow_gap_extension: bool | None = None,
        allow_tts_regen: bool | None = None,
    ) -> dict[str, Any]:
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            project = load_project(project_id)
            if not project:
                raise RuntimeError("Project not found.")
            if not project.segments:
                raise RuntimeError("No dialogue segments found.")

            settings = load_settings()
            tpl_map = {t.id: t for t in list_voice_templates()}
            self._update_job(job_id, stage="autofit", progress=5.0, message="Auto-fitting Khmer/translated speech to dialogue timing...")
            report = autofit_project_segments(
                project=project,
                settings=settings,
                templates_map=tpl_map,
                preset=preset,
                segment_ids=segment_ids,
                safety_margin_ms=safety_margin_ms,
                allow_gap_extension=allow_gap_extension,
                allow_tts_regen=allow_tts_regen,
                progress_cb=lambda p, m: self._update_job(job_id, stage="autofit", progress=p, message=m),
                cancel_check=cancel_ev.is_set,
            )
            save_project(project)
            rs = report.get("run_summary", {})
            msg = (
                f"Auto-Fit ({rs.get('preset', 'maximum')} ≤{rs.get('max_speed', 1.15)}x): "
                f"{rs.get('matched', 0)} matched, {rs.get('auto_fitted', 0)} fitted, "
                f"{rs.get('overflow', 0)} overflow, {rs.get('needs_review', 0)} review."
            )
            self._update_job(job_id, progress=100.0, message=msg)
            return report

        return self.submit_job(project_id, "autofit", _task)

    # -----------------------------------------------------------------------
    # Model Download Manager (External HF Model Cache — Keeps EXE Lightweight)
    # -----------------------------------------------------------------------
    def start_model_download_job(self, repo_id: str) -> dict[str, Any]:
        def _task(job_id: str, cancel_ev: threading.Event) -> dict[str, Any]:
            from huggingface_hub import snapshot_download

            settings = load_settings()
            cache_dir = settings.model_storage_dir.strip() or None
            self._update_job(job_id, stage="downloading", progress=15.0, message=f"Downloading {repo_id} from Hugging Face...")
            local_dir = snapshot_download(repo_id=repo_id, cache_dir=cache_dir)
            self._update_job(job_id, progress=100.0, message=f"Model ready: {repo_id}")
            return {"repo_id": repo_id, "local_dir": local_dir}

        return self.submit_job("system", f"download_model:{repo_id}", _task)


PIPELINE = PipelineManager(max_workers=2)
