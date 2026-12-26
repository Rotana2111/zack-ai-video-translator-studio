"""
Multi-Episode Sequential Processing Engine (Section 8 of Master Prompt).

Guarantees:
  - Processes episodes STRICTLY ONE AT A TIME sequentially to protect CPU/GPU/VRAM stability.
  - Full deterministic pipeline per episode:
      audio -> transcribe -> verify -> translate -> repair -> voice -> autofit -> mix -> export -> completed
  - Saves an atomic project checkpoint after EVERY completed stage.
  - Supports Pause, Resume, Stop, and Retry From Failed Stage without reprocessing completed episodes.
  - Keeps each episode's files, transcript, translation, voice cache & export cleanly isolated in its own child project.
  - Maintains consistent recurring character voice assignments across all episodes via `series_voice_map`.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from studio.autofit_engine import autofit_project_segments
from studio.cache_manager import compute_file_fingerprint
from studio.logging_utils import get_logger
from studio.media_engine import (
    extract_audio_wav,
    probe_video,
    render_media_with_progress,
    separate_stems,
)
from studio.models import AppSettings, EpisodeItem, Project, utc_now_iso
from studio.project_manager import (
    create_project,
    list_voice_templates,
    load_project,
    register_export,
    save_project,
    save_project_checkpoint,
)
from studio.speaker_engine import diarize_and_match_speakers
from studio.subtitle_engine import write_project_subtitles
from studio.sync_engine import build_synchronized_mix
from studio.transcription_engine import build_audio_validation_report, transcribe_audio
from studio.translation_engine import translate_segments, verify_and_repair_translations
from studio.voice_engine import (
    build_speaker_from_character,
    synthesize_all_segments,
)

log = get_logger("episodes")

EPISODE_STAGES = (
    "queued",
    "audio",
    "transcribe",
    "verify",
    "translate",
    "repair",
    "voice",
    "autofit",
    "mix",
    "export",
    "completed",
)


def _stage_index(stage: str) -> int:
    try:
        return EPISODE_STAGES.index((stage or "queued").lower())
    except ValueError:
        return 0


class _QueueControl:
    def __init__(self) -> None:
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.running: bool = False


class EpisodeQueueManager:
    """Thread-safe sequential multi-episode orchestrator (1 episode at a time per series project)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._controls: dict[str, _QueueControl] = {}
        self._ep_durations: dict[str, list[float]] = {}

    def _get_ctrl(self, project_id: str) -> _QueueControl:
        with self._lock:
            ctrl = self._controls.get(project_id)
            if ctrl is None:
                ctrl = _QueueControl()
                self._controls[project_id] = ctrl
            return ctrl

    def is_running(self, project_id: str) -> bool:
        ctrl = self._get_ctrl(project_id)
        return bool(ctrl.running and ctrl.thread is not None and ctrl.thread.is_alive())

    def get_queue_status(self, project: Project) -> dict[str, Any]:
        ctrl = self._get_ctrl(project.id)
        eps = project.episodes or []
        completed = sum(1 for e in eps if e.status == "completed")
        failed = sum(1 for e in eps if e.status == "failed")
        processing = next((e for e in eps if e.status == "processing"), None)
        state = "idle"
        if self.is_running(project.id):
            state = "paused" if ctrl.pause_event.is_set() else "running"
        elif any(e.status == "paused" for e in eps):
            state = "paused"
        elif eps and completed == len(eps):
            state = "completed"
        elif failed > 0:
            state = "attention"

        remaining_eps = sum(1 for e in eps if e.status in ("queued", "paused", "processing"))
        durs = self._ep_durations.get(project.id, [])
        avg_ep_sec = round(sum(durs) / len(durs), 1) if durs else 0.0
        eta_sec = round(avg_ep_sec * remaining_eps, 1) if (avg_ep_sec > 0 and remaining_eps > 0) else None

        return {
            "series_project_id": project.id,
            "queue_state": state,
            "is_running": self.is_running(project.id),
            "is_paused": ctrl.pause_event.is_set(),
            "total_episodes": len(eps),
            "completed_episodes": completed,
            "failed_episodes": failed,
            "active_episode_id": processing.episode_id if processing else None,
            "avg_episode_sec": avg_ep_sec,
            "eta_sec": eta_sec,
            "overall_progress_pct": round(
                (sum(float(e.progress or 0.0) for e in eps) / max(1, len(eps))), 1
            ) if eps else 0.0,
            "series_voice_map": dict(project.series_voice_map or {}),
            "episodes": [e.model_dump() for e in eps],
        }

    def add_episodes(
        self,
        series_project: Project,
        items: list[dict[str, Any]],
    ) -> list[EpisodeItem]:
        """Register one or more episode video files into the sequential series queue."""
        added: list[EpisodeItem] = []
        existing_paths = {str(Path(e.video_path).resolve()).lower() for e in (series_project.episodes or []) if e.video_path}
        next_num = len(series_project.episodes or []) + 1

        for raw in items or []:
            vpath = str(raw.get("video_path") or "").strip()
            if not vpath or not os.path.exists(vpath):
                continue
            resolved_low = str(Path(vpath).resolve()).lower()
            if resolved_low in existing_paths:
                continue
            existing_paths.add(resolved_low)
            title = str(raw.get("title") or "").strip() or f"Episode {next_num:02d} — {Path(vpath).stem}"
            ep_id = f"ep_{uuid.uuid4().hex[:8]}"

            # Create an isolated child project so each episode's data/cache/voices/exports never collide
            child_proj = create_project(
                name=f"{series_project.name}_{title[:32]}",
                source_language=series_project.source_language,
                target_language=series_project.target_language,
                whisper_model=series_project.whisper_model,
                translation_style=series_project.translation_style,
                output_dir=series_project.render.output_dir or "",
            )
            child_proj.default_tts_engine = series_project.default_tts_engine
            child_proj.voice_mode = series_project.voice_mode
            child_proj.single_voice_character_id = series_project.single_voice_character_id
            child_proj.glossary = dict(series_project.glossary or {})
            child_proj.audio_mix = series_project.audio_mix.model_copy(deep=True)
            child_proj.subtitles = series_project.subtitles.model_copy(deep=True)
            child_proj.render = series_project.render.model_copy(deep=True)
            child_proj.video = probe_video(vpath)
            child_proj.video_fingerprint = compute_file_fingerprint(vpath)
            save_project(child_proj)

            ep = EpisodeItem(
                episode_id=ep_id,
                title=title,
                video_path=vpath,
                child_project_id=child_proj.id,
                status="queued",
                current_stage="queued",
                last_completed_stage="queued",
                progress=0.0,
            )
            series_project.episodes.append(ep)
            added.append(ep)
            next_num += 1

        # Seed series_voice_map from current series project's confirmed speakers if not set yet
        self._harvest_voice_map_from_project(series_project, series_project)
        save_project(series_project)
        return added

    def remove_episode(self, series_project: Project, episode_id: str) -> bool:
        before = len(series_project.episodes)
        series_project.episodes = [e for e in series_project.episodes if e.episode_id != episode_id]
        if len(series_project.episodes) != before:
            save_project(series_project)
            return True
        return False

    def _harvest_voice_map_from_project(self, series_project: Project, source_proj: Project) -> None:
        """Record confirmed speaker-to-character voice assignments into `series_voice_map` for cross-episode consistency."""
        vmap = dict(series_project.series_voice_map or {})
        for spk in source_proj.speakers or []:
            if not spk.voice_character_id:
                continue
            key = spk.speaker_id
            if key not in vmap:
                vmap[key] = {
                    "speaker_id": spk.speaker_id,
                    "display_name": spk.display_name,
                    "gender": spk.gender,
                    "voice_character_id": spk.voice_character_id,
                    "assigned_character_name": spk.assigned_character_name,
                    "voice_engine": spk.voice_engine,
                    "fallback_voice_id": spk.fallback_voice_id,
                    "pitch_shift_hz": spk.pitch_shift_hz,
                    "rate_percent": spk.rate_percent,
                }
        series_project.series_voice_map = vmap

    def _apply_series_voice_map(self, series_project: Project, ep_proj: Project) -> None:
        """Apply consistent recurring character voice assignments from `series_voice_map` onto episode speakers."""
        vmap = series_project.series_voice_map or {}
        if not vmap:
            return
        by_gender: dict[str, list[dict[str, Any]]] = {"female": [], "male": []}
        for cfg in vmap.values():
            g = str(cfg.get("gender") or "").lower()
            if g in by_gender:
                by_gender[g].append(cfg)
        used_g_idx = {"female": 0, "male": 0}

        for spk in ep_proj.speakers or []:
            matched = vmap.get(spk.speaker_id)
            if matched and (spk.gender == matched.get("gender") or spk.gender == "uncertain"):
                cfg = matched
            else:
                g = (spk.gender or "").lower()
                pool = by_gender.get(g, [])
                if pool:
                    cfg = pool[used_g_idx[g] % len(pool)]
                    used_g_idx[g] += 1
                else:
                    cfg = None
            if cfg:
                spk.voice_character_id = str(cfg.get("voice_character_id") or spk.voice_character_id)
                spk.assigned_character_name = str(cfg.get("assigned_character_name") or spk.assigned_character_name)
                spk.voice_engine = str(cfg.get("voice_engine") or spk.voice_engine)
                spk.fallback_voice_id = str(cfg.get("fallback_voice_id") or spk.fallback_voice_id)
                spk.pitch_shift_hz = int(cfg.get("pitch_shift_hz", spk.pitch_shift_hz))
                spk.rate_percent = int(cfg.get("rate_percent", spk.rate_percent))
                if spk.gender == "uncertain" and cfg.get("gender") in ("female", "male"):
                    spk.gender = str(cfg["gender"])
                spk.assignment_status = "assigned"

    def process_single_episode(
        self,
        series_project: Project,
        ep: EpisodeItem,
        settings: AppSettings,
        ctrl: _QueueControl | None = None,
        skip_export: bool = False,
    ) -> EpisodeItem:
        """
        Execute one episode end-to-end strictly sequentially, resuming from `ep.last_completed_stage`,
        saving checkpoints after EVERY stage, and honoring pause/stop checks cleanly between stages!
        """
        if ep.status == "completed" and ep.last_completed_stage == "completed":
            return ep

        ep_proj = load_project(ep.child_project_id) if ep.child_project_id else None
        if ep_proj is None:
            raise RuntimeError(f"Child project '{ep.child_project_id}' missing for episode '{ep.title}'.")

        ep.status = "processing"
        ep.error_message = ""
        ep.updated_at = utc_now_iso()
        save_project(series_project)

        def _check_control() -> str:
            if ctrl is not None:
                if ctrl.stop_event.is_set():
                    return "stop"
                if ctrl.pause_event.is_set():
                    return "pause"
            return "ok"

        def _mark_stage(stage_name: str, pct: float) -> None:
            ep.current_stage = stage_name
            ep.last_completed_stage = stage_name
            ep.progress = round(pct, 1)
            ep.updated_at = utc_now_iso()
            ep_proj.last_completed_stage = stage_name
            save_project(ep_proj)
            save_project_checkpoint(ep_proj, label=f"ep_{stage_name}")
            save_project(series_project)

        proj_dir = Path(ep_proj.project_dir)
        audio_dir = proj_dir / "audio"
        voices_dir = proj_dir / "voices"
        templates_map = {t.id: t for t in list_voice_templates()}
        last_idx = _stage_index(ep.last_completed_stage)

        try:
            # 1. AUDIO EXTRACTION & STEM SEPARATION (Single FFmpeg pass — avoids duplicate decode!)
            if last_idx < _stage_index("audio"):
                if _check_control() != "ok":
                    ep.status = "paused" if _check_control() == "pause" else "queued"
                    save_project(series_project)
                    return ep
                ep.current_stage = "audio"
                ep.progress = 8.0
                save_project(series_project)
                orig_24k = audio_dir / "original_24k.wav"
                orig_16k = audio_dir / "original_16k.wav"
                try:
                    stems = separate_stems(
                        ep.video_path,
                        audio_dir,
                        sample_rate=int(settings.audio_sample_rate or 24000),
                        use_demucs=False,
                        separation_model="spectral_hpss",
                    )
                    ep_proj.separation_report = dict(stems.get("report") or {})
                    ep_proj.stems_ready = True
                except Exception as sep_exc:
                    log.debug("Episode %s stem separation optional skip: %s", ep.title, sep_exc)
                if not orig_24k.exists():
                    extract_audio_wav(ep.video_path, orig_24k, sample_rate=int(settings.audio_sample_rate or 24000), channels=1)
                if not orig_16k.exists():
                    extract_audio_wav(ep.video_path, orig_16k, sample_rate=16000, channels=1)
                ep_proj.audio_fingerprint = compute_file_fingerprint(str(orig_16k))
                ep_proj.status = "imported"
                _mark_stage("audio", 15.0)

            # 2. TRANSCRIPTION + SPEAKER DIARIZATION
            if last_idx < _stage_index("transcribe"):
                sig = _check_control()
                if sig != "ok":
                    ep.status = "paused" if sig == "pause" else "queued"
                    save_project(series_project)
                    return ep
                ep.current_stage = "transcribe"
                ep.progress = 22.0
                save_project(series_project)
                asr_wav = audio_dir / "original_16k.wav"
                orig_24k = audio_dir / "original_24k.wav"
                src_audio = str(asr_wav if asr_wav.exists() else orig_24k)
                segs, det_lang, _ = transcribe_audio(
                    src_audio,
                    ep_proj.source_language,
                    ep_proj.whisper_model or settings.whisper_model,
                    settings,
                    mode=settings.processing_profile or "balanced",
                    story_context=ep.title,
                )
                ep_proj.segments = segs
                ep_proj.detected_language = det_lang
                if segs:
                    segs, spks = diarize_and_match_speakers(
                        src_audio,
                        segs,
                        voices_dir,
                        target_language=ep_proj.target_language,
                        preferred_engine=ep_proj.default_tts_engine or settings.default_tts_engine or "edge_tts",
                        project_id=ep_proj.id,
                        project_dir=ep_proj.project_dir,
                        video_fingerprint=ep_proj.video_fingerprint,
                        audio_fingerprint=ep_proj.audio_fingerprint,
                    )
                    ep_proj.speakers = spks
                    ep_proj.segments = segs
                    ep_proj.diarization_done = True
                    # Enforce consistent character voice map across episodes!
                    self._apply_series_voice_map(series_project, ep_proj)
                    self._harvest_voice_map_from_project(series_project, ep_proj)
                ep_proj.status = "transcribed"
                _mark_stage("transcribe", 35.0)

            # 3. VERIFY TRANSCRIPT AGAINST REAL AUDIO
            if last_idx < _stage_index("verify"):
                sig = _check_control()
                if sig != "ok":
                    ep.status = "paused" if sig == "pause" else "queued"
                    save_project(series_project)
                    return ep
                ep.current_stage = "verify"
                asr_wav = audio_dir / "original_16k.wav"
                orig_24k = audio_dir / "original_24k.wav"
                build_audio_validation_report(ep_proj, str(asr_wav if asr_wav.exists() else orig_24k))
                _mark_stage("verify", 44.0)

            # 4. TRANSLATE
            if last_idx < _stage_index("translate"):
                sig = _check_control()
                if sig != "ok":
                    ep.status = "paused" if sig == "pause" else "queued"
                    save_project(series_project)
                    return ep
                ep.current_stage = "translate"
                ep.progress = 50.0
                save_project(series_project)
                translate_segments(
                    ep_proj.segments,
                    ep_proj.speakers,
                    ep_proj.detected_language or ep_proj.source_language,
                    ep_proj.target_language,
                    ep_proj.translation_style,
                    ep_proj.glossary,
                    settings,
                    story_context=ep.title,
                    project_id=ep_proj.id,
                    project_dir=ep_proj.project_dir,
                    video_fingerprint=ep_proj.video_fingerprint,
                    audio_fingerprint=ep_proj.audio_fingerprint,
                )
                ep_proj.status = "translated"
                _mark_stage("translate", 60.0)

            # 5. TRANSLATION VERIFY -> REPAIR -> FALLBACK & SMART KHMER COMPRESSION
            if last_idx < _stage_index("repair"):
                sig = _check_control()
                if sig != "ok":
                    ep.status = "paused" if sig == "pause" else "queued"
                    save_project(series_project)
                    return ep
                ep.current_stage = "repair"
                verify_and_repair_translations(
                    ep_proj.segments,
                    ep_proj.speakers,
                    ep_proj.detected_language or ep_proj.source_language,
                    ep_proj.target_language,
                    ep_proj.translation_style,
                    ep_proj.glossary,
                    settings,
                    story_context=ep.title,
                    project_id=ep_proj.id,
                    project_dir=ep_proj.project_dir,
                )
                _mark_stage("repair", 68.0)

            # 6. VOICE GENERATION (using consistent series voice map!)
            if last_idx < _stage_index("voice"):
                sig = _check_control()
                if sig != "ok":
                    ep.status = "paused" if sig == "pause" else "queued"
                    save_project(series_project)
                    return ep
                ep.current_stage = "voice"
                ep.progress = 72.0
                save_project(series_project)
                self._apply_series_voice_map(series_project, ep_proj)
                single_spk = (
                    build_speaker_from_character(
                        ep_proj.single_voice_character_id,
                        voice_engine=ep_proj.default_tts_engine or settings.default_tts_engine or "edge_tts",
                        fallback_lang=ep_proj.target_language,
                    )
                    if ep_proj.voice_mode == "single"
                    else None
                )
                synthesize_all_segments(
                    ep_proj.segments,
                    ep_proj.speakers,
                    ep_proj.target_language,
                    voices_dir,
                    settings,
                    templates_map,
                    only_missing=False,
                    voice_mode=ep_proj.voice_mode,
                    single_voice_speaker=single_spk,
                    project=ep_proj,
                )
                ep_proj.status = "voiced"
                _mark_stage("voice", 80.0)

            # 7. AUTO-FIT SPEECH TO TIMELINE
            if last_idx < _stage_index("autofit"):
                sig = _check_control()
                if sig != "ok":
                    ep.status = "paused" if sig == "pause" else "queued"
                    save_project(series_project)
                    return ep
                ep.current_stage = "autofit"
                autofit_project_segments(ep_proj, settings, templates_map=templates_map)
                _mark_stage("autofit", 86.0)

            # 8. SYNCHRONIZED AUDIO MIX + AUTO DUCKING
            if last_idx < _stage_index("mix"):
                sig = _check_control()
                if sig != "ok":
                    ep.status = "paused" if sig == "pause" else "queued"
                    save_project(series_project)
                    return ep
                ep.current_stage = "mix"
                mixed_wav = audio_dir / "mixed_dub_track.wav"
                stems_map = {
                    "original": str(audio_dir / "original_24k.wav") if (audio_dir / "original_24k.wav").exists() else "",
                    "vocals": str(audio_dir / "vocals.wav") if (audio_dir / "vocals.wav").exists() else "",
                    "bgm": str(audio_dir / "bgm.wav") if (audio_dir / "bgm.wav").exists() else "",
                    "sfx": str(audio_dir / "sfx.wav") if (audio_dir / "sfx.wav").exists() else "",
                    "ambient": str(audio_dir / "ambient.wav") if (audio_dir / "ambient.wav").exists() else "",
                }
                build_synchronized_mix(
                    ep_proj.segments,
                    stems_map,
                    ep_proj.audio_mix,
                    mixed_wav,
                    sample_rate=int(settings.audio_sample_rate or 24000),
                    target_duration_sec=float(ep_proj.video.duration or 0.0),
                    expected_voices_dir=voices_dir,
                )
                _mark_stage("mix", 92.0)

            # 9. FINAL EXPORT
            if last_idx < _stage_index("export"):
                sig = _check_control()
                if sig != "ok":
                    ep.status = "paused" if sig == "pause" else "queued"
                    save_project(series_project)
                    return ep
                ep.current_stage = "export"
                if not skip_export:
                    sub_dir = proj_dir / "subtitles"
                    sub_paths = write_project_subtitles(sub_dir, ep_proj.segments, ep_proj.subtitles, ep_proj.video.width, ep_proj.video.height)
                    out_dir = Path(ep_proj.render.output_dir) if ep_proj.render.output_dir else (proj_dir / "exports")
                    out_dir.mkdir(parents=True, exist_ok=True)
                    fmt = (ep_proj.render.export_format or "mp4").lower()
                    safe_stem = "".join(c if c.isalnum() or c in "._- " else "_" for c in Path(ep.video_path).stem).strip() or ep.episode_id
                    out_path = out_dir / f"{safe_stem}_{ep_proj.target_language}_{time.strftime('%Y%m%d_%H%M%S')}.{fmt}"
                    render_media_with_progress(
                        source_video=ep.video_path,
                        mixed_audio_wav=str(audio_dir / "mixed_dub_track.wav"),
                        output_path=out_path,
                        render_settings=ep_proj.render,
                        source_meta=ep_proj.video,
                        subtitle_ass_path=str(sub_paths.get("ass", "")) if ep_proj.subtitles.enabled else None,
                        burn_subtitles=bool(ep_proj.subtitles.enabled and ep_proj.subtitles.burn_into_video),
                        subtitle_srt_path=str(sub_paths.get("srt", "")),
                    )
                    register_export(ep_proj, str(out_path), fmt, ep_proj.render.profile)
                    ep.export_path = str(out_path)
                    ep_proj.status = "rendered"
                _mark_stage("export", 98.0)

            ep.status = "completed"
            ep.current_stage = "completed"
            ep.last_completed_stage = "completed"
            ep.progress = 100.0
            ep.error_message = ""
            ep.updated_at = utc_now_iso()
            save_project_checkpoint(ep_proj, label="ep_completed")
            save_project(series_project)
            # Release transient GPU/RAM models between episodes while keeping Whisper warm when VRAM permits
            try:
                from studio.model_manager import model_manager

                model_manager.release_episode_memory(keep_whisper=True)
            except Exception:
                pass
            return ep

        except Exception as exc:
            ep.status = "failed"
            ep.error_message = str(exc)
            ep.updated_at = utc_now_iso()
            ep_proj.status = "failed"
            save_project(ep_proj)
            save_project_checkpoint(ep_proj, label="ep_failed_state")
            save_project(series_project)
            log.error("Episode '%s' failed at stage '%s': %s", ep.title, ep.current_stage, exc)
            return ep

    def start_queue(self, project_id: str, settings: AppSettings, skip_export: bool = False) -> dict[str, Any]:
        """Start (or resume) background sequential processing — STRICTLY 1 episode at a time!"""
        proj = load_project(project_id)
        if not proj:
            raise ValueError(f"Project '{project_id}' not found.")
        ctrl = self._get_ctrl(project_id)
        ctrl.pause_event.clear()
        ctrl.stop_event.clear()
        if self.is_running(project_id):
            return self.get_queue_status(proj)

        def _worker() -> None:
            ctrl.running = True
            try:
                while not ctrl.stop_event.is_set():
                    cur_proj = load_project(project_id)
                    if not cur_proj:
                        break
                    # Pick the FIRST non-completed, non-failed episode (skip already completed!)
                    nxt = next((e for e in (cur_proj.episodes or []) if e.status in ("queued", "paused")), None)
                    if nxt is None:
                        break
                    if ctrl.pause_event.is_set():
                        nxt.status = "paused"
                        save_project(cur_proj)
                        break
                    t_ep = time.perf_counter()
                    done_ep = self.process_single_episode(cur_proj, nxt, settings, ctrl=ctrl, skip_export=skip_export)
                    if done_ep.status == "completed":
                        self._ep_durations.setdefault(project_id, []).append(round(time.perf_counter() - t_ep, 2))
                    if ctrl.pause_event.is_set() or ctrl.stop_event.is_set():
                        break
            finally:
                ctrl.running = False

        t = threading.Thread(target=_worker, name=f"EpisodeQueue-{project_id[:6]}", daemon=True)
        ctrl.thread = t
        t.start()
        time.sleep(0.05)
        refreshed = load_project(project_id) or proj
        return self.get_queue_status(refreshed)

    def pause_queue(self, project_id: str) -> dict[str, Any]:
        ctrl = self._get_ctrl(project_id)
        ctrl.pause_event.set()
        proj = load_project(project_id)
        if proj:
            for e in proj.episodes:
                if e.status == "processing":
                    e.status = "paused"
            save_project(proj)
            return self.get_queue_status(proj)
        return {"queue_state": "paused"}

    def stop_queue(self, project_id: str) -> dict[str, Any]:
        ctrl = self._get_ctrl(project_id)
        ctrl.stop_event.set()
        ctrl.pause_event.clear()
        proj = load_project(project_id)
        if proj:
            for e in proj.episodes:
                if e.status == "processing":
                    e.status = "paused"
            save_project(proj)
            return self.get_queue_status(proj)
        return {"queue_state": "idle"}

    def retry_episode(self, project_id: str, episode_id: str, settings: AppSettings) -> dict[str, Any]:
        """Reset a failed episode to queued (preserving its `last_completed_stage` checkpoint!) and start queue."""
        proj = load_project(project_id)
        if not proj:
            raise ValueError(f"Project '{project_id}' not found.")
        ep = next((e for e in proj.episodes if e.episode_id == episode_id), None)
        if not ep:
            raise ValueError(f"Episode '{episode_id}' not found.")
        ep.status = "queued"
        ep.error_message = ""
        ep.updated_at = utc_now_iso()
        save_project(proj)
        return self.start_queue(project_id, settings)


episode_queue_manager = EpisodeQueueManager()
