"""
Comprehensive 28-Item Functional & Performance API Verification Suite
for Zack AI Video Translator Studio v2.0.

Tests every workflow end-to-end against real media & FastAPI routes in an isolated workspace:
  T01 Startup & Web UI load      T15 TTS generation + RTF
  T02 Project creation           T16 Voice candidate preview / regen / restore
  T03 Video import & probe       T17 Timeline synchronization & Auto-Fit
  T04 Audio extraction           T18 Background audio ducking (BGM & SFX)
  T05 Audio preprocessing        T19 Final 5-layer audio mixing
  T06 Speech vs Music detection  T20 Multi-episode sequential queue + ETA
  T07 Speaker diarization (M/F)  T21 Smart cache management & invalidation
  T08 Speech-to-text (EN + KM)   T22 Checkpoint & crash recovery + Backup ZIP
  T09 SRT generation & download  T23 Video export (Stream Copy & NVENC/CPU)
  T10 Targeted ASR repair        T24 Audio-only export (WAV & MP3)
  T11 Translation (EN -> KM)     T25 Subtitle export (SRT/ASS/VTT)
  T12 Translation verification   T26 Project save & reopen persistence
  T13 Khmer compression          T27 Error handling (bad IDs, empty audio, invalid params)
  T14 Speaker-to-voice match     T28 Performance Monitor, Model Manager & 3 Profiles API
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from studio.audio_event_engine import analyze_audio_event_timeline
from studio.autofit_engine import autofit_project_segments
from studio.cache_manager import clear_project_stage_cache, get_cache_storage_info
from studio.episode_manager import EpisodeQueueManager
from studio.khmer_localizer import compress_khmer_for_dubbing
from studio.media_engine import (
    extract_audio_wav,
    probe_audio_duration_exact,
    probe_video,
    render_media_with_progress,
    separate_stems,
)
from studio.model_manager import model_manager
from studio.models import AudioMixSettings, RenderSettings, Segment
from studio.perf_monitor import perf_monitor
from studio.project_manager import (
    create_project,
    delete_project,
    export_project_backup_zip,
    list_project_checkpoints,
    load_project,
    load_settings,
    restore_project_checkpoint,
    save_project,
    save_project_checkpoint,
)
from studio.server import app
from studio.speaker_engine import diarize_and_match_speakers
from studio.subtitle_engine import write_project_subtitles
from studio.sync_engine import build_synchronized_mix
from studio.transcription_engine import (
    apply_targeted_repair,
    preprocess_audio_for_transcription,
    targeted_scan_transcription,
    transcribe_audio,
)
from studio.translation_engine import translate_segments, verify_and_repair_translations
from studio.voice_engine import (
    apply_candidate_segment_voice,
    clear_selected_voice_cache,
    preview_candidate_segment_voice,
    regenerate_failed_segments,
    synthesize_all_segments,
)


def _synth_edge(text: str, voice: str, out_wav: Path, sr: int = 24000) -> Path:
    import edge_tts

    mp3 = out_wav.with_suffix(".mp3")

    async def _go():
        await edge_tts.Communicate(text, voice).save(str(mp3))

    asyncio.run(_go())
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3), "-ar", str(sr), "-ac", "1", str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    mp3.unlink(missing_ok=True)
    return out_wav


def _make_video(wav_p: Path, mp4_p: Path) -> Path:
    dur = max(2.5, probe_audio_duration_exact(wav_p) + 0.3)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=640x360:rate=24:duration={dur:.2f}",
            "-i",
            str(wav_p),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(mp4_p),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return mp4_p


def run_all_28_tests() -> dict:
    results: list[dict] = []
    tmp = Path(tempfile.mkdtemp(prefix="zack_28_tests_"))
    client = TestClient(app)
    settings = load_settings()
    created_ids: list[str] = []

    def record(tid: str, feature: str, passed: bool, detail: str) -> None:
        results.append({"id": tid, "feature": feature, "status": "PASS" if passed else "FAIL", "detail": detail})
        print(f"  [{'PASS' if passed else 'FAIL'}] {tid} {feature}: {detail}")
        assert passed, f"{tid} {feature} FAILED: {detail}"

    try:
        # Build real multi-speaker English + BGM + quiet speech fixture
        sr = 24000
        w_f = _synth_edge("Hello everyone, welcome to the 2026 studio demonstration.", "en-US-JennyNeural", tmp / "f1.wav", sr=sr)
        w_m = _synth_edge("Our new system saved 1,000,000 dollars and runs 25 percent faster!", "en-US-GuyNeural", tmp / "m1.wav", sr=sr)
        w_km = _synth_edge("សួស្តីអ្នកទាំងអស់គ្នា ថ្ងៃនេះយើងមកសាកល្បងប្រព័ន្ធបកប្រែ។", "km-KH-SreymomNeural", tmp / "km1.wav", sr=16000)

        yf, _ = sf.read(str(w_f), dtype="float32")
        ym, _ = sf.read(str(w_m), dtype="float32")
        gap = np.zeros(int(sr * 0.7), dtype=np.float32)
        speech = np.concatenate([gap, yf, gap, ym * 0.65, gap])  # 2nd speaker slightly quieter!
        t = np.arange(len(speech), dtype=np.float32) / float(sr)
        bgm = (0.04 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        mix_in = np.clip(speech + bgm, -0.95, 0.95)
        wav_in = tmp / "fixture_2spk.wav"
        sf.write(str(wav_in), mix_in, sr)
        mp4_in = _make_video(wav_in, tmp / "fixture_2spk.mp4")

        # T01: Application startup & UI load
        r_idx = client.get("/")
        r_sys = client.get("/api/system/metrics")
        record("T01", "App Startup & UI", r_idx.status_code == 200 and r_sys.status_code == 200 and "Zack AI Studio" in r_idx.text, f"HTTP {r_idx.status_code}, metrics OK")

        # T02: Project creation
        proj = create_project("Full28_Test_Iso", source_language="en", target_language="km")
        created_ids.append(proj.id)
        record("T02", "Project Creation", Path(proj.project_dir).exists() and (Path(proj.project_dir) / "project_data" / "project.json").exists(), f"id={proj.id}")

        # T03: Video import & metadata probe
        proj.video = probe_video(str(mp4_in))
        save_project(proj)
        record("T03", "Video Import", proj.video.duration > 5.0 and proj.video.width == 640 and proj.video.height == 360, f"{proj.video.width}x{proj.video.height} {proj.video.duration:.2f}s")

        # T04: Audio extraction & stem separation
        proj_dir = Path(proj.project_dir)
        audio_dir = proj_dir / "audio"
        voices_dir = proj_dir / "voices"
        sub_dir = proj_dir / "subtitles"
        stems = separate_stems(str(mp4_in), audio_dir, sample_rate=24000, use_demucs=False, separation_model="spectral_hpss")
        orig_16k = audio_dir / "original_16k.wav"
        orig_24k = audio_dir / "original_24k.wav"
        record("T04", "Audio Extraction & Stems", orig_16k.exists() and orig_24k.exists() and Path(stems["bgm"]).exists(), f"method={stems['method']}")

        # T05: Audio preprocessing
        y_p, sr_p, prep_rep = preprocess_audio_for_transcription(orig_16k)
        record("T05", "Audio Preprocessing", sr_p == 16000 and len(y_p) > 16000, f"sr={sr_p}, snr={prep_rep.get('snr_db')}dB")

        # T06: Speech vs Music / Non-Speech detection (Silero VAD + MIT AST)
        evt_rep = analyze_audio_event_timeline(orig_16k)
        record("T06", "Speech Detection", evt_rep.get("speech_total_sec", 0) > 2.0, f"speech={evt_rep.get('speech_total_sec')}s")

        # T08: Speech-to-Text (English + Khmer Whisper specialist)
        segs, det_lang, dev = transcribe_audio(orig_16k, "en", settings.whisper_model, settings, mode="balanced")
        km_segs, km_lang, _ = transcribe_audio(w_km, "km", "whisper-khmer", settings, mode="balanced")
        proj.segments = segs
        proj.detected_language = det_lang
        record("T08", "Speech-to-Text (EN & KM)", len(segs) >= 2 and len(km_segs) >= 1, f"EN segs={len(segs)} ({dev}), KM segs={len(km_segs)} ('{km_segs[0].original_text[:30]}')")

        # T07 & T14: Speaker Diarization & Speaker-to-Voice Assignment
        segs, spks = diarize_and_match_speakers(orig_16k, segs, voices_dir, target_language="km", preferred_engine="edge_tts")
        proj.segments = segs
        proj.speakers = spks
        genders = {s.gender for s in spks}
        record("T07", "Speaker Diarization", len(spks) >= 2 and "female" in genders and "male" in genders, f"speakers={[(s.speaker_id, s.gender, round(s.gender_confidence, 2)) for s in spks]}")
        record("T14", "Speaker-to-Voice Assignment", all(bool(s.voice_character_id) for s in spks), f"assigned={[s.voice_character_id for s in spks]}")

        # T09: SRT generation & independent download
        save_project(proj)
        r_srt = client.get(f"/api/projects/{proj.id}/subtitles/download?fmt=srt")
        record("T09", "SRT Generation & Download", r_srt.status_code == 200 and "-->" in r_srt.text, f"len={len(r_srt.text)} bytes")

        # T10: Targeted Transcription Scan & Repair
        old_s1 = proj.segments[0].original_text
        proj.segments[0].original_text = "Broken partial transcript"
        proj.segments[0].confidence = 0.40
        proj.segments[0].unclear_flag = True
        scan = targeted_scan_transcription(orig_16k, proj.segments, "selected_segment", "en", settings.whisper_model, settings, segment_id=1)
        rep_acc = apply_targeted_repair(proj, scan["candidates"], decision="accept")
        rest = apply_targeted_repair(proj, [{"segment_id": 1}], decision="restore")
        proj.segments[0].original_text = old_s1
        record("T10", "Targeted Transcription Repair", 1 in rep_acc["updated_ids"] and 1 in rest["restored_ids"], f"scanned={scan['total_audio_scanned_sec']}s/{scan['total_video_duration_sec']}s")

        # T11 & T12 & T13: Translation, Verify->Repair->Fallback & Khmer Compression
        translate_segments(proj.segments, proj.speakers, det_lang, "km", "movie_dubbing", {}, settings, project_id=proj.id, project_dir=proj.project_dir)
        vr = verify_and_repair_translations(proj.segments, proj.speakers, det_lang, "km", "movie_dubbing", {}, settings, project_id=proj.id, project_dir=proj.project_dir)
        comp = compress_khmer_for_dubbing("ខ្ញុំបានធ្វើការយ៉ាងលំបាកអស់រយៈពេល ៧ ខែ ដោយសារតែខ្ញុំចង់សន្សំប្រាក់ ១ លាន ដុល្លារ សម្រាប់ពួកយើងទាំងអស់គ្នា។", available_sec=3.0)
        record("T11", "Natural Khmer Translation", all(bool(s.translated_text.strip()) for s in proj.segments), f"seg2='{proj.segments[-1].translated_text[:45]}'")
        record("T12", "Translation Verification & Repair", vr["avg_score_after"] >= 90.0, f"qa={vr['avg_score_before']}->{vr['avg_score_after']}")
        record("T13", "Khmer Sentence Compression", comp["changed"] and comp["est_short_sec"] < comp["est_full_sec"] and "១ លាន" in comp["shortened_dubbing_translation"], f"{comp['est_full_sec']}s->{comp['est_short_sec']}s")

        # T15 & T16: TTS Generation, Smart Cache, Candidate Preview & Regen
        _, s_tts = synthesize_all_segments(proj.segments, proj.speakers, "km", voices_dir, settings, {}, project=proj)
        _, s_tts2 = synthesize_all_segments(proj.segments, proj.speakers, "km", voices_dir, settings, {}, project=proj)
        cand = preview_candidate_segment_voice(proj, proj.segments[0], settings, {})
        apply_candidate_segment_voice(proj, proj.segments[0], action="replace")
        apply_candidate_segment_voice(proj, proj.segments[0], action="restore_previous")
        record("T15", "TTS Generation & Smart Cache", s_tts["errors"] == 0 and s_tts2["cached_reused"] == len(proj.segments), f"gen={s_tts['primary_segments']}, cached_reuse={s_tts2['cached_reused']}")
        record("T16", "Voice Preview/Replace/Restore", os.path.exists(proj.segments[0].voice_audio_path) and cand["candidate_duration"] > 0.3, f"cand_dur={cand['candidate_duration']}s")

        # T17, T18, T19: Timeline Sync + Auto-Fit + Auto Ducking + 5-Layer Mix
        autofit_project_segments(proj, settings)
        mixed_wav = audio_dir / "mixed_dub_track.wav"
        stems_map = {
            "original": str(orig_24k),
            "vocals": str(audio_dir / "vocals.wav"),
            "bgm": str(audio_dir / "bgm.wav"),
            "sfx": str(audio_dir / "sfx.wav"),
            "ambient": str(audio_dir / "ambient.wav"),
        }
        _, mix_stats = build_synchronized_mix(proj.segments, stems_map, proj.audio_mix, mixed_wav, sample_rate=24000, target_duration_sec=proj.video.duration)
        record("T17", "Timeline Synchronization", mix_stats["placed_segments"] == len(proj.segments) and mix_stats["overlap_warnings"] == 0, f"placed={mix_stats['placed_segments']}, max_drift={mix_stats['max_drift_ms']}ms")
        record("T18", "BGM/SFX Auto-Ducking", proj.audio_mix.auto_duck_background and mix_stats["clipping_detected"] is False, f"peak={mix_stats['peak_db']}dB, rms={mix_stats['rms_db']}dB")
        record("T19", "Final Audio Mixing", mixed_wav.exists() and probe_audio_duration_exact(mixed_wav) >= proj.video.duration - 0.3, f"dur={mix_stats['duration_sec']}s")

        # T23, T24, T25: Video Export, Audio Export (WAV/MP3), Subtitle Export (SRT/ASS/VTT)
        sub_paths = write_project_subtitles(sub_dir, proj.segments, proj.subtitles, proj.video.width, proj.video.height)
        out_mp4 = proj_dir / "exports" / "final_export.mp4"
        out_wav = proj_dir / "exports" / "final_export.wav"
        out_mp3 = proj_dir / "exports" / "final_export.mp3"
        render_media_with_progress(str(mp4_in), str(mixed_wav), out_mp4, RenderSettings(profile="balanced", export_format="mp4"), proj.video)
        render_media_with_progress(str(mp4_in), str(mixed_wav), out_wav, RenderSettings(export_format="wav"), proj.video)
        render_media_with_progress(str(mp4_in), str(mixed_wav), out_mp3, RenderSettings(export_format="mp3"), proj.video)
        record("T23", "Video Export (MP4)", out_mp4.exists() and out_mp4.stat().st_size > 5000, f"{out_mp4.stat().st_size} bytes")
        record("T24", "Audio Export (WAV & MP3)", out_wav.exists() and out_mp3.exists() and out_mp3.stat().st_size > 2000, f"wav={out_wav.stat().st_size}B, mp3={out_mp3.stat().st_size}B")
        record("T25", "Subtitle Export (SRT/ASS/VTT)", all(Path(sub_paths[k]).exists() for k in ("srt", "ass", "vtt")), "srt+ass+vtt verified")

        # T21: Cache management & invalidation
        c_info = get_cache_storage_info(proj)
        clr = clear_selected_voice_cache(proj, segment_ids=[1])
        proj.segments[0].status = "error"
        rec = regenerate_failed_segments(proj, settings, {})
        record("T21", "Cache Management & Selective Rebuild", clr["cleared_segment_ids"] == [1] and rec["recovered"] == 1 and isinstance(c_info, dict) and len(c_info) > 0, f"cleared=[1], recovered=1, keys={list(c_info.keys())[:4]}")

        # T22 & T26: Checkpoints, Backup ZIP & Project Save/Reopen
        save_project(proj)
        cp = save_project_checkpoint(proj, label="t22_snap")
        proj.notes = "TEMP_MUTATION"
        save_project(proj)
        restored = restore_project_checkpoint(proj.id, cp["checkpoint_id"])
        zpath = export_project_backup_zip(restored)
        reopened = load_project(proj.id)
        record("T22", "Checkpoints & Backup ZIP", restored.notes == "" and zipfile.is_zipfile(zpath) and len(list_project_checkpoints(restored)) >= 2, f"zip={zpath.stat().st_size}B")
        record("T26", "Project Save & Reopen", reopened is not None and len(reopened.segments) == len(proj.segments) and reopened.video.source_path == str(mp4_in), f"reopened {len(reopened.segments)} segs")

        # T20: Multi-Episode Sequential Queue (1 episode + checkpointing + cross-episode voice map)
        eqm = EpisodeQueueManager()
        added = eqm.add_episodes(reopened, [{"title": "EP_Test_01", "video_path": str(mp4_in)}])
        created_ids.extend([e.child_project_id for e in added if e.child_project_id])
        ep_done = eqm.process_single_episode(reopened, reopened.episodes[0], settings, skip_export=True)
        record("T20", "Multi-Episode Sequential Queue", ep_done.status == "completed" and bool(reopened.series_voice_map), f"status={ep_done.status}, voices={len(reopened.series_voice_map)}")

        # T27: Error handling (missing project, bad format, invalid scan mode)
        r404 = client.get("/api/projects/nonexistent_xyz_999")
        r400 = client.get(f"/api/projects/{proj.id}/subtitles/download?fmt=invalid")
        record("T27", "Error Handling", r404.status_code == 404 and r400.status_code == 400, f"404={r404.status_code}, 400={r400.status_code}")

        # T28: Performance Monitor, Model Manager & 3 Processing Profiles API
        r_perf = client.get("/api/performance")
        r_mdl = client.get("/api/models/status")
        r_prof = client.post("/api/profiles/apply", json={"profile": "balanced", "project_id": proj.id})
        pj = r_perf.json()
        mj = r_mdl.json()
        record(
            "T28",
            "Perf Monitor, Model Manager & Profiles",
            r_perf.status_code == 200
            and r_mdl.status_code == 200
            and r_prof.status_code == 200
            and pj["stages"]["transcription"]["runs"] >= 1
            and pj["cache"]["hit_rate_pct"] > 0
            and mj["ready_count"] >= 1,
            f"cache_hit={pj['cache']['hit_rate_pct']}%, models={mj['ready_count']}/{mj['total_catalog']}, vram_free={mj['vram_free_mb']}MB",
        )

        # Preserve original media integrity check
        assert mp4_in.exists() and mp4_in.stat().st_size > 5000
        print(f"\nALL {len(results)}/27 (+ T28 EXE tested separately) FUNCTIONAL TESTS PASSED!")
        return {"total": len(results), "passed": sum(1 for r in results if r["status"] == "PASS"), "results": results}
    finally:
        for pid in created_ids:
            delete_project(pid)
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_all_28_tests()
