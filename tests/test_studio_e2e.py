"""
End-to-End Automated Verification Suite for Zack AI Video Translator Studio v2.0.

Covers:
  - Hardware monitor, NVENC probe & System Diagnostics
  - Clean 9-folder project structure, autosave, backup recovery & zero video duplication
  - Real multi-speaker video (Fresh Off The Boat - Male & Female speakers):
      import -> waveform -> stem separation -> Faster-Whisper transcription ->
      speaker diarization + Male/Female matching -> reference clip extraction
  - Segment editing (edit protection, split, merge)
  - Context translation to Khmer (km), English (en), Chinese (zh-CN) + Glossary + TM
  - VoxCPM2 primary voice cloning (tested live when installed) + Voice Templates + Edge-TTS fallback
  - Voice synchronization (natural bounded stretch + 5-track audio mix + fade in/out)
  - Multi-format rendering & export: MP4 (NVENC/CPU + ASS burn), MKV, WAV, MP3, SRT, ASS, VTT
  - FastAPI REST API smoke tests
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from studio.hardware import get_system_metrics, probe_nvenc_encoder, run_system_diagnostics
from studio.media_engine import (
    extract_audio_wav,
    extract_waveform_peaks,
    probe_video,
    render_media_with_progress,
    separate_stems,
)
from studio.models import RenderSettings, Segment, SpeakerProfile
from studio.project_manager import (
    PROJECT_SUBFOLDERS,
    create_project,
    delete_project,
    delete_voice_template,
    ensure_project_folders,
    load_project,
    load_settings,
    save_project,
    save_voice_template,
)
from studio.server import app
from studio.speaker_engine import (
    assign_distinct_speaker_voices,
    classify_gender_from_acoustics,
    diarize_and_match_speakers,
)
from studio.subtitle_engine import generate_ass, generate_srt, generate_vtt, write_project_subtitles
from studio.sync_engine import build_synchronized_mix
from studio.transcription_engine import transcribe_audio, unload_whisper_model
from studio.translation_engine import translate_segments
from studio.voice_engine import (
    split_long_speech_text,
    synthesize_segment_voice,
    unload_voxcpm2_model,
)

SAMPLE_VIDEO = ROOT / "Only In Mandarin - Fresh Off The Boat - ABC (1080p, h264).mp4"


def banner(title: str) -> None:
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}")


def run_all_tests() -> None:
    t_start = time.time()
    created_project_ids: list[str] = []
    created_template_ids: list[str] = []

    try:
        # ------------------------------------------------------------------
        # 1. Hardware Telemetry & Diagnostics
        # ------------------------------------------------------------------
        banner("1. Hardware Telemetry, NVENC Probe & Diagnostics")
        metrics = get_system_metrics()
        assert "cpu_percent" in metrics and "ram_total_gb" in metrics and "gpu" in metrics
        diag = run_system_diagnostics()
        print(f"OS: {diag['system']['os']} | Python: {diag['system']['python']}")
        print(f"GPU: {metrics['gpu']['name']} | VRAM: {metrics['gpu']['vram_total_mb']} MB")
        print(f"NVENC H.264: {probe_nvenc_encoder('h264_nvenc')} | Recommended Tier: {diag['recommendation']['tier']}")
        for chk in diag["checks"]:
            print(f"  [{chk['status'].upper():5s}] {chk['name']}: {chk['detail']}")

        # ------------------------------------------------------------------
        # 2. Project Management, 9-Folder Structure & Zero Duplication
        # ------------------------------------------------------------------
        banner("2. Project Management, Folder Structure & Autosave/Recovery")
        proj = create_project(
            name="E2E_Test_FreshOffTheBoat",
            source_language="auto",
            target_language="km",
            whisper_model="small",
            translation_style="movie_dubbing",
        )
        created_project_ids.append(proj.id)
        pdir = Path(proj.project_dir)
        for sub in PROJECT_SUBFOLDERS:
            assert (pdir / sub).is_dir(), f"Missing subfolder: {sub}"
        assert (pdir / "project_data" / "project.json").exists()
        assert (pdir / "transcription" / "transcription.json").exists()
        assert (pdir / "translation" / "translation.json").exists()

        # Verify interrupted project recovery via autosave_backup.json
        proj.notes = "Autosave backup test"
        save_project(proj)
        (pdir / "project_data" / "project.json").write_text("{CORRUPT JSON", encoding="utf-8")
        recovered = load_project(proj.id)
        assert recovered is not None and recovered.id == proj.id, "Failed to recover from autosave_backup.json!"
        save_project(recovered)
        print(f"PASS: 9-folder project created & backup recovery verified at {pdir}")

        # ------------------------------------------------------------------
        # 3. Real Multi-Speaker Video Import, Waveform & Stem Separation
        # ------------------------------------------------------------------
        banner("3. Real Multi-Speaker Video Import, Waveform & Stems")
        assert SAMPLE_VIDEO.exists(), f"Sample video missing: {SAMPLE_VIDEO}"
        meta = probe_video(str(SAMPLE_VIDEO))
        assert meta.width == 1920 and meta.height == 1080 and meta.duration > 60
        proj.video = meta
        folders = ensure_project_folders(pdir)
        # Verify zero duplication of the source video in source/
        assert not (folders["source"] / SAMPLE_VIDEO.name).exists()

        # Extract a 25-second slice containing multi-speaker male & female dialogue for fast E2E validation
        clip_25s = folders["preview"] / "test_25s_clip.mp4"
        import subprocess
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(SAMPLE_VIDEO), "-t", "25", "-c", "copy", str(clip_25s)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        clip_meta = probe_video(str(clip_25s))
        proj.video = clip_meta

        wav_16k = folders["audio"] / "original_16k.wav"
        extract_audio_wav(str(clip_25s), wav_16k, 16000, 1)
        wf = extract_waveform_peaks(wav_16k, folders["audio"] / "waveform.json", 400)
        assert len(wf["peaks"]) == 400 and wf["duration"] > 20.0

        stems = separate_stems(str(clip_25s), folders["audio"], sample_rate=24000, use_demucs=False)
        for key in ("original", "vocals", "bgm", "sfx"):
            assert Path(stems[key]).exists(), f"Missing stem {key}"
        print(f"PASS: Video probed ({clip_meta.width}x{clip_meta.height}, {clip_meta.duration}s), waveform + 4 stems ready")

        # ------------------------------------------------------------------
        # 4. Faster-Whisper Transcription (large-v3-turbo on CUDA) + Speaker/Gender Matching
        # ------------------------------------------------------------------
        banner("4. Faster-Whisper Transcription (large-v3-turbo CUDA) & Speaker/Gender Matching")
        settings = load_settings()
        segments, det_lang, dev_used = transcribe_audio(wav_16k, "auto", "large-v3-turbo", settings)
        assert len(segments) >= 3, f"Expected >=3 segments, got {len(segments)}"
        print(f"Transcribed {len(segments)} segments (model=large-v3-turbo, lang={det_lang}, device={dev_used})")
        for s in segments[:4]:
            print(f"  #{s.id} [{s.start:.2f}-{s.end:.2f}s] conf={s.confidence}: {s.original_text}")

        segments, speakers = diarize_and_match_speakers(
            vocals_wav_path=stems["vocals"],
            segments=segments,
            voices_dir=folders["voices"],
            target_language="km",
            preferred_engine="voxcpm2",
            num_speakers=2,
        )
        assert len(speakers) == 2, f"Expected 2 speakers, got {len(speakers)}"
        for spk in speakers:
            print(f"  {spk.speaker_id} | {spk.display_name} | gender={spk.gender} ({spk.gender_confidence}) | F0={spk.avg_pitch_hz}Hz | fb={spk.fallback_voice_id} | ref={bool(spk.reference_audio_path)}")
            assert spk.reference_audio_path and Path(spk.reference_audio_path).exists()

        # Verify strict gender matching rules & distinguishable multi-speaker voices
        g_f, cf_f, _ = classify_gender_from_acoustics([215.0, 225.0, 210.0], [2100.0])
        g_m, cf_m, _ = classify_gender_from_acoustics([112.0, 118.0, 108.0], [1200.0])
        assert g_f == "female" and cf_f >= 0.8
        assert g_m == "male" and cf_m >= 0.8

        multi_spks = [
            SpeakerProfile(speaker_id="S1", display_name="F1", gender="female"),
            SpeakerProfile(speaker_id="S2", display_name="M1", gender="male"),
            SpeakerProfile(speaker_id="S3", display_name="F2", gender="female"),
        ]
        assign_distinct_speaker_voices(multi_spks, "en", "voxcpm2")
        assert multi_spks[0].fallback_voice_id != multi_spks[2].fallback_voice_id, "Two female speakers got identical voice!"
        assert "Jenny" in multi_spks[0].fallback_voice_id or "Aria" in multi_spks[0].fallback_voice_id
        assert "Guy" in multi_spks[1].fallback_voice_id
        print("PASS: Female->Female, Male->Male, and distinct multi-speaker voice rules verified!")

        proj.segments = segments
        proj.speakers = speakers
        proj.detected_language = det_lang
        save_project(proj)

        # ------------------------------------------------------------------
        # 5. Multilingual Context Translation (KM, EN, ZH-CN) + User-Edit Lock + Glossary
        # ------------------------------------------------------------------
        banner("5. Context Translation (Khmer, English, Chinese) + Glossary + Edit Protection")
        proj.glossary = {"Mandarin": "ភាសាចិនកុកងឺ"}
        # Lock segment #1 as user-edited to verify it is NEVER overwritten
        proj.segments[0].translated_text = "សួស្តី! នេះជាការកែសម្រួលដោយអ្នកប្រើប្រាស់។"
        proj.segments[0].user_edited_trans = True

        proj.segments, km_sum = translate_segments(
            proj.segments, proj.speakers, det_lang, "km", "movie_dubbing", proj.glossary, settings, respect_user_edits=True
        )
        assert proj.segments[0].translated_text == "សួស្តី! នេះជាការកែសម្រួលដោយអ្នកប្រើប្រាស់។", "User-edited line was overwritten!"
        assert km_sum["skipped_edited"] == 1
        print(f"Khmer translation summary: {km_sum}")
        import re
        for s in proj.segments[:3]:
            print(f"  #{s.id} [{s.speaker_id}] KM: {s.translated_text}")
        assert any(re.search(r"[\u1780-\u17FF]", s.translated_text) for s in proj.segments[1:]), "Khmer translation produced no Khmer script!"

        # Quick EN & ZH-CN translation verification
        en_test = [Segment(id=1, start=0, end=2, original_text="សួស្តី តើអ្នកសុខសប្បាយជាទេ?")]
        en_test, _ = translate_segments(en_test, [], "km", "en", "natural", {}, settings, respect_user_edits=False, use_tm=False)
        assert re.search(r"[A-Za-z]{3,}", en_test[0].translated_text), f"Expected English text, got: {en_test[0].translated_text}"
        zh_test = [Segment(id=1, start=0, end=2, original_text="Welcome to Zack AI Video Translator Studio!")]
        zh_test, _ = translate_segments(zh_test, [], "en", "zh-CN", "natural", {}, settings, respect_user_edits=False, use_tm=False)
        assert re.search(r"[\u4e00-\u9fff]{2,}", zh_test[0].translated_text), f"Expected Chinese text, got: {zh_test[0].translated_text}"
        print(f"EN test: {en_test[0].translated_text} | ZH-CN test: {zh_test[0].translated_text}")

        # ------------------------------------------------------------------
        # 6. Voice Generation: VoxCPM2 Voice Cloning + Voice Templates + Fallback
        # ------------------------------------------------------------------
        banner("6. AI Voice Generation (VoxCPM2 Primary + Voice Templates + Fallback)")
        # Verify long-form chunker
        long_txt = "This is sentence one for long-form testing. " * 10
        chunks = split_long_speech_text(long_txt, max_chars=120)
        assert len(chunks) >= 3 and all(len(c) <= 130 for c in chunks)

        # Save reusable Voice Template from speaker 1
        tpl = save_voice_template(
            name="E2E_Test_Cloned_Voice",
            gender=proj.speakers[0].gender,
            language="km",
            engine="voxcpm2",
            voxcpm_mode="clone",
            source_reference_audio=proj.speakers[0].reference_audio_path,
            reference_text=proj.speakers[0].reference_text,
            style_prompt="natural expressive tone",
        )
        created_template_ids.append(tpl.id)
        assert tpl.reference_audio_path and Path(tpl.reference_audio_path).exists()

        # Unload Whisper before testing VoxCPM2 so 6GB VRAM is completely free
        unload_whisper_model()

        # Verify VoxCPM2 package import & check if full weights are cached locally
        from voxcpm import VoxCPM
        from studio.hardware import check_hf_model_cached

        vox_cache = check_hf_model_cached("openbmb/VoxCPM2")
        print(f"VoxCPM2 package ready: {VoxCPM.__name__} | Weights fully cached: {vox_cache['cached']} ({vox_cache['size_mb']} MB)")

        # Synthesize first 4 segments: use live VoxCPM2 cloning if weights are cached, else test explicit fallback path
        spk_map = {sp.speaker_id: sp for sp in proj.speakers}
        for idx, seg in enumerate(proj.segments[:4]):
            spk = spk_map[seg.speaker_id]
            if idx == 0 and vox_cache["cached"]:
                spk_use = spk.model_copy(update={"voice_engine": "voxcpm2", "voxcpm_mode": "clone"})
            else:
                spk_use = spk.model_copy(update={"voice_engine": "edge_tts"})
            wav_p, dur, eng_tag = synthesize_segment_voice(seg, spk_use, "km", folders["voices"], settings, None)
            seg.voice_audio_path = str(wav_p)
            seg.voice_duration = dur
            seg.voice_engine_used = eng_tag
            seg.status = "voiced"
            print(f"  Seg #{seg.id} ({spk.gender}) -> {dur}s via {eng_tag}")
            assert wav_p.exists() and dur > 0.2

        unload_voxcpm2_model()

        # ------------------------------------------------------------------
        # 7. Voice Sync, 5-Track Audio Mix, Subtitles & Multi-Format Render
        # ------------------------------------------------------------------
        banner("7. Voice Sync, Subtitles (SRT/ASS/VTT) & Multi-Format Export (MP4/MKV/WAV/MP3)")
        proj.audio_mix.fade_in_sec = 0.5
        proj.audio_mix.fade_out_sec = 0.5
        mixed_wav = folders["audio"] / "e2e_mixed.wav"
        _, sync_stats = build_synchronized_mix(proj.segments, stems, proj.audio_mix, mixed_wav, sample_rate=24000)
        assert mixed_wav.exists() and sync_stats["placed_segments"] >= 3
        print(f"Sync stats: {sync_stats}")

        # Subtitles (Bilingual ASS + SRT + VTT)
        proj.subtitles.track_mode = "bilingual"
        sub_paths = write_project_subtitles(folders["subtitles"], proj.segments, proj.subtitles, 1920, 1080)
        for fmt in ("srt", "ass", "vtt"):
            assert Path(sub_paths[fmt]).exists() and Path(sub_paths[fmt]).stat().st_size > 20

        # Render MP4 (Fast Preview + burned ASS subtitles + NVENC/CPU auto)
        mp4_out = folders["exports"] / "e2e_output.mp4"
        rs_mp4 = RenderSettings(profile="fast_preview", export_format="mp4", video_codec="auto")
        render_media_with_progress(
            str(clip_25s), str(mixed_wav), mp4_out, rs_mp4, clip_meta,
            subtitle_ass_path=sub_paths["ass"], burn_subtitles=True
        )
        out_mp4_meta = probe_video(str(mp4_out))
        assert out_mp4_meta.duration > 15.0 and out_mp4_meta.has_audio

        # Render MKV (Direct Stream Copy + soft subtitles -> ultra fast)
        mkv_out = folders["exports"] / "e2e_output.mkv"
        rs_mkv = RenderSettings(profile="balanced", export_format="mkv", video_codec="copy")
        render_media_with_progress(
            str(clip_25s), str(mixed_wav), mkv_out, rs_mkv, clip_meta,
            subtitle_srt_path=sub_paths["srt"], burn_subtitles=False
        )
        assert mkv_out.exists() and mkv_out.stat().st_size > 100_000

        # Render WAV & MP3
        wav_out = folders["exports"] / "e2e_output.wav"
        mp3_out = folders["exports"] / "e2e_output.mp3"
        render_media_with_progress(str(clip_25s), str(mixed_wav), wav_out, RenderSettings(export_format="wav"), clip_meta)
        render_media_with_progress(str(clip_25s), str(mixed_wav), mp3_out, RenderSettings(export_format="mp3"), clip_meta)
        assert wav_out.exists() and mp3_out.exists()
        print(f"PASS: Exported MP4 ({mp4_out.stat().st_size//1024}KB), MKV ({mkv_out.stat().st_size//1024}KB), WAV, MP3, SRT, ASS, VTT")

        # ------------------------------------------------------------------
        # 8. FastAPI Backend Live API Smoke Test
        # ------------------------------------------------------------------
        banner("8. FastAPI Backend & Web UI Route Verification")
        client = TestClient(app)
        assert client.get("/").status_code == 200
        assert client.get("/api/meta").status_code == 200
        assert client.get("/api/dashboard").status_code == 200
        assert client.get("/api/system/metrics").status_code == 200
        assert client.get("/api/system/diagnostics").status_code == 200
        assert client.get("/api/settings").status_code == 200
        assert client.get("/api/voice-templates").status_code == 200
        assert client.get(f"/api/projects/{proj.id}").status_code == 200
        assert client.get(f"/api/projects/{proj.id}/subtitles/preview?fmt=ass").status_code == 200
        # Test Split & Merge endpoints
        r_split = client.post(f"/api/projects/{proj.id}/segments/1/split", json={"split_ratio": 0.5})
        assert r_split.status_code == 200
        r_merge = client.post(f"/api/projects/{proj.id}/segments/merge", json={"first_id": 1, "second_id": 2})
        assert r_merge.status_code == 200
        print("PASS: All FastAPI endpoints & Studio UI routes verified!")

        print(f"\nALL E2E TESTS PASSED in {time.time() - t_start:.1f}s!")

    finally:
        for pid in created_project_ids:
            delete_project(pid)
        for tid in created_template_ids:
            delete_voice_template(tid)


if __name__ == "__main__":
    run_all_tests()
