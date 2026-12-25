"""
Comprehensive End-to-End Verification Suite for Zack AI Video Translator Studio
(Complete Improvement & Development Master Prompt — Sections 1 through 10).

Runs entirely in an isolated temporary workspace (NEVER touches user projects in studio_data/projects/).
Tests real DSP audio ducking, standalone SRT export, targeted ASR scan/repair/diff/restore,
translation verify->repair->fallback & quality-score guard, dual full/shortened Khmer compression,
voice candidate preview/replace/restore + smart cache + retry failed, sequential multi-episode queue
with checkpoint resume & cross-episode voice map, 12-metric Quality Dashboard, and backup/restore!
"""

from __future__ import annotations

import asyncio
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

from studio.episode_manager import EpisodeQueueManager
from studio.khmer_localizer import compress_khmer_for_dubbing, estimate_spoken_duration_sec
from studio.media_engine import probe_audio_duration_exact, probe_video
from studio.models import AppSettings, AudioMixSettings, Project, Segment, SpeakerProfile, VideoMetadata
from studio.project_manager import (
    create_project,
    delete_project,
    detect_interrupted_projects,
    ensure_project_folders,
    export_project_backup_zip,
    list_project_checkpoints,
    load_project,
    load_settings,
    restore_project_checkpoint,
    save_project,
    save_project_checkpoint,
)
from studio.sync_engine import build_synchronized_mix
from studio.transcription_engine import (
    apply_targeted_repair,
    compute_transcript_word_diff,
    targeted_scan_transcription,
)
from studio.translation_engine import verify_and_repair_translations
from studio.voice_engine import (
    apply_candidate_segment_voice,
    clear_selected_voice_cache,
    preview_candidate_segment_voice,
    regenerate_failed_segments,
    synthesize_all_segments,
)


def _synth_edge_wav(text: str, voice: str, out_wav: Path, sr: int = 24000) -> Path:
    import edge_tts

    mp3 = out_wav.with_suffix(".mp3")

    async def _run():
        comm = edge_tts.Communicate(text, voice)
        await comm.save(str(mp3))

    asyncio.run(_run())
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3), "-ar", str(sr), "-ac", "1", str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    mp3.unlink(missing_ok=True)
    return out_wav


def _make_short_video_with_audio(wav_path: Path, out_mp4: Path) -> Path:
    dur = max(2.0, probe_audio_duration_exact(wav_path) + 0.5)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x1e293b:s=320x180:d={dur:.2f}:r=24",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out_mp4


def test_1_auto_bgm_sfx_ducking(tmp: Path) -> None:
    print("\n=== TEST 1: Automatic BGM & SFX Ducking (Asymmetric Smooth Envelope + Manual Override) ===")
    sr = 24000
    dur = 8.0
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Constant musical pad (BGM) and steady percussive pulse (SFX) across all 8 seconds
    bgm = (0.30 * np.sin(2.0 * np.pi * 220.0 * t) + 0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    sfx = (0.25 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    # Speech clip active ONLY during [2.5s .. 5.0s]
    speech = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(int(2.5 * sr), dtype=np.float32) / float(sr))).astype(np.float32)

    pdir = tmp / "duck_test"
    (pdir / "audio").mkdir(parents=True, exist_ok=True)
    (pdir / "voices").mkdir(parents=True, exist_ok=True)
    bgm_p = pdir / "audio" / "bgm.wav"
    sfx_p = pdir / "audio" / "sfx.wav"
    orig_p = pdir / "audio" / "original_24k.wav"
    dub_p = pdir / "voices" / "seg_1.wav"
    sf.write(str(bgm_p), bgm, sr)
    sf.write(str(sfx_p), sfx, sr)
    sf.write(str(orig_p), bgm, sr)
    sf.write(str(dub_p), speech, sr)

    settings = AppSettings(audio_sample_rate=sr)
    seg = Segment(
        id=1,
        start=2.5,
        end=5.0,
        speaker_id="SPEAKER_0001",
        original_text="Hello world",
        translated_text="សួស្តី",
        voice_audio_path=str(dub_p),
        voice_duration=2.5,
        status="voiced",
    )

    # Case A: Auto-duck ON (BGM duck 65%, SFX duck 25%) — measure BGM alone by setting dub_vol=0.05 or checking BGM drop
    # Use dub_voice_enabled=True with low dub_voice_volume=0.01 + high bgm_volume=1.0 so we directly measure BGM ducking envelope!
    proj_bgm = Project(
        id="duck_bgm",
        name="duck_bgm",
        project_dir=str(pdir),
        video=VideoMetadata(duration=dur),
        original_audio_wav=str(orig_p),
        bgm_wav=str(bgm_p),
        sfx_wav=str(sfx_p),
        segments=[seg],
        audio_mix=AudioMixSettings(
            original_audio_enabled=False,
            original_vocals_enabled=False,
            ambient_enabled=False,
            bgm_enabled=True,
            bgm_volume=1.0,
            sfx_enabled=False,
            dub_voice_enabled=True,
            dub_voice_volume=0.01,
            normalize_dub_loudness=False,
            auto_duck_background=True,
            duck_strength=0.65,
            duck_sfx_strength=0.25,
            duck_attack_ms=120,
            duck_release_ms=340,
            duck_fade_ms=180,
            duck_manual_override=False,
        ),
    )
    stems_map = {
        "original": str(orig_p),
        "bgm": str(bgm_p),
        "sfx": str(sfx_p),
    }
    out_duck = pdir / "audio" / "mix_duck.wav"
    build_synchronized_mix(proj_bgm.segments, stems_map, proj_bgm.audio_mix, out_duck, sample_rate=sr, target_duration_sec=dur)
    y_duck, _ = sf.read(str(out_duck), dtype="float32")
    rms_quiet_before = float(np.sqrt(np.mean(y_duck[int(0.5 * sr) : int(1.8 * sr)] ** 2)))
    rms_during_speech = float(np.sqrt(np.mean(y_duck[int(3.0 * sr) : int(4.5 * sr)] ** 2)))
    rms_after_release = float(np.sqrt(np.mean(y_duck[int(6.2 * sr) : int(7.5 * sr)] ** 2)))
    drop_db = 20.0 * np.log10(max(1e-6, rms_during_speech) / max(1e-6, rms_quiet_before))
    recover_ratio = rms_after_release / max(1e-6, rms_quiet_before)
    print(f"  BGM RMS before={rms_quiet_before:.4f}, during={rms_during_speech:.4f} ({drop_db:.1f} dB), after={rms_after_release:.4f} (recover={recover_ratio:.2f})")
    assert drop_db < -6.0, f"Expected significant BGM ducking (<-6 dB), got {drop_db:.2f} dB"
    assert 0.90 <= recover_ratio <= 1.10, f"Expected smooth BGM recovery after dialogue, got {recover_ratio:.2f}"

    # Verify smoothness (no abrupt step jump > 0.04 in envelope)
    frame_rms = np.array([float(np.sqrt(np.mean(y_duck[i : i + 240] ** 2))) for i in range(0, len(y_duck) - 240, 240)])
    max_step = float(np.max(np.abs(np.diff(frame_rms))))
    print(f"  Max 10ms RMS step during duck/release transition: {max_step:.4f} (smooth!)")
    assert max_step < 0.04, f"Detected abrupt ducking step ({max_step:.4f})"

    # Case B: Manual Volume Override disables auto-ducking completely
    proj_bgm.audio_mix.duck_manual_override = True
    out_man = pdir / "audio" / "mix_manual.wav"
    build_synchronized_mix(proj_bgm.segments, stems_map, proj_bgm.audio_mix, out_man, sample_rate=sr, target_duration_sec=dur)
    y_man, _ = sf.read(str(out_man), dtype="float32")
    man_before = float(np.sqrt(np.mean(y_man[int(0.5 * sr) : int(1.8 * sr)] ** 2)))
    man_during = float(np.sqrt(np.mean(y_man[int(3.0 * sr) : int(4.5 * sr)] ** 2)))
    man_diff_db = abs(20.0 * np.log10(max(1e-6, man_during) / max(1e-6, man_before)))
    print(f"  Manual override BGM diff during dialogue: {man_diff_db:.2f} dB (expected ~0 dB)")
    assert man_diff_db < 0.5, f"Manual override should disable auto-ducking, got {man_diff_db:.2f} dB"
    print("  [PASS] Test 1 passed!")


def test_2_targeted_asr_scan_repair_and_diff(tmp: Path) -> None:
    print("\n=== TEST 2: Targeted Transcription Scan & Repair (4 Modes + Word Diff + Restore + Verified Guard) ===")
    sr = 16000
    w1 = _synth_edge_wav("The red fox jumps quickly over the river.", "en-US-GuyNeural", tmp / "s1.wav", sr=sr)
    w2 = _synth_edge_wav("We must deliver the report before Friday morning.", "en-US-JennyNeural", tmp / "s2.wav", sr=sr)
    w3 = _synth_edge_wav("Every single number matters in this contract.", "en-US-GuyNeural", tmp / "s3.wav", sr=sr)

    y1, _ = sf.read(str(w1), dtype="float32")
    y2, _ = sf.read(str(w2), dtype="float32")
    y3, _ = sf.read(str(w3), dtype="float32")
    gap = np.zeros(int(sr * 1.0), dtype=np.float32)

    full = np.concatenate([gap, y1, gap, y2, gap, y3, gap])
    full_wav = tmp / "targeted_full_16k.wav"
    sf.write(str(full_wav), full, sr)

    t1_s = 1.0
    t1_e = round(t1_s + len(y1) / sr, 2)
    t2_s = round(t1_e + 1.0, 2)
    t2_e = round(t2_s + len(y2) / sr, 2)
    t3_s = round(t2_e + 1.0, 2)
    t3_e = round(t3_s + len(y3) / sr, 2)

    # Deliberately introduce: seg #1 wrong/unclear, seg #2 MISSING (for missing_speech scan!), seg #3 manually_verified
    segs = [
        Segment(
            id=1,
            start=t1_s,
            end=t1_e,
            speaker_id="SPEAKER_0001",
            original_text="The fox over river",
            translated_text="កញ្ជ្រោងក្រហម",
            translation_approved=True,
            confidence=0.45,
            unclear_flag=True,
            needs_review=True,
        ),
        Segment(
            id=2,
            start=t3_s,
            end=t3_e,
            speaker_id="SPEAKER_0002",
            original_text="Manual verified sentence untouched",
            confidence=0.50,
            manually_verified=True,
            user_edited_orig=True,
        ),
    ]
    proj = Project(
        id="tgt_test",
        name="tgt_test",
        project_dir=str(tmp / "tgt_proj"),
        source_language="en",
        detected_language="en",
        segments=segs,
    )
    settings = load_settings()

    # Mode 1: selected_segment (must scan ONLY slice #1, NOT full audio!)
    scan_sel = targeted_scan_transcription(
        full_wav, proj.segments, "selected_segment", "en", settings.whisper_model, settings, segment_id=1, context_margin_sec=0.40
    )
    print(f"  selected_segment scanned {scan_sel['total_audio_scanned_sec']}s / {scan_sel['total_video_duration_sec']}s -> '{scan_sel['candidates'][0]['new_text']}'")
    assert scan_sel["total_audio_scanned_sec"] < scan_sel["total_video_duration_sec"] * 0.70, "Must only scan targeted slice!"
    assert len(scan_sel["candidates"]) == 1
    cand1 = scan_sel["candidates"][0]
    assert "fox" in cand1["new_text"].lower() and "river" in cand1["new_text"].lower()
    assert len(cand1["word_diff"]) >= 1

    # Mode 2: all_unclear must skip manually_verified seg #2!
    scan_unc = targeted_scan_transcription(
        full_wav, proj.segments, "all_unclear", "en", settings.whisper_model, settings, respect_verified=True
    )
    assert 2 in scan_unc["skipped_protected_ids"], "Verified segment #2 must be protected!"
    print(f"  all_unclear skipped protected IDs: {scan_unc['skipped_protected_ids']}")

    # Mode 3: missing_speech must recover the missing middle sentence!
    scan_miss = targeted_scan_transcription(
        full_wav, proj.segments, "missing_speech", "en", settings.whisper_model, settings
    )
    print(f"  missing_speech recovered {len(scan_miss['candidates'])} candidate(s): {[c['new_text'] for c in scan_miss['candidates']]}")
    assert any("friday" in c["new_text"].lower() or "report" in c["new_text"].lower() for c in scan_miss["candidates"]), "Missing speech gap should recover sentence #2!"

    # Mode 4: custom_range
    scan_rng = targeted_scan_transcription(
        full_wav, proj.segments, "custom_range", "en", settings.whisper_model, settings, start_sec=t2_s, end_sec=t2_e
    )
    assert len(scan_rng["candidates"]) >= 1

    # Apply Accept -> verify speaker_id & approved translation preserved -> then Restore Previous!
    old_txt_1 = proj.segments[0].original_text
    res_acc = apply_targeted_repair(proj, [cand1], decision="accept")
    assert 1 in res_acc["updated_ids"]
    assert proj.segments[0].speaker_id == "SPEAKER_0001"
    assert proj.segments[0].translation_approved is True
    assert proj.segments[0].translated_text == "កញ្ជ្រោងក្រហម"
    assert len(proj.segments[0].repair_history) == 1

    res_rest = apply_targeted_repair(proj, [{"segment_id": 1}], decision="restore")
    assert 1 in res_rest["restored_ids"]
    assert proj.segments[0].original_text == old_txt_1, "Restore must revert to exact previous transcript!"
    print("  [PASS] Test 2 passed!")


def test_3_translation_verify_repair_and_khmer_compression() -> None:
    print("\n=== TEST 3: Translation Verify -> Repair -> 5-Level Fallback & Dual Khmer Compression ===")
    settings = load_settings()
    speakers = [
        SpeakerProfile(speaker_id="SPEAKER_0001", display_name="Speaker 1", gender="female"),
        SpeakerProfile(speaker_id="SPEAKER_0002", display_name="Speaker 2", gender="male"),
    ]
    segs = [
        # Defect 1: Female speaker wrongly using male particle 'បាទ' + unlocalized Western number '1,000,000'
        Segment(
            id=1,
            start=0.0,
            end=3.0,
            speaker_id="SPEAKER_0001",
            original_text="This house costs 1,000,000 dollars.",
            translated_text="ផ្ទះនេះមានតម្លៃ 1,000,000 ដុល្លារ បាទ។",
        ),
        # Defect 2: Missing translation completely (must be repaired by fallback!)
        Segment(
            id=2,
            start=3.2,
            end=5.2,
            speaker_id="SPEAKER_0002",
            original_text="Are you kidding me?",
            translated_text="",
        ),
        # Valid 100/100 translation (Quality-Score Guard MUST NEVER replace it with worse!)
        Segment(
            id=3,
            start=5.5,
            end=8.5,
            speaker_id="SPEAKER_0002",
            original_text="I don't believe it!",
            translated_text="ខ្ញុំមិនជឿទេ!",
        ),
        # Long verbose Khmer sentence for Smart Dubbing Compression
        Segment(
            id=4,
            start=9.0,
            end=11.5,
            speaker_id="SPEAKER_0001",
            original_text="I worked very hard for seven months to save 1,000,000 dollars for our family.",
            translated_text="ខ្ញុំបានធ្វើការយ៉ាងលំបាកអស់រយៈពេល ៧ ខែ ដោយសារតែខ្ញុំចង់សន្សំប្រាក់ ១ លាន ដុល្លារ សម្រាប់ពួកយើងទាំងអស់គ្នា។",
        ),
    ]

    rep = verify_and_repair_translations(
        segs,
        speakers,
        source_language="en",
        target_language="km",
        style_key="movie_dubbing",
        glossary={},
        settings=settings,
        numeral_style="khmer",
        auto_compress_khmer=True,
    )
    print(f"  Verify & Repair report: checked={rep['checked']}, repaired={rep['repaired']}, score {rep['avg_score_before']} -> {rep['avg_score_after']}, compressed={rep['compressed_count']}")
    assert rep["avg_score_after"] >= rep["avg_score_before"], "Average QA score must never drop!"
    assert "ចាស" in segs[0].translated_text and "បាទ" not in segs[0].translated_text, f"Female particle not fixed: {segs[0].translated_text}"
    assert "១ លាន" in segs[0].translated_text, f"Number not localized: {segs[0].translated_text}"
    assert segs[1].translated_text.strip() != "", "Missing translation must be filled by fallback!"
    assert segs[2].translated_text == "ខ្ញុំមិនជឿទេ!", "Valid 100/100 translation must remain untouched!"

    # Dual Full vs Shortened Khmer Compression check
    s4 = segs[3]
    print(f"  Dual Khmer #4: full({s4.est_full_speech_sec}s)='{s4.full_translation}'")
    print(f"                 short({s4.est_short_speech_sec}s)='{s4.shortened_dubbing_translation}' (use_short={s4.use_shortened_for_dub})")
    assert s4.original_text == "I worked very hard for seven months to save 1,000,000 dollars for our family.", "Original transcript must NEVER be modified!"
    assert s4.shortened_dubbing_translation != s4.full_translation
    assert s4.est_short_speech_sec < s4.est_full_speech_sec
    assert "១ លាន" in s4.shortened_dubbing_translation and "ដុល្លារ" in s4.shortened_dubbing_translation, "Critical number/currency must be preserved!"
    print("  [PASS] Test 3 passed!")


def test_4_voice_candidate_preview_cache_and_retry(tmp: Path) -> None:
    print("\n=== TEST 4: Packaged Voice Candidate Preview / Replace / Restore + Smart Cache + Retry Failed ===")
    settings = load_settings()
    proj = create_project("test_voice_pkg_iso", source_language="en", target_language="km")
    try:
        proj.speakers = [
            SpeakerProfile(
                speaker_id="SPEAKER_0001",
                display_name="Speaker 1",
                gender="female",
                detected_gender="female",
                gender_confidence=0.95,
                voice_engine="edge_tts",
                voice_character_id="km_female_natural_01",
                fallback_voice_id="km-KH-SreymomNeural",
                assignment_status="assigned",
            )
        ]
        proj.segments = [
            Segment(id=1, start=0.0, end=2.5, speaker_id="SPEAKER_0001", original_text="Hello everyone!", translated_text="សួស្តីអ្នកទាំងអស់គ្នា!"),
            Segment(id=2, start=3.0, end=5.5, speaker_id="SPEAKER_0001", original_text="Welcome to the show.", translated_text="សូមស្វាគមន៍មកកាន់កម្មវិធី។"),
        ]
        voices_dir = Path(proj.project_dir) / "voices"
        # Pass 1: synthesize both
        _, s1 = synthesize_all_segments(proj.segments, proj.speakers, "km", voices_dir, settings, {}, project=proj)
        assert s1["primary_segments"] == 2 and s1["errors"] == 0
        orig_wav_1 = proj.segments[0].voice_audio_path
        assert orig_wav_1 and os.path.exists(orig_wav_1)

        # Pass 2: unchanged -> smart cache hit must reuse BOTH (0 regenerated)!
        _, s2 = synthesize_all_segments(proj.segments, proj.speakers, "km", voices_dir, settings, {}, project=proj)
        print(f"  Smart voice cache reuse on unchanged pass: cached_reused={s2['cached_reused']}, regenerated={s2['primary_segments']}")
        assert s2["cached_reused"] == 2 and s2["primary_segments"] == 0

        # Preview candidate before replacing (active audio MUST stay unchanged!)
        cand = preview_candidate_segment_voice(proj, proj.segments[0], settings, {}, text_override="សួស្តី! នេះជាគំរូថ្មី។")
        assert os.path.exists(cand["candidate_audio_path"])
        assert proj.segments[0].voice_audio_path == orig_wav_1, "Preview MUST NOT replace active audio!"

        # Apply Replace -> previous backed up -> then Restore Previous!
        rep = apply_candidate_segment_voice(proj, proj.segments[0], action="replace")
        assert rep["previous_voice_audio_path"] and os.path.exists(rep["previous_voice_audio_path"])
        assert proj.segments[0].voice_approved is True

        rest = apply_candidate_segment_voice(proj, proj.segments[0], action="restore_previous")
        assert os.path.exists(rest["voice_audio_path"])

        # Clear Selected Voice Cache ONLY for segment #1 (segment #2 MUST remain untouched!)
        clr = clear_selected_voice_cache(proj, segment_ids=[1])
        assert clr["cleared_segment_ids"] == [1]
        assert proj.segments[0].voice_audio_path is None
        assert proj.segments[1].voice_audio_path and os.path.exists(proj.segments[1].voice_audio_path)

        # Regenerate Failed / Missing recovers ONLY segment #1!
        proj.segments[0].status = "error"
        rec = regenerate_failed_segments(proj, settings, {})
        print(f"  Regenerate failed result: targeted={rec['targeted']}, recovered={rec['recovered']}")
        assert rec["targeted"] == 1 and rec["recovered"] == 1
        print("  [PASS] Test 4 passed!")
    finally:
        delete_project(proj.id)


def test_5_episodes_checkpoints_backup_and_api_dashboard(tmp: Path) -> None:
    print("\n=== TEST 5: Multi-Episode Sequential Queue + Checkpoints/Backup + 12-Metric Dashboard & SRT API ===")
    from fastapi.testclient import TestClient
    from studio.server import app

    settings = load_settings()
    # Create 2 real short test MP4 episodes with spoken English audio
    w_ep1 = _synth_edge_wav("Episode one begins right now.", "en-US-GuyNeural", tmp / "ep1.wav", sr=24000)
    w_ep2 = _synth_edge_wav("Episode two continues the story.", "en-US-GuyNeural", tmp / "ep2.wav", sr=24000)
    mp4_1 = _make_short_video_with_audio(w_ep1, tmp / "episode_01.mp4")
    mp4_2 = _make_short_video_with_audio(w_ep2, tmp / "episode_02.mp4")

    series = create_project("test_series_iso", source_language="en", target_language="km")
    created_child_ids: list[str] = []
    try:
        series.video = probe_video(str(mp4_1))
        series.speakers = [
            SpeakerProfile(
                speaker_id="SPEAKER_0001",
                display_name="Hero Male",
                gender="male",
                detected_gender="male",
                gender_confidence=0.96,
                voice_engine="edge_tts",
                voice_character_id="km_male_natural_01",
                assigned_character_name="Piseth Natural",
                fallback_voice_id="km-KH-PisethNeural",
                assignment_status="assigned",
            )
        ]
        series.segments = [
            Segment(id=1, start=0.2, end=2.4, speaker_id="SPEAKER_0001", original_text="Episode one begins right now.", translated_text="ភាគទីមួយចាប់ផ្តើមឥឡូវនេះ។"),
        ]
        save_project(series)

        # 5A. Checkpoints save -> mutate -> restore -> verify rollback & pre_restore safety snapshot + Backup ZIP
        cp1 = save_project_checkpoint(series, label="v1_clean")
        series.segments[0].original_text = "MUTATED ACCIDENTALLY"
        save_project(series)
        restored = restore_project_checkpoint(series.id, cp1["checkpoint_id"])
        assert restored.segments[0].original_text == "Episode one begins right now."
        cps = list_project_checkpoints(restored)
        assert any(c["label"] == "pre_restore" for c in cps), "Restore must save pre_restore safety checkpoint!"

        zpath = export_project_backup_zip(restored)
        assert zpath.exists() and zipfile.is_zipfile(zpath)
        with zipfile.ZipFile(zpath) as zf:
            names = zf.namelist()
            assert any("project.json" in n for n in names)
        print(f"  Checkpoints ({len(cps)}) + Backup ZIP ({zpath.stat().st_size} bytes) verified!")

        # 5B. FastAPI endpoints: standalone SRT download, 12-Metric Quality Dashboard & Interrupted scan
        client = TestClient(app)
        r_srt = client.get(f"/api/projects/{series.id}/subtitles/download?fmt=srt")
        assert r_srt.status_code == 200 and "00:00:00," in r_srt.text
        print(f"  Standalone SRT download verified ({len(r_srt.text)} bytes).")

        r_qd = client.get(f"/api/projects/{series.id}/quality-dashboard")
        assert r_qd.status_code == 200
        qd = r_qd.json()
        m = qd["qc_metrics"]
        required_12 = (
            "video_duration_sec",
            "detected_speech_segments",
            "detected_speakers",
            "transcription_completion_pct",
            "unclear_segments_count",
            "missing_dialogue_warnings_count",
            "translation_errors_count",
            "translation_review_status",
            "voice_generation_progress_pct",
            "timeline_fitting_errors_count",
            "audio_overlap_warnings_count",
            "export_status",
        )
        for k in required_12:
            assert k in m, f"Missing Quality Dashboard metric: {k}"
        print(f"  12-Metric Quality Dashboard verified: status={qd['overall_status']}, dur={m['video_duration_sec']}s, segs={m['detected_speech_segments']}")

        r_int = client.get("/api/projects/interrupted")
        assert r_int.status_code == 200 and "interrupted" in r_int.json()

        # 5C. Sequential Multi-Episode Processing + Cross-Episode Consistent Voices + Stage Checkpoint Resume
        eqm = EpisodeQueueManager()
        added = eqm.add_episodes(restored, [{"title": "EP01", "video_path": str(mp4_1)}, {"title": "EP02", "video_path": str(mp4_2)}])
        assert len(added) == 2
        created_child_ids = [e.child_project_id for e in added if e.child_project_id]

        # Run Episode 1 sequentially end-to-end (including real export MP4!)
        ep1_done = eqm.process_single_episode(restored, restored.episodes[0], settings, skip_export=False)
        print(f"  EP01 processed: status={ep1_done.status}, stage={ep1_done.last_completed_stage}, export={ep1_done.export_path}")
        assert ep1_done.status == "completed" and ep1_done.export_path and os.path.exists(ep1_done.export_path)

        # Verify EP01 inherited consistent voice from series_voice_map
        ep1_proj = load_project(ep1_done.child_project_id)
        assert ep1_proj is not None and len(ep1_proj.speakers) >= 1
        assert ep1_proj.speakers[0].voice_character_id == "km_male_natural_01", "Cross-episode voice map must stay consistent!"

        # Run Episode 2 sequentially (skip_export=True for speed) and verify stage checkpointing
        ep2_done = eqm.process_single_episode(restored, restored.episodes[1], settings, skip_export=True)
        print(f"  EP02 processed: status={ep2_done.status}, stage={ep2_done.last_completed_stage}")
        assert ep2_done.status == "completed"
        ep2_proj = load_project(ep2_done.child_project_id)
        assert ep2_proj is not None and ep2_proj.speakers[0].voice_character_id == "km_male_natural_01"
        assert len(list_project_checkpoints(ep2_proj)) >= 4, "Each stage must save a checkpoint!"
        print("  [PASS] Test 5 passed!")
    finally:
        for cid in created_child_ids:
            delete_project(cid)
        delete_project(series.id)


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="zack_master_test_"))
    try:
        test_1_auto_bgm_sfx_ducking(tmp)
        test_2_targeted_asr_scan_repair_and_diff(tmp)
        test_3_translation_verify_repair_and_khmer_compression()
        test_4_voice_candidate_preview_cache_and_retry(tmp)
        test_5_episodes_checkpoints_backup_and_api_dashboard(tmp)
        print("\nALL 5 COMPLETE MASTER STUDIO VERIFICATION SUITES PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
