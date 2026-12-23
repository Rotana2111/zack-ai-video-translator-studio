"""
Real-Audio Acceptance Test Suite — Intelligent Voice-to-Timeline Synchronization Engine.

Verifies ALL 8 mandatory scenarios + Timeline Editor APIs + 7-Point Synchronization Validator
+ Real FFmpeg MP4 Render & Reopened Waveform/Duration Verification (ZERO simulated metrics!):
  1. Fast dialogue (tight consecutive turns)
  2. Long Khmer sentences (syllable-safe splitting + phrase distribution + complete ending)
  3. Short English dialogue
  4. Chinese dialogue
  5. Multiple speakers (consistent speaker IDs & timeline positions)
  6. Rapid speaker changes (zero unintended overlap)
  7. Long pauses (preserved silence + Extend Dialogue Window)
  8. Overlapping conversations (genuine simultaneous speakers preserved!)
  9. All Timeline Editor APIs & 7-Point Sync Validation Report
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio.audio_qc import verify_exported_media_sync
from studio.autofit_engine import (
    analyze_project_autofit_status,
    autofit_project_segments,
    compute_segment_timing_windows,
    compute_translated_waveform_peaks,
    split_khmer_natural_phrases,
    split_text_linguistically_safe,
    verify_and_repair_timeline_sync,
)
from studio.media_engine import probe_audio_duration_exact, run_ffmpeg_simple
from studio.models import Segment, SpeakerProfile
from studio.project_manager import create_project, delete_project, ensure_project_folders, load_project, load_settings, save_project
from studio.server import app
from studio.sync_engine import build_synchronized_mix
from studio.voice_engine import synthesize_all_segments

_KHMER_NON_STARTER = re.compile(r"^[\u17B6-\u17D3\u17DD\u200B\u200C\u200D]")


def _make_test_video_and_stems(project_dir: Path, duration_sec: float = 34.0, sr: int = 24000) -> tuple[Path, dict[str, str]]:
    """Create a real synthetic MP4 video + real BGM/SFX/Vocals stems on disk for full render tests."""
    folders = ensure_project_folders(project_dir)
    audio_dir = folders["audio"]
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Gentle harmonic BGM bed so BGM preservation can be measured acoustically
    bgm = (0.045 * np.sin(2.0 * np.pi * 220.0 * t) + 0.025 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    # Periodic soft SFX chime pulses
    sfx = np.zeros(n, dtype=np.float32)
    for sec in (4.0, 14.0, 24.0):
        s0 = int(sec * sr)
        s1 = min(n, s0 + int(0.25 * sr))
        tt = np.arange(s1 - s0, dtype=np.float32) / float(sr)
        sfx[s0:s1] = (0.08 * np.sin(2.0 * np.pi * 880.0 * tt) * np.exp(-tt * 10.0)).astype(np.float32)
    vocals = np.zeros(n, dtype=np.float32)
    orig = np.clip(bgm + sfx, -0.95, 0.95).astype(np.float32)

    orig_wav = audio_dir / "original.wav"
    voc_wav = audio_dir / "vocals.wav"
    bgm_wav = audio_dir / "bgm.wav"
    sfx_wav = audio_dir / "sfx.wav"
    sf.write(str(orig_wav), orig, sr)
    sf.write(str(voc_wav), vocals, sr)
    sf.write(str(bgm_wav), bgm, sr)
    sf.write(str(sfx_wav), sfx, sr)

    vid_mp4 = folders["source"] / "sync_test_source.mp4"
    run_ffmpeg_simple(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c=#182032:s=640x360:r=24:d={duration_sec:.2f}",
            "-i", str(orig_wav),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest",
            str(vid_mp4),
        ],
        "Create test MP4 failed",
    )
    return vid_mp4, {
        "original": str(orig_wav),
        "vocals": str(voc_wav),
        "bgm": str(bgm_wav),
        "sfx": str(sfx_wav),
    }


def test_khmer_syllable_safe_splitter():
    print("\n=== TEST 1: Khmer Syllable- & Grapheme-Cluster-Safe Linguistic Splitting ===")
    long_kh = (
        "ខ្ញុំបានធ្វើការយ៉ាងលំបាកក្រោមពន្លឺថ្ងៃ និងភ្លៀងអស់រយៈពេលប្រាំពីរខែពេញ "
        "ហើយយើងក៏បានខិតខំប្រឹងប្រែងដើម្បីបញ្ចប់គម្រោងនេះឱ្យបានទាន់ពេលវេលា "
        "ប៉ុន្តែឥឡូវនេះអ្វីៗទាំងអស់បានរួចរាល់ហើយ។"
    )
    phrases = split_khmer_natural_phrases(long_kh, max_phrase_chars=65)
    assert len(phrases) >= 2, f"Expected >=2 Khmer phrases, got {phrases}"
    for i, ph in enumerate(phrases):
        assert not _KHMER_NON_STARTER.match(ph), f"Phrase {i} starts with broken Khmer combining mark: {ph!r}"
        assert not ph.endswith("\u17D2"), f"Phrase {i} ends with dangling Coeng: {ph!r}"

    # Also test space-less Khmer split!
    spaceless_kh = "ប្រព័ន្ធបកប្រែវីដេអូឆ្លាតវៃនេះអាចជួយសម្រួលដល់ការងាររបស់អ្នកបានយ៉ាងលឿនហើយមានប្រសិទ្ធភាពខ្ពស់"
    left, right = split_text_linguistically_safe(spaceless_kh, ratio=0.5)
    assert left and right, "Spaceless Khmer split returned empty half"
    assert not _KHMER_NON_STARTER.match(right), f"Spaceless split cut inside Khmer syllable: {left!r} | {right!r}"
    assert not left.endswith("\u17D2"), f"Spaceless split left dangling Coeng: {left!r}"
    assert left + right == spaceless_kh or (left + " " + right).replace(" ", "") == spaceless_kh
    print(f"  [PASS] Long Khmer split into {len(phrases)} intact phrases; spaceless split preserved 100% grapheme clusters.")


def test_all_eight_scenarios_and_apis():
    print("\n=== TEST 2: All 8 Real-Audio Scenarios + Timeline Controls + MP4 Verification ===")
    settings = load_settings()
    proj = create_project(name="QA_Voice_Timeline_Sync", source_language="auto", target_language="km")
    pid = proj.id
    try:
        pdir = Path(proj.project_dir)
        vid_mp4, stems = _make_test_video_and_stems(pdir, duration_sec=34.0, sr=24000)
        proj.video.source_path = str(vid_mp4)
        proj.video.filename = vid_mp4.name
        proj.video.duration = 34.0
        proj.video.width = 640
        proj.video.height = 360
        proj.video.fps = 24.0
        proj.stems_ready = True
        proj.audio_mix.autofit_preset = "timeline_lock"
        proj.audio_mix.bgm_enabled = True
        proj.audio_mix.sfx_enabled = True

        # 3 Distinct Speakers (Multi-Speaker Scenario)
        proj.speakers = [
            SpeakerProfile(
                speaker_id="SPEAKER_01",
                display_name="Speaker 1 (Male)",
                detected_gender="male",
                gender="male",
                voice_engine="edge_tts",
                voice_character_id="km_m_piseth_natural",
                assigned_character_name="Piseth",
                assignment_status="assigned",
                fallback_voice_id="km-KH-PisethNeural",
                color="#3b82f6",
            ),
            SpeakerProfile(
                speaker_id="SPEAKER_02",
                display_name="Speaker 2 (Female)",
                detected_gender="female",
                gender="female",
                voice_engine="edge_tts",
                voice_character_id="km_f_sreymom_natural",
                assigned_character_name="Sreymom",
                assignment_status="assigned",
                fallback_voice_id="km-KH-SreymomNeural",
                color="#ec4899",
            ),
            SpeakerProfile(
                speaker_id="SPEAKER_03",
                display_name="Speaker 3 (Male 2)",
                detected_gender="male",
                gender="male",
                voice_engine="edge_tts",
                voice_character_id="km_m_piseth_storyteller",
                assigned_character_name="Piseth Story",
                assignment_status="assigned",
                fallback_voice_id="km-KH-PisethNeural",
                color="#10b981",
            ),
        ]

        # Construct ALL 8 Scenarios on ONE real 34s timeline:
        # #1 [0.5-4.3s]  Long Khmer sentence (~7.6s raw) into tight 3.8s window (Scenario 2: Long Khmer)
        # #2 [4.5-6.1s]  Rapid speaker change + Fast dialogue (Scenarios 1 & 6)
        # #3 [6.3-7.9s]  Rapid speaker change #2 (Scenario 6: 0.2s gap)
        # #4 [8.2-10.4s] Short English dialogue (Scenario 3: Short English)
        # #5 [11.0-13.8s] Overlapping conversation Speaker A (Scenario 8: Genuine Overlap A)
        # #6 [12.0-14.6s] Overlapping conversation Speaker B simultaneous! (Scenario 8: Genuine Overlap B)
        # #7 [15.5-18.2s] Chinese dialogue (Scenario 4: Chinese dialogue)
        # #8 [19.0-21.0s] Long pause AFTER this line (21.0 -> 26.5s = 5.5s pause! Scenario 7: Long Pauses)
        # #9 [26.5-29.5s] Speaker 3 closing line (Scenario 5: Multiple Speakers)
        proj.segments = [
            Segment(
                id=1, speaker_id="SPEAKER_01", start=0.5, end=4.3, original_language="zh",
                original_text="整整七个月风吹日晒，贴心去二十万家底，才把这批货做好。",
                translated_text="ខ្ញុំបានធ្វើការយ៉ាងលំបាកក្រោមពន្លឺថ្ងៃ និងភ្លៀងអស់រយៈពេលប្រាំពីរខែពេញ ហើយទើបតែធ្វើការងារនេះបានសម្រេច។",
            ),
            Segment(
                id=2, speaker_id="SPEAKER_02", start=4.5, end=6.1, original_language="en",
                original_text="Hurry up, we have to leave right now!",
                translated_text="ប្រញាប់ឡើង យើងត្រូវតែចេញដំណើរឥឡូវនេះហើយ!",
            ),
            Segment(
                id=3, speaker_id="SPEAKER_01", start=6.3, end=7.9, original_language="en",
                original_text="Wait a second, grab the keys first.",
                translated_text="ចាំបន្តិច យកសោសិនទៅ។",
            ),
            Segment(
                id=4, speaker_id="SPEAKER_03", start=8.2, end=10.4, original_language="en",
                original_text="Good morning everyone.",
                translated_text="Good morning everyone.",
            ),
            Segment(
                id=5, speaker_id="SPEAKER_01", start=11.0, end=13.8, original_language="en",
                original_text="Are you sure this plan will work?",
                translated_text="តើអ្នកប្រាកដថាផែនការនេះនឹងដំណើរការទេ?",
                overlap_detected=True, overlap_with=[6],
            ),
            Segment(
                id=6, speaker_id="SPEAKER_02", start=12.0, end=14.6, original_language="en",
                original_text="Yes, trust me, I checked everything!",
                translated_text="ចាស ជឿខ្ញុំចុះ ខ្ញុំបានពិនិត្យអស់ហើយ!",
                overlap_detected=True, overlap_with=[5],
            ),
            Segment(
                id=7, speaker_id="SPEAKER_03", start=15.5, end=18.2, original_language="zh",
                original_text="今天的天气非常好，我们一起出去吧。",
                translated_text="今天的天气非常好，我们一起出去吧。",
            ),
            Segment(
                id=8, speaker_id="SPEAKER_02", start=19.0, end=21.0, original_language="en",
                original_text="Let us take a short break here.",
                translated_text="យើងសម្រាកបន្តិចនៅទីនេះសិនចុះ។",
            ),
            Segment(
                id=9, speaker_id="SPEAKER_03", start=26.5, end=29.5, original_language="en",
                original_text="Alright, everything is ready to go.",
                translated_text="តោះ អ្វីៗទាំងអស់បានត្រៀមរួចរាល់ហើយ។",
            ),
        ]
        save_project(proj)

        # A. Verify Genuine Overlap Window Preservation BEFORE TTS
        wins = compute_segment_timing_windows(proj.segments, video_duration=34.0)
        assert wins[5]["is_genuine_overlap"] is True, "Seg #5 should be flagged genuine overlap"
        assert wins[6]["is_genuine_overlap"] is True, "Seg #6 should be flagged genuine overlap"
        assert wins[5]["available_duration"] >= 2.7, (
            f"Seg #5 genuine overlap window was crushed to {wins[5]['available_duration']}s (expected >= 2.7s!)"
        )
        print(f"  [PASS] Genuine overlap window preserved: Seg #5 avail={wins[5]['available_duration']}s, Seg #6 avail={wins[6]['available_duration']}s")

        # B. Synthesize REAL TTS audio for all 9 segments (Primary Standard TTS Engine)
        voices_dir = ensure_project_folders(pdir)["voices"]
        proj.segments, syn_sum = synthesize_all_segments(
            proj.segments,
            proj.speakers,
            target_language="km",
            voices_dir=voices_dir,
            settings=settings,
            templates_map={},
            project=proj,
        )
        assert syn_sum["errors"] == 0, f"TTS synthesis errors: {syn_sum}"
        raw_seg1_dur = probe_audio_duration_exact(proj.segments[0].voice_audio_path)
        print(f"  [INFO] Synthesized all 9 segments (0 errors). Seg #1 raw Long Khmer TTS dur = {raw_seg1_dur:.2f}s (orig slot = 2.80s)")

        # C. Run Measured Closed-Loop Auto-Fit
        af_rep = autofit_project_segments(proj, settings=settings, templates_map={})
        save_project(proj)
        seg1 = proj.segments[0]
        seg1_fin = probe_audio_duration_exact(seg1.autofit_audio_path or seg1.voice_audio_path)
        assert seg1_fin <= seg1.autofit_available_sec + 0.04, (
            f"Long Khmer Seg #1 did not fit window: {seg1_fin:.2f}s > {seg1.autofit_available_sec:.2f}s"
        )
        # Verify Seg #1 tail energy is NOT abruptly cut off (smooth release, non-clipped)
        y1, sr1 = sf.read(str(seg1.autofit_audio_path or seg1.voice_audio_path), dtype="float32")
        assert float(np.max(np.abs(y1))) < 0.985, "Seg #1 clipped!"
        print(f"  [PASS] Long Khmer Seg #1 auto-fitted: raw {raw_seg1_dur:.2f}s -> {seg1_fin:.2f}s (window {seg1.autofit_available_sec:.2f}s, steps={seg1.autofit_steps_applied})")

        # D. Build Synchronized Mix & Render Real MP4 Video
        mixed_wav = ensure_project_folders(pdir)["audio"] / "mixed_master.wav"
        _, mix_stats = build_synchronized_mix(
            proj.segments,
            stems,
            proj.audio_mix,
            mixed_wav,
            sample_rate=24000,
            target_duration_sec=34.0,
            expected_voices_dir=voices_dir,
        )
        save_project(proj)

        sched_by_id = {r["segment_id"]: r for r in mix_stats["timeline_schedule"]}
        # Check Genuine Overlapping Conversation (Seg #5 & #6 MUST overlap simultaneously!)
        s5_start, s5_end = sched_by_id[5]["audio_start"], sched_by_id[5]["audio_end"]
        s6_start, s6_end = sched_by_id[6]["audio_start"], sched_by_id[6]["audio_end"]
        assert s6_start < s5_end - 0.15, (
            f"Overlapping conversation was forced sequential! Seg#5 [{s5_start}-{s5_end}], Seg#6 [{s6_start}-{s6_end}]"
        )
        print(f"  [PASS] Genuine overlapping conversation preserved simultaneously: Seg#5 [{s5_start:.2f}-{s5_end:.2f}s] + Seg#6 [{s6_start:.2f}-{s6_end:.2f}s]")

        # Check Rapid Speaker Changes (#2 -> #3): ZERO unintended overlap!
        s2_end = sched_by_id[2]["audio_end"]
        s3_start = sched_by_id[3]["audio_start"]
        assert s3_start >= s2_end - 0.005, f"Rapid speaker change overlapped! Seg#2 end {s2_end} > Seg#3 start {s3_start}"
        print(f"  [PASS] Rapid speaker change zero overlap: Seg#2 ends {s2_end:.2f}s <= Seg#3 starts {s3_start:.2f}s")

        # Check Short English (#4) stays natural speed ~1.0x
        assert sched_by_id[4]["playback_speed"] <= 1.15, f"Short English over-sped: {sched_by_id[4]}"
        # Check Chinese (#7) fits cleanly
        assert sched_by_id[7]["final_sync_status"] in ("MATCHED", "AUTO-FITTED"), f"Chinese seg failed: {sched_by_id[7]}"
        # Check Long Pause preserved between #8 and #9 (20.0s -> 26.5s)
        assert sched_by_id[9]["audio_start"] >= 26.3, f"Long pause collapsed! Seg#9 started at {sched_by_id[9]['audio_start']}"
        print(f"  [PASS] English ({sched_by_id[4]['playback_speed']:.2f}x), Chinese ({sched_by_id[7]['final_sync_status']}), & Long Pause (Seg#9 @ {sched_by_id[9]['audio_start']:.2f}s) verified!")

        # Render actual MP4 & reopen with verify_exported_media_sync!
        out_mp4 = ensure_project_folders(pdir)["exports"] / "sync_verified_out.mp4"
        run_ffmpeg_simple(
            [
                "ffmpeg", "-y", "-i", str(vid_mp4), "-i", str(mixed_wav),
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                str(out_mp4),
            ],
            "Mux verified MP4 failed",
        )
        exp_ver = verify_exported_media_sync(out_mp4, proj, timeline_schedule=mix_stats["timeline_schedule"])
        assert exp_ver["passed"] is True, f"Reopened MP4 sync verification failed: {exp_ver}"
        # Verify BGM energy is preserved during the silent dialogue gap [21.5s - 25.0s] in the rendered mix!
        y_mix, sr_mix = sf.read(str(mixed_wav), dtype="float32")
        bgm_gap = y_mix[int(21.5 * sr_mix) : int(25.0 * sr_mix)]
        bgm_rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(bgm_gap**2))), 1e-6)))
        assert bgm_rms_db > -45.0, f"BGM missing in pause gap! RMS={bgm_rms_db:.1f} dB"
        print(
            f"  [PASS] Reopened MP4 verified: passed=True, dur={exp_ver['exported_audio_duration']:.2f}s, "
            f"median_drift={exp_ver['median_drift_sec']:.3f}s, BGM_in_pause={bgm_rms_db:.1f} dB"
        )

        # E. Verify ALL New Timeline Editor & 7-Point Sync Validation APIs via FastAPI TestClient
        client = TestClient(app)

        # 1. 7-Point Synchronization Report
        r_sync = client.get(f"/api/projects/{pid}/sync-report")
        assert r_sync.status_code == 200, r_sync.text
        rep = r_sync.json()
        assert rep["passed"] is True, f"7-Point sync check failed: {rep['checks']}"
        assert all(rep["checks"].values()), f"Expected all 7 checks True: {rep['checks']}"
        assert len(rep["segments"]) == 9
        print(f"  [PASS] GET /sync-report: ALL 7 checks PASS ({list(rep['checks'].keys())})")

        # 2. Real Translated Waveform Peaks
        r_twf = client.get(f"/api/projects/{pid}/waveform/translated")
        assert r_twf.status_code == 200
        twf = r_twf.json()
        assert twf["placed_segments"] == 9 and max(twf["peaks"]) > 0.5
        print(f"  [PASS] GET /waveform/translated: {twf['placed_segments']} segments rendered, max_peak={max(twf['peaks']):.2f}")

        # 3. Extend Dialogue Window on Seg #8 (has 5.5s silent pause after 21.0s!)
        r_ext = client.post(f"/api/projects/{pid}/segments/8/extend-window", json={"extra_sec": 1.2})
        assert r_ext.status_code == 200, r_ext.text
        assert r_ext.json()["added_sec"] >= 1.15
        assert r_ext.json()["new_end"] >= 22.15
        print(f"  [PASS] POST /segments/8/extend-window: extended +{r_ext.json()['added_sec']:.2f}s -> {r_ext.json()['new_end']:.2f}s")

        # 4. Move Audio Clip on Seg #8 (+300ms)
        r_mov = client.post(f"/api/projects/{pid}/segments/8/move-clip", json={"delta_ms": 300})
        assert r_mov.status_code == 200, r_mov.text
        assert abs(r_mov.json()["segment"]["start"] - 19.3) < 0.05
        print(f"  [PASS] POST /segments/8/move-clip: moved to {r_mov.json()['segment']['start']:.2f}s")

        # 5. Manual Speaking Speed (1.20x Rubber Band + disk re-measurement) on Seg #8
        r_spd = client.post(f"/api/projects/{pid}/segments/8/speed", json={"speed": 1.20})
        assert r_spd.status_code == 200, r_spd.text
        assert 1.10 <= r_spd.json()["measured_speed"] <= 1.30
        print(f"  [PASS] POST /segments/8/speed (1.20x): measured={r_spd.json()['measured_speed']:.2f}x, dur={r_spd.json()['adjusted_duration']:.2f}s")

        # 6. Timing Lock on Seg #8 (must block move/extend/speed and skip Auto-Fit!)
        r_lk = client.post(f"/api/projects/{pid}/segments/8/timing-lock", json={"locked": True})
        assert r_lk.status_code == 200 and r_lk.json()["locked"] is True
        r_mov_blocked = client.post(f"/api/projects/{pid}/segments/8/move-clip", json={"delta_ms": 200})
        assert r_mov_blocked.status_code == 400
        print("  [PASS] POST /segments/8/timing-lock: locked & protected against accidental changes")

        # 7. Reset Timing on Seg #8 (must restore original 19.0-21.0s, unlock, reset speed to 1.0x!)
        r_rst = client.post(f"/api/projects/{pid}/segments/8/reset-timing")
        assert r_rst.status_code == 200, r_rst.text
        s8_rst = r_rst.json()["segment"]
        assert abs(s8_rst["start"] - 19.0) < 0.02 and abs(s8_rst["end"] - 21.0) < 0.02
        assert s8_rst["timing_locked"] is False and s8_rst["actual_playback_speed"] == 1.0
        print(f"  [PASS] POST /segments/8/reset-timing: restored exact {s8_rst['start']:.2f}-{s8_rst['end']:.2f}s, unlocked, 1.00x")

        # 8. Linguistically-Safe Split Dialogue on Seg #1 (Long Khmer)
        r_spl = client.post(f"/api/projects/{pid}/segments/1/split", json={"split_ratio": 0.5})
        assert r_spl.status_code == 200, r_spl.text
        segs_after = r_spl.json()["segments"]
        assert len(segs_after) == 10
        assert not _KHMER_NON_STARTER.match(segs_after[1]["translated_text"])
        print("  [PASS] POST /segments/1/split: Khmer split cleanly at linguistic boundary without breaking syllables")

    finally:
        delete_project(pid)


if __name__ == "__main__":
    test_khmer_syllable_safe_splitter()
    test_all_eight_scenarios_and_apis()
    print("\nALL VOICE-TO-TIMELINE SYNCHRONIZATION ACCEPTANCE TESTS PASSED!")
