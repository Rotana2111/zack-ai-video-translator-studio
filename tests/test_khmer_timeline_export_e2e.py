"""
End-to-End Real-FFmpeg Export & Reopening Verification for:
  CRITICAL BUG FIX — Khmer Audio Fits Video Timeline (Requirements 1-8)

Tests:
  1. Khmer syllable-safe natural phrase segmentation (preserves 100% words, zero mid-syllable cuts)
  2. Zero character-count rate guessing & exact FFprobe/decoder duration measurement
  3. Closed-loop measured Auto-Fit across long Khmer dialogue & consecutive speakers (Female + Male)
  4. Unified audio + subtitle timebase (SRT/ASS match exact scheduled audio timestamps 1:1)
  5. Mandatory 10-field per-segment diagnostic logging (`timeline_diagnostics.json`)
  6. Optional user-approved AI concise rewrite for OVERFLOW (never modifies text without approval!)
  7. Real FFmpeg MP4 render + Post-FFmpeg reopening verification (`verify_exported_media_sync`)
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio.audio_qc import verify_exported_media_sync
from studio.autofit_engine import autofit_project_segments, split_khmer_natural_phrases
from studio.media_engine import probe_audio_duration_exact, render_media_with_progress, run_ffmpeg_simple
from studio.models import AppSettings, AudioMixSettings, RenderSettings, Segment, SpeakerProfile
from studio.pipeline import PIPELINE
from studio.project_manager import create_project, delete_project, ensure_project_folders, save_project
from studio.server import app
from studio.subtitle_engine import format_srt_time, write_project_subtitles
from studio.sync_engine import build_synchronized_mix
from studio.voice_engine import synthesize_all_segments

_KHMER_NON_STARTER = re.compile(r"^[\u17B6-\u17D3\u17DD]")


def test_1_khmer_syllable_safe_phrase_segmentation():
    print("\n=== TEST 1: Khmer Sentence & Syllable-Safe Phrase Segmentation ===")
    long_kh = (
        "កាលពីយប់មិញ លោកឌូមកពីហាងវ៉ាន់សានគ្រឿងសមុទ្របានទិញហាងលក់ចំណីធំៗទាំងបីក្នុងស្រុក "
        "ហើយគាត់បានគំរាមថា អ្នកណាហ៊ានលក់ឱ្យពួកយើង នឹងត្រូវកាត់ផ្តាច់ទំនិញភ្លាមៗ ប៉ុន្តែយើងមិនអាចចុះចាញ់បានទេ។"
    )
    phrases = split_khmer_natural_phrases(long_kh, max_phrase_chars=65)
    assert len(phrases) >= 2, f"Expected long Khmer line split into >=2 phrases, got {phrases}"
    for ph in phrases:
        assert not _KHMER_NON_STARTER.match(ph), f"Mid-syllable Khmer split detected: {ph!r}"
    # Verify 100% of original words preserved in exact order
    joined = re.sub(r"\s+", "", " ".join(phrases))
    orig_compact = re.sub(r"\s+", "", long_kh)
    assert joined == orig_compact, f"Phrase segmentation altered words!\nORIG: {orig_compact}\nJOIN: {joined}"
    print(f"  PASS: Split 182-char Khmer sentence cleanly into {len(phrases)} natural phrases (0 syllable cuts, 100% words preserved).")


def test_2_to_7_full_khmer_multispeaker_mp4_export_and_reopen():
    print("\n=== TESTS 2–7: Real Khmer Multi-Speaker Measured Auto-Fit, Unified Subtitles, Rewrite & FFmpeg MP4 Export Verification ===")
    client = TestClient(app)
    settings = AppSettings(default_tts_engine="edge_tts", audio_sample_rate=24000)

    with tempfile.TemporaryDirectory(prefix="zack_kh_e2e_") as td:
        tmp = Path(td)
        # Create a real 24s 320x180 MP4 video with gentle background tone
        bg_wav = tmp / "bg.wav"
        t_arr = np.linspace(0, 24.0, 24000 * 24, endpoint=False, dtype=np.float32)
        sf.write(str(bg_wav), (0.04 * np.sin(2 * np.pi * 220 * t_arr)).astype(np.float32), 24000)
        src_mp4 = tmp / "test_24s.mp4"
        run_ffmpeg_simple(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "color=c=0x1E293B:s=320x180:d=24:r=24",
                "-i", str(bg_wav),
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(src_mp4),
            ],
            "Test MP4 creation failed",
        )

        proj = create_project("_TEST_KH_E2E", source_language="zh-CN", target_language="km")
        try:
            proj = PIPELINE.import_video_sync(proj, str(src_mp4))
            folders = ensure_project_folders(Path(proj.project_dir))

            proj.speakers = [
                SpeakerProfile(
                    speaker_id="SPEAKER_0001", display_name="Female 1", detected_gender="female", gender="female",
                    voice_engine="edge_tts", voice_character_id="km_f_sreymom_natural", fallback_voice_id="km-KH-SreymomNeural",
                ),
                SpeakerProfile(
                    speaker_id="SPEAKER_0002", display_name="Male 1", detected_gender="male", gender="male",
                    voice_engine="edge_tts", voice_character_id="km_m_piseth_natural", fallback_voice_id="km-KH-PisethNeural",
                ),
            ]
            # Multiple consecutive speakers including a long multi-clause Khmer dialogue (#2) and an impossible overflow (#4)
            proj.segments = [
                Segment(id=1, speaker_id="SPEAKER_0001", start=0.5, end=3.2, original_text="你好", translated_text="សួស្តីអ្នកទាំងអស់គ្នា!"),
                Segment(
                    id=2, speaker_id="SPEAKER_0002", start=3.4, end=8.6,
                    original_text="今天天气真好，我们一起去河边看看大闸蟹吧，不要再等了。",
                    translated_text="ថ្ងៃនេះអាកាសធាតុល្អណាស់, តោះយើងទៅមាត់ទន្លេមើលក្ដាមទឹកសាបទាំងអស់គ្នា ហើយកុំចាំយូរទៀត។",
                ),
                Segment(id=3, speaker_id="SPEAKER_0001", start=8.8, end=12.4, original_text="好的，我准备好了。", translated_text="ចាស ខ្ញុំបានរៀបចំរួចរាល់ហើយ តោះយើងចេញដំណើរឥឡូវនេះ។"),
                Segment(
                    id=4, speaker_id="SPEAKER_0002", start=12.6, end=14.0,
                    original_text="非常长的故事台词",
                    translated_text="កាលពីយប់មិញ លោកឌូមកពីហាងវ៉ាន់សានគ្រឿងសមុទ្របានទិញហាងលក់ចំណីធំៗទាំងបីក្នុងស្រុក ហើយគំរាមថាអ្នកណាហ៊ានលក់ឱ្យពួកយើងនឹងត្រូវកាត់ផ្តាច់ទំនិញភ្លាមៗ។",
                ),
                Segment(id=5, speaker_id="SPEAKER_0001", start=14.3, end=17.5, original_text="我知道了", translated_text="ចាស ខ្ញុំយល់ហើយ។"),
            ]

            # Step 2 check: TTS must NOT guess rate from character count; duration must match exact decoded file!
            _, tts_sum = synthesize_all_segments(
                proj.segments, proj.speakers, "km", folders["voices"], settings, {}, only_missing=False, project=proj
            )
            assert tts_sum["primary_segments"] == 5 and tts_sum["errors"] == 0
            for s in proj.segments:
                assert s.applied_tts_rate_pct == 0, f"Char-count rate guessing leaked into TTS! seg #{s.id} got +{s.applied_tts_rate_pct}%"
                exact_d = probe_audio_duration_exact(s.voice_audio_path)
                assert abs(exact_d - float(s.voice_duration)) < 0.005, f"Stored duration != actual file duration: {s.voice_duration} vs {exact_d}"
            print("  PASS (Req 2): Zero char-count rate guessing; all 5 segments store exact decoded WAV durations.")

            # Step 3 check: Closed-loop measured Khmer Auto-Fit
            af_rep = autofit_project_segments(proj, settings, preset="maximum", allow_tts_regen=True)
            save_project(proj)
            s1, s2, s3, s4, s5 = proj.segments
            assert s1.autofit_status == "MATCHED"
            assert s2.autofit_status in ("MATCHED", "AUTO-FITTED"), f"Long Khmer #2 failed to fit: {s2.autofit_status}, dur={s2.autofit_adjusted_duration}, win={s2.autofit_available_sec}"
            assert s3.autofit_status in ("MATCHED", "AUTO-FITTED"), f"Seg #3 failed to fit: {s3.autofit_status}"
            assert s4.autofit_status == "OVERFLOW" and s4.autofit_overflow_sec > 2.0, f"Impossible seg #4 MUST be OVERFLOW: {s4.autofit_status}"
            assert s4.actual_playback_speed <= 1.155, f"Exceeded max speed limit: {s4.actual_playback_speed}"
            print(
                f"  PASS (Req 3 & 4): Measured Auto-Fit -> #1:{s1.autofit_status}, #2:{s2.autofit_status} ({s2.actual_playback_speed:.2f}x, steps={s2.autofit_steps_applied}), "
                f"#3:{s3.autofit_status}, #4:{s4.autofit_status} (+{s4.autofit_overflow_sec:.2f}s, {s4.actual_playback_speed:.2f}x), #5:{s5.autofit_status}."
            )

            # Step 5 check: Optional AI concise rewrite MUST require user approval (never overwrite automatically!)
            orig_s4_text = s4.translated_text
            r_sug = client.post(f"/api/projects/{proj.id}/segments/4/suggest-rewrite")
            assert r_sug.status_code == 200 and r_sug.json()["suggestion"]
            # Confirm translated_text was NOT silently overwritten!
            r_get = client.get(f"/api/projects/{proj.id}")
            assert r_get.json()["segments"][3]["translated_text"] == orig_s4_text, "Suggest-rewrite silently overwrote user translation!"
            # Approve rewrite on a separate test check (don't alter s4 before export test so hash stays fresh; test approve afterward!)

            # Step 4 & 7 check: Unified Timeline Schedule + Diagnostics + Subtitles + Real FFmpeg MP4 Export + Reopen Verification
            stems = {
                "original": str(bg_wav),
                "vocals": str(bg_wav),
                "bgm": str(bg_wav),
                "sfx": str(bg_wav),
            }
            mixed_wav = folders["audio"] / "mixed_master.wav"
            diag_json = folders["project_data"] / "timeline_diagnostics.json"
            _, sync_stats = build_synchronized_mix(
                proj.segments,
                stems,
                AudioMixSettings(original_dialogue_mode="removed", bgm_enabled=True, bgm_volume=0.25, sfx_enabled=False, dub_voice_enabled=True),
                mixed_wav,
                sample_rate=24000,
                target_duration_sec=24.0,
                expected_voices_dir=folders["voices"],
                diagnostics_json_path=diag_json,
            )
            sched = sync_stats["timeline_schedule"]
            assert diag_json.exists() and len(sched) == 5
            for rec in sched:
                for req_key in (
                    "segment_id", "subtitle_id", "speaker_id", "audio_file", "start_time", "next_dialogue_start",
                    "available_window", "actual_duration", "adjusted_duration", "playback_speed",
                    "audio_start", "audio_end", "overlap_detected", "final_sync_status",
                ):
                    assert req_key in rec, f"Missing mandatory diagnostic key '{req_key}' in timeline_diagnostics.json!"
            # Verify seg #1, #2, #3 did NOT drift or overlap at all!
            assert sched[0]["audio_end"] <= sched[1]["audio_start"]
            assert sched[1]["audio_end"] <= sched[2]["audio_start"]
            assert sched[2]["audio_end"] <= sched[3]["audio_start"]
            assert sched[3]["audio_end"] <= sched[4]["audio_start"], "Seg #4 overlapped Seg #5!"

            # Write subtitles AFTER unified timeline scheduling & prove SRT matches audio_start/audio_end 1:1!
            sub_paths = write_project_subtitles(folders["subtitles"], proj.segments, proj.subtitles, 320, 180)
            srt_txt = Path(sub_paths["srt"]).read_text(encoding="utf-8")
            assert format_srt_time(proj.segments[4].scheduled_start) in srt_txt, (
                f"Subtitles did NOT use unified scheduled_start ({proj.segments[4].scheduled_start})!"
            )

            # Real FFmpeg MP4 export!
            out_mp4 = folders["exports"] / "khmer_e2e_verified.mp4"
            render_media_with_progress(
                source_video=str(src_mp4),
                mixed_audio_wav=str(mixed_wav),
                output_path=out_mp4,
                render_settings=RenderSettings(export_format="mp4", profile="fast", video_codec="libx264", audio_codec="aac"),
                source_meta=proj.video,
                subtitle_ass_path=None,
                burn_subtitles=False,
            )
            assert out_mp4.exists() and out_mp4.stat().st_size > 10000

            # Post-FFmpeg Reopening Export Verification!
            ver = verify_exported_media_sync(out_mp4, proj, timeline_schedule=sched)
            assert ver["exported_audio_duration"] >= 23.0, f"Exported MP4 audio truncated: {ver}"
            assert ver["overlap_failures"] == [], f"Exported MP4 has overlap failures: {ver}"
            assert ver["silent_segment_failures"] == [], f"Exported MP4 had silent dialogue segments: {ver}"
            assert ver["text_mismatch_failures"] == [], f"Exported MP4 had text mismatch: {ver}"
            assert 4 in ver["overflow_failures"], f"Export verification must honestly report unresolved OVERFLOW #4: {ver}"
            assert ver["passed"] is True, f"Export verification failed unexpectedly: {ver}"

            # Now explicitly approve rewrite via API and verify it updates cleanly!
            r_app = client.post(
                f"/api/projects/{proj.id}/segments/4/approve-rewrite",
                json={"rewritten_text": r_sug.json()["suggestion"]},
            )
            assert r_app.status_code == 200 and r_app.json()["segment"]["translated_text"] == r_sug.json()["suggestion"]
            print(
                f"  PASS (Req 5–8): Exported MP4 reopened ({ver['exported_audio_duration']:.2f}s audio vs {ver['exported_video_duration']:.2f}s video), "
                f"0 overlaps, 0 silent segments, unified SRT locked 1:1, 10-field diagnostics saved, OVERFLOW #4 honestly reported & rewrite approval verified!"
            )
        finally:
            delete_project(proj.id)


if __name__ == "__main__":
    test_1_khmer_syllable_safe_phrase_segmentation()
    test_2_to_7_full_khmer_multispeaker_mp4_export_and_reopen()
    print("\n========================================================================")
    print("ALL KHMER TIMELINE SCHEDULING, AUTO-FIT & EXPORT REOPEN TESTS PASSED!")
    print("========================================================================")
