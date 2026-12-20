"""
Real Khmer TTS End-to-End Verification Suite for:
  Auto-Fit Long Khmer Speech to Video Timing (Sections 1-8)

Tests with REAL Khmer Neural TTS (km-KH-SreymomNeural + km-KH-PisethNeural),
REAL librubberband formant-preserving stretching, REAL 4-track synchronized mixing,
REAL Pre-Export Validation (Audio QC), and LIVE FastAPI endpoints.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio.audio_qc import build_audio_qc_report
from studio.autofit_engine import (
    analyze_project_autofit_status,
    autofit_project_segments,
    compute_segment_timing_windows,
    optimize_khmer_phrase_pauses,
    reset_project_autofit,
)
from studio.models import AppSettings, AudioMixSettings, Segment, SpeakerProfile
from studio.project_manager import create_project, delete_project, save_project
from studio.server import app
from studio.sync_engine import build_synchronized_mix
from studio.voice_engine import synthesize_all_segments


def test_1_exact_dialogue_timing_windows():
    print("\n=== TEST 1: Automatic Duration & Timing Window Calculation ===")
    segs = [
        Segment(id=1, speaker_id="SPEAKER_0001", start=1.0, end=3.0, original_text="a"),
        Segment(id=2, speaker_id="SPEAKER_0002", start=3.1, end=5.1, original_text="b"),
        Segment(id=3, speaker_id="SPEAKER_0001", start=7.5, end=9.5, original_text="c"),
    ]
    # Video is 120s long — final segment MUST NEVER assume 110s is available!
    wins = compute_segment_timing_windows(segs, video_duration=120.0, safety_margin_ms=80, allow_gap_extension=True)
    # Seg 1: next_start=3.1, cur_start=1.0, gap=0.10 -> usable gap = 0.02s -> avail = 2.02s
    assert abs(wins[1]["available_duration"] - 2.02) < 0.05, f"Wrong seg1 window: {wins[1]}"
    # Seg 2: next_start=7.5, cur_end=5.1 (2.4s silence gap!) -> capped safe extension <= +2.2s
    assert 4.0 <= wins[2]["available_duration"] <= 4.3, f"Wrong seg2 gap-extended window: {wins[2]}"
    # Seg 3 (final): MUST NOT be 112.5s! Capped at orig_dur + 1.5s = 3.5s
    assert wins[3]["available_duration"] <= 3.6, f"Final segment assumed full video duration: {wins[3]}"
    print(f"  PASS: Exact windows computed (seg1={wins[1]['available_duration']}s, seg2={wins[2]['available_duration']}s, final_seg3={wins[3]['available_duration']}s vs 120s video).")


def test_2_khmer_pause_optimization_preserves_speech():
    print("\n=== TEST 2: Khmer Phrase-Level Internal Pause Optimization ===")
    sr = 24000
    t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False, dtype=np.float32)
    phrase1 = (0.25 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)
    long_pause = np.zeros(int(sr * 0.65), dtype=np.float32)  # 650ms unnatural pause
    phrase2 = (0.25 * np.sin(2 * np.pi * 310 * t)).astype(np.float32)
    y = np.concatenate([phrase1, long_pause, phrase2])
    orig_dur = len(y) / sr  # 2.25s

    y_opt, saved = optimize_khmer_phrase_pauses(y, sr, target_duration_sec=1.80)
    new_dur = len(y_opt) / sr
    assert saved >= 0.35 and new_dur < orig_dur - 0.35, f"Expected pause savings >= 0.35s, got saved={saved}s"
    assert new_dur >= 1.65, f"Over-trimmed active speech! new_dur={new_dur:.2f}s (speech itself is 1.60s)"
    print(f"  PASS: Trimmed unnatural 650ms internal pause safely ({orig_dur:.2f}s -> {new_dur:.2f}s, saved {saved:.2f}s, speech intact).")


def test_3_to_6_real_khmer_autofit_presets_reset_and_export_qc():
    print("\n=== TESTS 3–6: Real Khmer TTS Auto-Fit (Natural/Balanced/Maximum), Overflow, Reset & Export Validation ===")
    client = TestClient(app)
    settings = AppSettings(default_tts_engine="edge_tts", audio_sample_rate=24000)
    proj = create_project("_TEST_AUTOFIT_KM", source_language="zh-CN", target_language="km")

    try:
        proj.video.duration = 26.0
        proj.speakers = [
            SpeakerProfile(
                speaker_id="SPEAKER_0001",
                display_name="Speaker 1 (Female)",
                detected_gender="female",
                gender="female",
                voice_engine="edge_tts",
                voice_character_id="km_f_sreymom_natural",
                fallback_voice_id="km-KH-SreymomNeural",
            ),
            SpeakerProfile(
                speaker_id="SPEAKER_0002",
                display_name="Speaker 2 (Male)",
                detected_gender="male",
                gender="male",
                voice_engine="edge_tts",
                voice_character_id="km_m_piseth_natural",
                fallback_voice_id="km-KH-PisethNeural",
            ),
        ]
        proj.segments = [
            # Seg 1: Short Khmer greeting in generous 3.5s slot -> MATCHED
            Segment(id=1, speaker_id="SPEAKER_0001", start=0.5, end=4.0, original_text="你好", translated_text="សួស្តី!"),
            # Seg 2: Long Khmer line with comma pause (~5.1s raw audio into 3.95s window) -> AUTO-FITTED <= 1.15x!
            Segment(
                id=2,
                speaker_id="SPEAKER_0002",
                start=4.1,
                end=8.05,
                original_text="今天天气真好，我们一起去河边看看大闸蟹吧。",
                translated_text="ថ្ងៃនេះអាកាសធាតុល្អណាស់, តោះយើងទៅមាត់ទន្លេមើលក្ដាមទឹកសាបទាំងអស់គ្នា។",
            ),
            # Seg 3: Long Khmer sentence with a 1.8s safe silent gap before Seg 4 -> borrows safe gap -> AUTO-FITTED!
            Segment(
                id=3,
                speaker_id="SPEAKER_0001",
                start=8.15,
                end=10.8,
                original_text="我们辛苦了一整年，绝对不能让他们压价。",
                translated_text="យើងបានខិតខំប្រឹងប្រែងពេញមួយឆ្នាំហើយ យើងមិនអាចឱ្យពួកគេបន្ទាបតម្លៃបានឡើយ។",
            ),
            # Seg 4: Impossibly long Khmer paragraph crammed into a 1.4s slot right before Seg 5 -> OVERFLOW (never truncated/robotic!)
            Segment(
                id=4,
                speaker_id="SPEAKER_0002",
                start=12.7,
                end=14.1,
                original_text="非常长的台词",
                translated_text="កាលពីយប់មិញ លោកឌូមកពីហាងវ៉ាន់សានគ្រឿងសមុទ្របានទិញហាងលក់ចំណីធំៗទាំងបីក្នុងស្រុក ហើយគំរាមថាអ្នកណាហ៊ានលក់ឱ្យពួកយើងនឹងត្រូវកាត់ផ្តាច់ទំនិញភ្លាមៗ។",
            ),
            # Seg 5: Next speaker starts immediately at 14.2s
            Segment(id=5, speaker_id="SPEAKER_0001", start=14.2, end=16.8, original_text="我知道了", translated_text="ចាស ខ្ញុំយល់ហើយ។"),
        ]

        voices_dir = Path(proj.project_dir) / "voices"
        _, tts_sum = synthesize_all_segments(
            proj.segments, proj.speakers, "km", voices_dir, settings, {}, only_missing=False, project=proj
        )
        assert tts_sum["primary_segments"] == 5 and tts_sum["errors"] == 0, f"Khmer TTS failed: {tts_sum}"
        save_project(proj)

        # Verify Natural preset (<= 1.05x) strictly caps speed at 1.05x
        rep_nat = autofit_project_segments(proj, settings, preset="natural", allow_tts_regen=True)
        for s in proj.segments:
            assert s.autofit_applied_speed <= 1.051, f"Natural preset exceeded 1.05x: seg #{s.id} got {s.autofit_applied_speed}x"

        # Verify Balanced preset (<= 1.10x) strictly caps speed at 1.10x
        rep_bal = autofit_project_segments(proj, settings, preset="balanced", allow_tts_regen=True)
        for s in proj.segments:
            assert s.autofit_applied_speed <= 1.101, f"Balanced preset exceeded 1.10x: seg #{s.id} got {s.autofit_applied_speed}x"

        # Verify Maximum preset (<= 1.15x default)
        rep_max = autofit_project_segments(proj, settings, preset="maximum", allow_tts_regen=True)
        save_project(proj)
        for s in proj.segments:
            assert s.autofit_applied_speed <= 1.151, f"Maximum preset exceeded 1.15x: seg #{s.id} got {s.autofit_applied_speed}x"

        s1, s2, s3, s4, s5 = proj.segments
        print(
            "  Segment results (Maximum <=1.15x):\n"
            + "\n".join(
                f"    #{s.id}: orig={s.end-s.start:.2f}s win={s.autofit_available_sec:.2f}s raw={s.voice_duration:.2f}s "
                f"adj={s.autofit_adjusted_duration:.2f}s spd={s.autofit_applied_speed:.2f}x status={s.autofit_status} "
                f"ov={s.autofit_overflow_sec:.2f}s steps={s.autofit_steps_applied}"
                for s in proj.segments
            )
        )
        assert s1.autofit_status == "MATCHED", f"Seg 1 should be MATCHED, got {s1.autofit_status}"
        assert s2.autofit_status in ("MATCHED", "AUTO-FITTED"), f"Seg 2 should fit naturally, got {s2.autofit_status}"
        assert s3.autofit_status in ("MATCHED", "AUTO-FITTED"), f"Seg 3 should borrow safe gap & fit, got {s3.autofit_status}"
        assert s4.autofit_status == "OVERFLOW" and s4.autofit_overflow_sec > 1.0, (
            f"Seg 4 impossibly long line MUST be flagged OVERFLOW (never truncated!): {s4.autofit_status}, ov={s4.autofit_overflow_sec}"
        )
        assert s5.autofit_status == "MATCHED"

        # Verify audio quality on adjusted clips: zero clipping (< 0.98) and original WAV still preserved!
        for s in proj.segments:
            assert s.voice_audio_path and os.path.exists(s.voice_audio_path), "Original raw TTS WAV must be preserved!"
            if s.autofit_audio_path:
                y_af, _ = sf.read(s.autofit_audio_path, dtype="float32")
                assert float(np.max(np.abs(y_af))) <= 0.98, f"Clipping in adjusted WAV for seg #{s.id}"

        # Live FastAPI endpoints: status + preview adjusted WAV
        r_st = client.get(f"/api/projects/{proj.id}/autofit/status")
        assert r_st.status_code == 200 and r_st.json()["counts"]["OVERFLOW"] >= 1
        r_aud = client.get(f"/api/projects/{proj.id}/segments/2/autofit-audio")
        assert r_aud.status_code == 200 and len(r_aud.content) > 1000

        # Synchronized mix uses auto-fitted WAVs without double-stretching or clipping
        with tempfile.TemporaryDirectory(prefix="zack_af_mix_") as td:
            silent = Path(td) / "silent.wav"
            sf.write(str(silent), np.zeros(24000 * 26, dtype=np.float32), 24000)
            stems = {"original": str(silent), "vocals": str(silent), "bgm": str(silent), "sfx": str(silent)}
            mix_wav = Path(td) / "mixed.wav"
            _, m_stats = build_synchronized_mix(
                proj.segments, stems, proj.audio_mix, mix_wav, sample_rate=24000, target_duration_sec=26.0,
                expected_voices_dir=voices_dir,
            )
            assert m_stats["placed_segments"] == 5 and m_stats["clipping_detected"] is False

            # Export Validation (Audio QC): must catch unresolved OVERFLOW + voice_text_mismatch after text edit!
            qc1 = build_audio_qc_report(proj, stems=stems, mixed_wav_path=mix_wav, expected_sample_rate=24000)
            codes1 = {it["code"] for it in qc1["issues"]}
            assert "unresolved_autofit_overflow" in codes1, f"QC missed unresolved overflow: {codes1}"
            assert qc1["autofit_summary"]["unresolved_overflows"] >= 1

            # Simulate user editing Seg 5 translated text without regenerating voice -> Export Validation must catch it!
            proj.segments[4].translated_text = "ចាស ខ្ញុំបានកែប្រែអត្ថបទថ្មីហើយ!"
            proj.segments[4].user_edited_trans = True
            qc2 = build_audio_qc_report(proj, stems=stems, mixed_wav_path=mix_wav, expected_sample_rate=24000)
            codes2 = {it["code"] for it in qc2["issues"]}
            assert "voice_text_mismatch" in codes2, f"Export Validation missed edited text mismatch: {codes2}"

        # Reset Original Speed via FastAPI endpoint
        r_rst = client.post(f"/api/projects/{proj.id}/autofit/reset", json={"segment_ids": None})
        assert r_rst.status_code == 200 and r_rst.json()["report"]["reset_count"] == 5
        for s_dict in r_rst.json()["project"]["segments"]:
            assert s_dict["autofit_applied_speed"] == 1.0 and s_dict["autofit_audio_path"] is None

        print("  PASS: All presets (1.05x/1.10x/1.15x), gap extension, overflow flagging, live APIs, Export QC & Reset passed!")
    finally:
        delete_project(proj.id)


if __name__ == "__main__":
    test_1_exact_dialogue_timing_windows()
    test_2_khmer_pause_optimization_preserves_speech()
    test_3_to_6_real_khmer_autofit_presets_reset_and_export_qc()
    print("\n=================================================================")
    print("ALL KHMER AUTO-FIT SPEECH DURATION & EXPORT VALIDATION TESTS PASSED!")
    print("=================================================================")
