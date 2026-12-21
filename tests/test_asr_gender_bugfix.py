"""
Real Audio Ground-Truth Test Suite for:
  BUG 1: ASR Missing Speech (real 1221_742eaa dropped window + quiet + fast + multi-speaker)
  BUG 2: Male Voice Detected as Female (cached 10-voice bank + English M/F + 1221_742eaa + short-word guard + manual overrides)
  BUG 3: Pre-Translation Transcription & Speaker Verification Stage (all 9 per-segment fields)
  BUG 4: 10-Metric Real Audio Validation Debugging Report + API + Real Exported MP4 Verification

ZERO simulated ASR or mocked speaker classification — runs real Faster-Whisper,
real acoustic/formant/F0 analysis, real Edge-TTS synthesis, and real FFmpeg MP4 rendering.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from studio.assignment_manager import resolve_and_validate_segment, sync_speaker_character_fields
from studio.media_engine import probe_video, render_media_with_progress
from studio.models import AppSettings, Project, Segment, SpeakerProfile
from studio.project_manager import create_project, delete_project, ensure_project_folders, load_project, save_project
from studio.server import app
from studio.speaker_engine import (
    _extract_segment_acoustic_features,
    assign_distinct_speaker_voices,
    classify_gender_from_acoustics,
    diarize_and_match_speakers,
)
from studio.subtitle_engine import write_project_subtitles
from studio.sync_engine import build_synchronized_mix
from studio.transcription_engine import build_audio_validation_report, transcribe_audio
from studio.voice_engine import synthesize_all_segments


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _word_recall(gt_text: str, hyp_text: str) -> float:
    gt_w = _tokenize_words(gt_text)
    hyp_w = _tokenize_words(hyp_text)
    if not gt_w:
        return 1.0
    # Bag-of-words recall (capped by count)
    from collections import Counter

    c_gt = Counter(gt_w)
    c_hyp = Counter(hyp_w)
    hits = sum(min(cnt, c_hyp[w]) for w, cnt in c_gt.items())
    return hits / float(len(gt_w))


async def _synth_edge_wav(text: str, voice: str, out_wav: Path, rate: str = "+0%") -> tuple[np.ndarray, int]:
    import edge_tts

    mp3_path = out_wav.with_suffix(".mp3")
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await comm.save(str(mp3_path))
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)],
        check=True,
        capture_output=True,
    )
    mp3_path.unlink(missing_ok=True)
    y, sr = sf.read(str(out_wav), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    return y, sr


def test_1_real_user_video_1221_dropped_window():
    print("\n=== TEST 1: Real User Audio 1221_742eaa Dropped Window [300s-470s] ===")
    src_wav = ROOT / "studio_data" / "projects" / "1221_742eaa" / "audio" / "original_16k.wav"
    if not src_wav.exists():
        print("SKIP: studio_data/projects/1221_742eaa/audio/original_16k.wav not present on this machine.")
        return

    with tempfile.TemporaryDirectory(prefix="qa_1221_") as td:
        slice_wav = Path(td) / "slice_300_470.wav"
        y, sr = sf.read(str(src_wav), start=int(300 * 16000), frames=int(170 * 16000), dtype="float32")
        sf.write(str(slice_wav), y, sr)

        settings = AppSettings(whisper_model="large-v3-turbo", processing_profile="balanced")
        # Pass the exact numeric title "1221" that previously poisoned chunks 1-82!
        segs, detected_lang, dev = transcribe_audio(
            slice_wav,
            source_language="auto",
            model_id="large-v3-turbo",
            settings=settings,
            mode="balanced",
            story_context="1221",
        )
        assert len(segs) >= 35, f"Expected >=35 segments across 170s active Chinese narration, got {len(segs)}"

        # Check maximum inter-segment gap (was 50-55s before!)
        ordered = sorted(segs, key=lambda s: s.start)
        max_gap = 0.0
        prev_e = 0.0
        for s in ordered:
            max_gap = max(max_gap, s.start - prev_e)
            prev_e = max(prev_e, s.end)
        max_gap = max(max_gap, 170.0 - prev_e)
        print(f"  -> Recovered {len(segs)} segments (lang={detected_lang}, dev={dev}), max_gap={max_gap:.2f}s (was 54s!)")
        assert max_gap < 20.0, f"Still has huge speech gap: {max_gap:.2f}s!"

        # Diarize & verify ZERO false female detection on this dramatic male narrator!
        segs, speakers = diarize_and_match_speakers(
            vocals_wav_path=slice_wav,
            segments=segs,
            voices_dir=Path(td) / "voices",
            target_language="km",
            preferred_engine="edge_tts",
        )
        for spk in speakers:
            vc = spk.voice_characteristics or {}
            print(
                f"  -> {spk.speaker_id}: gender={spk.gender} (conf={spk.gender_confidence:.2f}, "
                f"f0={spk.avg_pitch_hz}Hz, p25={vc.get('f0_p25_hz')}Hz, F3={vc.get('lpc_f3_hz')}Hz, lh={vc.get('low_hi_f0_ratio')})"
            )
            assert spk.gender != "female", f"REGRESSION: Male narrator {spk.speaker_id} was misclassified as FEMALE!"

        # Build 10-metric audio validation report
        dummy_proj = Project(
            id="qa_1221_slice",
            name="1221_slice",
            project_dir=td,
            detected_language=detected_lang,
            segments=segs,
            speakers=speakers,
        )
        rep = build_audio_validation_report(dummy_proj, slice_wav)
        print(
            f"  -> Audio Validation: dur={rep['original_audio_duration_sec']}s, vad_speech={rep['vad_speech_duration_sec']}s, "
            f"coverage={rep['speech_coverage_pct']}%, gaps={rep['suspicious_speech_gaps_count']}, "
            f"low_conf={rep['low_confidence_segments_count']}, unknown_spk={rep['unknown_speakers_count']}"
        )
        assert rep["speech_coverage_pct"] >= 70.0, f"Speech coverage too low: {rep['speech_coverage_pct']}%"
        assert rep["original_audio_duration_sec"] >= 169.0
        assert rep["audio_sample_rate_hz"] == 16000


def test_2_cached_10_voice_bank_and_short_word_guard():
    print("\n=== TEST 2: Real 10-Voice Khmer Bank (5 Female + 5 Male) + Short-Word Guard ===")
    prev_dir = ROOT / "studio_data" / "voice_library" / "previews"
    if not prev_dir.exists():
        print("SKIP: voice_library/previews not found.")
        return

    tested = 0
    for f in sorted(prev_dir.glob("km_*_edge_tts.wav")):
        expected = "female" if f.name.startswith("km_f_") else "male" if f.name.startswith("km_m_") else None
        if not expected:
            continue
        y, sr = sf.read(str(f), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        _, prof = _extract_segment_acoustic_features(y, sr)
        g, conf, lvl, med_f0 = classify_gender_from_acoustics(
            [prof["f0_med"]],
            [prof["centroid"]],
            total_duration=len(y) / float(sr),
            vtl_ratios=[prof["vtl_ratio"]],
            lpc_f3_values=[prof["lpc_f3"]],
            f0_p25_values=[prof["f0_p25"]],
            low_hi_f0_values=[prof["low_hi_f0"]],
        )
        print(
            f"  -> {f.name:38s} expected={expected:6s} got={g:9s} ({lvl} {conf:.2f}) "
            f"f0={med_f0:5.1f}Hz F3={prof['lpc_f3']:6.1f}Hz lh={prof['low_hi_f0']:.3f}"
        )
        assert g == expected, f"Misclassified {f.name}: expected {expected}, got {g}!"
        tested += 1

    assert tested == 10, f"Expected all 10 standard Khmer voices tested (5F + 5M), got {tested}"

    # Short single-word guard (< 0.85s must return 'uncertain', never guess!)
    g_short, conf_short, lvl_short, _ = classify_gender_from_acoustics(
        [210.0],
        [1200.0],
        total_duration=0.45,
        vtl_ratios=[1.0],
        lpc_f3_values=[2800.0],
        f0_p25_values=[195.0],
        low_hi_f0_values=[0.05],
    )
    print(f"  -> Short single-word (0.45s) guard: gender={g_short}, conf={conf_short}, level={lvl_short}")
    assert g_short == "uncertain", f"Short single-word must be classified as 'uncertain', got {g_short}"


def test_3_ground_truth_asr_quiet_fast_multispeaker_and_export():
    print("\n=== TEST 3: Ground-Truth Real Audio (Male, Female, Quiet -24dB, Fast +35%, Multi-Speaker + Export) ===")
    with tempfile.TemporaryDirectory(prefix="qa_gt_") as td:
        td_path = Path(td)
        gt_lines = [
            ("male", "en-US-AndrewNeural", "+0%", 1.0, "Good evening everyone, we must check the northern bridge before the heavy storm arrives tonight."),
            ("female", "en-US-JennyNeural", "+0%", 1.0, "I already inspected the main gate and secured every supply crate inside the warehouse."),
            ("male", "en-US-AndrewNeural", "+0%", 0.063, "Please speak quietly now because the guards are walking right past the eastern hallway."),  # -24 dB quiet!
            ("female", "en-US-JennyNeural", "+35%", 1.0, "Hurry up and grab the radio transmitter before the backup generator runs completely out of power!"),  # Fast +35%!
        ]

        clips: list[np.ndarray] = []
        sil = np.zeros(int(0.85 * 16000), dtype=np.float32)
        clips.append(np.zeros(int(0.5 * 16000), dtype=np.float32))
        gt_spans: list[tuple[float, float, str, str]] = []
        cursor = 0.5

        for idx, (exp_g, voice_id, rate, gain, text) in enumerate(gt_lines):
            w_path = td_path / f"line_{idx}.wav"
            y, sr = asyncio.run(_synth_edge_wav(text, voice_id, w_path, rate=rate))
            assert sr == 16000
            y_scaled = (y * gain).astype(np.float32)
            dur = len(y_scaled) / float(sr)
            gt_spans.append((cursor, cursor + dur, exp_g, text))
            clips.append(y_scaled)
            clips.append(sil)
            cursor += dur + 0.85

        full_wav = td_path / "multispeaker_gt.wav"
        full_y = np.concatenate(clips)
        sf.write(str(full_wav), full_y, 16000)
        total_dur = len(full_y) / 16000.0

        # Also create a real matching MP4 video for full end-to-end export verification!
        src_mp4 = td_path / "source_gt.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", f"color=c=0x1e293b:s=640x360:d={total_dur:.2f}:r=24",
                "-i", str(full_wav),
                "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest",
                str(src_mp4),
            ],
            check=True,
            capture_output=True,
        )

        settings = AppSettings(whisper_model="large-v3-turbo", processing_profile="balanced")
        segs, det_lang, dev = transcribe_audio(
            full_wav,
            source_language="en",
            model_id="large-v3-turbo",
            settings=settings,
            mode="balanced",
        )
        full_hyp = " ".join(s.original_text for s in segs)
        full_gt = " ".join(x[3] for x in gt_spans)
        overall_recall = _word_recall(full_gt, full_hyp)
        print(f"  -> Transcribed {len(segs)} segs (lang={det_lang}, dev={dev}) | Overall Ground-Truth Word Recall = {overall_recall*100:.1f}%")

        # Check individual scenario recalls (normal male, normal female, quiet -24dB, fast +35%)
        scenario_names = ["Normal Male", "Normal Female", "Quiet (-24dB)", "Fast (+35%)"]
        for (st, en, exp_g, gt_txt), label in zip(gt_spans, scenario_names):
            near_txt = " ".join(s.original_text for s in segs if s.end >= st - 0.5 and s.start <= en + 0.5)
            rec = _word_recall(gt_txt, near_txt)
            print(f"     [{label:14s}] Recall={rec*100:5.1f}% | Hyp: {near_txt[:85]}")
            assert rec >= 0.70, f"Ground-truth recall too low on {label}: {rec*100:.1f}% (hyp='{near_txt}')"

        assert overall_recall >= 0.85, f"Overall word recall too low: {overall_recall*100:.1f}%"

        # Diarize & verify Male vs Female accuracy!
        segs, speakers = diarize_and_match_speakers(
            vocals_wav_path=full_wav,
            segments=segs,
            voices_dir=td_path / "voices",
            target_language="en",
            preferred_engine="edge_tts",
            num_speakers=2,
        )
        spk_by_id = {s.speaker_id: s for s in speakers}
        genders_found = {s.gender for s in speakers}
        for spk in speakers:
            vc = spk.voice_characteristics or {}
            print(
                f"  -> Diarized {spk.speaker_id}: gender={spk.gender} (conf={spk.gender_confidence:.2f}, "
                f"f0={spk.avg_pitch_hz}Hz, F3={vc.get('lpc_f3_hz')}Hz, lh={vc.get('low_hi_f0_ratio')})"
            )
        assert "male" in genders_found and "female" in genders_found, f"Expected both male and female speakers, got {genders_found}"

        # Verify each ground-truth span got matched to the right speaker gender (0 male-as-female, 0 female-as-male!)
        for st, en, exp_g, _ in gt_spans:
            mid = (st + en) / 2.0
            seg_mid = min(segs, key=lambda s: abs(((s.start + s.end) / 2.0) - mid))
            got_g = spk_by_id[seg_mid.speaker_id].gender
            assert got_g == exp_g, f"Span [{st:.1f}-{en:.1f}s] expected {exp_g}, got {got_g} ({seg_mid.speaker_id})!"

        # --- TEST 4: Manual Overrides (Male/Female/Neutral/Unknown), Pre-Translation Verification, API & Real MP4 Export ---
        print("\n=== TEST 4: Pre-Translation Verification, Manual Overrides, 10-Metric API & Real MP4 Export ===")
        proj = create_project(name="QA_ASR_Gender_Export", target_language="km", source_language="en")
        try:
            folders = ensure_project_folders(Path(proj.project_dir))
            shutil.copy2(full_wav, folders["audio"] / "original_16k.wav")
            shutil.copy2(full_wav, folders["audio"] / "original_24k.wav")
            proj.video = probe_video(str(src_mp4))
            proj.detected_language = "en"
            proj.segments = segs
            proj.speakers = speakers
            assign_distinct_speaker_voices(proj.speakers, "km", "edge_tts", force_reassign=True)

            # Run Pre-Translation Verification & Real Audio Validation Report
            rep = build_audio_validation_report(proj, str(folders["audio"] / "original_16k.wav"))
            save_project(proj)

            # Verify ALL 10 required BUG 4 keys
            required_10 = [
                "original_audio_duration_sec",
                "audio_sample_rate_hz",
                "vad_speech_duration_sec",
                "total_detected_speech_segments",
                "total_asr_segments",
                "suspicious_speech_gaps_count",
                "low_confidence_segments_count",
                "speaker_classification_results",
                "unknown_speakers_count",
                "processing_errors",
            ]
            for k in required_10:
                assert k in rep, f"Missing BUG 4 metric key: {k}"

            # Verify ALL 9 required BUG 3 per-segment fields
            assert len(rep["segment_verifications"]) == len(proj.segments)
            for rec in rep["segment_verifications"]:
                for fk in (
                    "segment_id", "start_time", "end_time", "original_transcript",
                    "asr_confidence", "speaker_id", "voice_classification",
                    "classification_confidence", "verification_status",
                ):
                    assert fk in rec, f"Missing BUG 3 verification field: {fk}"
            print(f"  -> Pre-Translation Verification OK: {len(rep['segment_verifications'])} segments, all 10 report metrics verified.")

            # Verify FastAPI endpoint GET /api/projects/{id}/audio-validation-report
            client = TestClient(app)
            r_api = client.get(f"/api/projects/{proj.id}/audio-validation-report?recompute=true")
            assert r_api.status_code == 200, f"API error: {r_api.text}"
            api_rep = r_api.json()
            assert api_rep["total_asr_segments"] == len(proj.segments)
            assert api_rep["audio_sample_rate_hz"] == 16000
            print(f"  -> API /audio-validation-report HTTP 200 OK (coverage={api_rep['speech_coverage_pct']}%)")

            # Test Manual Override: Unknown/Uncertain MUST block permanent gender-specific Edge-TTS!
            test_spk = proj.speakers[0]
            orig_gender = test_spk.gender
            test_seg = next(s for s in proj.segments if s.speaker_id == test_spk.speaker_id)

            test_spk.gender = "uncertain"
            test_spk.voice_engine = "edge_tts"
            res_unk = resolve_and_validate_segment(proj, test_seg, settings)
            assert not res_unk.valid and res_unk.validation_status == "unassigned", f"Uncertain speaker should be blocked, got {res_unk}"
            print("  -> Guard OK: Uncertain/Unknown speaker blocked from permanent gender-specific TTS.")

            # Test Manual Override: Neutral MUST be accepted cleanly via PUT /speakers and resolve valid=True!
            spks_payload = [s.model_dump() for s in proj.speakers]
            spks_payload[0]["gender"] = "neutral"
            r_put = client.put(f"/api/projects/{proj.id}/speakers", json={"speakers": spks_payload})
            assert r_put.status_code == 200, f"PUT speakers neutral failed: {r_put.text}"
            proj_reloaded = load_project(proj.id)
            assert proj_reloaded.speakers[0].gender == "neutral"
            assert proj_reloaded.speakers[0].manual_override is True
            res_neu = resolve_and_validate_segment(proj_reloaded, next(s for s in proj_reloaded.segments if s.speaker_id == test_spk.speaker_id), settings)
            assert res_neu.valid, f"Neutral manual override should validate OK, got: {res_neu.error_message}"
            print(f"  -> Manual Neutral Override OK & persisted ({res_neu.selection_reason})")

            # Restore confirmed Male/Female override, apply manual transcript edit, generate dubbed voices & export REAL MP4!
            spks_payload[0]["gender"] = orig_gender
            client.put(f"/api/projects/{proj.id}/speakers", json={"speakers": spks_payload})
            proj = load_project(proj.id)
            assert proj is not None
            proj.segments[0].original_text = "VERIFIED_MANUAL_EDIT_NORTHERN_BRIDGE"
            proj.segments[0].user_edited_orig = True
            for i, s in enumerate(proj.segments):
                s.translated_text = f"សួស្តី នេះជាប្រយោគទី {i + 1} សម្រាប់ការសាកល្បង។"
            proj.subtitles.enabled = True
            proj.subtitles.track_mode = "bilingual"
            save_project(proj)

            # Synthesize real Khmer voices with PRIMARY Standard TTS using the corrected speaker profiles
            proj.segments, stats = synthesize_all_segments(
                proj.segments,
                proj.speakers,
                proj.target_language,
                folders["voices"],
                settings,
                {},
                project=proj,
            )
            voiced_total = int(stats.get("primary_segments", 0)) + int(stats.get("voxcpm2_segments", 0))
            assert voiced_total == len(proj.segments) and stats.get("errors", 0) == 0, f"Expected all segments voiced, got {stats}"
            for seg_v in proj.segments:
                spk_v = next(sp for sp in proj.speakers if sp.speaker_id == seg_v.speaker_id)
                assert seg_v.voice_audio_path and Path(seg_v.voice_audio_path).exists()
                assert spk_v.voice_character_id == seg_v.character_id_used
            save_project(proj)

            # Mix synchronized audio & write subtitles + render REAL MP4
            stems = {"vocals": "", "bgm": "", "sfx": "", "original": str(folders["audio"] / "original_24k.wav")}
            mix_wav = folders["audio"] / "mixed_master.wav"
            build_synchronized_mix(
                proj.segments,
                stems,
                proj.audio_mix,
                mix_wav,
                sample_rate=24000,
                target_duration_sec=proj.video.duration,
            )
            subs = write_project_subtitles(folders["subtitles"], proj.segments, proj.subtitles, 640, 360)
            srt_text = Path(subs["srt"]).read_text(encoding="utf-8")
            assert "VERIFIED_MANUAL_EDIT_NORTHERN_BRIDGE" in srt_text, "Exported SRT missing manually corrected transcript!"

            out_mp4 = folders["exports"] / "qa_verified_export.mp4"
            proj.render.export_format = "mp4"
            proj.render.video_codec = "libx264"
            render_media_with_progress(
                proj.video.source_path,
                str(mix_wav),
                out_mp4,
                proj.render,
                proj.video,
                subtitle_ass_path=None,
                burn_subtitles=False,
                subtitle_srt_path=str(subs["srt"]),
            )
            assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
            exp_meta = probe_video(str(out_mp4))
            assert exp_meta.has_audio and abs(exp_meta.duration - proj.video.duration) <= 1.2
            print(
                f"  -> Real Exported MP4 verified: {out_mp4.name} ({out_mp4.stat().st_size:,} bytes, "
                f"dur={exp_meta.duration:.2f}s vs orig {proj.video.duration:.2f}s, corrected transcript in SRT!)"
            )
        finally:
            delete_project(proj.id)


if __name__ == "__main__":
    test_1_real_user_video_1221_dropped_window()
    test_2_cached_10_voice_bank_and_short_word_guard()
    test_3_ground_truth_asr_quiet_fast_multispeaker_and_export()
    print("\nALL REAL AUDIO GROUND-TRUTH TESTS PASSED!")
