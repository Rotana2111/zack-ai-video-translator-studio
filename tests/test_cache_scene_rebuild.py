"""
13-Scenario Mandatory Regression & Real-Backend Verification Suite:
  Cache Isolation, Two-Pass Transcription, Scene-Aware Character Detection,
  Character Locking, Khmer Transcription/TTS, and Audio Mixing.

Tests all 13 scenarios against the REAL FastAPI backend, Faster-Whisper,
FFmpeg visual scene detector, PyAV frame sampler, Edge-TTS (Primary),
and 4-track synchronized mixer — cleaning up temporary test projects afterward.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio.cache_manager import (
    ProjectCacheStore,
    compute_file_fingerprint,
    make_cache_key,
    revalidate_project_integrity,
)
from studio.media_engine import run_ffmpeg_simple
from studio.models import AppSettings, AudioMixSettings, Segment, SpeakerProfile
from studio.pipeline import PIPELINE
from studio.project_manager import create_project, delete_project, load_project, save_project
from studio.scene_engine import build_scenes_and_characters, merge_character_profiles
from studio.server import app
from studio.speaker_engine import assign_distinct_speaker_voices, diarize_and_match_speakers
from studio.sync_engine import build_synchronized_mix
from studio.transcription_engine import recheck_unclear_segments, transcribe_audio
from studio.translation_engine import translate_segments
from studio.voice_engine import _edge_tts_save, _run_async, synthesize_all_segments

REAL_VIDEO_A = ROOT / "temp_work" / "tmp_a8887717a5_input.mp4"


def _build_real_multiscene_video_b(tmp_dir: Path) -> Path:
    """
    Create a REAL 3-scene MP4 video (different colors per scene so FFmpeg detects 2 sharp visual cuts!)
    with real spoken multi-speaker audio (Female Speaker 1 in Scene 1 & Scene 3, Male Speaker 2 + Female Speaker 1 in Scene 2):
      - Scene 1 (0.0s - 6.0s): Red background, Female Speaker 1 speaking English
      - Scene 2 (6.0s - 13.0s): Blue background, Male Speaker 2 AND Female Speaker 1 speaking (2 chars in 1 scene!)
      - Scene 3 (13.0s - 19.0s): Green background, Female Speaker 1 returning (same speaker across scenes 1 & 3!)
    """
    sr = 24000
    clips = [
        ("c1_f", "en-US-JennyNeural", "Good morning everyone, welcome to the first scene of our new movie.", 0.5),
        ("c2_m", "en-US-AndrewNeural", "Thank you for coming today, let us review the second scene together.", 6.5),
        ("c3_f", "en-US-JennyNeural", "Yes, I agree completely with your plan right here in scene two.", 10.0),
        ("c4_f", "en-US-JennyNeural", "And now we are back in the third scene to finish our story.", 13.6),
    ]
    total_sec = 19.0
    track = np.zeros(int(sr * total_sec), dtype=np.float32)

    for tag, vid, text, t0 in clips:
        mp3 = tmp_dir / f"{tag}.mp3"
        wav = tmp_dir / f"{tag}.wav"
        ok = _run_async(_edge_tts_save(text, vid, 0, 0, mp3))
        assert ok, f"Edge-TTS failed generating fixture clip {tag}"
        run_ffmpeg_simple(["ffmpeg", "-y", "-i", str(mp3), "-ar", str(sr), "-ac", "1", str(wav)], "wav decode")
        y, _ = sf.read(str(wav), dtype="float32")
        s_idx = int(t0 * sr)
        e_idx = min(len(track), s_idx + len(y))
        track[s_idx:e_idx] += y[: e_idx - s_idx]

    audio_wav = tmp_dir / "video_b_audio.wav"
    sf.write(str(audio_wav), np.clip(track, -0.95, 0.95), sr)

    # Render 3 visually distinct color scenes (6s red -> 7s blue -> 6s green) muxed with the real speech
    video_b = tmp_dir / "video_b_multiscene.mp4"
    run_ffmpeg_simple(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=0x141828:s=320x180:d=6:r=24",
            "-f", "lavfi", "-i", "color=c=0xF0EEE4:s=320x180:d=7:r=24",
            "-f", "lavfi", "-i", "color=c=0x1C3320:s=320x180:d=6:r=24",
            "-i", str(audio_wav),
            "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map", "[v]", "-map", "3:a",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(video_b),
        ],
        "Video B creation failed",
    )
    return video_b


def _build_real_khmer_audio(tmp_dir: Path) -> Path:
    """Create a real spoken Khmer WAV using Edge-TTS for Scenario 12 (Khmer transcription + Khmer TTS)."""
    mp3 = tmp_dir / "khmer_src.mp3"
    wav = tmp_dir / "khmer_src.wav"
    ok = _run_async(_edge_tts_save("សួស្តីអ្នកទាំងអស់គ្នា ថ្ងៃនេះអាកាសធាតុល្អណាស់ សូមស្វាគមន៍មកកាន់ស្ទូឌីយោ។", "km-KH-SreymomNeural", 0, 0, mp3))
    assert ok, "Edge-TTS failed generating Khmer test audio"
    run_ffmpeg_simple(["ffmpeg", "-y", "-i", str(mp3), "-ar", "16000", "-ac", "1", str(wav)], "khmer wav decode")
    return wav


def run_all_13_scenarios():
    client = TestClient(app)
    settings = AppSettings(
        whisper_model="small",
        default_tts_engine="edge_tts",
        translation_provider="smart_free",
        audio_sample_rate=24000,
    )
    created_project_ids: list[str] = []

    with tempfile.TemporaryDirectory(prefix="zack_rebuild_suite_") as td:
        tmp = Path(td)
        try:
            # ------------------------------------------------------------------
            # SCENARIO 0: 9-Field CacheKey Isolation Regression Check
            # ------------------------------------------------------------------
            print("\n=== REGRESSION: 9-Field CacheKey Isolation Check ===")
            k_a = make_cache_key(
                project_id="proj_A", video_fingerprint="vidA", audio_fingerprint="audA",
                segment_id=1, source_text="Hello world", target_language="km",
                tts_engine="edge_tts", voice_profile_id="km_f_1", model_version="v4",
            )
            k_b = make_cache_key(
                project_id="proj_B", video_fingerprint="vidA", audio_fingerprint="audA",
                segment_id=1, source_text="Hello world", target_language="km",
                tts_engine="edge_tts", voice_profile_id="km_f_1", model_version="v4",
            )
            k_vid = make_cache_key(
                project_id="proj_A", video_fingerprint="vidB", audio_fingerprint="audA",
                segment_id=1, source_text="Hello world", target_language="km",
                tts_engine="edge_tts", voice_profile_id="km_f_1", model_version="v4",
            )
            assert k_a.to_hash() != k_b.to_hash(), "Different project_ids produced colliding cache key!"
            assert k_a.to_hash() != k_vid.to_hash(), "Different video_fingerprints produced colliding cache key!"
            store_a = ProjectCacheStore(tmp / "cache_a", "proj_A")
            store_a.put("translation", k_a, "សួស្តីពិភពលោក")
            store_a.save()
            assert store_a.get("translation", k_a) == "សួស្តីពិភពលោក"
            assert store_a.get("translation", k_b) is None, "Project B read Project A cache!"
            assert store_a.get("translation", k_vid) is None, "Changed video fingerprint hit old cache!"
            print("  PASS: 9-field cache keys strictly isolate project_id, fingerprints, segment, language, engine & voice.")

            # ------------------------------------------------------------------
            # SCENARIOS 1 & 2: Create Project A, Import Real Video A, Transcribe, Translate, Voice
            # ------------------------------------------------------------------
            print("\n=== SCENARIOS 1 & 2: Project A (Real Video A) Transcribe -> Translate -> Voice ===")
            assert REAL_VIDEO_A.exists(), f"Missing real video A: {REAL_VIDEO_A}"
            # Trim 14s slice of Real Video A so test runs fast while staying 100% real audio/video!
            vid_a_clip = tmp / "real_video_a_14s.mp4"
            run_ffmpeg_simple(
                ["ffmpeg", "-y", "-i", str(REAL_VIDEO_A), "-t", "14", "-c", "copy", str(vid_a_clip)],
                "Video A slice failed",
            )
            proj_a = create_project("_TEST_PROJ_A", source_language="auto", target_language="km", whisper_model="small")
            created_project_ids.append(proj_a.id)
            proj_a = PIPELINE.import_video_sync(proj_a, str(vid_a_clip))
            assert proj_a.video_fingerprint and proj_a.audio_fingerprint, "Project A missing cryptographic fingerprints!"

            wav_a = Path(proj_a.project_dir) / "audio" / "original_16k.wav"
            segs_a, lang_a, _ = transcribe_audio(wav_a, "auto", "small", settings, mode="balanced", story_context=proj_a.name)
            assert len(segs_a) >= 2, f"Expected >=2 segments from Video A, got {len(segs_a)}"
            segs_a, spks_a = diarize_and_match_speakers(
                wav_a, segs_a, Path(proj_a.project_dir) / "voices", "km", preferred_engine="edge_tts"
            )
            # Confirm any uncertain speaker for clean TTS generation
            for s in spks_a:
                if s.gender == "uncertain":
                    s.gender = "female"
            assign_distinct_speaker_voices(spks_a, "km", "edge_tts", force_reassign=True)
            proj_a.detected_language = lang_a
            proj_a.segments = segs_a
            proj_a.speakers = spks_a
            build_scenes_and_characters(proj_a, analyze_visuals=True)

            proj_a.segments, tr_info_a = translate_segments(
                proj_a.segments, proj_a.speakers, lang_a, "km", "movie_dubbing", {}, settings,
                project_id=proj_a.id, project_dir=proj_a.project_dir,
                video_fingerprint=proj_a.video_fingerprint, audio_fingerprint=proj_a.audio_fingerprint,
            )
            assert all((s.translated_text or "").strip() for s in proj_a.segments), "Project A missing translations!"

            _, v_info_a = synthesize_all_segments(
                proj_a.segments, proj_a.speakers, "km", Path(proj_a.project_dir) / "voices",
                settings, {}, only_missing=False, project=proj_a,
            )
            assert v_info_a["primary_segments"] == len(proj_a.segments) and v_info_a["errors"] == 0, f"Proj A TTS error: {v_info_a}"
            save_project(proj_a)
            proj_a_texts = {s.translated_text for s in proj_a.segments}
            proj_a_wavs = {str(Path(s.voice_audio_path).resolve()) for s in proj_a.segments if s.voice_audio_path}
            print(f"  PASS: Project A ({proj_a.id}) fp={proj_a.video_fingerprint[:10]} -> {len(proj_a.segments)} segs, {len(proj_a.scenes)} scene(s), {v_info_a['primary_segments']} voices.")

            # ------------------------------------------------------------------
            # SCENARIOS 3, 4, 8, 9, 10, 11: Project B (Completely Different 3-Scene Multi-Speaker Video B)
            # ------------------------------------------------------------------
            print("\n=== SCENARIOS 3, 4, 8, 9, 10, 11: Project B Multi-Scene Isolation, Speakers & Locking ===")
            vid_b = _build_real_multiscene_video_b(tmp)
            proj_b = create_project("_TEST_PROJ_B", source_language="en", target_language="km", whisper_model="small")
            created_project_ids.append(proj_b.id)
            proj_b = PIPELINE.import_video_sync(proj_b, str(vid_b))
            assert proj_b.id != proj_a.id
            assert proj_b.video_fingerprint != proj_a.video_fingerprint, "Different videos must have different fingerprints!"
            assert proj_b.audio_fingerprint != proj_a.audio_fingerprint
            assert len(proj_b.segments) == 0 and len(proj_b.speakers) == 0, "Fresh Project B inherited segments/speakers!"

            wav_b = Path(proj_b.project_dir) / "audio" / "original_16k.wav"
            segs_b, lang_b, _ = transcribe_audio(wav_b, "en", "small", settings, mode="balanced", story_context=proj_b.name)
            assert len(segs_b) >= 3, f"Expected >=3 segments from Video B, got {len(segs_b)}"
            segs_b, spks_b = diarize_and_match_speakers(
                wav_b, segs_b, Path(proj_b.project_dir) / "voices", "km", preferred_engine="edge_tts", num_speakers=2
            )
            proj_b.detected_language = lang_b
            proj_b.segments = segs_b
            proj_b.speakers = spks_b
            # Verify male + female speakers detected distinctly
            genders_b = {s.gender for s in proj_b.speakers}
            assert "female" in genders_b and "male" in genders_b, f"Expected both female & male speakers in Video B, got {[(s.speaker_id, s.gender, s.avg_pitch_hz) for s in proj_b.speakers]}"

            scenes_b, chars_b = build_scenes_and_characters(proj_b, analyze_visuals=True)
            save_project(proj_b)
            assert len(scenes_b) >= 3, f"Expected >=3 visual scenes from Red/Blue/Green video B, got {len(scenes_b)}"
            # Scenario 9: One character (Female) appears across multiple scenes (Scene 1 & Scene 3) with SAME Character ID!
            multi_scene_chars = [c for c in chars_b if len(c.scene_ids) >= 2]
            assert len(multi_scene_chars) >= 1, f"Expected recurring character across multiple scenes, got: {[(c.character_id, c.scene_ids) for c in chars_b]}"
            # Scenario 10: Two characters speaking in ONE scene (Scene 2)!
            two_char_scenes = [sc for sc in scenes_b if len(sc.character_ids) >= 2]
            assert len(two_char_scenes) >= 1, f"Expected >=1 scene with 2 characters speaking, got: {[(sc.scene_id, sc.character_ids) for sc in scenes_b]}"

            # Scenario 11: Lock a character and verify force_reassign=True NEVER silently changes it!
            locked_ch = chars_b[0]
            orig_locked_voice = locked_ch.voice_profile_id
            r_lock = client.put(f"/api/projects/{proj_b.id}/characters/{locked_ch.character_id}", json={"locked": True})
            assert r_lock.status_code == 200
            proj_b = load_project(proj_b.id)
            assert proj_b.characters[0].locked is True
            # Also verify visual scenes were preserved after character locking (not wiped back to 1!)
            assert len(proj_b.scenes) == len(scenes_b), f"Character lock wiped visual scenes: {len(proj_b.scenes)} vs {len(scenes_b)}"
            assign_distinct_speaker_voices(proj_b.speakers, "km", "edge_tts", force_reassign=True)
            locked_spk = next(s for s in proj_b.speakers if s.speaker_id == locked_ch.primary_speaker_id)
            assert locked_spk.voice_character_id == orig_locked_voice, "Locked character voice was silently overwritten!"

            # Translate & voice Project B and verify ZERO Project A leakage!
            proj_b.segments, tr_info_b = translate_segments(
                proj_b.segments, proj_b.speakers, "en", "km", "movie_dubbing", {}, settings,
                project_id=proj_b.id, project_dir=proj_b.project_dir,
                video_fingerprint=proj_b.video_fingerprint, audio_fingerprint=proj_b.audio_fingerprint,
            )
            assert tr_info_b["tm_hits"] == 0, "Project B must NOT get TM cache hits from Project A!"
            _, v_info_b = synthesize_all_segments(
                proj_b.segments, proj_b.speakers, "km", Path(proj_b.project_dir) / "voices",
                settings, {}, only_missing=False, project=proj_b,
            )
            assert v_info_b["primary_segments"] == len(proj_b.segments) and v_info_b["errors"] == 0
            save_project(proj_b)

            proj_b_texts = {s.translated_text for s in proj_b.segments}
            proj_b_wavs = {str(Path(s.voice_audio_path).resolve()) for s in proj_b.segments if s.voice_audio_path}
            assert proj_a_texts.isdisjoint(proj_b_texts), "CONTAMINATION: Project B contains Project A translations!"
            assert proj_a_wavs.isdisjoint(proj_b_wavs), "CONTAMINATION: Project B references Project A audio!"

            # Inject a foreign Project A WAV path into Project B and prove BOTH sync_engine & refresh block/strip it!
            tampered_seg = proj_b.segments[0].model_copy(update={"voice_audio_path": next(iter(proj_a_wavs))})
            silent_wav = tmp / "silent19.wav"
            sf.write(str(silent_wav), np.zeros(24000 * 5, dtype=np.float32), 24000)
            _, mix_block_stats = build_synchronized_mix(
                [tampered_seg],
                {"original": str(silent_wav), "vocals": str(silent_wav), "bgm": str(silent_wav), "sfx": str(silent_wav)},
                AudioMixSettings(),
                tmp / "blocked_mix.wav",
                sample_rate=24000,
                expected_voices_dir=Path(proj_b.project_dir) / "voices",
            )
            assert mix_block_stats["foreign_files_blocked"] == 1 and mix_block_stats["placed_segments"] == 0, (
                f"Sync engine failed to block foreign project WAV: {mix_block_stats}"
            )
            proj_b_check = load_project(proj_b.id)
            proj_b_check.segments[0].voice_audio_path = next(iter(proj_a_wavs))
            val_rep = revalidate_project_integrity(proj_b_check)
            assert val_rep["foreign_audio_stripped"] == 1, f"Revalidate failed to strip foreign WAV: {val_rep}"
            print(
                f"  PASS: Zero Project A leakage in Project B! Scenes={len(scenes_b)}, recurring_chars={len(multi_scene_chars)}, "
                f"two_char_scenes={len(two_char_scenes)}, locked_preserved=True, foreign_audio_blocked=1."
            )

            # ------------------------------------------------------------------
            # SCENARIO 7: Fast Speech / Unclear Recheck + User Edit Protection
            # ------------------------------------------------------------------
            print("\n=== SCENARIO 7: Recheck Unclear Segments & Manual Edit Protection ===")
            proj_b = load_project(proj_b.id)
            proj_b.segments[0].user_edited_orig = True
            proj_b.segments[0].original_text = "USER MANUALLY EDITED LINE"
            proj_b.segments[0].unclear_flag = True
            proj_b.segments[1].confidence = 0.45
            proj_b.segments[1].unclear_flag = True
            _, rc_stats = recheck_unclear_segments(
                wav_b, proj_b.segments, "en", "small", settings, respect_user_edits=True
            )
            assert proj_b.segments[0].original_text == "USER MANUALLY EDITED LINE", "Recheck overwrote user-edited transcript!"
            assert rc_stats["skipped_edited"] == 1 and rc_stats["checked"] >= 1, f"Unexpected recheck stats: {rc_stats}"
            print(f"  PASS: Recheck checked {rc_stats['checked']} unclear line(s) and strictly protected user-edited text.")

            # ------------------------------------------------------------------
            # SCENARIO 13: Original Dialogue + Translated Dialogue Playback Modes
            # ------------------------------------------------------------------
            print("\n=== SCENARIO 13: Original Dialogue + Translated Dialogue Mix (Mode A vs Mode B) ===")
            stems_b = {
                "original": str(wav_b),
                "vocals": str(wav_b),
                "bgm": str(silent_wav),
                "sfx": str(silent_wav),
            }
            _, s_mode_a = build_synchronized_mix(
                proj_b.segments, stems_b,
                AudioMixSettings(original_dialogue_mode="removed", original_vocals_enabled=True, dub_voice_enabled=True),
                tmp / "mix_mode_a.wav", sample_rate=24000, target_duration_sec=19.0,
                expected_voices_dir=Path(proj_b.project_dir) / "voices",
            )
            _, s_mode_b = build_synchronized_mix(
                proj_b.segments, stems_b,
                AudioMixSettings(original_dialogue_mode="background", original_vocals_enabled=True, original_vocals_volume=0.90, dub_voice_enabled=True),
                tmp / "mix_mode_b.wav", sample_rate=24000, target_duration_sec=19.0,
                expected_voices_dir=Path(proj_b.project_dir) / "voices",
            )
            assert s_mode_a["track_peaks_db"]["original_vocals"] <= -100.0
            assert -38.0 < s_mode_b["track_peaks_db"]["original_vocals"] < s_mode_b["track_peaks_db"]["dub_voice"] - 5.0
            print(f"  PASS: Mode A orig={s_mode_a['track_peaks_db']['original_vocals']} dB; Mode B orig={s_mode_b['track_peaks_db']['original_vocals']} dB under dub={s_mode_b['track_peaks_db']['dub_voice']} dB.")

            # ------------------------------------------------------------------
            # SCENARIOS 5 & 6: Clear Project B Cache & Data via API -> Verify Project A 100% Intact!
            # ------------------------------------------------------------------
            print("\n=== SCENARIOS 5 & 6: Clear Project B Cache/Data & Reopen Project A Intact ===")
            r_info = client.get(f"/api/cache/info?project_id={proj_b.id}")
            assert r_info.status_code == 200 and r_info.json()["project_cache_bytes"] > 0
            r_clr = client.post("/api/cache/clear", json={"scope": "project", "project_id": proj_b.id, "clear_stems": False})
            assert r_clr.status_code == 200 and r_clr.json()["success"] is True

            r_clr_data = client.post(f"/api/projects/{proj_b.id}/clear-data")
            assert r_clr_data.status_code == 200
            pb_after = r_clr_data.json()["project"]
            assert len(pb_after["segments"]) == 0 and len(pb_after["speakers"]) == 0 and len(pb_after["scenes"]) == 0
            assert os.path.exists(pb_after["video"]["source_path"]), "Clear Project Data must NEVER delete original video!"

            # Refresh Project A via API & verify EVERY transcript, translation & audio WAV is still 100% intact!
            r_ref_a = client.post(f"/api/projects/{proj_a.id}/refresh")
            assert r_ref_a.status_code == 200
            pa_after = r_ref_a.json()["project"]
            val_a = r_ref_a.json()["validation"]
            assert val_a["valid"] is True and val_a["foreign_audio_stripped"] == 0 and val_a["missing_voice_files"] == 0
            assert len(pa_after["segments"]) == len(proj_a.segments)
            assert {s["translated_text"] for s in pa_after["segments"]} == proj_a_texts
            assert all(os.path.exists(s["voice_audio_path"]) for s in pa_after["segments"])
            print(f"  PASS: Project B cleared cleanly (original video preserved); Project A reopened 100% intact ({len(pa_after['segments'])} segs, all WAVs valid).")

            # ------------------------------------------------------------------
            # SCENARIO 12: Real Khmer Transcription + Khmer TTS
            # ------------------------------------------------------------------
            print("\n=== SCENARIO 12: Real Khmer Transcription & Khmer TTS ===")
            km_wav = _build_real_khmer_audio(tmp)
            km_segs, km_lang, _ = transcribe_audio(km_wav, "km", "large-v3-turbo", settings, mode="balanced")
            assert km_lang == "km" and len(km_segs) >= 1, f"Khmer transcription failed: lang={km_lang}, segs={len(km_segs)}"
            km_spk = SpeakerProfile(
                speaker_id="SPEAKER_0001", display_name="Khmer Female", detected_gender="female", gender="female",
                voice_engine="edge_tts", voice_character_id="km_f_sreymom_natural", fallback_voice_id="km-KH-SreymomNeural",
            )
            km_segs[0].speaker_id = "SPEAKER_0001"
            km_segs[0].translated_text = "សួស្តី! នេះជាការសាកល្បងសំឡេងភាសាខ្មែរ។"
            km_proj = create_project("_TEST_KHMER", source_language="km", target_language="km", whisper_model="small")
            created_project_ids.append(km_proj.id)
            km_proj.speakers = [km_spk]
            km_proj.segments = [km_segs[0]]
            _, km_tts = synthesize_all_segments(
                km_proj.segments, km_proj.speakers, "km", Path(km_proj.project_dir) / "voices",
                settings, {}, only_missing=False, project=km_proj,
            )
            assert km_tts["primary_segments"] == 1 and km_tts["errors"] == 0
            assert os.path.exists(km_proj.segments[0].voice_audio_path)
            print(f"  PASS: Khmer transcribed ('{km_segs[0].original_text[:50]}') and Khmer TTS generated cleanly ({km_proj.segments[0].voice_duration}s).")

            print("\n=================================================================")
            print("ALL 13 MANDATORY REBUILD & REGRESSION SCENARIOS PASSED 100%!")
            print("=================================================================")
        finally:
            for pid in created_project_ids:
                try:
                    delete_project(pid)
                except Exception:
                    pass


if __name__ == "__main__":
    run_all_13_scenarios()
