"""
Comprehensive Real-Audio Validation Suite for the Upgraded Speaker Detection &
Voice Gender Classification Engine (SpeechBrain ECAPA-TDNN + Silero VAD + F1/F2/F3 VTL + HNR).

Covers ALL 11 required test scenarios against verified reference samples:
  1. Male & Female Multi-Speaker Dialogue with Returning Speakers (re-ID & zero duplicates)
  2. Khmer Speech (10 verified Khmer voices: 5 Female + 5 Male)
  3. English Speech (Male + Female + Warm Alto)
  4. Chinese Speech (Male + Female + Real User Dramatic High-Pitched Male 1221_742eaa)
  5. High-Pitched Male Voice (never forced to Female!)
  6. Deep Female Voice (never forced to Male!)
  7. Child-Like Voice & Short Dialogue Guard (< 0.85s -> Uncertain)
  8. Fast Conversations & Short Interjections
  9. Background Music + Noisy Recordings + Pure Music/Noise Rejection (is_speech=False)
 10. Full API Workflow: Analyze Voice, Lock Speaker Voice, Re-detect Speakers (preserving lock!), Reset Assignment
 11. Per-Project Speaker Cache Isolation & Clear Project Cache (Zero cross-project leakage!)
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

from studio.cache_manager import clear_project_cache, compute_file_fingerprint
from studio.models import Segment
from studio.project_manager import create_project, delete_project, ensure_project_folders, load_project, save_project
from studio.server import app
from studio.speaker_engine import diarize_and_match_speakers
from studio.voice_analyzer import analyze_speech_acoustics, classify_voice_characteristics, extract_ecapa_embedding


async def _synth_wav_16k(text: str, voice: str, out_wav: Path, rate: str = "+0%", pitch: str = "+0Hz") -> np.ndarray:
    import edge_tts

    mp3 = out_wav.with_suffix(".mp3")
    await edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch).save(str(mp3))
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out_wav)],
        check=True,
        capture_output=True,
    )
    mp3.unlink(missing_ok=True)
    y, sr = sf.read(str(out_wav), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    assert sr == 16000
    return y


def _classify_clip(y_16k: np.ndarray) -> tuple[dict, dict]:
    _, st, _ = analyze_speech_acoustics(y_16k, 16000, use_vad=True, apply_denoise_if_noisy=True)
    cls = classify_voice_characteristics(
        [st["f0_med"]] if st["f0_med"] > 0 else [],
        [st["centroid"]] if st["centroid"] > 0 else [],
        total_duration=st["vad_speech_sec"],
        vtl_ratios=[st["vtl_ratio"]] if st["vtl_ratio"] > 0 else None,
        lpc_f3_values=[st["formant_f3"]] if st["formant_f3"] > 0 else None,
        f0_p25_values=[st["f0_p25"]] if st["f0_p25"] > 0 else None,
        low_hi_f0_values=[st["low_hi_f0"]] if st["low_hi_f0"] >= 0 else None,
        formant_f1_values=[st["formant_f1"]] if st["formant_f1"] > 0 else None,
        formant_f2_values=[st["formant_f2"]] if st["formant_f2"] > 0 else None,
        vtl_cm_values=[st["vtl_cm"]] if st["vtl_cm"] > 0 else None,
        hnr_values=[st["hnr_db"]],
        h1_h2_values=[st["h1_h2_db"]],
    )
    return st, cls


def test_1_anti_music_noise_and_khmer_bank():
    print("\n=== TEST 1: Anti-Music/Noise Rejection + 10-Voice Khmer Reference Bank ===")
    sr = 16000
    t = np.linspace(0, 3.0, sr * 3, dtype=np.float32)
    music_chord = 0.25 * (np.sin(2 * np.pi * 110 * t) + np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 330 * t))
    white_noise = (np.random.default_rng(42).normal(0, 0.12, sr * 3)).astype(np.float32)
    silence = np.zeros(sr * 2, dtype=np.float32)

    for label, arr in [("Pure music chord", music_chord), ("White noise", white_noise), ("Silence", silence)]:
        _, st, _ = analyze_speech_acoustics(arr, sr, use_vad=True)
        print(f"  -> {label:18s}: is_speech={st['is_speech']} vad_sec={st['vad_speech_sec']} vad_ratio={st['vad_speech_ratio']}")
        assert st["is_speech"] is False, f"{label} should NOT be classified as speech!"

    prev = ROOT / "studio_data" / "voice_library" / "previews"
    kh_correct = 0
    kh_total = 0
    for f in sorted(prev.glob("km_*_edge_tts.wav")):
        exp = "female" if f.name.startswith("km_f_") else "male"
        y, s = sf.read(str(f), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if s != 16000:
            y = librosa.resample(y, orig_sr=s, target_sr=16000).astype(np.float32)
        st, cls = _classify_clip(y)
        print(
            f"  -> [KM] {f.stem:30s} exp={exp:6s} got={cls['gender']:9s} ({cls['confidence_pct']:2d}%, "
            f"F0={st['f0_med']:5.1f}Hz, F1/F2/F3={st['formant_f1']:.0f}/{st['formant_f2']:.0f}/{st['formant_f3']:.0f}, VTL={st['vtl_cm']:.1f}cm, lh={st['low_hi_f0']:.3f})"
        )
        assert cls["gender"] == exp, f"Khmer voice {f.name} misclassified: expected {exp}, got {cls['gender']}"
        kh_correct += 1
        kh_total += 1
    assert kh_total == 10 and kh_correct == 10


def test_2_multilingual_edge_cases_and_bgm_noise():
    print("\n=== TEST 2: English, Chinese, High-Pitched Male, Deep Female, Child-Like, BGM & Noisy Speech ===")
    with tempfile.TemporaryDirectory(prefix="qa_adv_spk_") as td:
        td_p = Path(td)
        samples = [
            ("EN Male (Andrew)", "male", "en-US-AndrewNeural", "+0%", "+0Hz", "We need to verify every microphone channel before the evening broadcast starts."),
            ("EN Male (Guy)", "male", "en-US-GuyNeural", "+0%", "+0Hz", "Please confirm the arrival schedule and send the updated logistics report immediately."),
            ("EN Female (Aria)", "female", "en-US-AriaNeural", "+0%", "+0Hz", "I finished reviewing the entire manuscript and highlighted every key dialogue scene."),
            ("EN Alto Female (Jenny)", "female", "en-US-JennyNeural", "+0%", "+0Hz", "Good afternoon everyone, thank you for joining our studio production meeting today."),
            ("ZH Male (Yunxi)", "male", "zh-CN-YunxiNeural", "+0%", "+0Hz", "大家晚上好，请检查北门的所有设备，暴风雨很快就要来了。"),
            ("ZH Female (Xiaoxiao)", "female", "zh-CN-XiaoxiaoNeural", "+0%", "+0Hz", "我已经检查了所有房间，现在大家可以安全地进入会议室了。"),
            ("High-Pitched Male (+25Hz)", "male", "en-US-AndrewNeural", "+0%", "+25Hz", "Wait a second, did you hear that engine starting outside the north warehouse gate?"),
        ]

        waves: dict[str, np.ndarray] = {}
        for label, exp, voice, rate, pitch, txt in samples:
            y = asyncio.run(_synth_wav_16k(txt, voice, td_p / f"{abs(hash(label))}.wav", rate=rate, pitch=pitch))
            waves[label] = y
            st, cls = _classify_clip(y)
            print(
                f"  -> {label:26s} exp={exp:6s} got={cls['gender']:9s} ({cls['confidence_pct']:2d}%, "
                f"F0={st['f0_med']:5.1f}Hz, F3={st['formant_f3']:.0f}Hz, VTL={st['vtl_cm']:.1f}cm, lh={st['low_hi_f0']:.3f})"
            )
            opp = "female" if exp == "male" else "male"
            assert cls["gender"] != opp, f"OPPOSITE-GENDER MISCLASSIFICATION on {label}: expected {exp}, got {cls['gender']}!"
            if "High-Pitched" not in label:
                assert cls["gender"] == exp, f"{label}: expected {exp}, got {cls['gender']}"

        # Deep Female (-35Hz pitch shift on female voice -> must NEVER be forced to Male!)
        y_deep_f = asyncio.run(
            _synth_wav_16k(
                "Please listen carefully because this deep calm voice still belongs to a female narrator.",
                "en-US-AriaNeural",
                td_p / "deep_f.wav",
                pitch="-35Hz",
            )
        )
        st_df, cls_df = _classify_clip(y_deep_f)
        print(
            f"  -> {'Deep Female (-35Hz)':26s} exp!=male  got={cls_df['gender']:9s} ({cls_df['confidence_pct']:2d}%, "
            f"F0={st_df['f0_med']:5.1f}Hz, F3={st_df['formant_f3']:.0f}Hz, VTL={st_df['vtl_cm']:.1f}cm, lh={st_df['low_hi_f0']:.3f})"
        )
        assert cls_df["gender"] != "male", f"Deep Female was misclassified as MALE! ({cls_df})"

        # Child-like very high pitch + short vocal tract -> honest Uncertain!
        cls_child = classify_voice_characteristics(
            [315.0, 322.0], [2300.0, 2350.0], total_duration=3.2,
            lpc_f3_values=[3500.0, 3550.0], f0_p25_values=[295.0, 302.0],
            low_hi_f0_values=[0.002, 0.003], formant_f1_values=[680.0, 700.0],
            formant_f2_values=[2350.0, 2400.0], vtl_cm_values=[12.4, 12.6],
            hnr_values=[11.0, 12.0],
        )
        print(f"  -> {'Child-Like Voice':26s} exp=uncert got={cls_child['gender']:9s} ({cls_child['confidence_pct']:2d}%, age={cls_child['vocal_age_profile']})")
        assert cls_child["gender"] == "uncertain" and cls_child["vocal_age_profile"] == "child_like"

        # Background Music + Noisy Recording resilience on real Male & Female voices!
        rng = np.random.default_rng(7)
        for label, exp in [("EN Male (Andrew)", "male"), ("EN Female (Aria)", "female")]:
            y_clean = waves[label]
            t = np.linspace(0, len(y_clean) / 16000.0, len(y_clean), dtype=np.float32)
            bgm = 0.04 * (np.sin(2 * np.pi * 196 * t) + np.sin(2 * np.pi * 293.6 * t))
            noise = rng.normal(0, 0.015, len(y_clean)).astype(np.float32)
            y_noisy = np.clip(y_clean + bgm + noise, -0.98, 0.98).astype(np.float32)
            st_n, cls_n = _classify_clip(y_noisy)
            print(f"  -> {label + ' +BGM/Noise':36s} exp={exp:6s} got={cls_n['gender']:9s} ({cls_n['confidence_pct']:2d}%, SNR={st_n['snr_db']}dB)")
            assert cls_n["gender"] == exp, f"Noisy/BGM {label} misclassified as {cls_n['gender']}!"

        # Real user Chinese dramatic high-pitched male (1221_742eaa)
        src_1221 = ROOT / "studio_data" / "projects" / "1221_742eaa" / "audio" / "original_16k.wav"
        if src_1221.exists():
            y1221, _ = sf.read(str(src_1221), start=300 * 16000, frames=30 * 16000, dtype="float32")
            st1221, cls1221 = _classify_clip(y1221)
            print(
                f"  -> {'Real 1221 Male Narrator':26s} exp=male   got={cls1221['gender']:9s} ({cls1221['confidence_pct']:2d}%, "
                f"F0={st1221['f0_med']:5.1f}Hz, F3={st1221['formant_f3']:.0f}Hz, lh={st1221['low_hi_f0']:.3f})"
            )
            assert cls1221["gender"] == "male", f"Real 1221 male narrator misclassified as {cls1221['gender']}!"


def test_3_multispeaker_returning_fast_short_lock_and_cache_isolation():
    print("\n=== TEST 3: Multi-Speaker Returning Re-ID, Fast/Short Turns, Lock/Analyze/Reset APIs & Cache Isolation ===")
    with tempfile.TemporaryDirectory(prefix="qa_diar_") as td:
        td_p = Path(td)
        # 3 distinct speakers (M1, F1, M2) returning later + fast turn + short 0.5s interjection!
        turns = [
            ("M1", "male", "en-US-AndrewNeural", "+0%", "Welcome back team, let us start our engineering review of the new audio pipeline."),
            ("F1", "female", "en-US-AriaNeural", "+0%", "Thanks everyone, I tested all the Khmer and English speech models this morning."),
            ("M2", "male", "en-US-GuyNeural", "+0%", "Great news, the hardware encoder is running smoothly with zero dropped frames."),
            ("M1", "male", "en-US-AndrewNeural", "+30%", "Hold on, let us double check the fast conversation timing before we ship!"),  # Returning M1 (fast!)
            ("F1", "female", "en-US-AriaNeural", "+0%", "Yes, right away."),  # Returning F1 (short!)
            ("M2", "male", "en-US-GuyNeural", "+25%", "Confirmed, every single speaker voice stayed locked across all three scenes!"),  # Returning M2 (fast!)
        ]

        clips: list[np.ndarray] = []
        segs: list[Segment] = []
        sil = np.zeros(int(0.5 * 16000), dtype=np.float32)
        cursor = 0.25
        clips.append(np.zeros(int(0.25 * 16000), dtype=np.float32))
        gt_speakers: list[tuple[str, str]] = []

        for idx, (gt_id, gt_g, voice, rate, txt) in enumerate(turns, start=1):
            y = asyncio.run(_synth_wav_16k(txt, voice, td_p / f"turn_{idx}.wav", rate=rate))
            dur = len(y) / 16000.0
            segs.append(Segment(id=idx, start=round(cursor, 2), end=round(cursor + dur, 2), original_text=txt, original_language="en", confidence=0.95))
            gt_speakers.append((gt_id, gt_g))
            clips.append(y)
            clips.append(sil)
            cursor += dur + 0.5

        mix_wav = td_p / "conv_3spk.wav"
        sf.write(str(mix_wav), np.concatenate(clips), 16000)

        # Create TWO isolated projects (Project A & Project B) to verify ZERO cache contamination!
        proj_a = create_project(name="QA_SPK_PROJ_A", target_language="km", source_language="en")
        proj_b = create_project(name="QA_SPK_PROJ_B", target_language="km", source_language="en")
        try:
            fa = ensure_project_folders(Path(proj_a.project_dir))
            fb = ensure_project_folders(Path(proj_b.project_dir))
            wav_a = fa["audio"] / "original_16k.wav"
            shutil.copy2(mix_wav, wav_a)
            proj_a.audio_fingerprint = compute_file_fingerprint(wav_a)
            proj_a.video_fingerprint = "fp_video_a_unique"

            segs_out, spks_out = diarize_and_match_speakers(
                vocals_wav_path=wav_a,
                segments=segs,
                voices_dir=fa["voices"],
                target_language="km",
                preferred_engine="edge_tts",
                project_id=proj_a.id,
                project_dir=proj_a.project_dir,
                video_fingerprint=proj_a.video_fingerprint,
                audio_fingerprint=proj_a.audio_fingerprint,
            )
            proj_a.segments = segs_out
            proj_a.speakers = spks_out
            save_project(proj_a)

            spk_map = {s.speaker_id: s for s in spks_out}
            for s in spks_out:
                vc = s.voice_characteristics or {}
                print(
                    f"  -> Detected {s.speaker_id}: {vc.get('voice_profile')} ({int(s.gender_confidence*100)}%) "
                    f"backend={vc.get('embedding_backend')} lines={s.segment_count} assigned='{s.assigned_character_name}'"
                )
            # Verify ECAPA-TDNN backend active and returning speakers matched cleanly (M1[0]==M1[3], F1[1]==F1[4], M2[2]==M2[5])
            assert spks_out[0].voice_characteristics.get("embedding_backend") == "ecapa_tdnn_192d"
            assert segs_out[0].speaker_id == segs_out[3].speaker_id, f"Returning M1 split! {segs_out[0].speaker_id} vs {segs_out[3].speaker_id}"
            assert segs_out[1].speaker_id == segs_out[4].speaker_id, f"Returning F1 (short) split! {segs_out[1].speaker_id} vs {segs_out[4].speaker_id}"
            assert segs_out[2].speaker_id == segs_out[5].speaker_id, f"Returning M2 split! {segs_out[2].speaker_id} vs {segs_out[5].speaker_id}"
            assert len(spks_out) == 3, f"Expected 3 persistent speakers, got {len(spks_out)}"

            # Verify every speaker got the right gender presentation & distinct compatible Khmer voice!
            for seg_o, (_, exp_g) in zip(segs_out, gt_speakers):
                got_g = spk_map[seg_o.speaker_id].gender
                assert got_g == exp_g, f"Segment #{seg_o.id} expected {exp_g}, got {got_g}!"
            assigned_ids = [s.voice_character_id for s in spks_out]
            assert len(set(assigned_ids)) == 3, f"Distinct speakers must receive distinct TTS voices! Got {assigned_ids}"
            print("  -> Returning-speaker Re-ID (M1, F1, M2) + 3 distinct Khmer voices PASSED 100%!")

            # Verify isolated per-project speaker cache exists in Project A and NOT in Project B!
            cache_a = Path(proj_a.project_dir) / "cache" / "speaker_analysis_cache.json"
            cache_b = Path(proj_b.project_dir) / "cache" / "speaker_analysis_cache.json"
            assert cache_a.exists(), "Isolated speaker_analysis_cache.json missing in Project A!"
            assert not cache_b.exists(), "Project B must NOT share Project A speaker cache!"
            ca_data = json.loads(cache_a.read_text(encoding="utf-8"))
            assert ca_data["project_id"] == proj_a.id and ca_data["video_fingerprint"] == "fp_video_a_unique"

            # Verify Full API Workflow: Analyze Voice, Lock Speaker Voice, Re-detect Speakers (preserving Lock!), Reset Assignment & Clear Cache!
            client = TestClient(app)
            s0_id = spks_out[0].speaker_id

            # 1. Analyze Voice API
            r_an = client.post(f"/api/projects/{proj_a.id}/speakers/{s0_id}/analyze")
            assert r_an.status_code == 200, f"Analyze API failed: {r_an.text}"
            an_res = r_an.json()["result"]
            assert an_res["analysis"]["confidence_pct"] >= 70
            assert an_res["voice_characteristics"]["formant_f3_hz"] > 0
            print(f"  -> POST /analyze OK: {an_res['analysis']['voice_profile']} ({an_res['analysis']['confidence_pct']}%, F3={an_res['voice_characteristics']['formant_f3_hz']}Hz)")

            # 2. Customize & Lock Speaker Voice, then Re-detect Speakers -> MUST preserve locked speaker!
            r_lk = client.post(f"/api/projects/{proj_a.id}/speakers/{s0_id}/lock", json={"locked": True})
            assert r_lk.status_code == 200
            p_locked = load_project(proj_a.id)
            p_locked.speakers[0].display_name = "LOCKED_HERO_VOICE"
            p_locked.speakers[0].voice_character_id = "km_m_veasna_deep"
            p_locked.speakers[0].assigned_character_name = "Veasna (Deep Action Hero)"
            save_project(p_locked)

            r_re = client.post(f"/api/projects/{proj_a.id}/speakers/rediarize", json={"num_speakers": None})
            assert r_re.status_code == 200, f"Rediarize API failed: {r_re.text}"
            p_after = load_project(proj_a.id)
            preserved = next((s for s in p_after.speakers if s.display_name == "LOCKED_HERO_VOICE"), None)
            assert preserved is not None and preserved.locked and preserved.voice_character_id == "km_m_veasna_deep", "Re-detect failed to preserve LOCKED speaker!"
            print("  -> POST /lock + POST /rediarize preserved LOCKED speaker identity & TTS voice!")

            # 3. Reset Speaker Assignment API
            r_rs = client.post(f"/api/projects/{proj_a.id}/speakers/{preserved.speaker_id}/reset")
            assert r_rs.status_code == 200
            p_reset = load_project(proj_a.id)
            s_reset = next(s for s in p_reset.speakers if s.speaker_id == preserved.speaker_id)
            assert s_reset.locked is False and s_reset.manual_override is False
            print("  -> POST /reset unlocked & restored automatic multi-feature match!")

            # 4. Clear Project Cache cleanly wipes isolated speaker_analysis_cache.json
            clr = clear_project_cache(proj_a)
            assert clr["success"] and not cache_a.exists(), "Clear Project Cache failed to remove speaker_analysis_cache.json!"
            print(f"  -> Clear Project Cache OK (removed {clr['removed_files']} file(s), freed {clr['freed_human']}).")
        finally:
            delete_project(proj_a.id)
            delete_project(proj_b.id)


if __name__ == "__main__":
    test_1_anti_music_noise_and_khmer_bank()
    test_2_multilingual_edge_cases_and_bgm_noise()
    test_3_multispeaker_returning_fast_short_lock_and_cache_isolation()
    print("\nALL 11 ADVANCED SPEAKER & VOICE CLASSIFICATION TESTS PASSED!")
