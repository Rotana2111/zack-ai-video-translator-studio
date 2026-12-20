"""
Comprehensive 8-Scenario Verification Suite for:
  - Emotion/Shout/Whisper-Resilient Speaker Diarization (SPEAKER_0001..)
  - Acoustic Gender Presentation Accuracy (Male / Female / Uncertain)
  - Central Authoritative Speaker Assignment Manager & Pre-Generation Validation
  - PRIMARY Standard TTS Engine (Edge-TTS) & SECONDARY VoxCPM2 Cloning Engine
  - Real Synthesized Audio Acoustic Verification + Per-Segment Debug Audit Logging
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

import studio.config  # init CUDA DLLs
from studio.assignment_manager import (
    get_tts_engines_status,
    load_generation_logs,
    resolve_and_validate_segment,
    validate_project_assignments,
)
from studio.models import AppSettings, Project, Segment, SpeakerProfile
from studio.project_manager import load_settings
from studio.speaker_engine import diarize_and_match_speakers
from studio.voice_engine import synthesize_all_segments, unload_voxcpm2_model


def _synth_voice(sr: int, dur: float, f0: float, formants: tuple[float, float, float], amp: float = 0.35, whisper: bool = False, rng_seed: int = 0) -> np.ndarray:
    """Synthesize a realistic glottal-pulse + 3-formant vocal-tract utterance for speaker testing."""
    rng = np.random.default_rng(rng_seed)
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / float(sr)

    if whisper:
        # Breathy unvoiced whisper through the EXACT same vocal tract formants!
        exc = rng.normal(0.0, 1.0, n).astype(np.float32)
    else:
        # Sawtooth-like harmonic glottal source with subtle vibrato & prosody
        f0_t = f0 * (1.0 + 0.04 * np.sin(2.0 * np.pi * 2.1 * t) + 0.02 * np.sin(2.0 * np.pi * 5.3 * t))
        phase = np.cumsum(2.0 * np.pi * f0_t / sr)
        exc = np.zeros(n, dtype=np.float32)
        for h in range(1, 16):
            if f0 * h < sr * 0.45:
                exc += (1.0 / (h**0.85)) * np.sin(h * phase)
        exc += 0.03 * rng.normal(0.0, 1.0, n).astype(np.float32)

    # Shape excitation through the speaker's unique 3 vocal-tract formant resonators
    out = np.zeros(n, dtype=np.float32)
    gains = (1.0, 0.72, 0.42)
    bws = (110.0, 180.0, 260.0)
    for fc, g, bw in zip(formants, gains, bws):
        lo = max(90.0, fc - bw)
        hi = min(sr * 0.47, fc + bw)
        sos = butter(2, [lo / (sr * 0.5), hi / (sr * 0.5)], btype="bandpass", output="sos")
        out += g * sosfilt(sos, exc).astype(np.float32)

    # Natural syllable amplitude envelope
    env = 0.55 + 0.45 * np.abs(np.sin(2.0 * np.pi * 3.4 * t))
    fade = min(int(sr * 0.03), n // 5)
    if fade > 1:
        env[:fade] *= np.linspace(0, 1, fade)
        env[-fade:] *= np.linspace(1, 0, fade)
    out = out * env
    pk = float(np.max(np.abs(out)) + 1e-7)
    return (out / pk * amp).astype(np.float32)


def _measure_wav_f0(path: Path) -> float:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y_trim, _ = librosa.effects.trim(y, top_db=25)
    f0 = librosa.yin(y_trim, fmin=65, fmax=360, sr=sr, frame_length=1024, hop_length=256)
    e = librosa.feature.rms(y=y_trim, frame_length=1024, hop_length=256)[0]
    m = min(len(f0), len(e))
    mask = (f0[:m] > 72) & (f0[:m] < 350) & (e[:m] >= np.percentile(e[:m], 45))
    vals = f0[:m][mask]
    return round(float(np.median(vals)), 1) if len(vals) >= 3 else 0.0


def _build_timeline(sr: int, clips: list[tuple[np.ndarray, str]], gap_sec: float = 0.25) -> tuple[np.ndarray, list[Segment]]:
    chunks = []
    segs: list[Segment] = []
    cur = 0.1
    gap = np.zeros(int(sr * gap_sec), dtype=np.float32)
    chunks.append(np.zeros(int(sr * 0.1), dtype=np.float32))
    for i, (arr, txt) in enumerate(clips, start=1):
        dur = len(arr) / float(sr)
        segs.append(Segment(id=i, speaker_id="SPEAKER_0001", start=round(cur, 2), end=round(cur + dur, 2), original_text=txt, translated_text=txt, confidence=0.92))
        chunks.append(arr)
        chunks.append(gap)
        cur += dur + gap_sec
    return np.concatenate(chunks), segs


def main():
    sr = 16000
    settings = load_settings()
    assert (settings.default_tts_engine or "edge_tts") == "edge_tts", "PRIMARY engine must default to edge_tts!"

    eng_stat = get_tts_engines_status(settings)
    print("=== ENGINE MANAGER STATUS ===")
    print("  PRIMARY :", eng_stat["engines"]["edge_tts"]["role"], eng_stat["engines"]["edge_tts"]["status"])
    print("  SECONDARY:", eng_stat["engines"]["voxcpm2"]["role"], eng_stat["engines"]["voxcpm2"]["status"])
    assert eng_stat["engines"]["edge_tts"]["role"] == "PRIMARY"
    assert eng_stat["engines"]["voxcpm2"]["role"] == "SECONDARY"

    with tempfile.TemporaryDirectory(prefix="test_multi_tts_") as tmp:
        tmp_p = Path(tmp)

        # ---- TEST 1: One male speaker with 20 dialogue segments ----
        print("\n=== TEST 1: One Male Speaker (20 segments) ===")
        clips1 = [(_synth_voice(sr, 1.4, 112.0 + (i % 5) * 3.0, (460, 1180, 2450), rng_seed=i), f"Line {i}") for i in range(20)]
        y1, segs1 = _build_timeline(sr, clips1)
        w1 = tmp_p / "t1.wav"
        sf.write(str(w1), y1, sr)
        segs1, spks1 = diarize_and_match_speakers(w1, segs1, tmp_p / "v1", target_language="km", preferred_engine="edge_tts")
        print("  Detected:", [(s.speaker_id, s.gender, s.voice_character_id, s.voice_engine, s.segment_count) for s in spks1])
        assert len(spks1) == 1, f"Expected 1 male speaker, got {len(spks1)}"
        assert spks1[0].speaker_id == "SPEAKER_0001"
        assert spks1[0].gender == "male"
        assert spks1[0].voice_engine == "edge_tts"
        assert len({s.speaker_id for s in segs1}) == 1
        assert spks1[0].voice_character_id and spks1[0].voice_character_id.startswith("km_m_")

        # ---- TEST 2: One female speaker with 20 dialogue segments ----
        print("\n=== TEST 2: One Female Speaker (20 segments) ===")
        clips2 = [(_synth_voice(sr, 1.4, 224.0 + (i % 5) * 4.0, (660, 1850, 3150), rng_seed=100 + i), f"Line {i}") for i in range(20)]
        y2, segs2 = _build_timeline(sr, clips2)
        w2 = tmp_p / "t2.wav"
        sf.write(str(w2), y2, sr)
        segs2, spks2 = diarize_and_match_speakers(w2, segs2, tmp_p / "v2", target_language="km", preferred_engine="edge_tts")
        print("  Detected:", [(s.speaker_id, s.gender, s.voice_character_id, s.voice_engine, s.segment_count) for s in spks2])
        assert len(spks2) == 1, f"Expected 1 female speaker, got {len(spks2)}"
        assert spks2[0].speaker_id == "SPEAKER_0001"
        assert spks2[0].gender == "female"
        assert spks2[0].voice_character_id and spks2[0].voice_character_id.startswith("km_f_")

        # ---- TEST 3: Three Male + Three Female Speakers (6 distinct voices) ----
        print("\n=== TEST 3: Three Male + Three Female Speakers (6 speakers) ===")
        cast = [
            ("M1", 98.0, (410, 1050, 2250)),
            ("F1", 215.0, (620, 1750, 3050)),
            ("M2", 118.0, (510, 1320, 2550)),
            ("F2", 242.0, (740, 2120, 3450)),
            ("M3", 132.0, (570, 1520, 2750)),
            ("F3", 268.0, (820, 2400, 3700)),
        ]
        clips3 = []
        for rep in range(3):
            for idx, (tag, f0_v, fmts) in enumerate(cast):
                clips3.append((_synth_voice(sr, 1.5, f0_v + rep * 2.0, fmts, rng_seed=200 + rep * 10 + idx), f"{tag}_{rep}"))
        y3, segs3 = _build_timeline(sr, clips3)
        w3 = tmp_p / "t3.wav"
        sf.write(str(w3), y3, sr)
        segs3, spks3 = diarize_and_match_speakers(w3, segs3, tmp_p / "v3", target_language="km", preferred_engine="edge_tts", num_speakers=6)
        males3 = [s for s in spks3 if s.gender == "male"]
        females3 = [s for s in spks3 if s.gender == "female"]
        print("  Detected:", [(s.speaker_id, s.gender, s.voice_character_id) for s in spks3])
        assert len(spks3) == 6
        assert len(males3) == 3 and len(females3) == 3, f"Expected 3M+3F, got {len(males3)}M+{len(females3)}F"
        assert len({s.voice_character_id for s in males3}) == 3, "3 males must have 3 distinct male characters!"
        assert len({s.voice_character_id for s in females3}) == 3, "3 females must have 3 distinct female characters!"

        # ---- TEST 4: One Male Speaker Shouting and Whispering ----
        print("\n=== TEST 4: One Male Speaker Shouting & Whispering ===")
        m_formants = (465, 1200, 2480)
        clips4 = []
        for i in range(4):
            clips4.append((_synth_voice(sr, 1.5, 112.0, m_formants, amp=0.32, whisper=False, rng_seed=300 + i), f"normal_{i}"))
        for i in range(4):
            # Shouting: louder (+9dB) & higher excited pitch (+45Hz), SAME vocal tract!
            clips4.append((_synth_voice(sr, 1.5, 156.0, m_formants, amp=0.85, whisper=False, rng_seed=310 + i), f"shout_{i}"))
        for i in range(4):
            # Whispering: soft (-14dB) & breathy unvoiced, SAME vocal tract!
            clips4.append((_synth_voice(sr, 1.5, 110.0, m_formants, amp=0.09, whisper=True, rng_seed=320 + i), f"whisper_{i}"))
        y4, segs4 = _build_timeline(sr, clips4)
        w4 = tmp_p / "t4.wav"
        sf.write(str(w4), y4, sr)
        segs4, spks4 = diarize_and_match_speakers(w4, segs4, tmp_p / "v4", target_language="km", preferred_engine="edge_tts")
        print("  Detected:", [(s.speaker_id, s.gender, s.avg_pitch_hz, s.segment_count) for s in spks4])
        assert len(spks4) == 1, f"Shouting/whispering male must stay 1 speaker, got {len(spks4)}"
        assert spks4[0].speaker_id == "SPEAKER_0001"
        assert spks4[0].gender == "male"

        # ---- TEST 5: Same Speaker Returning at the End of the Video ----
        print("\n=== TEST 5: Returning Speaker Keeps Persistent SPEAKER_0001 ID ===")
        clips5 = [
            (_synth_voice(sr, 1.6, 108.0, (440, 1120, 2380), rng_seed=401), "M_start_1"),
            (_synth_voice(sr, 1.6, 111.0, (440, 1120, 2380), rng_seed=402), "M_start_2"),
            (_synth_voice(sr, 1.6, 235.0, (700, 1980, 3320), rng_seed=403), "F_mid_1"),
            (_synth_voice(sr, 1.6, 239.0, (700, 1980, 3320), rng_seed=404), "F_mid_2"),
            (_synth_voice(sr, 1.6, 109.0, (440, 1120, 2380), rng_seed=405), "M_end_1"),
            (_synth_voice(sr, 1.6, 112.0, (440, 1120, 2380), rng_seed=406), "M_end_2"),
        ]
        y5, segs5 = _build_timeline(sr, clips5)
        w5 = tmp_p / "t5.wav"
        sf.write(str(w5), y5, sr)
        segs5, spks5 = diarize_and_match_speakers(w5, segs5, tmp_p / "v5", target_language="km", preferred_engine="edge_tts")
        print("  Timeline IDs:", [(s.original_text, s.speaker_id) for s in segs5])
        assert segs5[0].speaker_id == "SPEAKER_0001"
        assert segs5[4].speaker_id == "SPEAKER_0001" and segs5[5].speaker_id == "SPEAKER_0001", "Returning speaker lost persistent ID!"
        assert segs5[2].speaker_id != segs5[0].speaker_id

        # ---- TEST 6: Generate REAL AUDIO using PRIMARY Standard TTS Engine (Edge-TTS) ----
        print("\n=== TEST 6: Real Audio Generation via PRIMARY Standard TTS (edge_tts) ===")
        proj6_dir = tmp_p / "proj6"
        (proj6_dir / "voices").mkdir(parents=True, exist_ok=True)
        (proj6_dir / "project_data").mkdir(parents=True, exist_ok=True)
        # Reuse detected male & female speakers from Test 5 (with real reference WAVs extracted!)
        spk_m = spks5[0].model_copy(update={"voice_engine": "edge_tts"})
        spk_f = spks5[1].model_copy(update={"voice_engine": "edge_tts"})
        segs6 = [
            Segment(id=1, speaker_id=spk_m.speaker_id, start=0.0, end=2.5, original_text="Hello", translated_text="សួស្តី ខ្ញុំឈ្មោះពិសិដ្ឋ ថ្ងៃនេះខ្ញុំសប្បាយចិត្តណាស់។"),
            Segment(id=2, speaker_id=spk_f.speaker_id, start=2.8, end=5.3, original_text="Hi", translated_text="ចាស សួស្តី ខ្ញុំឈ្មោះស្រីមុំ រីករាយដែលបានជួបអ្នក។"),
        ]
        proj6 = Project(
            id="test_proj_6",
            name="Test Primary TTS",
            project_dir=str(proj6_dir),
            target_language="km",
            default_tts_engine="edge_tts",
            speakers=[spk_m, spk_f],
            segments=segs6,
        )
        _, sum6 = synthesize_all_segments(
            proj6.segments, proj6.speakers, "km", proj6_dir / "voices", settings, {}, project=proj6
        )
        print("  Primary summary:", sum6)
        assert sum6["primary_segments"] == 2 and sum6["voxcpm2_segments"] == 0 and sum6["errors"] == 0
        f0_m_out = _measure_wav_f0(Path(proj6.segments[0].voice_audio_path))
        f0_f_out = _measure_wav_f0(Path(proj6.segments[1].voice_audio_path))
        print(f"  REAL AUDIO F0 CHECK: Male WAV={f0_m_out} Hz | Female WAV={f0_f_out} Hz")
        assert f0_f_out > f0_m_out + 35.0, f"Expected female audio pitch > male audio pitch + 35Hz! ({f0_f_out} vs {f0_m_out})"
        logs6 = load_generation_logs(proj6_dir)
        assert len(logs6) == 2
        assert all(r["selected_engine"] == "edge_tts" and r["validation_status"] == "ok" for r in logs6)

        # ---- TEST 7 & 8: Switch Engine for ONE Speaker to SECONDARY VoxCPM2 + Validation Guard ----
        print("\n=== TEST 7 & 8: Per-Speaker Engine Switch (VoxCPM2 Secondary) + Strict Validation ===")
        # Switch ONLY SPEAKER_0001 to VoxCPM2 (using its extracted reference WAV); SPEAKER_0002 MUST stay edge_tts!
        spk_m_vox = spk_m.model_copy(update={"voice_engine": "voxcpm2", "voxcpm_mode": "clone"})
        spk_f_stay = spk_f.model_copy()  # untouched!
        segs78 = [
            Segment(id=1, speaker_id=spk_m_vox.speaker_id, start=0.0, end=2.5, original_text="Hi", translated_text="Hello everyone, this is a VoxCPM2 cloned male voice test."),
            Segment(id=2, speaker_id=spk_f_stay.speaker_id, start=2.8, end=5.3, original_text="Hi", translated_text="ចាស សួស្តី ខ្ញុំនៅតែប្រើសំឡេងធម្មតា។"),
            # Per-segment override on SPEAKER_0001 line #3 back to edge_tts!
            Segment(id=3, speaker_id=spk_m_vox.speaker_id, start=5.6, end=7.8, original_text="Hi", translated_text="សួស្តី នេះជាការប្តូរម៉ាស៊ីនសម្រាប់តែប្រយោគមួយនេះ។", tts_engine_override="edge_tts"),
        ]
        proj78 = Project(
            id="test_proj_78",
            name="Test Multi-Engine Switch",
            project_dir=str(proj6_dir),
            target_language="km",
            default_tts_engine="edge_tts",
            speakers=[spk_m_vox, spk_f_stay],
            segments=segs78,
        )
        _, sum78 = synthesize_all_segments(
            proj78.segments, proj78.speakers, "km", proj6_dir / "voices", settings, {}, project=proj78
        )
        print("  Mixed-engine summary:", sum78)
        print("  Seg #1 (VoxCPM2):", proj78.segments[0].voice_engine_used, "|", proj78.segments[0].selection_reason)
        print("  Seg #2 (EdgeTTS):", proj78.segments[1].voice_engine_used, "|", proj78.segments[1].selection_reason)
        print("  Seg #3 (Seg Override):", proj78.segments[2].voice_engine_used, "|", proj78.segments[2].selection_reason)
        assert sum78["voxcpm2_segments"] == 1 and sum78["primary_segments"] == 2 and sum78["errors"] == 0
        assert proj78.segments[0].voice_engine_used.startswith("voxcpm2")
        assert proj78.segments[1].voice_engine_used.startswith("edge_tts")
        assert proj78.segments[2].voice_engine_used.startswith("edge_tts")
        assert spk_f_stay.voice_engine == "edge_tts", "Switching Speaker 1 changed Speaker 2!"
        assert Path(proj78.segments[0].voice_audio_path).stat().st_size > 4000

        # Validation Guard Checks (MUST block incompatible gender, unassigned, and missing reference!)
        bad_gender_spk = spk_m.model_copy(update={"gender": "male", "voice_character_id": "km_f_sreymom_natural", "voice_engine": "edge_tts"})
        bad_unassigned_spk = SpeakerProfile(speaker_id="SPEAKER_0099", display_name="Uncertain", gender="uncertain", voice_engine="edge_tts")
        bad_missing_ref = spk_m.model_copy(update={"speaker_id": "SPEAKER_0088", "voice_engine": "voxcpm2", "voxcpm_mode": "clone", "reference_audio_path": "nonexistent_ref.wav", "voice_character_id": None})
        bad_proj = Project(
            id="bad_val",
            name="Validation Test",
            project_dir=str(proj6_dir),
            target_language="km",
            speakers=[bad_gender_spk, bad_unassigned_spk, bad_missing_ref],
            segments=[
                Segment(id=10, speaker_id=bad_gender_spk.speaker_id, start=0, end=1, translated_text="test"),
                Segment(id=11, speaker_id=bad_unassigned_spk.speaker_id, start=1, end=2, translated_text="test"),
                Segment(id=12, speaker_id=bad_missing_ref.speaker_id, start=2, end=3, translated_text="test"),
                Segment(id=13, speaker_id="SPEAKER_MISSING", start=3, end=4, translated_text="test"),
            ],
        )
        val_rep = validate_project_assignments(bad_proj, settings)
        statuses = {x["segment_id"]: x["validation_status"] for x in val_rep["issues"]}
        print("  Validation guard blocks:", statuses)
        assert not val_rep["valid"]
        assert statuses[10] == "incompatible_gender"
        assert statuses[11] == "unassigned"
        assert statuses[12] == "missing_reference"
        assert statuses[13] == "missing_speaker"

        unload_voxcpm2_model()

    print("\nALL 8 SCENARIOS + REAL AUDIO F0 + VALIDATION GUARD TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
