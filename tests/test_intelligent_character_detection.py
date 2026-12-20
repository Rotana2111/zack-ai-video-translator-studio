"""
Automated verification of ALL 8 required Intelligent Character Detection & Voice Assignment scenarios:
  Test 1: One male speaker
  Test 2: One female speaker
  Test 3: Three female and two male speakers (5 distinct voices -> 3F + 2M distinct library characters)
  Test 4: Multiple speakers with similar voices (close F0 pitch, distinct vocal-tract formants)
  Test 5: A speaker appearing at the beginning and returning near the end (same Speaker ID & voice)
  Test 6: Overlapping dialogue detection
  Test 7: Background music and noisy audio resilience
  Test 8: Manual reassignment, Add/Merge/Split/Delete, Uncertain speaker guard, Review Summary & Project Reload persistence
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import studio.config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from studio.models import Segment  # noqa: E402
from studio.project_manager import load_project, save_project  # noqa: E402
from studio.server import app  # noqa: E402
from studio.speaker_engine import build_review_summary, diarize_and_match_speakers  # noqa: E402

SR = 16000


def synth_voice_clip(
    f0_hz: float,
    formants: tuple[float, float, float],
    dur_sec: float = 2.2,
    seed: int = 0,
) -> np.ndarray:
    """
    Synthesize realistic formant-shaped voiced speech (glottal harmonic pulse train
    filtered through 3 vocal-tract formant resonators + natural syllabic modulation).
    """
    rng = np.random.default_rng(seed)
    n = int(SR * dur_sec)
    t = np.arange(n, dtype=np.float32) / SR

    # Natural slight pitch prosody (+/- 3% slow contour)
    f0_t = f0_hz * (1.0 + 0.03 * np.sin(2.0 * np.pi * 1.1 * t + rng.uniform(0, 6.28)))
    phase = 2.0 * np.pi * np.cumsum(f0_t) / SR

    # Glottal harmonic source (up to 18 harmonics with 1/k^0.85 spectral tilt)
    src = np.zeros(n, dtype=np.float32)
    for k in range(1, 19):
        if k * f0_hz < SR * 0.45:
            src += (np.sin(k * phase) / (k ** 0.85)).astype(np.float32)

    # Pass through 3 vocal-tract formant band-pass resonators (F1, F2, F3)
    out = np.zeros(n, dtype=np.float32)
    weights = (1.0, 0.72, 0.45)
    bws = (90.0, 140.0, 200.0)
    for f_c, bw, w in zip(formants, bws, weights):
        lo = max(80.0, f_c - bw) / (SR * 0.5)
        hi = min(SR * 0.48, f_c + bw) / (SR * 0.5)
        if lo < hi:
            sos = butter(2, [lo, hi], btype="bandpass", output="sos")
            out += (w * sosfilt(sos, src)).astype(np.float32)

    # Syllabic amplitude envelope + tiny breath noise
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.2 * t + rng.uniform(0, 3.14)) ** 2
    out = out * env + rng.normal(0.0, 0.008, n).astype(np.float32)
    peak = float(np.max(np.abs(out)) + 1e-7)
    return (out / peak) * 0.75


def build_timeline_wav(
    clips: list[tuple[float, float, np.ndarray, str]],
    out_wav: Path,
    add_bgm_noise: bool = False,
) -> list[Segment]:
    total_sec = max(e for _, e, _, _ in clips) + 0.5
    buf = np.zeros(int(total_sec * SR), dtype=np.float32)
    segs: list[Segment] = []

    for idx, (s, e, clip, text) in enumerate(clips, start=1):
        si = int(s * SR)
        ei = min(len(buf), si + len(clip))
        buf[si:ei] += clip[: ei - si]
        segs.append(Segment(id=idx, start=s, end=e, original_text=text, confidence=0.95))

    if add_bgm_noise:
        rng = np.random.default_rng(777)
        t = np.arange(len(buf), dtype=np.float32) / SR
        # Polyphonic low-mid BGM chords + ambient noise
        bgm = (
            0.10 * np.sin(2.0 * np.pi * 196.0 * t)
            + 0.08 * np.sin(2.0 * np.pi * 246.94 * t)
            + 0.07 * np.sin(2.0 * np.pi * 329.63 * t)
            + rng.normal(0.0, 0.045, len(buf))
        ).astype(np.float32)
        buf = buf + bgm

    peak = float(np.max(np.abs(buf)) + 1e-7)
    if peak > 0.95:
        buf = (buf / peak) * 0.92
    sf.write(str(out_wav), buf, SR)
    return segs


def main() -> None:
    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="zack_spk_8tests_"))
    try:
        # ------------------------------------------------------------------
        # TEST 1: One male speaker
        # ------------------------------------------------------------------
        print("=== Test 1: One Male Speaker ===")
        male_a = (112.0, (500.0, 1250.0, 2450.0))
        clips1 = [(i * 2.5, i * 2.5 + 2.1, synth_voice_clip(male_a[0], male_a[1], 2.1, seed=i), f"Male line {i+1}") for i in range(6)]
        w1 = tmp / "t1.wav"
        segs1 = build_timeline_wav(clips1, w1)
        segs1, spks1 = diarize_and_match_speakers(w1, segs1, tmp / "v1", target_language="km")
        assert len(spks1) == 1, f"Expected 1 male speaker, got {len(spks1)}"
        assert spks1[0].gender == "male" and spks1[0].confidence_level == "high"
        assert spks1[0].voice_character_id and spks1[0].assignment_status == "assigned"
        assert len({s.voice_assignment for s in segs1}) == 1
        print(f"  OK: 1 speaker ({spks1[0].gender}, {spks1[0].confidence_level} {spks1[0].gender_confidence}, char={spks1[0].assigned_character_name})")

        # ------------------------------------------------------------------
        # TEST 2: One female speaker
        # ------------------------------------------------------------------
        print("=== Test 2: One Female Speaker ===")
        fem_a = (228.0, (720.0, 1850.0, 2850.0))
        clips2 = [(i * 2.5, i * 2.5 + 2.1, synth_voice_clip(fem_a[0], fem_a[1], 2.1, seed=20 + i), f"Female line {i+1}") for i in range(6)]
        w2 = tmp / "t2.wav"
        segs2 = build_timeline_wav(clips2, w2)
        segs2, spks2 = diarize_and_match_speakers(w2, segs2, tmp / "v2", target_language="km")
        assert len(spks2) == 1, f"Expected 1 female speaker, got {len(spks2)}"
        assert spks2[0].gender == "female" and spks2[0].confidence_level == "high"
        assert spks2[0].voice_character_id and spks2[0].assignment_status == "assigned"
        assert len({s.voice_assignment for s in segs2}) == 1
        print(f"  OK: 1 speaker ({spks2[0].gender}, {spks2[0].confidence_level} {spks2[0].gender_confidence}, char={spks2[0].assigned_character_name})")

        # ------------------------------------------------------------------
        # TEST 3: Three female and two male speakers (5 distinct characters!)
        # ------------------------------------------------------------------
        print("=== Test 3: Three Female + Two Male Speakers (5 Total) ===")
        cast5 = [
            ("F1", 205.0, (680.0, 1750.0, 2700.0)),
            ("M1", 104.0, (440.0, 1100.0, 2350.0)),
            ("F2", 252.0, (820.0, 2250.0, 3200.0)),
            ("M2", 136.0, (590.0, 1520.0, 2650.0)),
            ("F3", 184.0, (540.0, 1380.0, 2950.0)),
        ]
        clips3 = []
        t_cur = 0.2
        for rep in range(3):
            for idx, (tag, f0, fmts) in enumerate(cast5):
                clips3.append((t_cur, t_cur + 2.0, synth_voice_clip(f0, fmts, 2.0, seed=100 + rep * 10 + idx), f"{tag} turn {rep+1}"))
                t_cur += 2.3
        w3 = tmp / "t3.wav"
        segs3 = build_timeline_wav(clips3, w3)
        segs3, spks3 = diarize_and_match_speakers(w3, segs3, tmp / "v3", target_language="km")
        f_spks = [s for s in spks3 if s.gender == "female"]
        m_spks = [s for s in spks3 if s.gender == "male"]
        assert len(spks3) == 5, f"Expected 5 speakers, got {len(spks3)}: {[(s.speaker_id, s.gender, s.avg_pitch_hz) for s in spks3]}"
        assert len(f_spks) == 3 and len(m_spks) == 2, f"Expected 3F+2M, got {len(f_spks)}F+{len(m_spks)}M"
        char_ids3 = [s.voice_character_id for s in spks3]
        assert len(set(char_ids3)) == 5, f"Expected 5 distinct AI characters, got {char_ids3}"
        print(f"  OK: Detected 5 speakers (3F + 2M) with 5 distinct characters: {[s.assigned_character_name for s in spks3]}")

        # ------------------------------------------------------------------
        # TEST 4: Multiple speakers with similar voices (close F0, distinct formants)
        # ------------------------------------------------------------------
        print("=== Test 4: Multiple Speakers With Similar Voices ===")
        sim_a = (208.0, (520.0, 1350.0, 2450.0))  # Warm female @ 208Hz
        sim_b = (214.0, (860.0, 2350.0, 3300.0))  # Bright female @ 214Hz (only 6Hz apart!)
        clips4 = []
        t_cur = 0.2
        for rep in range(4):
            clips4.append((t_cur, t_cur + 2.0, synth_voice_clip(sim_a[0], sim_a[1], 2.0, seed=200 + rep), f"SimA {rep}"))
            t_cur += 2.3
            clips4.append((t_cur, t_cur + 2.0, synth_voice_clip(sim_b[0], sim_b[1], 2.0, seed=250 + rep), f"SimB {rep}"))
            t_cur += 2.3
        w4 = tmp / "t4.wav"
        segs4 = build_timeline_wav(clips4, w4)
        segs4, spks4 = diarize_and_match_speakers(w4, segs4, tmp / "v4", target_language="km")
        assert len(spks4) == 2, f"Expected 2 similar-pitch speakers, got {len(spks4)}"
        assert all(s.gender == "female" for s in spks4)
        assert spks4[0].voice_character_id != spks4[1].voice_character_id
        print(f"  OK: Separated 2 similar-pitch female speakers ({spks4[0].avg_pitch_hz}Hz vs {spks4[1].avg_pitch_hz}Hz) -> 2 distinct characters")

        # ------------------------------------------------------------------
        # TEST 5: Speaker appearing at the beginning & returning near the end
        # ------------------------------------------------------------------
        print("=== Test 5: Recurring Speaker (Start & End of Video) ===")
        spk_start_end = (232.0, (740.0, 1950.0, 2900.0))
        spk_mid = (114.0, (480.0, 1200.0, 2400.0))
        clips5 = [
            (0.2, 2.4, synth_voice_clip(spk_start_end[0], spk_start_end[1], 2.2, seed=301), "Intro 1"),
            (2.6, 4.8, synth_voice_clip(spk_start_end[0], spk_start_end[1], 2.2, seed=302), "Intro 2"),
            (5.5, 7.7, synth_voice_clip(spk_mid[0], spk_mid[1], 2.2, seed=303), "Mid 1"),
            (8.0, 10.2, synth_voice_clip(spk_mid[0], spk_mid[1], 2.2, seed=304), "Mid 2"),
            (10.5, 12.7, synth_voice_clip(spk_mid[0], spk_mid[1], 2.2, seed=305), "Mid 3"),
            (13.0, 15.2, synth_voice_clip(spk_mid[0], spk_mid[1], 2.2, seed=306), "Mid 4"),
            (18.0, 20.2, synth_voice_clip(spk_start_end[0], spk_start_end[1], 2.2, seed=307), "Outro 1"),
            (20.5, 22.7, synth_voice_clip(spk_start_end[0], spk_start_end[1], 2.2, seed=308), "Outro 2"),
        ]
        w5 = tmp / "t5.wav"
        segs5 = build_timeline_wav(clips5, w5)
        segs5, spks5 = diarize_and_match_speakers(w5, segs5, tmp / "v5", target_language="km")
        assert len(spks5) == 2, f"Expected 2 recurring speakers, got {len(spks5)}"
        assert segs5[0].speaker_id == segs5[-1].speaker_id == "SPEAKER_01", "Returning speaker did not retain SPEAKER_01!"
        assert segs5[0].voice_assignment == segs5[-1].voice_assignment
        assert spks5[0].first_appearance <= 0.3 and spks5[0].last_appearance >= 22.5
        print(f"  OK: SPEAKER_01 matched at start ({spks5[0].first_appearance}s) & end ({spks5[0].last_appearance}s) with identical voice '{segs5[0].voice_assignment}'")

        # ------------------------------------------------------------------
        # TEST 6: Overlapping dialogue detection
        # ------------------------------------------------------------------
        print("=== Test 6: Overlapping Dialogue Detection ===")
        clips6 = [
            (0.2, 3.0, synth_voice_clip(225.0, (720.0, 1900.0, 2850.0), 2.8, seed=401), "Line A"),
            (2.2, 5.0, synth_voice_clip(115.0, (490.0, 1220.0, 2400.0), 2.8, seed=402), "Line B overlapping A"),
            (5.5, 8.0, synth_voice_clip(225.0, (720.0, 1900.0, 2850.0), 2.5, seed=403), "Line C clean"),
        ]
        w6 = tmp / "t6.wav"
        segs6 = build_timeline_wav(clips6, w6)
        segs6, spks6 = diarize_and_match_speakers(w6, segs6, tmp / "v6", target_language="km")
        assert segs6[0].overlap_detected is True and 2 in segs6[0].overlap_with
        assert segs6[1].overlap_detected is True and 1 in segs6[1].overlap_with
        assert segs6[2].overlap_detected is False
        print(f"  OK: Detected overlapping dialogue between #1 & #2 ({segs6[0].overlap_with} / {segs6[1].overlap_with}), #3 clean")

        # ------------------------------------------------------------------
        # TEST 7: Background music and noisy audio resilience
        # ------------------------------------------------------------------
        print("=== Test 7: Background Music & Noisy Audio ===")
        clips7 = [
            (0.2, 2.4, synth_voice_clip(235.0, (750.0, 1950.0, 2900.0), 2.2, seed=501), "Noisy F1"),
            (2.7, 4.9, synth_voice_clip(110.0, (470.0, 1180.0, 2380.0), 2.2, seed=502), "Noisy M1"),
            (5.2, 7.4, synth_voice_clip(235.0, (750.0, 1950.0, 2900.0), 2.2, seed=503), "Noisy F2"),
            (7.7, 9.9, synth_voice_clip(110.0, (470.0, 1180.0, 2380.0), 2.2, seed=504), "Noisy M2"),
        ]
        w7 = tmp / "t7.wav"
        segs7 = build_timeline_wav(clips7, w7, add_bgm_noise=True)
        segs7, spks7 = diarize_and_match_speakers(w7, segs7, tmp / "v7", target_language="km")
        assert len(spks7) == 2, f"Expected 2 speakers under BGM/noise, got {len(spks7)}"
        genders7 = sorted(s.gender for s in spks7)
        assert genders7 == ["female", "male"], f"Expected ['female', 'male'], got {genders7}"
        print(f"  OK: Cleanly separated Female & Male speakers under polyphonic BGM + noise: {[(s.speaker_id, s.gender, s.avg_pitch_hz) for s in spks7]}")

        # ------------------------------------------------------------------
        # TEST 8: Manual reassignment, Add/Merge/Split/Delete, Uncertain Guard & Reload Persistence
        # ------------------------------------------------------------------
        print("=== Test 8: Manual Reassignment, Add/Merge/Split/Delete & Persistence ===")
        client = TestClient(app)
        pid = None
        try:
            pr = client.post("/api/projects", json={"name": "Test8_SpeakerOps", "target_language": "km"})
            assert pr.status_code == 200
            pid = pr.json()["id"]

            # Seed project with Test 5's diarized results + translated text
            proj = load_project(pid)
            proj.segments = segs5
            for s in proj.segments:
                s.translated_text = f"បកប្រែ {s.original_text}"
            proj.speakers = spks5
            proj.diarization_done = True
            save_project(proj)

            # Check review summary
            rv = client.get(f"/api/projects/{pid}/review-summary").json()
            assert rv["original_speakers"] == 2 and rv["translated_segments"] == len(segs5) and rv["ready_for_dub"] is True

            # Manual Add Speaker (uncertain gender -> verify NEVER silently assigns incompatible voice!)
            add_r = client.post(f"/api/projects/{pid}/speakers/add", json={"display_name": "Mystery Voice", "gender": "uncertain"})
            assert add_r.status_code == 200
            new_id = add_r.json()["speaker"]["speaker_id"]
            rv2 = client.get(f"/api/projects/{pid}/review-summary").json()
            assert rv2["uncertain_speakers"] == 1 and rv2["ready_for_dub"] is False

            # Manual Delete the uncertain speaker
            del_r = client.delete(f"/api/projects/{pid}/speakers/{new_id}")
            assert del_r.status_code == 200
            assert len(del_r.json()["speakers"]) == 2

            # Manual Split SPEAKER_02 into 2 speakers, then Merge them back!
            sp_r = client.post(f"/api/projects/{pid}/speakers/SPEAKER_02/split", json={"segment_ids": [5, 6]})
            assert sp_r.status_code == 200
            split_id = sp_r.json()["new_speaker"]["speaker_id"]
            assert len(sp_r.json()["project"]["speakers"]) == 3

            mg_r = client.post(f"/api/projects/{pid}/speakers/merge", json={"source_speaker_id": split_id, "target_speaker_id": "SPEAKER_02"})
            assert mg_r.status_code == 200
            assert len(mg_r.json()["speakers"]) == 2

            # Manual Reassignment of SPEAKER_01 to a different Female Khmer character + Verify persistence after reload
            km_females = client.get("/api/voice-library", params={"language": "km", "gender": "female"}).json()["characters"]
            alt_f = next(c for c in km_females if c["id"] != spks5[0].voice_character_id)
            ap_r = client.post(f"/api/projects/{pid}/speakers/SPEAKER_01/apply-character", json={"character_id": alt_f["id"]})
            assert ap_r.status_code == 200

            # Re-open project from disk & verify manual override + embeddings + consistent voice survived!
            reloaded = load_project(pid)
            spk1_re = next(s for s in reloaded.speakers if s.speaker_id == "SPEAKER_01")
            assert spk1_re.voice_character_id == alt_f["id"]
            assert spk1_re.manual_override is True
            assert len(spk1_re.voice_embedding) == 16
            spk1_seg_voices = {s.voice_assignment for s in reloaded.segments if s.speaker_id == "SPEAKER_01"}
            assert len(spk1_seg_voices) == 1 and alt_f["id"] in next(iter(spk1_seg_voices))
            print(f"  OK: Manual Add/Delete/Split/Merge/Reassign, Uncertain guard & disk reload persistence verified!")
        finally:
            if pid:
                client.delete(f"/api/projects/{pid}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nALL 8 INTELLIGENT CHARACTER DETECTION TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
