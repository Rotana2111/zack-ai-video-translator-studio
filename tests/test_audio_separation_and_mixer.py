"""Live benchmark & quality verification for 3-Stem Audio Separation (HDemucs GPU FP16 + Fast HPSS) and 4-Track Mixer."""

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

import studio.config  # init CUDA DLLs
from studio.media_engine import separate_stems
from studio.models import AudioMixSettings
from studio.sync_engine import build_synchronized_mix


def _rms_db(path: Path) -> float:
    y, _ = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    rms = float(np.sqrt(np.mean(y**2) + 1e-12))
    return round(20.0 * np.log10(rms), 2)


def main():
    sample_vid = Path(r"d:\Tools\ZACK_AI_VIDEO_STUDIO\temp_work\tmp_a8887717a5_input.mp4")
    assert sample_vid.exists(), f"Missing sample video: {sample_vid}"

    with tempfile.TemporaryDirectory(prefix="sep_bench_") as tmp:
        tmp_p = Path(tmp)

        # 1. Benchmark Fast Offline Spectral + Vectorized HPSS
        t0 = time.time()
        res_fast = separate_stems(
            str(sample_vid),
            tmp_p / "fast",
            sample_rate=24000,
            use_demucs=False,
            force_recompute=True,
            separation_model="spectral_hpss",
        )
        dt_fast = time.time() - t0
        rep_f = res_fast["report"]
        print(f"=== 1. FAST SPECTRAL+HPSS (82.3s video): {dt_fast:.2f}s | method={res_fast['method']} ===")
        print("  Tracks:", {k: (v["rms_db"], f"{v['share_pct']}%") for k, v in rep_f["tracks"].items()})
        assert dt_fast < 12.0, f"Fast spectral+HPSS took too long: {dt_fast:.2f}s"

        # 2. Benchmark Neural HDemucs GPU FP16 Batched (True Dialogue / BGM / SFX Isolation)
        t1 = time.time()
        res_neural = separate_stems(
            str(sample_vid),
            tmp_p / "neural",
            sample_rate=24000,
            use_demucs=True,
            force_recompute=True,
            separation_model="hdemucs_neural",
        )
        dt_neural_cold = time.time() - t1
        print(f"\n=== 2. HDEMUCS NEURAL GPU FP16 (cold/download+run): {dt_neural_cold:.2f}s | method={res_neural['method']} ===")
        rep_n = res_neural["report"]
        print("  Tracks:", {k: (v["rms_db"], f"{v['share_pct']}%") for k, v in rep_n["tracks"].items()})

        # Measure warm cached-model GPU speed (what user experiences every time!)
        t2 = time.time()
        res_warm = separate_stems(
            str(sample_vid),
            tmp_p / "neural_warm",
            sample_rate=24000,
            use_demucs=True,
            force_recompute=True,
            separation_model="hdemucs_neural",
        )
        dt_neural_warm = time.time() - t2
        print(f"  [WARM GPU SPEED] 82.3s video separated in {dt_neural_warm:.2f}s ({82.3 / max(0.1, dt_neural_warm):.1f}x real-time!)")
        assert res_warm["method"] == "hdemucs_neural", f"Expected hdemucs_neural, got {res_warm['method']}"

        # 3. Verify Track 1 (Original Dialogue), Track 3 (BGM), Track 4 (SFX) independently control the mix & preview is instant!
        stems = res_warm
        print("\n=== 3. VERIFY TRACK 1 / 3 / 4 MIXER CONTROLS & INSTANT PREVIEW SPEED ===")

        def _mix_case(label: str, cfg: AudioMixSettings):
            tm0 = time.time()
            out_w = tmp_p / f"mix_{label}.wav"
            _, st = build_synchronized_mix([], stems, cfg, out_w, sample_rate=24000, clip_start_sec=10.0, clip_end_sec=30.0)
            dt_m = time.time() - tm0
            db = _rms_db(out_w)
            print(f"  [{label:14s}] {dt_m*1000:5.0f}ms | rms={db:6.2f} dB | peaks={st['track_peaks_db']}")
            assert dt_m < 1.5, f"Windowed preview too slow ({dt_m:.2f}s)!"
            return db, st

        db_all_off, _ = _mix_case(
            "ALL_OFF",
            AudioMixSettings(original_vocals_enabled=False, bgm_enabled=False, sfx_enabled=False, dub_voice_enabled=False),
        )
        db_voc_only, st_voc = _mix_case(
            "T1_DIALOGUE",
            AudioMixSettings(original_vocals_enabled=True, original_vocals_volume=1.0, bgm_enabled=False, sfx_enabled=False, dub_voice_enabled=False),
        )
        db_bgm_only, st_bgm = _mix_case(
            "T3_BGM",
            AudioMixSettings(original_vocals_enabled=False, bgm_enabled=True, bgm_volume=1.0, sfx_enabled=False, dub_voice_enabled=False),
        )
        db_sfx_only, st_sfx = _mix_case(
            "T4_SFX",
            AudioMixSettings(original_vocals_enabled=False, bgm_enabled=False, sfx_enabled=True, sfx_volume=1.0, dub_voice_enabled=False),
        )
        db_bgm_muted, _ = _mix_case(
            "T3_BGM_MUTED",
            AudioMixSettings(original_vocals_enabled=False, bgm_enabled=True, bgm_muted=True, bgm_volume=1.0, sfx_enabled=False, dub_voice_enabled=False),
        )
        db_solo_sfx, _ = _mix_case(
            "SOLO_T4_SFX",
            AudioMixSettings(original_vocals_enabled=True, original_vocals_volume=1.0, bgm_enabled=True, bgm_volume=1.0, sfx_enabled=True, sfx_volume=1.0, solo_track="sfx", dub_voice_enabled=False),
        )

        assert db_all_off < -60.0, f"All-off should be silent, got {db_all_off}"
        assert db_voc_only > -35.0, f"Track 1 Original Dialogue too quiet: {db_voc_only}"
        assert db_bgm_only > -50.0, f"Track 3 BGM silent: {db_bgm_only}"
        assert db_sfx_only > -50.0, f"Track 4 SFX silent: {db_sfx_only}"
        assert db_bgm_muted < -60.0, f"Muted BGM leaked audio: {db_bgm_muted}"
        assert abs(db_solo_sfx - db_sfx_only) < 0.3, f"Solo SFX mismatch: {db_solo_sfx} vs {db_sfx_only}"

        print("\nALL 3-STEM SEPARATION & 4-TRACK MIXER CHECKS PASSED!")


if __name__ == "__main__":
    main()
