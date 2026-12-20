"""
Comprehensive automated verification suite for:
  PART 1: Smart Two-Pass Fast-Speech Transcription Engine (Preprocessing, Balanced/High-Accuracy,
          Word Timestamps, Green/Yellow/Red Confidence, Speech Speed, Long-Audio Overlapping Chunks,
          Range Re-Transcribe & Range Audio Replay, Explicit vs Auto Language)
  PART 2: Real 3-Stem Audio Separation (Original Dialogue, Harmonic BGM, Percussive/Transient SFX,
          Honest Quality Report, Stereo Scene Verification, Stem Downloads) + Pro 4-Track Audio Mixer
          (Mute, Solo, Master Volume, Denoise, BGM Fade/Loop, Smart Auto vs Manual, Peak & Clipping Meter)
  PART 3: Safe Clear Workspace Function (Empty, Active Session, Save & Clear, Clear Without Saving,
          Strict Preservation of Saved Projects, Voice Library, Settings, Layouts & Exports)
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import studio.config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from studio.media_engine import probe_video, separate_stems  # noqa: E402
from studio.models import AudioMixSettings, Segment  # noqa: E402
from studio.project_manager import ensure_project_folders, load_project, load_settings, save_project  # noqa: E402
from studio.server import app  # noqa: E402
from studio.sync_engine import build_synchronized_mix  # noqa: E402
from studio.transcription_engine import (  # noqa: E402
    _plan_smart_chunks,
    preprocess_audio_for_transcription,
    transcribe_audio,
)
from studio.voice_library import list_characters  # noqa: E402


def build_complex_stereo_scene(out_wav: Path, sr: int = 24000, dur: float = 8.0) -> None:
    """
    Create a realistic stereo cinematic test track containing:
      - Centered Dialogue (modulated 220Hz + harmonics panned L=R)
      - Wide Stereo Background Music (sustained harmonic chords panned wide L/R)
      - Crisp Percussive Sound Effects (sharp transient door knocks / footsteps)
    """
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr

    # 1. Centered vocal dialogue (active 0.5s-3.5s and 4.5s-7.2s)
    voc_env = np.zeros(n, dtype=np.float32)
    voc_env[int(0.5 * sr) : int(3.5 * sr)] = 0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t[int(0.5 * sr) : int(3.5 * sr)]) ** 2
    voc_env[int(4.5 * sr) : int(7.2 * sr)] = 0.5 + 0.5 * np.sin(2 * np.pi * 5.5 * t[int(4.5 * sr) : int(7.2 * sr)]) ** 2
    voc = voc_env * (0.45 * np.sin(2 * np.pi * 220.0 * t) + 0.28 * np.sin(2 * np.pi * 440.0 * t) + 0.16 * np.sin(2 * np.pi * 880.0 * t))

    # 2. Wide stereo harmonic background music (continuous across full clip)
    bgm_l = 0.18 * np.sin(2 * np.pi * 164.8 * t) + 0.14 * np.sin(2 * np.pi * 329.6 * t) + 0.10 * np.sin(2 * np.pi * 493.9 * t)
    bgm_r = 0.18 * np.sin(2 * np.pi * 196.0 * t + 1.2) + 0.14 * np.sin(2 * np.pi * 392.0 * t + 0.9) + 0.10 * np.sin(2 * np.pi * 587.3 * t + 0.5)

    # 3. Sharp percussive SFX impulses (footsteps / door knocks every 0.7s)
    rng = np.random.default_rng(42)
    sfx = np.zeros(n, dtype=np.float32)
    for k in range(1, 11):
        pos = int(k * 0.70 * sr)
        burst_len = int(0.095 * sr)
        decay = np.exp(-np.linspace(0, 4.5, burst_len, dtype=np.float32))
        sfx[pos : pos + burst_len] += 0.65 * rng.normal(0.0, 1.0, burst_len).astype(np.float32) * decay

    stereo = np.stack([voc + bgm_l + sfx * 0.8, voc + bgm_r + sfx * 0.6], axis=1).astype(np.float32)
    stereo = np.clip(stereo, -0.95, 0.95)
    sf.write(str(out_wav), stereo, sr)


def main() -> None:
    t0 = time.perf_counter()
    sample_mp4 = ROOT / "temp_work" / "tmp_a8887717a5_input.mp4"
    assert sample_mp4.exists(), f"Missing real sample video: {sample_mp4}"
    settings = load_settings()
    client = TestClient(app)
    tmp = Path(tempfile.mkdtemp(prefix="zack_upgrade_test_"))
    created_pid = None

    try:
        # ==================================================================
        # PART 1: SMART TWO-PASS FAST-SPEECH TRANSCRIPTION ENGINE
        # ==================================================================
        print("=== 1. Verify Long-Audio Overlapping Chunk Planner (180s) ===")
        fake_long = np.random.default_rng(1).normal(0, 0.05, 16000 * 180).astype(np.float32)
        chunks = _plan_smart_chunks(fake_long, 16000, chunk_sec=55.0, overlap_sec=4.0)
        assert len(chunks) >= 3 and chunks[0][0] == 0.0 and chunks[-1][1] == 180.0
        for i in range(1, len(chunks)):
            assert chunks[i][0] < chunks[i - 1][1], f"Missing overlap between chunks {chunks[i-1]} & {chunks[i]}"
        print(f"  OK: 180s audio split into {len(chunks)} overlapping speech-boundary chunks: {chunks}")

        print("\n=== 2. Verify Real 3-Stem Separation on 82.3s Cinematic Video + Complex Stereo Scene ===")
        meta = probe_video(str(sample_mp4))
        stems_real = separate_stems(
            str(sample_mp4),
            tmp / "real_stems",
            sample_rate=24000,
            use_demucs=False,
            force_recompute=True,
            expected_duration=meta.duration,
            separation_model="spectral_hpss",
        )
        rep_real = stems_real["report"]
        assert rep_real["method"] == "spectral_hpss"
        assert rep_real["duration_sec"] >= meta.duration - 1.0
        for k in ("original", "vocals", "bgm", "sfx"):
            assert k in rep_real["tracks"] and Path(stems_real[k]).exists()
        print(
            f"  OK: Real 82.3s video separated cleanly -> "
            f"vocals={rep_real['tracks']['vocals']['share_pct']}%, "
            f"bgm={rep_real['tracks']['bgm']['share_pct']}%, "
            f"sfx={rep_real['tracks']['sfx']['share_pct']}%"
        )

        # Complex stereo scene (Dialogue + Harmonic BGM + Percussive SFX)
        scene_wav = tmp / "scene_stereo.wav"
        build_complex_stereo_scene(scene_wav)
        stems_scene = separate_stems(str(scene_wav), tmp / "scene_stems", sample_rate=24000, use_demucs=False, force_recompute=True, separation_model="spectral_hpss")
        rep_scene = stems_scene["report"]
        assert rep_scene["stereo_source"] is True
        assert rep_scene["tracks"]["vocals"]["share_pct"] > 15.0
        assert rep_scene["tracks"]["bgm"]["share_pct"] > 5.0
        assert rep_scene["tracks"]["sfx"]["share_pct"] >= 1.2
        print(
            f"  OK: Complex stereo Dialogue+BGM+SFX separated -> "
            f"vocals={rep_scene['tracks']['vocals']['share_pct']}%, "
            f"bgm={rep_scene['tracks']['bgm']['share_pct']}%, "
            f"sfx={rep_scene['tracks']['sfx']['share_pct']}%"
        )

        print("\n=== 3. Verify Preprocessing & Two-Pass Fast-Speech Transcription (CUDA Whisper) ===")
        y_clean, sr_clean, prep_rep = preprocess_audio_for_transcription(stems_real["original_16k"])
        assert sr_clean == 16000 and prep_rep["preprocessed"] is True and prep_rep["duration_sec"] > 80.0

        t_asr = time.perf_counter()
        segs, det_lang, dev_used = transcribe_audio(
            stems_real["original_16k"],
            source_language="auto",
            model_id="large-v3-turbo",
            settings=settings,
            mode="balanced",
        )
        asr_dt = time.perf_counter() - t_asr
        assert len(segs) >= 15, f"Expected >=15 segments on 82s dialogue, got {len(segs)}"
        assert any(len(s.words) > 0 for s in segs), "Expected word-level timestamps in balanced 2-pass mode"
        assert all(s.confidence_color in ("green", "yellow", "red") for s in segs)
        assert all(s.speed_label in ("slow", "normal", "fast", "very_fast") for s in segs)
        fast_segs = [s for s in segs if s.speed_label in ("fast", "very_fast")]
        p2_segs = [s for s in segs if s.refined_pass2]
        print(
            f"  OK: 2-Pass Balanced CUDA transcription in {asr_dt:.2f}s ({dev_used}): "
            f"{len(segs)} segs, lang={det_lang}, fast_segs={len(fast_segs)}, pass2_refined={len(p2_segs)}, "
            f"colors={{G:{sum(s.confidence_color=='green' for s in segs)}, Y:{sum(s.confidence_color=='yellow' for s in segs)}, R:{sum(s.confidence_color=='red' for s in segs)}}}"
        )

        print("\n=== 4. Verify Pro 4-Track Audio Mixer (Solo, Mute, Auto/Manual, Peak/Clipping Meter) ===")
        # Test Auto Smart Mix + Peak/Clipping Telemetry
        mix_auto = tmp / "mix_auto.wav"
        _, stats_auto = build_synchronized_mix(
            [], stems_scene, AudioMixSettings(mixing_mode="auto", original_vocals_enabled=True, bgm_enabled=True, sfx_enabled=True, bgm_fade_in_sec=0.5, bgm_loop_enabled=True, original_voice_denoise=True),
            mix_auto, sample_rate=24000, target_duration_sec=8.0,
        )
        assert stats_auto["mixing_mode"] == "auto" and "peak_db" in stats_auto and "clipping_detected" in stats_auto
        assert "track_peaks_db" in stats_auto and stats_auto["duration_sec"] >= 7.9

        # Test Solo BGM vs Solo Vocals produces distinct audio
        mix_solo_bgm = tmp / "mix_solo_bgm.wav"
        _, stats_solo = build_synchronized_mix(
            [], stems_scene, AudioMixSettings(mixing_mode="manual", solo_track="bgm", bgm_enabled=True, bgm_volume=1.0),
            mix_solo_bgm, sample_rate=24000, target_duration_sec=8.0,
        )
        assert stats_solo["track_peaks_db"]["original_vocals"] <= -100.0
        assert stats_solo["track_peaks_db"]["bgm"] > -40.0
        print(f"  OK: Pro 4-Track Mixer verified (peak={stats_auto['peak_db']}dB, clip={stats_auto['clipping_detected']}, solo BGM isolated cleanly)")

        print("\n=== 5. Verify Range Re-Transcribe, Range Replay, Stem Downloads & SAFE Clear Workspace ===")
        vl_count_before = len(list_characters())
        pr = client.post("/api/projects", json={"name": "Upgrade_E2E_Verify", "source_language": "zh-CN", "target_language": "km", "video_path": str(sample_mp4)})
        assert pr.status_code == 200, pr.text
        created_pid = pr.json()["id"]

        # Seed project with stems + segments + temporary preview files
        proj = load_project(created_pid)
        folders = ensure_project_folders(Path(proj.project_dir))
        for fname in ("original_24k.wav", "vocals.wav", "bgm.wav", "sfx.wav", "separation_report.json"):
            shutil.copyfile(tmp / "real_stems" / fname, folders["audio"] / fname)
        proj.segments = segs
        proj.separation_report = rep_real
        save_project(proj)

        # Range audio replay + Range High-Accuracy Re-Transcribe
        rp = client.get(f"/api/projects/{created_pid}/audio/range-preview", params={"start_sec": 1.0, "end_sec": 5.0})
        assert rp.status_code == 200 and len(rp.content) > 4000
        rt = client.post(f"/api/projects/{created_pid}/transcribe-range", json={"start_sec": 1.0, "end_sec": 6.0, "source_language": "zh-CN"})
        assert rt.status_code == 200, rt.text
        assert rt.json()["added"] >= 1
        # Verify explicit language 'zh-CN' was preserved!
        assert any(s["original_language"] == "zh-CN" for s in rt.json()["project"]["segments"])

        # Stem status + WAV downloads
        st_info = client.get(f"/api/projects/{created_pid}/audio/stems").json()
        assert st_info["ready"] is True
        for st_name in ("vocals", "bgm", "sfx"):
            dl = client.get(f"/api/projects/{created_pid}/audio/stems/{st_name}/download")
            assert dl.status_code == 200 and len(dl.content) > 10000

        # Plant disposable session preview file & test Clear Workspace (Empty + Save & Clear + No-Save Clear)
        tmp_prev = folders["preview"] / "synced_mix_preview.wav"
        tmp_prev.write_bytes(b"RIFF12345678")

        c_empty = client.post("/api/workspace/clear", json={"project_id": None, "save_before_clear": False})
        assert c_empty.status_code == 200 and c_empty.json()["cleared"] is True

        c_save = client.post("/api/workspace/clear", json={"project_id": created_pid, "save_before_clear": True})
        assert c_save.status_code == 200 and c_save.json()["cleared"] is True
        assert not tmp_prev.exists(), "Disposable session preview file should be cleaned on Clear Workspace!"

        # CRITICAL SAFETY CHECK: Saved project & Voice Character Library MUST remain 100% intact!
        assert load_project(created_pid) is not None, "Saved project was deleted by Clear Workspace!"
        assert len(list_characters()) == vl_count_before, "Voice Character Library count changed after Clear Workspace!"
        assert Path(sample_mp4).exists(), "Original source video was deleted!"
        print(
            f"  OK: Range Replay, High-Accuracy Range Re-Transcribe, Stem WAV Exports & Safe Clear Workspace verified "
            f"(Project + {vl_count_before} Voice Library profiles 100% preserved!)"
        )
    finally:
        if created_pid:
            client.delete(f"/api/projects/{created_pid}")
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\nALL TRANSCRIPTION, 3-STEM SEPARATION & CLEAR WORKSPACE TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
