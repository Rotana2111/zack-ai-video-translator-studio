"""Verify natural script-fitting voice sync, inline preview APIs, and Original Voice / Source FX toggles."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio.media_engine import probe_video, separate_stems
from studio.models import AudioMixSettings, Segment, SpeakerProfile
from studio.project_manager import create_project, delete_project, ensure_project_folders, save_project
from studio.server import app
from studio.sync_engine import build_synchronized_mix
from studio.voice_engine import _compute_adaptive_edge_rate

VID = ROOT / "Only In Mandarin - Fresh Off The Boat - ABC (1080p, h264).mp4"
if not VID.exists():
    VID = ROOT / "temp_work" / "tmp_a8887717a5_input.mp4"


def main() -> None:
    proj = create_project("VoiceFit_Toggle_Test", "zh-CN", "km", "small", "movie_dubbing")
    try:
        folders = ensure_project_folders(Path(proj.project_dir))
        proj.video = probe_video(str(VID))
        stems = separate_stems(str(VID), folders["audio"], 24000, use_demucs=False, force_recompute=True)
        proj.segments = [
            Segment(
                id=1,
                speaker_id="SPEAKER_01",
                start=1.5,
                end=4.0,
                original_text="Hello",
                translated_text="សួស្តី នេះជាការសាកល្បងសំឡេងធម្មជាតិ។",
            )
        ]
        proj.speakers = [
            SpeakerProfile(
                speaker_id="SPEAKER_01",
                display_name="Speaker 1 (Female)",
                gender="female",
                voice_engine="edge_tts",
                fallback_voice_id="km-KH-SreymomNeural",
            )
        ]
        save_project(proj)

        # 1. Adaptive natural rate calculation
        r_short = _compute_adaptive_edge_rate("សួស្តី", proj.segments[0], 0)
        r_long = _compute_adaptive_edge_rate("សួស្តី " * 14, proj.segments[0], 0)
        assert r_long > r_short and 0 < r_long <= 22, f"Unexpected rates: {r_short} vs {r_long}"
        print(f"PASS: Adaptive rate fit -> short={r_short:+d}%, long={r_long:+d}%")

        # 2. Speaker Target Voice Preview API with custom script text
        client = TestClient(app)
        resp = client.post(
            f"/api/projects/{proj.id}/speakers/SPEAKER_01/preview-target",
            json={"sample_text": "សួស្តី នេះជាសំឡេងសាកល្បង!"},
        )
        assert resp.status_code == 200, resp.text
        j = resp.json()
        assert j["audio_url"].startswith("/api/media/stream")
        stream_r = client.get(j["audio_url"])
        assert stream_r.status_code == 200 and len(stream_r.content) > 2000
        eng_used = j["engine_used"]
        print(f"PASS: Speaker voice preview API works ({eng_used}, {len(stream_r.content)} bytes)")

        proj.segments[0].voice_audio_path = str(folders["preview"] / "preview_speaker_01.wav")
        save_project(proj)

        # 3. Original Voice ON vs OFF & Source FX (SFX) ON vs OFF produce distinct mixes
        mix_all_off = folders["preview"] / "m_off.wav"
        mix_voc_on = folders["preview"] / "m_voc.wav"
        mix_sfx_on = folders["preview"] / "m_sfx.wav"

        build_synchronized_mix(
            proj.segments,
            stems,
            AudioMixSettings(
                original_audio_enabled=False,
                original_vocals_enabled=False,
                bgm_enabled=False,
                sfx_enabled=False,
                dub_voice_enabled=True,
            ),
            mix_all_off,
            24000,
            0,
            10,
        )
        build_synchronized_mix(
            proj.segments,
            stems,
            AudioMixSettings(
                original_audio_enabled=False,
                original_vocals_enabled=True,
                original_vocals_volume=0.8,
                bgm_enabled=False,
                sfx_enabled=False,
                dub_voice_enabled=True,
            ),
            mix_voc_on,
            24000,
            0,
            10,
        )
        build_synchronized_mix(
            proj.segments,
            stems,
            AudioMixSettings(
                original_audio_enabled=False,
                original_vocals_enabled=False,
                bgm_enabled=False,
                sfx_enabled=True,
                sfx_volume=0.9,
                dub_voice_enabled=True,
            ),
            mix_sfx_on,
            24000,
            0,
            10,
        )

        a_off, _ = sf.read(str(mix_all_off))
        a_voc, _ = sf.read(str(mix_voc_on))
        a_sfx, _ = sf.read(str(mix_sfx_on))
        diff_voc = float(np.mean(np.abs(a_voc - a_off)))
        diff_sfx = float(np.mean(np.abs(a_sfx - a_off)))
        assert diff_voc > 0.002, f"Original voice toggle had no effect: {diff_voc}"
        assert diff_sfx > 0.001, f"Source FX toggle had no effect: {diff_sfx}"
        print(f"PASS: Original Voice ON/OFF delta={diff_voc:.4f} | Source FX ON/OFF delta={diff_sfx:.4f}")

        # 4. 15s Synchronized Preview Mix API
        pm = client.post(f"/api/projects/{proj.id}/audio/preview-mix", json={"start_sec": 0, "end_sec": 15})
        assert pm.status_code == 200, pm.text
        stats = pm.json()["stats"]
        print(f"PASS: 15s Synchronized Mix Preview API works -> {stats}")
        print("\nALL VOICE FIT, PREVIEW & STEM TOGGLE TESTS PASSED!")
    finally:
        delete_project(proj.id)


if __name__ == "__main__":
    main()
