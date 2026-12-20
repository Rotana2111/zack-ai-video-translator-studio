"""Verify 44 Voice Characters catalog, cached voice previews, Single-Voice & Multi-Voice modes."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio.config import VOICE_CHARACTERS
from studio.models import Segment, SpeakerProfile
from studio.project_manager import create_project, delete_project, ensure_project_folders, load_settings, save_project
from studio.server import app
from studio.voice_engine import build_speaker_from_character, synthesize_all_segments


def main() -> None:
    client = TestClient(app)

    # 1. Verify catalog exposed in /api/meta
    meta = client.get("/api/meta").json()
    chars = meta["voice_characters"]
    assert len(chars) == len(VOICE_CHARACTERS) and len(chars) >= 40
    by_lang = {}
    for c in chars:
        by_lang[c["language"]] = by_lang.get(c["language"], 0) + 1
    print(f"PASS: Loaded {len(chars)} voice characters across languages: {by_lang}")

    # 2. Verify live preview + instant cache hit on multiple characters
    for cid in ("km_f_bopha_warm", "km_m_veasna_deep", "en_m_christopher", "zh_f_xiaoyi"):
        r1 = client.post(f"/api/voice-characters/{cid}/preview", json={"engine": "edge_tts", "sample_text": ""})
        assert r1.status_code == 200, r1.text
        j1 = r1.json()
        wav_r = client.get(j1["audio_url"])
        assert wav_r.status_code == 200 and len(wav_r.content) > 2000
        # Second call should be instant cache hit
        r2 = client.post(f"/api/voice-characters/{cid}/preview", json={"engine": "edge_tts", "sample_text": ""})
        assert r2.status_code == 200 and r2.json()["cached"] is True
        print(f"PASS: Character '{cid}' preview verified ({len(wav_r.content)} bytes, cached replay=True)")

    # 3. Verify Single Voice Mode vs Multi-Voice Mode assignment & generation
    proj = create_project("Single_Multi_Voice_Test", "en", "km", "small", "movie_dubbing")
    try:
        folders = ensure_project_folders(Path(proj.project_dir))
        proj.segments = [
            Segment(id=1, speaker_id="SPEAKER_01", start=0.0, end=2.0, original_text="Hi", translated_text="សួស្តីអ្នកទាំងអស់គ្នា!"),
            Segment(id=2, speaker_id="SPEAKER_02", start=2.2, end=4.2, original_text="Welcome", translated_text="សូមស្វាគមន៍មកកាន់កម្មវិធី។"),
        ]
        proj.speakers = [
            SpeakerProfile(speaker_id="SPEAKER_01", display_name="Speaker 1", gender="female", voice_engine="edge_tts", fallback_voice_id="km-KH-SreymomNeural"),
            SpeakerProfile(speaker_id="SPEAKER_02", display_name="Speaker 2", gender="male", voice_engine="edge_tts", fallback_voice_id="km-KH-PisethNeural"),
        ]
        save_project(proj)

        # Apply character to speaker in Multi-Voice mode
        r_apply = client.post(
            f"/api/projects/{proj.id}/speakers/SPEAKER_01/apply-character",
            json={"character_id": "km_f_dara_bright", "voice_engine": "edge_tts"},
        )
        assert r_apply.status_code == 200
        updated_spk1 = r_apply.json()["speakers"][0]
        assert updated_spk1["voice_character_id"] == "km_f_dara_bright" and updated_spk1["pitch_shift_hz"] == 8
        print("PASS: Multi-Voice character assignment applied cleanly to SPEAKER_01")

        # Switch to Single Voice Mode & synthesize both segments with ONE voice character
        r_upd = client.put(
            f"/api/projects/{proj.id}",
            json={"voice_mode": "single", "single_voice_character_id": "km_m_veasna_deep", "single_voice_engine": "edge_tts"},
        )
        assert r_upd.status_code == 200 and r_upd.json()["voice_mode"] == "single"

        settings = load_settings()
        single_spk = build_speaker_from_character("km_m_veasna_deep", "edge_tts", "km")
        segs_out, summary = synthesize_all_segments(
            proj.segments,
            proj.speakers,
            "km",
            folders["voices"],
            settings,
            {},
            voice_mode="single",
            single_voice_speaker=single_spk,
        )
        assert summary["errors"] == 0 and len(segs_out) == 2
        assert all("Piseth" in (s.voice_engine_used or "") for s in segs_out)
        print(f"PASS: Single Voice Mode synthesized all {len(segs_out)} segments with unified character '{single_spk.display_name}'")
        print("\nALL SINGLE/MULTI VOICE & CHARACTER GALLERY TESTS PASSED!")
    finally:
        delete_project(proj.id)


if __name__ == "__main__":
    main()
