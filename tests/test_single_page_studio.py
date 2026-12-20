"""Verify the Single-Page Studio HTML/JS/CSS shell + thumbnail, selected-segment translate, and speaker regen APIs."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio.media_engine import probe_video
from studio.models import Segment, SpeakerProfile
from studio.project_manager import create_project, delete_project, load_project, save_project
from studio.server import app

VID = ROOT / "Only In Mandarin - Fresh Off The Boat - ABC (1080p, h264).mp4"
if not VID.exists():
    VID = ROOT / "temp_work" / "tmp_a8887717a5_input.mp4"


def wait_job(client: TestClient, job_id: str, timeout: float = 45.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("completed", "failed", "cancelled"):
            return j
        time.sleep(0.3)
    raise TimeoutError(f"Job {job_id} timed out")


def main() -> None:
    client = TestClient(app)

    # 1. Verify Single-Page HTML structure & static assets
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    html = r_idx.text
    for marker in (
        "top-header",
        "left-panel",
        "center-panel",
        "right-panel",
        "resizer-left",
        "resizer-right",
        "welcome-stage",
        "studio-stage",
        "workflow-bar",
        "studio-video",
        "studio-waveform",
        "context-menu",
        "audio-dock",
    ):
        assert marker in html, f"Missing single-page element: {marker}"
    assert client.get("/static/css/studio.css").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200
    assert client.get("/static/js/views.js").status_code == 200
    print("PASS: Single-page 5-zone studio HTML, CSS, and JS served cleanly")

    # 2. Verify Thumbnail, Translate Selected Segments, and Per-Speaker Regenerate
    proj = create_project("SinglePage_API_Test", "en", "km", "small", "movie_dubbing")
    try:
        proj.video = probe_video(str(VID))
        proj.segments = [
            Segment(id=1, speaker_id="SPEAKER_01", start=0.5, end=2.5, original_text="Good morning!", translated_text="UNCHANGED_1"),
            Segment(id=2, speaker_id="SPEAKER_02", start=3.0, end=5.0, original_text="Welcome to the studio.", translated_text=""),
        ]
        proj.speakers = [
            SpeakerProfile(speaker_id="SPEAKER_01", display_name="Speaker 1 (Female)", gender="female", voice_engine="edge_tts", fallback_voice_id="km-KH-SreymomNeural"),
            SpeakerProfile(speaker_id="SPEAKER_02", display_name="Speaker 2 (Male)", gender="male", voice_engine="edge_tts", fallback_voice_id="km-KH-PisethNeural"),
        ]
        save_project(proj)

        # Video thumbnail endpoint
        r_th = client.get(f"/api/projects/{proj.id}/thumbnail")
        assert r_th.status_code == 200 and r_th.headers["content-type"] == "image/jpeg" and len(r_th.content) > 2000
        print(f"PASS: Real video thumbnail generated ({len(r_th.content)} bytes JPEG)")

        # Translate ONLY segment #2
        j_tr = client.post(
            f"/api/projects/{proj.id}/translate",
            json={"target_language": "km", "force_overwrite_edited": True, "segment_ids": [2]},
        ).json()
        res_tr = wait_job(client, j_tr["job_id"])
        assert res_tr["status"] == "completed", res_tr
        reloaded = load_project(proj.id)
        assert reloaded.segments[0].translated_text == "UNCHANGED_1", "Unselected segment #1 was modified!"
        assert len(reloaded.segments[1].translated_text) > 2, "Selected segment #2 was not translated!"
        print(f"PASS: Translate Selected translated ONLY #2 -> '{reloaded.segments[1].translated_text}'")

        # Regenerate ONLY SPEAKER_02
        j_v = client.post(
            f"/api/projects/{proj.id}/generate-voices",
            json={"only_missing": False, "speaker_id": "SPEAKER_02"},
        ).json()
        res_v = wait_job(client, j_v["job_id"])
        assert res_v["status"] == "completed", res_v
        reloaded = load_project(proj.id)
        assert reloaded.segments[0].voice_audio_path is None, "SPEAKER_01 should not have been voiced!"
        assert reloaded.segments[1].voice_audio_path is not None, "SPEAKER_02 was not voiced!"
        print("PASS: Per-speaker voice regeneration voiced ONLY SPEAKER_02 cleanly")
        print("\nALL SINGLE-PAGE UI & WORKFLOW API TESTS PASSED!")
    finally:
        delete_project(proj.id)


if __name__ == "__main__":
    main()
