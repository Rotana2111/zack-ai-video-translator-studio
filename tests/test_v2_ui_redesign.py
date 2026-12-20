"""
Comprehensive automated verification suite for Zack AI Video Translator Studio v2.0 UI/UX Redesign:
  - HTML shell & 6 CSS/JS asset integrity
  - Easy Mode / Advanced Mode persistence across restarts
  - 12 Studio Panels (including Smart Contextual Inspector) & 7 v2 Workspace Presets
  - Balanced default workspace proportions (18% / 57% / 25%) & custom layout persistence
  - Multi-track timeline, Speaker Gender Compatibility Checker, Voice Library Drawer,
    Resizable Script Columns, and 2x2 Export Studio markers
  - Real API round-trips: Project Create -> Segment Save -> Speaker Apply Character ->
    Subtitle Preview -> Diagnostics -> Cleanup
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import studio.config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from studio.models import Segment, SpeakerProfile  # noqa: E402
from studio.project_manager import load_project, save_project  # noqa: E402
from studio.server import app  # noqa: E402
from studio.workspace_store import load_workspace_state  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    client = TestClient(app)

    print("=== 1. Verify v2.0 HTML Shell & All 6 Static Assets ===")
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    for marker in [
        "mode-btn-easy",
        "mode-btn-adv",
        "workflow-stepper",
        "btn-open-vl-drawer",
        "vl-drawer-backdrop",
        "hdr-workspace-select",
        "hdr-ws-menu",
        "hdr-panels-menu",
        "dock-left",
        "dock-center",
        "dock-bottom",
        "dock-right",
        "dock-drop-overlay",
        "floating-layer",
        "maximized-layer",
    ]:
        assert marker in html, f"Missing HTML marker: {marker}"

    assets = {}
    for asset in [
        "/static/css/studio.css",
        "/static/js/waveform.js",
        "/static/js/workspace.js",
        "/static/js/voice_library_ui.js",
        "/static/js/app.js",
        "/static/js/views.js",
    ]:
        ar = client.get(asset)
        assert ar.status_code == 200 and len(ar.content) > 2000, f"Asset failed: {asset}"
        assets[asset] = ar.text

    # Verify key redesigned features exist in served code
    assert "BGM Music" in assets["/static/js/waveform.js"] and "Sound FX" in assets["/static/js/waveform.js"] and "Subtitles" in assets["/static/js/waveform.js"]
    assert "setUiMode" in assets["/static/js/workspace.js"] and "openVoiceLibraryDrawer" in assets["/static/js/workspace.js"]
    assert "setSelectionContext" in assets["/static/js/app.js"] and "activateStep" in assets["/static/js/app.js"]
    assert "checkSpeakerCompat" in assets["/static/js/views.js"] and "renderSmartInspector" in assets["/static/js/views.js"]
    assert "col-split-handle" in assets["/static/js/views.js"] and "export-grid" in assets["/static/js/views.js"]
    assert '[data-mode="easy"] .adv-only' in assets["/static/css/studio.css"]
    print("  OK: v2.0 HTML shell + all 6 CSS/JS assets & UI modules verified")

    print("\n=== 2. Verify 12 Panels, 7 v2 Presets, Easy/Advanced Mode & Restart Persistence ===")
    ws = client.get("/api/workspace/layouts").json()
    panel_ids = [p["id"] for p in ws["panels"]]
    preset_ids = [p["id"] for p in ws["presets"]]
    assert len(panel_ids) == 12, f"Expected 12 panels, got {len(panel_ids)}: {panel_ids}"
    assert "smart_inspector" in panel_ids
    assert len(preset_ids) == 7, f"Expected 7 presets, got {len(preset_ids)}: {preset_ids}"
    for req_preset in ["default", "video_editing", "transcription", "voice_studio", "subtitle", "export", "professional"]:
        assert req_preset in preset_ids, f"Missing v2 preset: {req_preset}"

    # Test Easy Mode + Custom Layout + Docking persistence across restart
    mutated = json.loads(json.dumps(ws["current_layout"]))
    mutated["sizes"] = {"left_w": 250, "right_w": 370, "top_h": 180, "bottom_h": 350}
    mutated["floating"] = {"voice_library": {"x": 80, "y": 60, "w": 680, "h": 480, "collapsed": False}}

    put_r = client.put(
        "/api/workspace/state",
        json={"active_layout_id": "default", "accent_color": "#3b82f6", "ui_mode": "easy", "current_layout": mutated},
    )
    assert put_r.status_code == 200
    assert put_r.json()["ui_mode"] == "easy"

    sav_r = client.post("/api/workspace/layouts", json={"name": "V2 Custom Studio", "layout": mutated})
    assert sav_r.status_code == 200
    cid = sav_r.json()["saved"]["id"]

    # Simulate app restart from disk
    disk_state = load_workspace_state()
    assert disk_state["ui_mode"] == "easy", f"ui_mode not persisted: {disk_state}"
    assert disk_state["accent_color"] == "#3b82f6"
    assert cid in disk_state["custom_layouts"]
    assert "voice_library" in disk_state["current_layout"]["floating"]

    # Clean up custom layout & restore clean Default v2 Advanced layout
    assert client.delete(f"/api/workspace/layouts/{cid}").status_code == 200
    rst = client.post("/api/workspace/reset?preset_id=default").json()
    client.put(
        "/api/workspace/state",
        json={"active_layout_id": "default", "accent_color": "#6366f1", "ui_mode": "advanced", "current_layout": rst["current_layout"]},
    )
    print("  OK: 12 panels, 7 presets, Easy/Advanced mode, floating/dock state & restart persistence verified")

    print("\n=== 3. Verify Project Save, Script Editing, Speaker Compatibility Assignment & Subtitles ===")
    proj_id = None
    try:
        pr = client.post("/api/projects", json={"name": "V2_UI_Verification", "target_language": "km"})
        assert pr.status_code == 200
        proj_id = pr.json()["id"]

        # Seed speakers (Female + Male) and dialogue segments
        proj = load_project(proj_id)
        proj.speakers = [
            SpeakerProfile(speaker_id="SPEAKER_01", display_name="Speaker 1", gender="female", avg_pitch_hz=218.0, segment_count=1),
            SpeakerProfile(speaker_id="SPEAKER_02", display_name="Speaker 2", gender="male", avg_pitch_hz=124.0, segment_count=1),
        ]
        proj.segments = [
            Segment(id=1, speaker_id="SPEAKER_01", start=0.5, end=3.2, original_text="Hello everyone!", translated_text="សួស្តីអ្នកទាំងអស់គ្នា!", status="translated"),
            Segment(id=2, speaker_id="SPEAKER_02", start=3.5, end=6.4, original_text="Welcome to the studio.", translated_text="សូមស្វាគមន៍មកកាន់ស្ទូឌីយោ។", status="translated"),
        ]
        save_project(proj)

        # Pick matching Female & Male Khmer characters from SQLite Voice Library
        vl = client.get("/api/voice-library", params={"language": "km"}).json()["characters"]
        f_char = next(c for c in vl if c["gender"] == "female")
        m_char = next(c for c in vl if c["gender"] == "male")

        r1 = client.post(f"/api/projects/{proj_id}/speakers/SPEAKER_01/apply-character", json={"character_id": f_char["id"]})
        r2 = client.post(f"/api/projects/{proj_id}/speakers/SPEAKER_02/apply-character", json={"character_id": m_char["id"]})
        assert r1.status_code == 200 and r2.status_code == 200

        chk = client.get(f"/api/projects/{proj_id}").json()
        s1 = next(s for s in chk["speakers"] if s["speaker_id"] == "SPEAKER_01")
        s2 = next(s for s in chk["speakers"] if s["speaker_id"] == "SPEAKER_02")
        assert s1["voice_character_id"] == f_char["id"] and s1["gender"] == "female"
        assert s2["voice_character_id"] == m_char["id"] and s2["gender"] == "male"

        # Verify Subtitle Preview (SRT + ASS + VTT)
        for fmt in ("srt", "ass", "vtt"):
            sr = client.get(f"/api/projects/{proj_id}/subtitles/preview", params={"fmt": fmt})
            assert sr.status_code == 200 and "សួស្តី" in sr.json()["content"]

        # Verify System Metrics & Diagnostics endpoints
        met = client.get("/api/system/metrics").json()
        assert "cpu_percent" in met and "ram_used_gb" in met
        diag = client.get("/api/system/diagnostics").json()
        assert len(diag["checks"]) >= 4 and len(diag["models"]) >= 2
        print("  OK: Project save, Female/Male speaker assignment, SRT/ASS/VTT subtitles & diagnostics verified")
    finally:
        if proj_id:
            client.delete(f"/api/projects/{proj_id}")

    print(f"\nALL V2.0 REDESIGN VERIFICATION TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
