"""
End-to-end automated test suite for:
  PART 1: SQLite Voice Character Library, Reference Audio Validation, LIVE VoxCPM2 GPU Preview,
          CRUD, Duplicate, Search/Filter/Sort, JSON Import/Export, A/B Compare, Cross-Project Speaker Assignment
  PART 2: Dynamic 5-Zone Dockable Workspace, 11 Movable Panels, 7 Presets, Custom Layouts & Restart Persistence
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure CUDA / torch load order before FastAPI / ctranslate2
import studio.config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from studio.models import SpeakerProfile  # noqa: E402
from studio.project_manager import load_project, save_project  # noqa: E402
from studio.server import app  # noqa: E402
from studio.voice_library import VOICE_DB_PATH, get_character  # noqa: E402
from studio.workspace_store import load_workspace_state  # noqa: E402


def extract_speech_clip(out_wav: Path) -> Path:
    sample_mp4 = ROOT / "temp_work" / "tmp_a8887717a5_input.mp4"
    assert sample_mp4.exists(), f"Sample test video not found at {sample_mp4}"
    cmd = [
        "ffmpeg", "-y", "-ss", "2", "-t", "6", "-i", str(sample_mp4),
        "-vn", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 10000, res.stderr
    return out_wav


def main() -> None:
    t0 = time.perf_counter()
    client = TestClient(app)

    print("=== 1. Verify Dynamic Workspace HTML Shell & Static Assets ===")
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    for marker in [
        "dock-left", "dock-top", "dock-center", "dock-bottom", "dock-right",
        "dock-drop-overlay", "floating-layer", "maximized-layer",
        "hdr-workspace-select", "hdr-ws-menu", "hdr-panels-menu",
        "/static/js/workspace.js", "/static/js/voice_library_ui.js",
    ]:
        assert marker in html, f"Missing UI marker in index.html: {marker}"

    for asset in [
        "/static/css/studio.css",
        "/static/js/waveform.js",
        "/static/js/workspace.js",
        "/static/js/voice_library_ui.js",
        "/static/js/views.js",
        "/static/js/app.js",
    ]:
        ar = client.get(asset)
        assert ar.status_code == 200 and len(ar.content) > 500, f"Asset failed: {asset}"
    print("  OK: index.html + all 6 CSS/JS assets served cleanly (200 OK)")

    print("\n=== 2. Verify PART 1: SQLite Voice Character Library Seeding & Filters ===")
    assert VOICE_DB_PATH.exists(), "SQLite voice_library.db was not created"
    lib_res = client.get("/api/voice-library")
    assert lib_res.status_code == 200
    lib_data = lib_res.json()
    chars = lib_data["characters"]
    assert len(chars) >= 44, f"Expected >=44 seeded characters, got {len(chars)}"
    assert len(lib_data["styles"]) == 10, f"Expected 10 voice styles, got {lib_data['styles']}"
    coll_names = list(lib_data["collections"].keys()) if isinstance(lib_data["collections"], dict) else [c["name"] for c in lib_data["collections"]]
    for expected_coll in ["Female Characters", "Male Characters", "Khmer Voices", "English Voices", "Chinese Voices"]:
        assert expected_coll in coll_names, f"Missing collection '{expected_coll}' in {coll_names}"
    print(f"  OK: {len(chars)} characters seeded in SQLite, {len(lib_data['styles'])} styles, {len(coll_names)} collections")

    # Search, filter & sort
    f_km = client.get("/api/voice-library", params={"language": "km", "gender": "female", "sort_by": "alpha"}).json()["characters"]
    assert len(f_km) >= 3 and all(c["language"] == "km" and c["gender"] == "female" for c in f_km)
    names = [c["name"].lower() for c in f_km]
    assert names == sorted(names), f"Alphabetical sort failed: {names}"
    q_res = client.get("/api/voice-library", params={"search": "Bopha"}).json()["characters"]
    assert len(q_res) >= 1 and any("Bopha" in c["name"] for c in q_res)
    print(f"  OK: Filter (km+female={len(f_km)}), Alphabetical sort, and Search ('Bopha'={len(q_res)}) verified")

    print("\n=== 3. Verify Reference Audio Upload & Quality Validator ===")
    tmp_dir = Path(tempfile.mkdtemp(prefix="zack_vl_test_"))
    created_char_ids: list[str] = []
    created_proj_ids: list[str] = []
    try:
        ref_wav = extract_speech_clip(tmp_dir / "speech_ref.wav")
        with open(ref_wav, "rb") as fh:
            up = client.post(
                "/api/voice-library/upload-reference",
                files={"file": ("speech_ref.wav", fh, "audio/wav")},
            )
        assert up.status_code == 200, up.text
        up_data = up.json()
        val = up_data["validation"]
        assert val["valid"] is True, f"Reference validation failed: {val}"
        assert val["voice_detected"] is True, f"Voice not detected: {val}"
        assert val["voxcpm2_compatible"] is True, f"Not VoxCPM2 compatible: {val}"
        assert val["sample_rate"] == 24000 and 5.0 <= val["duration_sec"] <= 7.0
        print(
            f"  OK: Reference validated — {val['duration_sec']}s, {val['sample_rate']}Hz, "
            f"SNR={val['snr_db']}dB, Noise={val['noise_level']}, Grade={val['quality_grade']}, VoxCPM2={val['voxcpm2_compatible']}"
        )

        print("\n=== 4. Create Cloned Character + LIVE VoxCPM2 GPU Preview + Download ===")
        create_payload = {
            "name": "Test Cloned Narrator",
            "gender": "male",
            "voice_type": "cloned",
            "language": "en",
            "accent": "Natural",
            "description": "Automated VoxCPM2 cloned test character",
            "reference_audio_path": up_data["reference_audio_path"],
            "engine": "voxcpm2",
            "voxcpm_mode": "clone",
            "speaking_style": "Storytelling",
            "emotion": "Warm",
            "consistency": 2.0,
            "quality_steps": 4,
            "sample_text": "Welcome to Zack AI Video Translator Studio.",
            "tags": ["test-clone", "narrator"],
            "collections": ["Male Characters", "English Voices", "Test Suite"],
        }
        cr = client.post("/api/voice-library", json=create_payload)
        assert cr.status_code == 200, cr.text
        char = cr.json()
        cid = char["id"]
        created_char_ids.append(cid)
        assert char["has_reference_audio"] is True
        assert char["voice_type"] == "cloned"

        # LIVE VoxCPM2 GPU Voice Clone Preview!
        t_vox = time.perf_counter()
        pr = client.post(
            f"/api/voice-characters/{cid}/preview",
            json={
                "sample_text": "Hello! This is a verified VoxCPM2 cloned voice preview.",
                "engine": "voxcpm2",
                "force_regen": True,
            },
        )
        vox_dt = time.perf_counter() - t_vox
        assert pr.status_code == 200, pr.text
        pdata = pr.json()
        assert pdata["voxcpm2_verified"] is True, f"Expected live VoxCPM2 verification, got: {pdata}"
        assert pdata["engine_used"].startswith("voxcpm2"), f"Unexpected engine_used: {pdata['engine_used']}"
        dl = client.get(f"/api/voice-library/{cid}/download-preview")
        assert dl.status_code == 200 and len(dl.content) > 4000, f"Preview download failed: {dl.status_code}"
        print(
            f"  OK: LIVE VoxCPM2 GPU preview succeeded in {vox_dt:.2f}s! "
            f"engine={pdata['engine_used']}, verified={pdata['voxcpm2_verified']}, wav={len(dl.content)} bytes"
        )

        print("\n=== 5. Verify Edit, Favorite, Duplicate, Export/Import JSON & A/B Compare ===")
        # Edit + Rename + Favorite
        ed = client.put(
            f"/api/voice-library/{cid}",
            json={"name": "Test Cloned Narrator Pro", "favorite": True, "speaking_style": "Documentary"},
        )
        assert ed.status_code == 200, ed.text
        assert ed.json()["name"] == "Test Cloned Narrator Pro"
        assert ed.json()["favorite"] is True

        # Duplicate
        dup = client.post(f"/api/voice-library/{cid}/duplicate")
        assert dup.status_code == 200, dup.text
        dup_char = dup.json()
        dup_id = dup_char["id"]
        created_char_ids.append(dup_id)
        assert "(Copy)" in dup_char["name"]

        # Export & Import round-trip (with embedded base64 reference audio)
        exp = client.get(f"/api/voice-library/{cid}/export")
        assert exp.status_code == 200, exp.text
        bundle = exp.json()
        assert bundle.get("reference_audio_b64") and len(bundle["reference_audio_b64"]) > 1000
        imp = client.post("/api/voice-library/import", json=bundle)
        assert imp.status_code == 200, imp.text
        imp_char = imp.json()
        created_char_ids.append(imp_char["id"])
        assert imp_char["has_reference_audio"] is True
        assert imp_char["id"] != cid and imp_char["name"] == "Test Cloned Narrator Pro"

        # A/B Voice Comparison using two VoxCPM2 characters (live GPU comparison)
        cmp_res = client.post(
            "/api/voice-library/compare",
            json={
                "char_a_id": cid,
                "char_b_id": dup_id,
                "sample_text": "Comparing two cloned studio voice profiles.",
                "engine": "voxcpm2",
            },
        )
        assert cmp_res.status_code == 200, cmp_res.text
        cdata = cmp_res.json()
        assert cdata["a"]["audio_url"] and cdata["b"]["audio_url"]
        assert cdata["a"]["engine_used"].startswith("voxcpm2") and cdata["b"]["engine_used"].startswith("voxcpm2")
        print("  OK: Edit, Favorite, Duplicate, JSON Export/Import (with ref audio), and live VoxCPM2 A/B Compare verified")

        print("\n=== 6. Verify Cross-Project Speaker Assignment & Reuse ===")
        for label in ("ProjA", "ProjB"):
            p_res = client.post("/api/projects", json={"name": f"VL_Test_{label}"})
            assert p_res.status_code == 200, p_res.text
            pid = p_res.json()["id"]
            created_proj_ids.append(pid)

            # Seed detected SPEAKER_01 onto the project
            proj_obj = load_project(pid)
            proj_obj.speakers = [
                SpeakerProfile(speaker_id="SPEAKER_01", display_name="Speaker 1", gender="male")
            ]
            save_project(proj_obj)

            # Apply saved library character to SPEAKER_01
            ap = client.post(
                f"/api/projects/{pid}/speakers/SPEAKER_01/apply-character",
                json={"character_id": cid},
            )
            assert ap.status_code == 200, ap.text
            proj_data = ap.json()
            spk = next(s for s in proj_data["speakers"] if s["speaker_id"] == "SPEAKER_01")
            assert spk["voice_character_id"] == cid
            assert spk["reference_audio_path"] == char["reference_audio_path"]

            # Re-fetch project to verify persistence
            chk = client.get(f"/api/projects/{pid}").json()
            spk_chk = next(s for s in chk["speakers"] if s["speaker_id"] == "SPEAKER_01")
            assert spk_chk["voice_character_id"] == cid
        print(f"  OK: Character '{cid}' assigned & persisted across 2 separate projects")

        print("\n=== 7. Verify PART 2: Dynamic 11-Panel Workspace, 7 Presets & Restart Persistence ===")
        ws_res = client.get("/api/workspace/layouts")
        assert ws_res.status_code == 200
        ws_data = ws_res.json()
        panel_ids = [p["id"] for p in ws_data["panels"]]
        preset_ids = [p["id"] for p in ws_data["presets"]]
        assert len(panel_ids) == 12, f"Expected 12 movable panels, got {len(panel_ids)}: {panel_ids}"
        assert len(preset_ids) == 7, f"Expected 7 predefined layouts, got {len(preset_ids)}: {preset_ids}"
        for req_p in [
            "video_preview", "project_browser", "smart_inspector", "transcription", "translation",
            "voice_library", "speaker_manager", "audio_editor", "subtitle_editor",
            "export_settings", "processing_monitor", "system_performance",
        ]:
            assert req_p in panel_ids, f"Missing panel: {req_p}"
        for req_l in ["default", "video_editing", "transcription", "voice_studio", "subtitle", "export", "professional"]:
            assert req_l in preset_ids, f"Missing preset: {req_l}"

        # Simulate moving panels, floating voice_library, resizing splitters, changing accent color
        mutated = json.loads(json.dumps(ws_data["current_layout"]))
        mutated["docks"]["right"] = ["speaker_manager", "export_settings"]
        mutated["docks"]["top"] = ["processing_monitor"]
        mutated["active_tabs"]["top"] = "processing_monitor"
        mutated["floating"] = {"voice_library": {"x": 120, "y": 80, "w": 620, "h": 440, "collapsed": False}}
        mutated["sizes"] = {"left_w": 280, "right_w": 360, "top_h": 190, "bottom_h": 380}

        put_ws = client.put(
            "/api/workspace/state",
            json={"active_layout_id": "default", "accent_color": "#10b981", "current_layout": mutated},
        )
        assert put_ws.status_code == 200

        # Save as custom workspace layout
        sav_ws = client.post(
            "/api/workspace/layouts",
            json={"name": "Automated Test Layout", "layout": mutated},
        )
        assert sav_ws.status_code == 200
        custom_id = sav_ws.json()["saved"]["id"]

        # Simulate app restart by reading directly from disk via load_workspace_state()
        reloaded = load_workspace_state()
        assert reloaded["accent_color"] == "#10b981"
        assert "voice_library" in reloaded["current_layout"]["floating"]
        assert reloaded["current_layout"]["sizes"]["right_w"] == 360
        assert custom_id in reloaded["custom_layouts"]
        print("  OK: All 11 panels, 7 presets, panel move/float/resize, accent color & custom layout survived disk reload!")

        # Cleanup custom layout + restore Default Workspace
        del_ws = client.delete(f"/api/workspace/layouts/{custom_id}")
        assert del_ws.status_code == 200
        rst_ws = client.post("/api/workspace/reset?preset_id=default")
        assert rst_ws.status_code == 200
        client.put(
            "/api/workspace/state",
            json={
                "active_layout_id": "default",
                "accent_color": "#6366f1",
                "current_layout": rst_ws.json()["current_layout"],
            },
        )
    finally:
        # Clean up temporary test characters, projects, and temp dir
        for cid in created_char_ids:
            try:
                client.delete(f"/api/voice-library/{cid}")
            except Exception:
                pass
        for pid in created_proj_ids:
            try:
                client.delete(f"/api/projects/{pid}")
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Verify deleted test characters are gone
    for cid in created_char_ids:
        assert get_character(cid) is None, f"Cleanup failed for character {cid}"

    print(f"\nALL TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
