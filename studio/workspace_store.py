"""
Persistent Desktop Workspace Layout Store (v2.0 Redesign).
Provides balanced 18% / 57% / 25% default studio proportions, 7 predefined layouts
(Default, Video Editing, Transcription, Voice Studio, Subtitle Editing, Export,
Professional Editing), Easy/Advanced UI mode persistence, and unlimited custom layouts.
"""

from __future__ import annotations

import json
import os
from typing import Any

from studio.config import STUDIO_DATA_DIR
from studio.logging_utils import get_logger

log = get_logger("workspace_store")

WORKSPACE_FILE = STUDIO_DATA_DIR / "workspace_layouts.json"

ALL_PANELS: list[dict[str, str]] = [
    {"id": "video_preview", "title": "Video & Timeline", "icon": "🎬"},
    {"id": "project_browser", "title": "Project", "icon": "📁"},
    {"id": "smart_inspector", "title": "Inspector", "icon": "🎛"},
    {"id": "speaker_manager", "title": "Speakers", "icon": "🗣"},
    {"id": "transcription", "title": "Transcription", "icon": "🎙"},
    {"id": "translation", "title": "Translation", "icon": "🌐"},
    {"id": "review_qa", "title": "Review & QA", "icon": "📝"},
    {"id": "voice_library", "title": "Voice Library", "icon": "🎭"},
    {"id": "audio_editor", "title": "Audio Mixer", "icon": "🎚"},
    {"id": "video_overlays", "title": "Overlays & Ads", "icon": "🎞"},
    {"id": "subtitle_editor", "title": "Subtitles", "icon": "💬"},
    {"id": "export_settings", "title": "Export", "icon": "🚀"},
    {"id": "processing_monitor", "title": "Jobs", "icon": "⚡"},
    {"id": "system_performance", "title": "System", "icon": "📊"},
]


def _make_preset(
    preset_id: str,
    name: str,
    description: str,
    docks: dict[str, list[str]],
    active_tabs: dict[str, str],
    sizes: dict[str, int] | None = None,
    hidden: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": preset_id,
        "name": name,
        "description": description,
        "is_preset": True,
        "docks": {
            "left": docks.get("left", []),
            "top": docks.get("top", []),
            "center": docks.get("center", []),
            "bottom": docks.get("bottom", []),
            "right": docks.get("right", []),
        },
        "active_tabs": active_tabs,
        "sizes": {
            # Balanced ~18% / 57% / 25% proportions at 1440-1920px
            "left_w": (sizes or {}).get("left_w", 260),
            "right_w": (sizes or {}).get("right_w", 360),
            "top_h": (sizes or {}).get("top_h", 200),
            "bottom_h": (sizes or {}).get("bottom_h", 330),
        },
        "collapsed_docks": {
            "left": len(docks.get("left", [])) == 0,
            "right": len(docks.get("right", [])) == 0,
            "top": len(docks.get("top", [])) == 0,
            "bottom": len(docks.get("bottom", [])) == 0,
        },
        "floating": {},  # panel_id -> {x, y, w, h, collapsed}
        "hidden_panels": hidden or [],
    }


PREDEFINED_LAYOUTS: dict[str, dict[str, Any]] = {
    "default": _make_preset(
        "default",
        "Default Workspace",
        "Clean 18% / 57% / 25% balanced studio ready immediately.",
        docks={
            "left": ["project_browser"],
            "center": ["video_preview"],
            "bottom": ["transcription", "translation", "review_qa", "voice_library", "video_overlays", "subtitle_editor", "audio_editor", "export_settings"],
            "right": ["speaker_manager", "smart_inspector"],
        },
        active_tabs={
            "left": "project_browser",
            "center": "video_preview",
            "bottom": "transcription",
            "right": "speaker_manager",
        },
        sizes={"left_w": 260, "right_w": 360, "bottom_h": 320},
        hidden=["processing_monitor", "system_performance"],
    ),
    "video_editing": _make_preset(
        "video_editing",
        "Video Editing",
        "Expanded video stage with multi-track timeline and audio mixer.",
        docks={
            "left": ["project_browser"],
            "center": ["video_preview"],
            "bottom": ["audio_editor", "subtitle_editor"],
            "right": ["smart_inspector", "export_settings"],
        },
        active_tabs={"left": "project_browser", "center": "video_preview", "bottom": "audio_editor", "right": "smart_inspector"},
        sizes={"left_w": 240, "right_w": 340, "bottom_h": 270},
        hidden=["transcription", "translation", "voice_library", "speaker_manager", "processing_monitor", "system_performance"],
    ),
    "transcription": _make_preset(
        "transcription",
        "Transcription",
        "Generous script & translation workspace with contextual segment controls.",
        docks={
            "left": ["project_browser"],
            "center": ["video_preview"],
            "bottom": ["transcription", "translation"],
            "right": ["smart_inspector", "speaker_manager"],
        },
        active_tabs={"left": "project_browser", "center": "video_preview", "bottom": "transcription", "right": "smart_inspector"},
        sizes={"left_w": 235, "right_w": 340, "bottom_h": 420},
        hidden=["voice_library", "audio_editor", "subtitle_editor", "export_settings", "processing_monitor", "system_performance"],
    ),
    "voice_studio": _make_preset(
        "voice_studio",
        "Voice Studio",
        "Full Voice Character Library paired with Speaker Cards and live audio preview.",
        docks={
            "left": ["speaker_manager", "project_browser"],
            "center": ["voice_library"],
            "bottom": ["audio_editor", "transcription"],
            "right": ["video_preview", "smart_inspector"],
        },
        active_tabs={"left": "speaker_manager", "center": "voice_library", "bottom": "audio_editor", "right": "video_preview"},
        sizes={"left_w": 360, "right_w": 380, "bottom_h": 260},
        hidden=["translation", "subtitle_editor", "export_settings", "processing_monitor", "system_performance"],
    ),
    "subtitle": _make_preset(
        "subtitle",
        "Subtitle Editing",
        "Centered video preview with live styled subtitle editor and script table.",
        docks={
            "left": ["project_browser"],
            "center": ["video_preview"],
            "bottom": ["subtitle_editor", "translation", "transcription"],
            "right": ["smart_inspector", "export_settings"],
        },
        active_tabs={"left": "project_browser", "center": "video_preview", "bottom": "subtitle_editor", "right": "smart_inspector"},
        sizes={"left_w": 235, "right_w": 340, "bottom_h": 340},
        hidden=["voice_library", "speaker_manager", "audio_editor", "processing_monitor", "system_performance"],
    ),
    "export": _make_preset(
        "export",
        "Export Studio",
        "Focused final preview, 5-track mix check, and rendering controls.",
        docks={
            "left": ["project_browser"],
            "center": ["video_preview"],
            "bottom": ["export_settings", "audio_editor"],
            "right": ["processing_monitor", "system_performance"],
        },
        active_tabs={"left": "project_browser", "center": "video_preview", "bottom": "export_settings", "right": "processing_monitor"},
        sizes={"left_w": 240, "right_w": 320, "bottom_h": 390},
        hidden=["transcription", "translation", "voice_library", "speaker_manager", "subtitle_editor"],
    ),
    "professional": _make_preset(
        "professional",
        "Professional Editing",
        "Complete studio layout with all editing, voice, and telemetry panels ready.",
        docks={
            "left": ["project_browser", "processing_monitor"],
            "center": ["video_preview"],
            "bottom": ["transcription", "translation", "voice_library", "audio_editor", "subtitle_editor", "export_settings"],
            "right": ["speaker_manager", "smart_inspector", "system_performance"],
        },
        active_tabs={"left": "project_browser", "center": "video_preview", "bottom": "transcription", "right": "speaker_manager"},
        sizes={"left_w": 255, "right_w": 370, "bottom_h": 340},
    ),
}


def _default_state() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "active_layout_id": "default",
        "accent_color": "#6366f1",
        "ui_mode": "advanced",  # "easy" | "advanced"
        "current_layout": json.loads(json.dumps(PREDEFINED_LAYOUTS["default"])),
        "custom_layouts": {},
    }


def load_workspace_state() -> dict[str, Any]:
    if WORKSPACE_FILE.exists():
        try:
            raw = json.loads(WORKSPACE_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "current_layout" in raw:
                # Auto-upgrade v1 saved layouts once so users immediately get the clean v2 layout
                if raw.get("schema_version", 1) < 2:
                    st = _default_state()
                    st["accent_color"] = raw.get("accent_color", "#6366f1")
                    st["custom_layouts"] = raw.get("custom_layouts", {})
                    save_workspace_state(st)
                    return st
                raw.setdefault("ui_mode", "advanced")
                # Ensure newly added video_overlays & review_qa panels are accessible in existing saved layouts
                cl = raw.get("current_layout") or {}
                docks = cl.get("docks") or {}
                all_docked = sum((docks.get(z) or [] for z in ("left", "right", "top", "center", "bottom")), [])
                for new_pid in ("video_overlays", "review_qa"):
                    if new_pid not in all_docked and new_pid not in (cl.get("hidden_panels") or []):
                        docks.setdefault("bottom", []).append(new_pid)
                return raw
        except Exception as exc:
            log.warning("Failed reading workspace_layouts.json, using default: %s", exc)
    st = _default_state()
    save_workspace_state(st)
    return st


def save_workspace_state(state: dict[str, Any]) -> dict[str, Any]:
    state.setdefault("schema_version", 2)
    WORKSPACE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = WORKSPACE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, WORKSPACE_FILE)
    return state


def list_all_layouts() -> dict[str, Any]:
    st = load_workspace_state()
    return {
        "panels": ALL_PANELS,
        "presets": list(PREDEFINED_LAYOUTS.values()),
        "custom_layouts": list((st.get("custom_layouts") or {}).values()),
        "active_layout_id": st.get("active_layout_id", "default"),
        "accent_color": st.get("accent_color", "#6366f1"),
        "ui_mode": st.get("ui_mode", "advanced"),
        "current_layout": st.get("current_layout", PREDEFINED_LAYOUTS["default"]),
    }


def save_custom_layout(name: str, layout_data: dict[str, Any]) -> dict[str, Any]:
    st = load_workspace_state()
    clean_id = "custom_" + "".join(c.lower() if c.isalnum() else "_" for c in name.strip())[:32].strip("_")
    if clean_id == "custom_":
        clean_id = "custom_workspace"
    entry = dict(layout_data)
    entry["id"] = clean_id
    entry["name"] = name.strip() or "Custom Workspace"
    entry["is_preset"] = False
    st.setdefault("custom_layouts", {})[clean_id] = entry
    st["active_layout_id"] = clean_id
    st["current_layout"] = entry
    save_workspace_state(st)
    return entry


def delete_custom_layout(layout_id: str) -> bool:
    st = load_workspace_state()
    customs = st.get("custom_layouts") or {}
    if layout_id in customs:
        del customs[layout_id]
        if st.get("active_layout_id") == layout_id:
            st["active_layout_id"] = "default"
            st["current_layout"] = json.loads(json.dumps(PREDEFINED_LAYOUTS["default"]))
        save_workspace_state(st)
        return True
    return False
