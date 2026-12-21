"""
Central Authoritative Speaker Assignment Manager, Pre-Generation Validation,
and Per-Segment Voice Selection Debug Logger.

Guarantees:
  - One persistent, authoritative character & engine assignment per Speaker ID
  - Deterministic voice resolution directly from the SQLite Voice Character Library
    (never uses stale fallback_voice_id, never falls back silently to another speaker!)
  - Strict pre-generation validation (speaker exists, character assigned, gender compatible,
    engine available, model ready, reference audio exists for VoxCPM2 cloning)
  - Full per-segment audit log explaining WHY each voice & engine was chosen
"""

from __future__ import annotations

import importlib.util
import json
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from studio.config import FALLBACK_VOICE_POOLS, LANGUAGES
from studio.hardware import check_hf_model_cached, get_loaded_models_status
from studio.logging_utils import get_logger
from studio.models import AppSettings, Project, Segment, SpeakerProfile, VoiceTemplate, utc_now_iso

log = get_logger("assignments")

_LOG_LOCK = threading.Lock()
_ENGINE_RUNTIME_STATE: dict[str, dict[str, Any]] = {
    "edge_tts": {"status": "available", "last_error": None},
    "voxcpm2": {"status": "available", "last_error": None},
}


def set_engine_runtime_state(engine: str, status: str, last_error: str | None = None) -> None:
    """Track live multi-engine status: available | loading | ready | processing | failed | model_missing."""
    if engine not in _ENGINE_RUNTIME_STATE:
        return
    with _LOG_LOCK:
        _ENGINE_RUNTIME_STATE[engine] = {
            "status": status,
            "last_error": last_error,
            "updated_at": utc_now_iso(),
        }


def get_tts_engines_status(settings: AppSettings) -> dict[str, Any]:
    """Return authoritative live status for PRIMARY (Standard Edge-TTS) and SECONDARY (VoxCPM2) engines."""
    edge_installed = importlib.util.find_spec("edge_tts") is not None
    vox_installed = importlib.util.find_spec("voxcpm") is not None
    torch_installed = importlib.util.find_spec("torch") is not None
    model_id = settings.voxcpm2_model_id or "openbmb/VoxCPM2"
    cache_info = check_hf_model_cached(model_id, settings.model_storage_dir or "")
    loaded_models = get_loaded_models_status()
    vox_loaded_state = loaded_models.get("voxcpm2", {})

    with _LOG_LOCK:
        edge_rt = dict(_ENGINE_RUNTIME_STATE.get("edge_tts", {}))
        vox_rt = dict(_ENGINE_RUNTIME_STATE.get("voxcpm2", {}))

    if not edge_installed:
        edge_status = "failed"
    elif edge_rt.get("status") in ("processing", "failed"):
        edge_status = edge_rt["status"]
    else:
        edge_status = "ready"

    if not (vox_installed and torch_installed):
        vox_status = "failed"
    elif vox_loaded_state.get("status") == "loading" or vox_rt.get("status") == "loading":
        vox_status = "loading"
    elif vox_loaded_state.get("status") == "synthesizing" or vox_rt.get("status") == "processing":
        vox_status = "processing"
    elif vox_loaded_state.get("loaded"):
        vox_status = "ready"
    elif not cache_info.get("cached"):
        vox_status = "model_missing"
    elif vox_rt.get("status") == "failed":
        vox_status = "failed"
    else:
        vox_status = "available"

    default_eng = settings.default_tts_engine or settings.voxcpm2_prefer_engine or "edge_tts"
    return {
        "default_engine": default_eng,
        "engines": {
            "edge_tts": {
                "id": "edge_tts",
                "role": "PRIMARY",
                "name": "Standard Neural TTS Engine (Edge-TTS)",
                "status": edge_status,
                "installed": edge_installed,
                "model_cached": True,
                "description": "Fast, stable, consistent multilingual neural voices (Khmer, English, Chinese & 20+ languages). Default for dubbing.",
                "last_error": edge_rt.get("last_error"),
            },
            "voxcpm2": {
                "id": "voxcpm2",
                "role": "SECONDARY",
                "name": "VoxCPM2 Voice Cloning Engine",
                "status": vox_status,
                "installed": bool(vox_installed and torch_installed),
                "model_id": model_id,
                "model_cached": bool(cache_info.get("cached")),
                "model_size_mb": cache_info.get("size_mb", 0.0),
                "device": vox_loaded_state.get("device"),
                "description": "Reference-audio voice cloning & controllable voice design. Selectable per project, speaker, or segment.",
                "last_error": vox_rt.get("last_error"),
            },
        },
    }


@dataclass(frozen=True)
class AssignmentResolution:
    """Immutable, speaker-specific voice synthesis configuration for a single segment."""
    valid: bool
    validation_status: str  # ok | unassigned | incompatible_gender | missing_speaker | missing_reference | engine_unavailable | model_missing
    error_message: str
    selection_reason: str
    project_id: str
    segment_id: int
    speaker_id: str
    speaker_name: str
    speaker_gender: str
    character_id: str
    character_name: str
    character_gender: str
    selected_engine: str  # edge_tts | voxcpm2
    edge_voice_id: str
    pitch_shift_hz: int
    rate_percent: int
    voice_reference_path: str
    voice_reference_text: str
    voxcpm_mode: str
    voxcpm_style_prompt: str
    cfg_value: float
    inference_timesteps: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sync_speaker_character_fields(spk: SpeakerProfile, target_language: str) -> SpeakerProfile:
    """
    Synchronize a SpeakerProfile's derived voice fields cleanly from the authoritative
    SQLite Voice Character Library so stale fallback_voice_id / pitch / rate NEVER persist
    when a user changes gender or selects a different voice character!
    """
    from studio.voice_library import get_character

    if spk.voice_character_id:
        char = get_character(spk.voice_character_id)
        if char:
            spk.assigned_character_name = str(char["name"])
            spk.fallback_voice_id = str(char.get("edge_voice_id") or "")
            spk.pitch_shift_hz = int(char.get("pitch_hz", spk.pitch_shift_hz or 0))
            spk.rate_percent = int(char.get("rate_percent", spk.rate_percent or 0))
            if not spk.voxcpm_style_prompt:
                spk.voxcpm_style_prompt = str(char.get("voxcpm_prompt") or "")
            if not spk.reference_audio_path and char.get("reference_audio_path"):
                if os.path.exists(str(char["reference_audio_path"])):
                    spk.reference_audio_path = str(char["reference_audio_path"])
                    spk.reference_text = str(char.get("reference_text") or "")
            return spk

    # No character selected: ensure fallback_voice_id matches speaker's CURRENT gender if known
    if spk.gender in ("female", "male"):
        pool = FALLBACK_VOICE_POOLS.get(target_language) or FALLBACK_VOICE_POOLS["en"]
        g_voices = pool.get(spk.gender) or FALLBACK_VOICE_POOLS["en"][spk.gender]
        valid_ids = {str(v["id"]) for v in g_voices}
        if spk.fallback_voice_id not in valid_ids:
            spk.fallback_voice_id = str(g_voices[0]["id"])
            spk.pitch_shift_hz = int(g_voices[0].get("pitch", 0))
            spk.rate_percent = int(g_voices[0].get("rate", 0))
    return spk


def resolve_and_validate_segment(
    project: Project,
    seg: Segment,
    settings: AppSettings,
    templates_map: dict[str, VoiceTemplate] | None = None,
    single_voice_speaker: SpeakerProfile | None = None,
    require_model_cached: bool = False,
) -> AssignmentResolution:
    """
    Authoritatively resolve & validate the exact voice configuration for ONE segment.
    Never substitutes a random speaker, never silently swaps genders, never silently swaps engines!
    """
    from studio.voice_library import get_character

    templates_map = templates_map or {}
    use_single = project.voice_mode == "single" and single_voice_speaker is not None

    # 1. Verify Speaker ID exists (no silent fallback to default_spk!)
    if use_single:
        spk = single_voice_speaker
        assert spk is not None
    else:
        spk = next((s for s in project.speakers if s.speaker_id == seg.speaker_id), None)
        if spk is None:
            return AssignmentResolution(
                valid=False,
                validation_status="missing_speaker",
                error_message=f"Segment #{seg.id} references unknown speaker '{seg.speaker_id}'. Reassign to a valid speaker first.",
                selection_reason="Validation failed: missing speaker ID",
                project_id=project.id,
                segment_id=seg.id,
                speaker_id=seg.speaker_id,
                speaker_name="",
                speaker_gender="uncertain",
                character_id="",
                character_name="",
                character_gender="",
                selected_engine=project.default_tts_engine or "edge_tts",
                edge_voice_id="",
                pitch_shift_hz=0,
                rate_percent=0,
                voice_reference_path="",
                voice_reference_text="",
                voxcpm_mode="clone",
                voxcpm_style_prompt="",
                cfg_value=float(settings.voxcpm2_cfg_value),
                inference_timesteps=int(settings.voxcpm2_inference_timesteps),
            )

    tpl = templates_map.get(spk.voice_template_id) if spk.voice_template_id else None
    char = get_character(spk.voice_character_id) if spk.voice_character_id else None

    # 2. Engine selection hierarchy: Segment Override > Template > Speaker > Project > Global Default (PRIMARY = edge_tts)
    selected_engine = (
        seg.tts_engine_override
        or (tpl.engine if tpl and tpl.engine else None)
        or spk.voice_engine
        or project.default_tts_engine
        or settings.default_tts_engine
        or "edge_tts"
    )
    if selected_engine not in ("edge_tts", "voxcpm2"):
        selected_engine = "edge_tts"

    # Resolve reference audio & character metadata
    char_id = str(char["id"]) if char else (spk.voice_character_id or "")
    char_name = str(char["name"]) if char else (spk.assigned_character_name or "")
    char_gender = str(char.get("gender", "")).lower() if char else ""

    ref_wav = (
        (tpl.reference_audio_path if tpl and tpl.reference_audio_path else None)
        or (str(char["reference_audio_path"]) if (char and char.get("reference_audio_path")) else None)
        or spk.reference_audio_path
        or ""
    )
    ref_text = (
        (tpl.reference_text if tpl and tpl.reference_text else None)
        or (str(char.get("reference_text") or "") if char else None)
        or spk.reference_text
        or ""
    )
    vox_mode = (tpl.voxcpm_mode if tpl else None) or spk.voxcpm_mode or ("clone" if (ref_wav and os.path.exists(ref_wav)) else "voice_design")
    style_prompt = (
        (tpl.style_prompt if tpl and tpl.style_prompt else None)
        or (str(char.get("voxcpm_prompt") or "") if char else None)
        or spk.voxcpm_style_prompt
        or ""
    )
    cfg_val = float(tpl.cfg_value if tpl else (char.get("consistency") if char and char.get("consistency") else settings.voxcpm2_cfg_value))
    steps = int(tpl.inference_timesteps if tpl else (char.get("quality_steps") if char and char.get("quality_steps") else settings.voxcpm2_inference_timesteps))

    # Resolve authoritative Edge-TTS voice ID directly from the assigned Character (NEVER stale fallback_voice_id!)
    edge_voice_id = ""
    pitch_hz = int(spk.pitch_shift_hz or 0)
    rate_pct = int(spk.rate_percent or 0)
    if tpl and tpl.fallback_voice_id:
        edge_voice_id = str(tpl.fallback_voice_id)
    elif char and char.get("edge_voice_id"):
        edge_voice_id = str(char["edge_voice_id"])
        # Respect speaker-level tweaks if modified, otherwise character's tuned pitch/rate
        pitch_hz = int(spk.pitch_shift_hz if spk.pitch_shift_hz is not None else char.get("pitch_hz", 0))
        rate_pct = int(spk.rate_percent if spk.rate_percent is not None else char.get("rate_percent", 0))
    elif spk.fallback_voice_id:
        edge_voice_id = str(spk.fallback_voice_id)

    def _fail(v_status: str, err: str) -> AssignmentResolution:
        return AssignmentResolution(
            valid=False,
            validation_status=v_status,
            error_message=err,
            selection_reason=f"Blocked ({v_status}): {err}",
            project_id=project.id,
            segment_id=seg.id,
            speaker_id=spk.speaker_id,
            speaker_name=spk.display_name,
            speaker_gender=spk.gender,
            character_id=char_id,
            character_name=char_name,
            character_gender=char_gender,
            selected_engine=selected_engine,
            edge_voice_id=edge_voice_id,
            pitch_shift_hz=pitch_hz,
            rate_percent=rate_pct,
            voice_reference_path=ref_wav,
            voice_reference_text=ref_text,
            voxcpm_mode=vox_mode,
            voxcpm_style_prompt=style_prompt,
            cfg_value=cfg_val,
            inference_timesteps=steps,
        )

    # 3. Validate Speaker Gender Presentation is confirmed (unless VoxCPM2 direct original voice clone!)
    # Note: "neutral" is a valid manual override; "uncertain" / "unknown" require user confirmation.
    has_valid_ref = bool(ref_wav and os.path.exists(ref_wav))
    eff_gender = (spk.gender or "uncertain").lower()
    if eff_gender in ("uncertain", "unknown") and not (selected_engine == "voxcpm2" and has_valid_ref):
        return _fail(
            "unassigned",
            f"Speaker '{spk.display_name}' ({spk.speaker_id}) has UNCERTAIN/UNKNOWN gender presentation. "
            "Confirm Male, Female, or Neutral voice and select a voice character before generating.",
        )

    # 4. Validate Character Assignment exists
    if selected_engine == "edge_tts":
        if not char and not (tpl and tpl.fallback_voice_id) and not edge_voice_id:
            return _fail(
                "unassigned",
                f"Speaker '{spk.display_name}' ({spk.speaker_id}) is UNASSIGNED. "
                "Assign a valid Voice Character in Speaker Manager before generating.",
            )
    else:
        # VoxCPM2: requires either a valid reference WAV (for clone/ultimate_clone) OR a voice character / style prompt (for voice_design)
        if vox_mode in ("clone", "ultimate_clone") and not has_valid_ref:
            return _fail(
                "missing_reference",
                f"VoxCPM2 ({vox_mode}) for '{spk.display_name}' requires a valid reference WAV audio file (not found: '{ref_wav or 'none'}'). "
                "Re-extract speaker audio, pick a cloned character, or switch to Standard TTS.",
            )
        if vox_mode == "voice_design" and not style_prompt.strip() and not char:
            return _fail(
                "unassigned",
                f"VoxCPM2 Voice Design for '{spk.display_name}' has no character or style prompt assigned.",
            )

    # 5. Strict Gender Compatibility Check (never generate male with female voice or vice versa!)
    if char and char_gender in ("female", "male") and spk.gender in ("female", "male") and char_gender != spk.gender:
        return _fail(
            "incompatible_gender",
            f"Gender mismatch blocked: {spk.display_name} ({spk.speaker_id}) is confirmed '{spk.gender}', "
            f"but assigned '{char_gender}' character '{char_name}'. Fix character assignment or update speaker gender.",
        )

    # Also verify edge_voice_id gender consistency for Standard TTS (prevents stale voice ID bugs!)
    if selected_engine == "edge_tts" and edge_voice_id and spk.gender in ("female", "male"):
        pool_lang = FALLBACK_VOICE_POOLS.get(project.target_language) or {}
        opp_gender = "male" if spk.gender == "female" else "female"
        opp_ids = {str(v["id"]) for v in pool_lang.get(opp_gender, [])}
        if edge_voice_id in opp_ids:
            return _fail(
                "incompatible_gender",
                f"Blocked opposite-gender Edge-TTS voice '{edge_voice_id}' for {spk.gender} speaker '{spk.display_name}'. "
                "Re-select a compatible character in Speaker Manager.",
            )

    # 6. Validate Engine & Model Availability (no silent engine substitution!)
    eng_info = get_tts_engines_status(settings)["engines"][selected_engine]
    if not eng_info.get("installed"):
        return _fail(
            "engine_unavailable",
            f"Selected TTS engine '{selected_engine}' is not installed/available. Switch engine or install dependencies.",
        )
    if selected_engine == "voxcpm2":
        if not bool(LANGUAGES.get(project.target_language, {}).get("voxcpm2", True)):
            return _fail(
                "engine_unavailable",
                f"VoxCPM2 does not support target language '{project.target_language}'. Switch speaker to Standard TTS (Primary).",
            )
        if require_model_cached and not eng_info.get("model_cached"):
            return _fail(
                "model_missing",
                f"VoxCPM2 model '{settings.voxcpm2_model_id}' is not downloaded yet. Download via Settings -> Model Manager or switch to Standard TTS.",
            )

    # Build transparent human-readable explanation for Debugging Inspector!
    engine_label = "PRIMARY Standard TTS (edge_tts)" if selected_engine == "edge_tts" else f"SECONDARY VoxCPM2 ({vox_mode})"
    override_note = " [segment override]" if seg.tts_engine_override else (" [template]" if tpl else "")
    voice_detail = (
        f"voice={edge_voice_id}, pitch={pitch_hz:+d}Hz, rate={rate_pct:+d}%"
        if selected_engine == "edge_tts"
        else f"ref={Path(ref_wav).name if has_valid_ref else 'voice_design'}"
    )
    reason = (
        f"{spk.speaker_id} ({spk.gender}) -> {char_name or 'Original Speaker Clone'} "
        f"[{char_id or 'direct_clone'}] via {engine_label}{override_note} ({voice_detail})"
    )

    return AssignmentResolution(
        valid=True,
        validation_status="ok",
        error_message="",
        selection_reason=reason,
        project_id=project.id,
        segment_id=seg.id,
        speaker_id=spk.speaker_id,
        speaker_name=spk.display_name,
        speaker_gender=spk.gender,
        character_id=char_id,
        character_name=char_name,
        character_gender=char_gender or spk.gender,
        selected_engine=selected_engine,
        edge_voice_id=edge_voice_id,
        pitch_shift_hz=pitch_hz,
        rate_percent=rate_pct,
        voice_reference_path=ref_wav if has_valid_ref else "",
        voice_reference_text=ref_text,
        voxcpm_mode=vox_mode,
        voxcpm_style_prompt=style_prompt,
        cfg_value=cfg_val,
        inference_timesteps=steps,
    )


def validate_project_assignments(
    project: Project,
    settings: AppSettings,
    templates_map: dict[str, VoiceTemplate] | None = None,
    single_voice_speaker: SpeakerProfile | None = None,
) -> dict[str, Any]:
    """Run full pre-generation validation across every segment in the project."""
    issues: list[dict[str, Any]] = []
    valid_count = 0
    per_speaker_summary: dict[str, dict[str, Any]] = {}

    for seg in project.segments:
        res = resolve_and_validate_segment(project, seg, settings, templates_map, single_voice_speaker)
        if res.valid:
            valid_count += 1
        else:
            issues.append({
                "segment_id": seg.id,
                "speaker_id": res.speaker_id,
                "validation_status": res.validation_status,
                "error": res.error_message,
                "selected_engine": res.selected_engine,
            })
        if res.speaker_id not in per_speaker_summary:
            per_speaker_summary[res.speaker_id] = {
                "speaker_id": res.speaker_id,
                "speaker_name": res.speaker_name,
                "gender": res.speaker_gender,
                "character_id": res.character_id,
                "character_name": res.character_name,
                "engine": res.selected_engine,
                "valid": res.valid,
                "validation_status": res.validation_status,
                "selection_reason": res.selection_reason,
                "error": res.error_message,
            }

    return {
        "valid": len(issues) == 0 and len(project.segments) > 0,
        "total_segments": len(project.segments),
        "valid_segments": valid_count,
        "invalid_segments": len(issues),
        "issues": issues[:50],
        "speakers": list(per_speaker_summary.values()),
        "engines": get_tts_engines_status(settings),
    }


# ---------------------------------------------------------------------------
# Per-Segment Voice Generation Debug Logger (Phase 12)
# ---------------------------------------------------------------------------
def _debug_log_path(project_dir: str | Path) -> Path:
    p = Path(project_dir) / "project_data" / "tts_debug_log.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def record_generation_log(
    project_dir: str | Path,
    resolution: AssignmentResolution,
    generation_status: str,
    processing_time_ms: int,
    engine_detail: str = "",
    error_message: str = "",
) -> dict[str, Any]:
    """Persist structured per-segment voice synthesis audit record for debugging."""
    entry = {
        "timestamp": utc_now_iso(),
        "project_id": resolution.project_id,
        "segment_id": resolution.segment_id,
        "speaker_id": resolution.speaker_id,
        "speaker_gender": resolution.speaker_gender,
        "character_id": resolution.character_id or "direct_clone",
        "character_name": resolution.character_name or "Original Speaker Clone",
        "selected_engine": resolution.selected_engine,
        "engine_detail": engine_detail or resolution.selected_engine,
        "voice_reference": (
            resolution.voice_reference_path
            if resolution.selected_engine == "voxcpm2"
            else resolution.edge_voice_id
        ),
        "validation_status": resolution.validation_status,
        "generation_status": generation_status,
        "processing_time_ms": int(processing_time_ms),
        "selection_reason": resolution.selection_reason,
        "error_message": error_message or resolution.error_message or "",
    }
    log.info(
        "TTS_AUDIT proj=%s seg=#%d spk=%s char=%s eng=%s ref=%s valid=%s status=%s ms=%d err=%s",
        entry["project_id"],
        entry["segment_id"],
        entry["speaker_id"],
        entry["character_id"],
        entry["selected_engine"],
        Path(entry["voice_reference"]).name if entry["voice_reference"] else "-",
        entry["validation_status"],
        entry["generation_status"],
        entry["processing_time_ms"],
        entry["error_message"] or "none",
    )

    with _LOG_LOCK:
        path = _debug_log_path(project_dir)
        rows: list[dict[str, Any]] = []
        if path.exists():
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                rows = []
        # Keep latest entry per segment at top + history capped at 1000 rows
        rows.append(entry)
        if len(rows) > 1000:
            rows = rows[-1000:]
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    return entry


def load_generation_logs(project_dir: str | Path, limit: int = 300) -> list[dict[str, Any]]:
    path = _debug_log_path(project_dir)
    if not path.exists():
        return []
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        return list(reversed(rows[-limit:]))
    except Exception:
        return []
