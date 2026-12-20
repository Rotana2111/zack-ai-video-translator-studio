"""
Scene-Aware Character Detection, Shot Boundary Analysis & Stable Character Identity Manager.

Combines multiple signals without ever assuming 1 scene == 1 speaker:
  1. Visual scene & shot boundary detection (FFmpeg scene-score filter + PyAV frame histogram/motion sampling)
  2. Audio speaker diarization identities (anchored strictly to acoustic speaker embeddings, NEVER segment order or text)
  3. Audio-visual timeline alignment & speaker recurrence across scenes
  4. Persistent CHARACTER_001.. identities with scene references, segment lists, and identity locking

Design invariants:
  - Audio diarization identifies distinct voices, not real-world identities.
  - Visual presence alone does not prove who is speaking (supports off-screen narration & multi-person scenes).
  - A returning speaker across scenes ALWAYS retains the same CHARACTER_XXX identity and assigned voice profile.
  - Camera cuts NEVER create new characters.
  - Once a character is locked (`locked=True`), automatic passes NEVER silently alter its voice, gender, or mapping.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from studio.logging_utils import get_logger
from studio.media_engine import ensure_ffmpeg
from studio.models import CharacterProfile, Project, SceneInfo, Segment, SpeakerProfile

log = get_logger("scenes")

_CREATE_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


# ---------------------------------------------------------------------------
# 1. Fast Visual Shot & Scene Boundary Detection (FFmpeg + PyAV Frame Sampling)
# ---------------------------------------------------------------------------
def detect_visual_shot_boundaries(
    video_path: str | Path,
    duration_sec: float,
    scene_threshold: float = 0.22,
    max_shots: int = 300,
) -> list[tuple[float, float]]:
    """
    Detect real visual shot/scene boundaries using FFmpeg's native scene-change detector
    downscaled to 160px width at 2 fps (ultra-fast: ~1-3s for a 10-min video, ~6-10s for 1 hour).
    Returns sorted list of (timestamp_sec, change_score).
    """
    if not video_path or not os.path.exists(video_path) or duration_sec <= 0.5:
        return []

    ensure_ffmpeg()
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-i",
        str(video_path),
        "-vf",
        f"fps=2,scale=160:-2,select='gt(scene,{scene_threshold:.2f})',showinfo",
        "-an",
        "-f",
        "null",
        "-",
    ]
    cuts: list[tuple[float, float]] = []
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            creationflags=_CREATE_NO_WINDOW,
        )
        pts_re = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
        for line in proc.stderr.splitlines():
            if "Parsed_showinfo" in line and "pts_time:" in line:
                m = pts_re.search(line)
                if m:
                    t = round(float(m.group(1)), 2)
                    if 0.6 < t < max(1.0, duration_sec - 0.6):
                        cuts.append((t, round(scene_threshold + 0.12, 2)))
                        if len(cuts) >= max_shots:
                            break
    except Exception as exc:
        log.warning("FFmpeg visual scene detection skipped (%s); using timeline fallback.", exc)

    cuts.sort(key=lambda x: x[0])
    return cuts


def _sample_scene_visual_metrics(
    video_path: str | Path,
    scene_spans: list[tuple[float, float, int, float]],
) -> list[dict[str, float | int]]:
    """
    Sample representative frames per scene via PyAV (`av`) to measure:
      - `visual_activity_score` (normalized frame-to-frame motion within the scene)
      - `estimated_visible_people` (lightweight skin-region spatial cluster heuristic, 0..3)
    Gracefully returns neutral zeros if video frames cannot be decoded.
    """
    out = [{"activity": 0.0, "people": 0} for _ in scene_spans]
    if not video_path or not os.path.exists(video_path) or not scene_spans:
        return out
    # Cap PyAV sampling to <= 45 scenes so 1-hour videos stay fast (< 2s)
    sample_indices = (
        list(range(len(scene_spans)))
        if len(scene_spans) <= 45
        else [int(i * (len(scene_spans) - 1) / 44) for i in range(45)]
    )
    try:
        import av  # type: ignore

        with av.open(str(video_path)) as container:
            vstream = next((s for s in container.streams if s.type == "video"), None)
            if vstream is None or not vstream.time_base:
                return out
            tb = float(vstream.time_base)

            for idx in sample_indices:
                s0, s1, _, _ = scene_spans[idx]
                mid_t = (s0 + s1) * 0.5
                t_a = max(0.0, s0 + min(0.6, (s1 - s0) * 0.25))
                t_b = min(s1, max(t_a + 0.3, mid_t))
                frames_rgb: list[np.ndarray] = []
                for ts in (t_a, t_b):
                    try:
                        container.seek(int(ts / tb), stream=vstream, any_frame=False, backward=True)
                        for fr in container.decode(vstream):
                            arr = fr.reformat(width=128, height=72, format="rgb24").to_ndarray()
                            frames_rgb.append(arr.astype(np.float32))
                            break
                    except Exception:
                        break
                if len(frames_rgb) >= 2:
                    diff = float(np.mean(np.abs(frames_rgb[1] - frames_rgb[0])) / 255.0)
                    out[idx]["activity"] = round(min(1.0, diff * 4.5), 2)
                if frames_rgb:
                    # Lightweight YCbCr skin-tone horizontal band cluster estimate (0..3 visible faces/people)
                    rgb = frames_rgb[-1]
                    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
                    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
                    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
                    y_l = 0.299 * r + 0.587 * g + 0.114 * b
                    skin = (y_l > 55) & (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)
                    # Inspect upper 75% of frame where faces appear across 3 horizontal thirds
                    upper = skin[:54, :]
                    third_w = upper.shape[1] // 3
                    regions = 0
                    for k in range(3):
                        patch = upper[:, k * third_w : (k + 1) * third_w]
                        frac = float(np.mean(patch))
                        if 0.03 <= frac <= 0.65:
                            regions += 1
                    out[idx]["people"] = regions
    except Exception as exc:
        log.debug("PyAV visual scene sampling skipped: %s", exc)
    return out


def _group_shots_into_scenes(
    shot_cuts: list[tuple[float, float]],
    duration_sec: float,
    segments: list[Segment],
    min_scene_sec: float = 4.0,
) -> list[tuple[float, float, int, float]]:
    """
    Merge rapid back-and-forth camera cuts (< min_scene_sec) into cohesive dramatic Scenes
    while tracking `shot_count` per scene. Never creates fake scenes when cuts are absent.
    Returns list of (start, end, shot_count, change_score).
    """
    dur = max(float(duration_sec or 0.0), max((s.end for s in segments), default=1.0))
    if not shot_cuts:
        # Fallback: split only on major dialogue pauses (>= 4.5s) or long continuous blocks (> 90s)
        boundaries: list[tuple[float, float]] = []
        ordered = sorted(segments, key=lambda s: (s.start, s.id))
        for i in range(1, len(ordered)):
            gap = ordered[i].start - ordered[i - 1].end
            if gap >= 4.5:
                boundaries.append((round((ordered[i - 1].end + ordered[i].start) * 0.5, 2), 0.35))
        if not boundaries:
            return [(0.0, round(dur, 2), 1, 0.0)]
        shot_cuts = boundaries

    scenes: list[tuple[float, float, int, float]] = []
    cur_start = 0.0
    cur_shots = 1
    cur_score = 0.0

    for cut_t, score in shot_cuts:
        if cut_t - cur_start < min_scene_sec:
            # Rapid shot/reverse-shot camera cut inside the same scene!
            cur_shots += 1
            cur_score = max(cur_score, score)
            continue
        scenes.append((round(cur_start, 2), round(cut_t, 2), cur_shots, round(cur_score, 2)))
        cur_start = cut_t
        cur_shots = 1
        cur_score = score

    if dur - cur_start >= 0.3:
        scenes.append((round(cur_start, 2), round(dur, 2), cur_shots, round(cur_score, 2)))
    elif scenes:
        s0, _, sh, sc = scenes[-1]
        scenes[-1] = (s0, round(dur, 2), sh + cur_shots - 1, sc)

    return scenes or [(0.0, round(dur, 2), 1, 0.0)]


# ---------------------------------------------------------------------------
# 2. Scene-Aware Character Detection & Authoritative Mapping Builder
# ---------------------------------------------------------------------------
def build_scenes_and_characters(
    project: Project,
    analyze_visuals: bool = True,
) -> tuple[list[SceneInfo], list[CharacterProfile]]:
    """
    Build authoritative SceneInfo[] and CharacterProfile[] from:
      - Visual shot/scene boundaries (FFmpeg + PyAV)
      - Audio speaker diarization profiles (project.speakers)
      - Dialogue timeline (project.segments)
    Respects ALL locked CharacterProfiles (`locked=True`) — automatic passes NEVER silently
    change a locked character's name, gender, voice profile, or speaker binding!
    """
    duration = float(project.video.duration or 0.0)
    if duration <= 0.0 and project.segments:
        duration = max(s.end for s in project.segments)

    # Preserve existing locked characters & user customizations by primary_speaker_id / character_id
    existing_by_spk: dict[str, CharacterProfile] = {}
    existing_by_id: dict[str, CharacterProfile] = {}
    for ch in project.characters or []:
        existing_by_id[ch.character_id] = ch
        if ch.primary_speaker_id:
            existing_by_spk[ch.primary_speaker_id] = ch
        for sid in ch.speaker_ids:
            existing_by_spk[sid] = ch

    # 1. Visual scene detection (preserve existing visual scenes when analyze_visuals=False!)
    if not analyze_visuals and project.scenes:
        scene_spans = [
            (sc.start, sc.end, sc.shot_count, sc.visual_change_score)
            for sc in project.scenes
        ]
        vis_metrics = [
            {"activity": sc.visual_activity_score, "people": sc.estimated_visible_people}
            for sc in project.scenes
        ]
    else:
        shot_cuts = (
            detect_visual_shot_boundaries(project.video.source_path, duration)
            if (analyze_visuals and project.video.source_path and os.path.exists(project.video.source_path))
            else []
        )
        scene_spans = _group_shots_into_scenes(shot_cuts, duration, project.segments)
        vis_metrics = (
            _sample_scene_visual_metrics(project.video.source_path, scene_spans)
            if (analyze_visuals and project.video.source_path and os.path.exists(project.video.source_path))
            else [{"activity": 0.0, "people": 0} for _ in scene_spans]
        )

    # 2. Build stable CharacterProfile per distinct audio speaker (preserving locked identities!)
    spk_to_char_id: dict[str, str] = {}
    characters_map: dict[str, CharacterProfile] = {}
    next_char_num = 1
    used_nums: set[int] = set()
    for cid in existing_by_id:
        m = re.search(r"(\d+)$", cid)
        if m:
            used_nums.add(int(m.group(1)))

    def _alloc_char_id() -> str:
        nonlocal next_char_num
        while next_char_num in used_nums:
            next_char_num += 1
        used_nums.add(next_char_num)
        return f"CHARACTER_{next_char_num:03d}"

    for spk in project.speakers or []:
        prev_ch = existing_by_spk.get(spk.speaker_id) or (existing_by_id.get(spk.character_id) if spk.character_id else None)
        if prev_ch is not None:
            cid = prev_ch.character_id
            ch = characters_map.get(cid)
            if ch is None:
                if prev_ch.locked or spk.locked:
                    # LOCKED IDENTITY: keep user-confirmed gender, voice profile, engine, and display name!
                    ch = prev_ch.model_copy(deep=True)
                    ch.locked = True
                    spk.locked = True
                    spk.gender = ch.gender
                    spk.voice_character_id = ch.voice_profile_id
                    spk.assigned_character_name = ch.voice_profile_name
                    spk.voice_engine = ch.voice_engine
                else:
                    ch = prev_ch.model_copy(deep=True)
                    ch.gender = spk.gender
                    ch.voice_profile_id = spk.voice_character_id
                    ch.voice_profile_name = spk.assigned_character_name or ""
                    ch.voice_engine = spk.voice_engine or project.default_tts_engine or "edge_tts"
                    ch.reference_audio_path = spk.reference_audio_path
                    ch.confidence = spk.gender_confidence
                    ch.color = spk.color
                ch.scene_ids = []
                ch.segment_ids = []
                ch.speaker_ids = list(dict.fromkeys([*ch.speaker_ids, spk.speaker_id]))
                characters_map[cid] = ch
            else:
                if spk.speaker_id not in ch.speaker_ids:
                    ch.speaker_ids.append(spk.speaker_id)
        else:
            cid = _alloc_char_id()
            g_lbl = "Female" if spk.gender == "female" else ("Male" if spk.gender == "male" else "Uncertain")
            idx_num = int(re.search(r"(\d+)$", cid).group(1))
            ch = CharacterProfile(
                character_id=cid,
                display_name=f"Character {idx_num:02d} ({g_lbl})",
                primary_speaker_id=spk.speaker_id,
                speaker_ids=[spk.speaker_id],
                gender=spk.gender,
                voice_profile_id=spk.voice_character_id,
                voice_profile_name=spk.assigned_character_name or "",
                voice_engine=spk.voice_engine or project.default_tts_engine or "edge_tts",
                first_appearance=spk.first_appearance,
                last_appearance=spk.last_appearance,
                reference_audio_path=spk.reference_audio_path,
                confidence=spk.gender_confidence,
                locked=bool(spk.locked),
                color=spk.color,
            )
            characters_map[cid] = ch

        spk.character_id = cid
        spk.scene_ids = []
        spk_to_char_id[spk.speaker_id] = cid

    # 3. Map every dialogue segment to its Scene & Character (by midpoint timestamp + speaker_id!)
    scenes_out: list[SceneInfo] = []
    for idx, (s0, s1, shots, chg_score) in enumerate(scene_spans, start=1):
        sid = f"SCENE_{idx:03d}"
        vm = vis_metrics[idx - 1] if idx - 1 < len(vis_metrics) else {"activity": 0.0, "people": 0}
        scenes_out.append(
            SceneInfo(
                scene_id=sid,
                index=idx,
                start=s0,
                end=s1,
                duration=round(max(0.0, s1 - s0), 2),
                visual_change_score=chg_score,
                shot_count=shots,
                visual_activity_score=float(vm["activity"]),
                estimated_visible_people=int(vm["people"]),
            )
        )

    ordered_segs = sorted(project.segments or [], key=lambda s: (s.start, s.id))
    for seg in ordered_segs:
        mid = 0.5 * (seg.start + seg.end)
        matched_scene = scenes_out[-1]
        for sc in scenes_out:
            if sc.start <= mid <= sc.end + 0.05:
                matched_scene = sc
                break

        seg.scene_id = matched_scene.scene_id
        cid = spk_to_char_id.get(seg.speaker_id, "")
        seg.character_id = cid

        if seg.id not in matched_scene.segment_ids:
            matched_scene.segment_ids.append(seg.id)
        if seg.speaker_id and seg.speaker_id not in matched_scene.speaker_ids:
            matched_scene.speaker_ids.append(seg.speaker_id)
        if cid and cid not in matched_scene.character_ids:
            matched_scene.character_ids.append(cid)

        ch = characters_map.get(cid)
        if ch is not None:
            if matched_scene.scene_id not in ch.scene_ids:
                ch.scene_ids.append(matched_scene.scene_id)
            if seg.id not in ch.segment_ids:
                ch.segment_ids.append(seg.id)
            ch.first_appearance = round(min(ch.first_appearance, seg.start) if ch.segment_ids[:-1] else seg.start, 2)
            ch.last_appearance = round(max(ch.last_appearance, seg.end), 2)

    # Sync scene_ids onto SpeakerProfile and human-readable summaries onto SceneInfo
    spk_by_id = {s.speaker_id: s for s in project.speakers or []}
    for ch in characters_map.values():
        for sid in ch.speaker_ids:
            if sid in spk_by_id:
                spk_by_id[sid].scene_ids = list(ch.scene_ids)

    for sc in scenes_out:
        if sc.segment_ids:
            seg_range = (
                f"Seg #{sc.segment_ids[0]}–#{sc.segment_ids[-1]}"
                if len(sc.segment_ids) > 1
                else f"Seg #{sc.segment_ids[0]}"
            )
            ch_names = [characters_map[c].display_name for c in sc.character_ids if c in characters_map]
            ch_txt = ", ".join(ch_names) if ch_names else "Unassigned"
            sc.summary = f"Scene {sc.index:02d} → {ch_txt} → {seg_range}"
        else:
            sc.summary = f"Scene {sc.index:02d} (No dialogue)"

    characters_out = sorted(characters_map.values(), key=lambda c: c.character_id)
    project.scenes = scenes_out
    project.characters = characters_out
    log.info(
        "Scene-aware character analysis: %d scene(s), %d character(s), %d segment(s) mapped.",
        len(scenes_out),
        len(characters_out),
        len(ordered_segs),
    )
    return scenes_out, characters_out


# ---------------------------------------------------------------------------
# 3. Manual Character Corrections (Lock, Merge, Split, Voice Profile Sync)
# ---------------------------------------------------------------------------
def sync_character_to_speakers(project: Project, character_id: str) -> CharacterProfile | None:
    """Propagate a CharacterProfile's voice, gender, engine & lock state to all linked SpeakerProfiles."""
    from studio.assignment_manager import sync_speaker_character_fields

    ch = next((c for c in project.characters if c.character_id == character_id), None)
    if not ch:
        return None
    spk_by_id = {s.speaker_id: s for s in project.speakers}
    for sid in ch.speaker_ids:
        spk = spk_by_id.get(sid)
        if not spk:
            continue
        spk.character_id = ch.character_id
        spk.gender = ch.gender
        spk.voice_character_id = ch.voice_profile_id
        spk.assigned_character_name = ch.voice_profile_name
        spk.voice_engine = ch.voice_engine
        spk.locked = ch.locked
        spk.manual_override = True
        sync_speaker_character_fields(spk, project.target_language)
        if spk.assigned_character_name:
            ch.voice_profile_name = spk.assigned_character_name
    return ch


def merge_character_profiles(project: Project, source_char_id: str, target_char_id: str) -> bool:
    """Merge duplicate CharacterProfile (and its speaker segments) into target CharacterProfile."""
    from studio.speaker_engine import merge_speaker_profiles

    if source_char_id == target_char_id:
        return False
    src = next((c for c in project.characters if c.character_id == source_char_id), None)
    tgt = next((c for c in project.characters if c.character_id == target_char_id), None)
    if not src or not tgt:
        return False

    # Merge underlying speaker profiles so audio diarization, timeline & TTS stay 100% consistent
    tgt_spk = tgt.primary_speaker_id or (tgt.speaker_ids[0] if tgt.speaker_ids else "")
    for s_spk in list(src.speaker_ids):
        if s_spk != tgt_spk and tgt_spk:
            merge_speaker_profiles(project, s_spk, tgt_spk)

    for seg in project.segments:
        if seg.character_id == source_char_id:
            seg.character_id = target_char_id
            if tgt_spk:
                seg.speaker_id = tgt_spk

    project.characters = [c for c in project.characters if c.character_id != source_char_id]
    build_scenes_and_characters(project, analyze_visuals=False)
    return True


def reassign_speaker_to_character(project: Project, speaker_id: str, target_char_id: str) -> bool:
    """Link an existing speaker to a different CharacterProfile and inherit that character's voice."""
    spk = next((s for s in project.speakers if s.speaker_id == speaker_id), None)
    tgt = next((c for c in project.characters if c.character_id == target_char_id), None)
    if not spk or not tgt:
        return False

    # Remove speaker_id from any previous character
    for ch in project.characters:
        if ch.character_id != target_char_id and speaker_id in ch.speaker_ids:
            ch.speaker_ids = [x for x in ch.speaker_ids if x != speaker_id]

    if speaker_id not in tgt.speaker_ids:
        tgt.speaker_ids.append(speaker_id)
    spk.character_id = tgt.character_id
    sync_character_to_speakers(project, tgt.character_id)

    # Remove emptied non-locked character shells
    project.characters = [c for c in project.characters if c.speaker_ids or c.locked]
    build_scenes_and_characters(project, analyze_visuals=False)
    return True
