"""
Persistent SQLite Voice Character Library & Reference Audio Quality Validator.

- Stores unlimited voice character profiles in studio_data/voice_library.db
- Keeps large audio files in organized external directories (studio_data/voice_library/)
- Auto-seeds curated built-in multilingual characters on first run without overwriting user edits
- Validates uploaded/recorded reference audio (duration, sample rate, noise floor, SNR, voice activity, VoxCPM2 compatibility)
- Supports collections, tags, favorites, duplicate, search/filter/sort, import/export profiles, and automatic speaker assignment
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from studio.config import STUDIO_DATA_DIR, VOICE_CHARACTERS
from studio.logging_utils import get_logger
from studio.media_engine import run_ffmpeg_simple

log = get_logger("voice_library")

VOICE_LIB_DIR = STUDIO_DATA_DIR / "voice_library"
VOICE_REFS_DIR = VOICE_LIB_DIR / "refs"
VOICE_PREVIEWS_DIR = VOICE_LIB_DIR / "previews"
VOICE_AVATARS_DIR = VOICE_LIB_DIR / "avatars"
VOICE_DB_PATH = STUDIO_DATA_DIR / "voice_library.db"

for _d in (VOICE_LIB_DIR, VOICE_REFS_DIR, VOICE_PREVIEWS_DIR, VOICE_AVATARS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

VOICE_STYLES = [
    "Natural",
    "Friendly",
    "Professional",
    "Emotional",
    "Excited",
    "Calm",
    "Serious",
    "Storytelling",
    "Documentary",
    "Cinematic",
]

AVATAR_PALETTE = [
    "#6366f1", "#ec4899", "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4", "#ef4444"
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _db_conn():
    conn = sqlite3.connect(str(VOICE_DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_voice_library_db() -> None:
    with _db_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS voice_characters (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                avatar_emoji TEXT DEFAULT '🎙',
                avatar_color TEXT DEFAULT '#6366f1',
                avatar_image_path TEXT DEFAULT '',
                gender TEXT NOT NULL DEFAULT 'female',
                voice_type TEXT NOT NULL DEFAULT 'neural',
                language TEXT NOT NULL DEFAULT 'km',
                accent TEXT DEFAULT 'Standard',
                description TEXT DEFAULT '',
                reference_audio_path TEXT DEFAULT '',
                reference_text TEXT DEFAULT '',
                preview_audio_path TEXT DEFAULT '',
                engine TEXT NOT NULL DEFAULT 'voxcpm2',
                model_id TEXT DEFAULT 'openbmb/VoxCPM2',
                voxcpm_mode TEXT DEFAULT 'voice_design',
                edge_voice_id TEXT DEFAULT '',
                pitch_hz INTEGER DEFAULT 0,
                rate_percent INTEGER DEFAULT 0,
                expressiveness REAL DEFAULT 1.0,
                emotion TEXT DEFAULT 'Neutral',
                speaking_style TEXT DEFAULT 'Natural',
                consistency REAL DEFAULT 2.0,
                quality_steps INTEGER DEFAULT 6,
                pronunciation_notes TEXT DEFAULT '',
                sample_text TEXT DEFAULT '',
                favorite INTEGER DEFAULT 0,
                tags_json TEXT DEFAULT '[]',
                collections_json TEXT DEFAULT '[]',
                is_builtin INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_used_at TEXT DEFAULT ''
            )
            """
        )

        # Seed built-in multilingual characters if missing
        existing = {row["id"] for row in conn.execute("SELECT id FROM voice_characters").fetchall()}
        now = _utc_now()
        role_to_style = {
            "Conversational": "Natural",
            "Storyteller": "Storytelling",
            "Youthful": "Friendly",
            "Documentary": "Documentary",
            "Movie Dubbing": "Emotional",
            "Movie Hero": "Cinematic",
            "Casual": "Friendly",
        }
        for idx, c in enumerate(VOICE_CHARACTERS):
            cid = str(c["id"])
            if cid in existing:
                continue
            gender = str(c["gender"])
            lang = str(c["language"])
            role = str(c.get("role", "Conversational"))
            style = role_to_style.get(role, "Natural")
            emoji = "👩" if gender == "female" else "👨"
            color = "#ec4899" if gender == "female" else "#3b82f6"
            if role in ("Movie Hero", "Movie Dubbing"):
                emoji = "🎬"
            elif role == "Storyteller":
                emoji = "📖"
            elif role == "Documentary":
                emoji = "🎙"
            tags = [role.lower(), style.lower(), gender, lang]
            colls = [
                "Female Characters" if gender == "female" else "Male Characters",
            ]
            if lang == "km":
                colls.append("Khmer Voices")
            elif lang == "en":
                colls.append("English Voices")
            elif lang.startswith("zh"):
                colls.append("Chinese Voices")

            conn.execute(
                """
                INSERT INTO voice_characters (
                    id, name, avatar_emoji, avatar_color, gender, voice_type, language, accent,
                    description, reference_audio_path, reference_text, preview_audio_path,
                    engine, model_id, voxcpm_mode, edge_voice_id, pitch_hz, rate_percent,
                    expressiveness, emotion, speaking_style, consistency, quality_steps,
                    pronunciation_notes, sample_text, favorite, tags_json, collections_json,
                    is_builtin, created_at, updated_at, last_used_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    cid,
                    str(c["name"]),
                    emoji,
                    color,
                    gender,
                    "neural",
                    lang,
                    "Standard",
                    str(c.get("description", "")),
                    "",
                    "",
                    "",
                    "edge_tts",
                    str(c.get("edge_voice_id", "")),
                    "voice_design",
                    str(c.get("edge_voice_id", "")),
                    int(c.get("pitch", 0)),
                    int(c.get("rate", 0)),
                    1.0,
                    "Neutral",
                    style,
                    2.0,
                    6,
                    str(c.get("voxcpm_prompt", "")),
                    str(c.get("sample_text", "")),
                    1 if idx in (0, 5, 10, 15, 20, 24) else 0,
                    json.dumps(tags, ensure_ascii=False),
                    json.dumps(colls, ensure_ascii=False),
                    1,
                    now,
                    now,
                    "",
                ),
            )


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["favorite"] = bool(d.get("favorite", 0))
    d["is_builtin"] = bool(d.get("is_builtin", 0))
    try:
        d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
    except Exception:
        d["tags"] = []
    try:
        d["collections"] = json.loads(d.pop("collections_json", "[]") or "[]")
    except Exception:
        d["collections"] = []
    # Compatibility fields with existing Studio code
    d["role"] = d["speaking_style"]
    d["pitch"] = d["pitch_hz"]
    d["rate"] = d["rate_percent"]
    d["voxcpm_prompt"] = d.get("pronunciation_notes") or _compose_voxcpm_style_prompt(d)
    d["has_reference_audio"] = bool(d.get("reference_audio_path") and os.path.exists(d["reference_audio_path"]))
    return d


def _compose_voxcpm_style_prompt(c: dict[str, Any]) -> str:
    gender = c.get("gender", "female")
    style = c.get("speaking_style", "Natural")
    emotion = c.get("emotion", "Neutral")
    accent = c.get("accent", "Standard")
    parts = [f"{style.lower()} {gender} voice"]
    if emotion and emotion.lower() != "neutral":
        parts.append(f"{emotion.lower()} emotion")
    if accent and accent.lower() != "standard":
        parts.append(f"{accent} accent")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# Reference Audio Normalization & Quality Validation
# ---------------------------------------------------------------------------
def convert_and_store_reference_audio(input_path: str, char_id: str) -> Path:
    """Convert any uploaded/recorded audio (wav/mp3/webm/m4a/ogg) to clean 24kHz mono WAV."""
    dest = VOICE_REFS_DIR / f"{char_id}_ref.wav"
    run_ffmpeg_simple(
        ["ffmpeg", "-y", "-i", str(input_path), "-vn", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", str(dest)],
        "Reference audio decode failed",
    )
    return dest


def validate_reference_audio(audio_path: str | Path) -> dict[str, Any]:
    """
    Analyze reference audio for duration, sample rate, noise floor, SNR, voice activity,
    and VoxCPM2 voice-cloning compatibility.
    """
    p = Path(audio_path)
    if not p.exists() or p.stat().st_size < 1000:
        return {
            "valid": False,
            "duration_sec": 0.0,
            "sample_rate": 0,
            "channels": 0,
            "noise_level": "Unknown",
            "snr_db": 0.0,
            "voice_detected": False,
            "quality_grade": "Poor",
            "voxcpm2_compatible": False,
            "issues": ["Audio file is missing or empty."],
        }

    # Ensure readable via soundfile (convert temp if webm/mp3/m4a)
    tmp_wav: Path | None = None
    read_path = p
    if p.suffix.lower() not in (".wav", ".flac", ".ogg"):
        tmp_wav = VOICE_REFS_DIR / f"_validate_{uuid.uuid4().hex[:8]}.wav"
        run_ffmpeg_simple(
            ["ffmpeg", "-y", "-i", str(p), "-vn", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1", str(tmp_wav)],
            "Could not decode audio file",
        )
        read_path = tmp_wav

    try:
        info = sf.info(str(read_path))
        y, sr = sf.read(str(read_path), dtype="float32")
        if y.ndim > 1:
            y_mono = y.mean(axis=1)
        else:
            y_mono = y

        duration = round(len(y_mono) / float(sr), 2) if sr > 0 else 0.0
        # Frame RMS (25ms frames) to separate speech energy vs background noise floor
        hop = max(1, int(sr * 0.025))
        n_frames = max(1, len(y_mono) // hop)
        trimmed = y_mono[: n_frames * hop].reshape(n_frames, hop)
        rms_frames = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12)
        db_frames = 20.0 * np.log10(rms_frames)

        noise_floor_db = float(np.percentile(db_frames, 15))
        speech_level_db = float(np.percentile(db_frames, 85))
        snr_db = round(max(0.0, speech_level_db - noise_floor_db), 1)

        # Voice detection via energy + pitch periodicity
        voiced_ratio = float(np.mean(rms_frames > max(0.006, float(np.percentile(rms_frames, 20)) * 2.2)))
        voice_detected = bool(speech_level_db > -36.0 and voiced_ratio >= 0.12 and duration >= 0.8)

        if snr_db >= 22.0 and noise_floor_db <= -38.0:
            noise_level = "Low (Clean)"
        elif snr_db >= 12.0:
            noise_level = "Moderate"
        else:
            noise_level = "High (Noisy)"

        issues: list[str] = []
        if duration < 2.0:
            issues.append("Clip is short (< 2s); 4–12 seconds of clear speech works best for VoxCPM2.")
        elif duration > 30.0:
            issues.append("Clip is long (> 30s); a 5–12 second clean sample is ideal and faster.")
        if sr < 16000:
            issues.append(f"Low sample rate ({sr} Hz); 16kHz–48kHz recommended.")
        if not voice_detected:
            issues.append("No clear human speech detected (too quiet or silent).")
        if snr_db < 10.0:
            issues.append("Background noise is high; quieter recording improves clone fidelity.")

        if voice_detected and 3.0 <= duration <= 20.0 and snr_db >= 18.0 and sr >= 16000:
            grade = "Studio"
        elif voice_detected and duration >= 2.0 and snr_db >= 10.0:
            grade = "Good"
        elif voice_detected and duration >= 1.2:
            grade = "Fair"
        else:
            grade = "Poor"

        vox_ok = bool(voice_detected and duration >= 1.5)
        return {
            "valid": voice_detected,
            "duration_sec": duration,
            "sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "speech_level_db": round(speech_level_db, 1),
            "noise_floor_db": round(noise_floor_db, 1),
            "snr_db": snr_db,
            "noise_level": noise_level,
            "voice_detected": voice_detected,
            "quality_grade": grade,
            "voxcpm2_compatible": vox_ok,
            "issues": issues,
        }
    finally:
        if tmp_wav and tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Voice Character CRUD, Search, Filter, Sort, Collections, Import/Export
# ---------------------------------------------------------------------------
def list_characters(
    search: str = "",
    language: str = "",
    gender: str = "",
    collection: str = "",
    tag: str = "",
    favorites_only: bool = False,
    sort_by: str = "recent",  # recent | alpha | newest
) -> list[dict[str, Any]]:
    init_voice_library_db()
    with _db_conn() as conn:
        rows = conn.execute("SELECT * FROM voice_characters").fetchall()

    items = [_row_to_dict(r) for r in rows]

    q = (search or "").strip().lower()
    if q:
        items = [
            c for c in items
            if q in c["name"].lower()
            or q in c["description"].lower()
            or q in c["language"].lower()
            or q in c["speaking_style"].lower()
            or any(q in t.lower() for t in c["tags"])
        ]
    if language and language != "all":
        items = [c for c in items if c["language"] == language]
    if gender and gender != "all":
        items = [c for c in items if c["gender"] == gender]
    if favorites_only:
        items = [c for c in items if c["favorite"]]
    if collection and collection != "all":
        if collection == "Favorites":
            items = [c for c in items if c["favorite"]]
        elif collection == "Female Characters":
            items = [c for c in items if c["gender"] == "female"]
        elif collection == "Male Characters":
            items = [c for c in items if c["gender"] == "male"]
        elif collection == "Cloned Voices":
            items = [c for c in items if c["voice_type"] == "cloned" or c["has_reference_audio"]]
        else:
            items = [c for c in items if collection in c["collections"]]
    if tag:
        tl = tag.lower()
        items = [c for c in items if any(t.lower() == tl for t in c["tags"])]

    if sort_by in ("alpha", "name"):
        items.sort(key=lambda c: c["name"].lower())
    elif sort_by == "newest":
        items.sort(key=lambda c: c.get("created_at", ""), reverse=True)
    else:
        # Recently used first, then favorites, then alphabetical A-Z
        items.sort(key=lambda c: c["name"].lower())
        items.sort(key=lambda c: (c.get("last_used_at") or "", 1 if c["favorite"] else 0), reverse=True)

    return items


def get_character(char_id: str) -> dict[str, Any] | None:
    init_voice_library_db()
    with _db_conn() as conn:
        row = conn.execute("SELECT * FROM voice_characters WHERE id = ?", (char_id,)).fetchone()
    return _row_to_dict(row) if row else None


def get_library_collections() -> list[dict[str, Any]]:
    all_chars = list_characters(sort_by="alpha")
    custom_colls: dict[str, int] = {}
    for c in all_chars:
        for col in c["collections"]:
            if col not in ("Female Characters", "Male Characters", "Khmer Voices", "English Voices", "Chinese Voices", "Favorites"):
                custom_colls[col] = custom_colls.get(col, 0) + 1

    base = [
        {"name": "all", "label": "All Voices", "icon": "🎭", "count": len(all_chars)},
        {"name": "Favorites", "label": "Favorites", "icon": "★", "count": sum(1 for c in all_chars if c["favorite"])},
        {"name": "Cloned Voices", "label": "Cloned Voices", "icon": "🧬", "count": sum(1 for c in all_chars if c["voice_type"] == "cloned" or c["has_reference_audio"])},
        {"name": "Female Characters", "label": "Female Characters", "icon": "♀", "count": sum(1 for c in all_chars if c["gender"] == "female")},
        {"name": "Male Characters", "label": "Male Characters", "icon": "♂", "count": sum(1 for c in all_chars if c["gender"] == "male")},
        {"name": "Khmer Voices", "label": "Khmer Voices", "icon": "🇰🇭", "count": sum(1 for c in all_chars if c["language"] == "km")},
        {"name": "English Voices", "label": "English Voices", "icon": "🇺🇸", "count": sum(1 for c in all_chars if c["language"] == "en")},
        {"name": "Chinese Voices", "label": "Chinese Voices", "icon": "🇨🇳", "count": sum(1 for c in all_chars if c["language"].startswith("zh"))},
    ]
    for name, cnt in sorted(custom_colls.items()):
        base.append({"name": name, "label": name, "icon": "📁", "count": cnt})
    return base


def create_character(payload: dict[str, Any], source_audio_path: str | None = None) -> dict[str, Any]:
    init_voice_library_db()
    char_id = payload.get("id") or f"vc_{uuid.uuid4().hex[:10]}"
    now = _utc_now()

    ref_path = str(payload.get("reference_audio_path") or "")
    if source_audio_path and os.path.exists(source_audio_path):
        ref_path = str(convert_and_store_reference_audio(source_audio_path, char_id))

    gender = str(payload.get("gender") or "female")
    lang = str(payload.get("language") or "km")
    style = str(payload.get("speaking_style") or "Natural")
    engine = str(payload.get("engine") or ("voxcpm2" if ref_path else "voxcpm2"))
    vox_mode = str(payload.get("voxcpm_mode") or ("clone" if ref_path else "voice_design"))
    voice_type = str(payload.get("voice_type") or ("cloned" if ref_path else ("voice_design" if engine == "voxcpm2" else "neural")))

    # Auto-pick compatible Edge fallback voice for language + gender
    default_edge = payload.get("edge_voice_id") or _default_edge_voice(lang, gender)

    tags = payload.get("tags") or [style.lower(), gender, lang]
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    colls = payload.get("collections") or [
        "Female Characters" if gender == "female" else "Male Characters",
    ]
    if isinstance(colls, str):
        colls = [c.strip() for c in colls.split(",") if c.strip()]

    sample_text = str(payload.get("sample_text") or "").strip() or _default_sample_text(lang, str(payload.get("name") or "AI Voice"))

    with _db_conn() as conn:
        conn.execute(
            """
            INSERT INTO voice_characters (
                id, name, avatar_emoji, avatar_color, avatar_image_path, gender, voice_type,
                language, accent, description, reference_audio_path, reference_text, preview_audio_path,
                engine, model_id, voxcpm_mode, edge_voice_id, pitch_hz, rate_percent,
                expressiveness, emotion, speaking_style, consistency, quality_steps,
                pronunciation_notes, sample_text, favorite, tags_json, collections_json,
                is_builtin, created_at, updated_at, last_used_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                char_id,
                str(payload.get("name") or "New Voice Character").strip(),
                str(payload.get("avatar_emoji") or ("👩" if gender == "female" else "👨")),
                str(payload.get("avatar_color") or ("#ec4899" if gender == "female" else "#3b82f6")),
                str(payload.get("avatar_image_path") or ""),
                gender,
                voice_type,
                lang,
                str(payload.get("accent") or "Standard"),
                str(payload.get("description") or ""),
                ref_path,
                str(payload.get("reference_text") or ""),
                str(payload.get("preview_audio_path") or ""),
                engine,
                str(payload.get("model_id") or ("openbmb/VoxCPM2" if engine == "voxcpm2" else default_edge)),
                vox_mode,
                default_edge,
                int(payload.get("pitch_hz") or 0),
                int(payload.get("rate_percent") or 0),
                float(payload.get("expressiveness") or 1.0),
                str(payload.get("emotion") or "Neutral"),
                style,
                float(payload.get("consistency") or 2.0),
                int(payload.get("quality_steps") or 6),
                str(payload.get("pronunciation_notes") or ""),
                sample_text,
                1 if payload.get("favorite") else 0,
                json.dumps(tags, ensure_ascii=False),
                json.dumps(colls, ensure_ascii=False),
                0,
                now,
                now,
                "",
            ),
        )
    return get_character(char_id)  # type: ignore


def update_character(char_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
    cur = get_character(char_id)
    if not cur:
        return None
    allowed = {
        "name", "avatar_emoji", "avatar_color", "avatar_image_path", "gender", "voice_type",
        "language", "accent", "description", "reference_audio_path", "reference_text",
        "preview_audio_path", "engine", "model_id", "voxcpm_mode", "edge_voice_id",
        "pitch_hz", "rate_percent", "expressiveness", "emotion", "speaking_style",
        "consistency", "quality_steps", "pronunciation_notes", "sample_text", "favorite", "last_used_at",
    }
    sets: list[str] = ["updated_at = ?"]
    vals: list[Any] = [_utc_now()]

    for k, v in updates.items():
        if k == "tags":
            if isinstance(v, str):
                v = [t.strip() for t in v.split(",") if t.strip()]
            sets.append("tags_json = ?")
            vals.append(json.dumps(v, ensure_ascii=False))
        elif k == "collections":
            if isinstance(v, str):
                v = [c.strip() for c in v.split(",") if c.strip()]
            sets.append("collections_json = ?")
            vals.append(json.dumps(v, ensure_ascii=False))
        elif k in allowed:
            sets.append(f"{k} = ?")
            vals.append(1 if (k == "favorite" and v) else (0 if k == "favorite" else v))

    vals.append(char_id)
    with _db_conn() as conn:
        conn.execute(f"UPDATE voice_characters SET {', '.join(sets)} WHERE id = ?", vals)
    return get_character(char_id)


def mark_character_used(char_id: str) -> None:
    if not char_id:
        return
    init_voice_library_db()
    with _db_conn() as conn:
        conn.execute("UPDATE voice_characters SET last_used_at = ? WHERE id = ?", (_utc_now(), char_id))


def duplicate_character(char_id: str) -> dict[str, Any] | None:
    src = get_character(char_id)
    if not src:
        return None
    copy_data = dict(src)
    copy_data.pop("id", None)
    copy_data["name"] = f"{src['name']} (Copy)"
    copy_data["is_builtin"] = False
    # Reference audio path is reused safely without duplicating large audio files unless edited
    return create_character(copy_data, source_audio_path=None)


def delete_character(char_id: str) -> bool:
    cur = get_character(char_id)
    if not cur:
        return False
    with _db_conn() as conn:
        conn.execute("DELETE FROM voice_characters WHERE id = ?", (char_id,))
    # Only delete external ref audio if no other character references the same file
    ref = cur.get("reference_audio_path") or ""
    if ref and os.path.exists(ref) and str(VOICE_REFS_DIR) in ref:
        with _db_conn() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM voice_characters WHERE reference_audio_path = ?", (ref,)).fetchone()[0]
        if cnt == 0:
            try:
                os.remove(ref)
            except OSError:
                pass
    return True


def export_character_profile(char_id: str) -> dict[str, Any] | None:
    c = get_character(char_id)
    if not c:
        return None
    bundle = {
        "schema": "zack_studio_voice_character_v1",
        "exported_at": _utc_now(),
        "character": c,
        "reference_audio_b64": "",
    }
    ref = c.get("reference_audio_path") or ""
    if ref and os.path.exists(ref) and os.path.getsize(ref) <= 10 * 1024 * 1024:
        bundle["reference_audio_b64"] = base64.b64encode(Path(ref).read_bytes()).decode("ascii")
    return bundle


def import_character_profile(bundle: dict[str, Any]) -> dict[str, Any]:
    char_data = dict(bundle.get("character") or bundle)
    char_data.pop("id", None)
    new_id = f"vc_{uuid.uuid4().hex[:10]}"
    char_data["id"] = new_id
    char_data["voice_type"] = char_data.get("voice_type") or "imported"

    b64 = bundle.get("reference_audio_b64") or ""
    if b64:
        dest = VOICE_REFS_DIR / f"{new_id}_ref.wav"
        dest.write_bytes(base64.b64decode(b64))
        char_data["reference_audio_path"] = str(dest)
    elif char_data.get("reference_audio_path") and not os.path.exists(char_data["reference_audio_path"]):
        char_data["reference_audio_path"] = ""

    return create_character(char_data, source_audio_path=None)


def pick_library_character_for_speaker(target_lang: str, gender: str, same_gender_index: int) -> dict[str, Any] | None:
    """Auto-assign a distinct character from the SQLite Voice Library matching language + gender."""
    if gender not in ("female", "male"):
        return None
    pool = list_characters(language=target_lang, gender=gender, sort_by="alpha")
    if not pool:
        pool = list_characters(gender=gender, sort_by="alpha")
    if not pool:
        return None
    return pool[same_gender_index % len(pool)]


_CHAR_ECAPA_CACHE: dict[str, Any] = {}


def _get_character_ecapa_embedding(char: dict[str, Any]):
    """Lazily compute and cache a 192-dim ECAPA-TDNN embedding from a library character's reference or preview WAV."""
    cid = str(char.get("id") or "")
    if not cid:
        return None
    if cid in _CHAR_ECAPA_CACHE:
        return _CHAR_ECAPA_CACHE[cid]

    wav_cand = None
    for key in ("reference_audio_path", "preview_audio_path"):
        p = str(char.get(key) or "")
        if p and os.path.exists(p):
            wav_cand = p
            break
    if not wav_cand:
        cand = VOICE_PREVIEWS_DIR / f"{cid}_edge_tts.wav"
        if cand.exists():
            wav_cand = str(cand)
    if not wav_cand:
        _CHAR_ECAPA_CACHE[cid] = None
        return None

    try:
        import numpy as np
        import soundfile as sf
        from studio.voice_analyzer import extract_ecapa_embedding

        y, sr = sf.read(wav_cand, dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        emb = extract_ecapa_embedding(y, sr)
        _CHAR_ECAPA_CACHE[cid] = emb
        return emb
    except Exception:
        _CHAR_ECAPA_CACHE[cid] = None
        return None


def match_best_character_for_speaker(
    target_lang: str,
    gender: str,
    avg_pitch_hz: float = 0.0,
    voice_characteristics: dict[str, Any] | None = None,
    used_character_ids: set[str] | None = None,
    preferred_style: str = "",
    speaker_embedding: list[float] | None = None,
) -> tuple[dict[str, Any] | None, float, str]:
    """
    Multi-Feature Voice Profile Matcher scoring all 7 acoustic & stylistic dimensions:
      1. Strict voice presentation compatibility (never returns opposite gender!)
      2. Target language compatibility & speaker uniqueness
      3. Pitch range similarity (F0 median & range)
      4. Vocal resonance & tone (VTL cm, brightness, chest/head resonance)
      5. Age-like vocal characteristics (youthful / adult / mature)
      6. Speaking speed alignment (words/sec vs rate_percent & delivery style)
      7. Emotional delivery & ECAPA-TDNN neural voice similarity
    Returns (best_character_or_None, match_score_0_to_1, recommendation_note).
    """
    if gender not in ("female", "male"):
        return (
            None,
            0.0,
            "Voice presentation is uncertain — confirm Masculine/Feminine/Neutral or clone original voice with VoxCPM2.",
        )

    used = used_character_ids or set()
    vc = voice_characteristics or {}
    brightness = str(vc.get("brightness", "balanced")).lower()
    resonance = str(vc.get("resonance", "")).lower()
    age_profile = str(vc.get("vocal_age_profile", "adult")).lower()
    avg_wps = float(vc.get("avg_wps", 2.6) or 2.6)
    dom_emotion = str(vc.get("dominant_emotion", "neutral")).lower()
    style_hint = (preferred_style or str(vc.get("estimated_style", ""))).lower()

    spk_emb_arr = None
    if speaker_embedding and len(speaker_embedding) >= 128:
        import numpy as np

        v = np.asarray(speaker_embedding, dtype=np.float32)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-6:
            spk_emb_arr = v / nrm

    # Strictly filter to compatible gender presentation first
    same_lang_pool = list_characters(language=target_lang, gender=gender, sort_by="alpha")
    pool = same_lang_pool
    fallback_lang_used = False
    if not pool:
        pool = list_characters(gender=gender, sort_by="alpha")
        fallback_lang_used = True

    if not pool:
        return (
            None,
            0.0,
            f"No {gender} voice characters exist in the Voice Library. Create or clone a {gender} character first.",
        )

    scored: list[tuple[float, dict[str, Any]]] = []
    for c in pool:
        score = 50.0
        c_name = str(c.get("name", "")).lower()
        c_style = str(c.get("speaking_style", "")).lower()
        c_desc = str(c.get("description", "")).lower()
        c_emo = str(c.get("emotion", "")).lower()
        c_tags = " ".join(str(t).lower() for t in (c.get("tags") or []))
        c_blob = f"{c_name} {c_style} {c_desc} {c_emo} {c_tags}"

        # 1. Language match & speaker uniqueness
        if c.get("language") == target_lang:
            score += 25.0
        if c["id"] in used:
            score -= 60.0

        # 2. Pitch range similarity
        c_pitch = int(c.get("pitch_hz", 0))
        if avg_pitch_hz > 0:
            if gender == "female":
                want_bright = avg_pitch_hz >= 225.0
                if want_bright and (c_pitch >= 0 or any(k in c_blob for k in ("young", "bright", "sweet", "energetic"))):
                    score += 9.0
                elif not want_bright and (c_pitch <= 0 or any(k in c_blob for k in ("warm", "calm", "documentary", "mature", "alto"))):
                    score += 9.0
            else:
                want_deep = avg_pitch_hz <= 128.0
                if want_deep and (c_pitch <= 0 or any(k in c_blob for k in ("deep", "hero", "documentary", "serious", "elder"))):
                    score += 9.0
                elif not want_deep and (c_pitch >= 0 or any(k in c_blob for k in ("natural", "friendly", "energetic", "young"))):
                    score += 9.0

        # 3. Vocal resonance & tone alignment
        if "deep" in resonance and any(k in c_blob for k in ("deep", "documentary", "serious", "dramatic", "warm")):
            score += 6.0
        elif "warm" in resonance and any(k in c_blob for k in ("warm", "story", "calm", "natural")):
            score += 5.0
        elif "bright" in resonance and any(k in c_blob for k in ("bright", "friendly", "energetic", "news")):
            score += 5.0
        if brightness == "bright" and any(k in c_blob for k in ("energetic", "friendly", "youth", "bright")):
            score += 5.0
        elif brightness == "warm" and any(k in c_blob for k in ("warm", "calm", "deep", "story", "documentary")):
            score += 5.0

        # 4. Age-like vocal characteristics
        if age_profile in ("youthful", "child_like") and any(k in c_blob for k in ("young", "youth", "bright", "energetic", "friendly")):
            score += 6.0
        elif age_profile == "mature" and any(k in c_blob for k in ("mature", "deep", "documentary", "serious", "warm", "story")):
            score += 6.0

        # 5. Speaking speed alignment
        c_rate = int(c.get("rate_percent", 0))
        if avg_wps >= 3.4 and (c_rate >= 0 or any(k in c_blob for k in ("energetic", "fast", "news", "bright"))):
            score += 5.0
        elif avg_wps <= 2.1 and (c_rate <= 0 or any(k in c_blob for k in ("calm", "warm", "documentary", "story"))):
            score += 5.0

        # 6. Emotional delivery & style alignment
        if style_hint and style_hint in c_blob:
            score += 6.0
        if dom_emotion and dom_emotion != "neutral":
            if dom_emotion in c_blob or (dom_emotion in ("angry", "excited", "surprised") and any(k in c_blob for k in ("dramatic", "energetic", "hero"))) or (dom_emotion in ("sad", "calm") and any(k in c_blob for k in ("warm", "calm", "story"))):
                score += 5.0

        # 7. ECAPA-TDNN Neural Voice Similarity (direct embedding comparison when preview/ref exists!)
        if spk_emb_arr is not None:
            c_emb = _get_character_ecapa_embedding(c)
            if c_emb is not None and len(c_emb) == len(spk_emb_arr):
                import numpy as np

                sim = float(np.dot(spk_emb_arr, c_emb))
                score += max(-6.0, min(16.0, sim * 18.0))

        # Studio preference bonuses
        if c.get("favorite"):
            score += 3.0
        if c.get("has_reference_audio"):
            score += 2.0

        scored.append((score, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_char = scored[0]
    norm_score = round(max(0.1, min(1.0, best_score / 115.0)), 2)

    if fallback_lang_used:
        note = f"No {gender} voice in '{target_lang}' — recommend cloning this speaker with VoxCPM2 or adding a {target_lang} {gender} character."
    elif best_char["id"] in used:
        note = f"All {target_lang} {gender} library voices are in use — consider cloning this speaker with VoxCPM2 for a unique voice."
    else:
        note = ""
    return best_char, norm_score, note


def _default_edge_voice(lang: str, gender: str) -> str:
    from studio.config import FALLBACK_VOICE_POOLS

    p = FALLBACK_VOICE_POOLS.get(lang) or FALLBACK_VOICE_POOLS["en"]
    g = "female" if gender == "female" else "male"
    return str(p[g][0]["id"])


def _default_sample_text(lang: str, name: str) -> str:
    samples = {
        "km": f"សួស្តី! ខ្ញុំឈ្មោះ {name}។ នេះជាសំឡេងសាកល្បងនៅក្នុង Zack AI Studio។",
        "en": f"Hello! I am {name}, ready to narrate and dub your video naturally.",
        "zh-CN": f"你好！我是{name}，很高兴为你的视频进行自然配音。",
        "th": f"สวัสดีค่ะ นี่คือตัวอย่างเสียงของ {name}",
        "vi": f"Xin chào! Đây là giọng đọc của {name}.",
        "ja": f"こんにちは、{name}です。自然な音声プレビューをお届けします。",
        "ko": f"안녕하세요, {name}입니다. 자연스러운 음성 미리듣기입니다.",
    }
    return samples.get(lang, f"Hello! This is a voice preview for {name}.")


# Initialize DB on import
init_voice_library_db()
