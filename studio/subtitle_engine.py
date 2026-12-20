"""Subtitle generation for SRT, ASS (styled + bilingual tracks), and WebVTT."""

from __future__ import annotations

from pathlib import Path

from studio.models import Segment, SubtitleSettings


def format_srt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    if millis >= 1000:
        secs += 1
        millis -= 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def format_vtt_time(seconds: float) -> str:
    return format_srt_time(seconds).replace(",", ".")


def format_ass_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centis = int(round((seconds - int(seconds)) * 100))
    if centis >= 100:
        secs += 1
        centis -= 100
    return f"{hrs:d}:{mins:02d}:{secs:02d}.{centis:02d}"


def hex_to_ass_color(hex_color: str, alpha_0_to_1: float = 1.0) -> str:
    """Convert #RRGGBB + opacity (1.0=opaque, 0.0=transparent) to ASS &HAABBGGRR."""
    h = (hex_color or "#FFFFFF").lstrip("#")
    if len(h) != 6:
        h = "FFFFFF"
    r, g, b = h[0:2], h[2:4], h[4:6]
    # ASS alpha: 00 is opaque, FF is fully transparent
    alpha_byte = max(0, min(255, int(round((1.0 - float(alpha_0_to_1)) * 255))))
    return f"&H{alpha_byte:02X}{b.upper()}{g.upper()}{r.upper()}"


def _segment_text_for_track(seg: Segment, track_mode: str) -> tuple[str, str]:
    orig = (seg.original_text or "").strip()
    trans = (seg.translated_text or "").strip()
    if track_mode == "original":
        return orig or trans, ""
    if track_mode == "bilingual":
        return trans or orig, orig if (orig and orig != trans) else ""
    return trans or orig, ""


def _segment_unified_window(seg: Segment, offset: float) -> tuple[float, float]:
    """
    Use the single consistent audio/subtitle timeline timebase:
    when the timeline scheduler has placed dubbed audio at [scheduled_start, scheduled_end],
    lock subtitle display directly to those exact timestamps!
    """
    base_s = seg.scheduled_start if seg.scheduled_start is not None else seg.start
    base_e = seg.scheduled_end if seg.scheduled_end is not None else seg.end
    start = max(0.0, float(base_s) + offset)
    end = max(start + 0.2, float(base_e) + offset)
    return start, end


def generate_srt(segments: list[Segment], settings: SubtitleSettings, track_mode: str | None = None) -> str:
    mode = track_mode or settings.track_mode
    offset = settings.timing_offset_ms / 1000.0
    blocks: list[str] = []
    idx = 1
    for seg in segments:
        primary, secondary = _segment_text_for_track(seg, mode)
        if not primary:
            continue
        start, end = _segment_unified_window(seg, offset)
        text = f"{primary}\n{secondary}" if secondary else primary
        blocks.append(f"{idx}\n{format_srt_time(start)} --> {format_srt_time(end)}\n{text}\n")
        idx += 1
    return "\n".join(blocks)


def generate_vtt(segments: list[Segment], settings: SubtitleSettings, track_mode: str | None = None) -> str:
    mode = track_mode or settings.track_mode
    offset = settings.timing_offset_ms / 1000.0
    blocks: list[str] = ["WEBVTT\n"]
    for seg in segments:
        primary, secondary = _segment_text_for_track(seg, mode)
        if not primary:
            continue
        start, end = _segment_unified_window(seg, offset)
        text = f"{primary}\n{secondary}" if secondary else primary
        blocks.append(f"{format_vtt_time(start)} --> {format_vtt_time(end)}\n{text}\n")
    return "\n".join(blocks)


def generate_ass(
    segments: list[Segment],
    settings: SubtitleSettings,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    track_mode: str | None = None,
) -> str:
    """Generate full ASS subtitle file with font, color, outline, background box, position, and dual tracks."""
    mode = track_mode or settings.track_mode
    offset = settings.timing_offset_ms / 1000.0

    # ASS Alignment: 2=bottom-center, 5=middle-center, 8=top-center
    alignment = {"bottom": 2, "middle": 5, "top": 8}.get(settings.position, 2)
    # BorderStyle: 3=Opaque Box background, 1=Outline + Drop shadow
    border_style = 3 if settings.background_enabled else 1

    # Scale font size proportionally for resolution relative to 1080p
    scale_factor = max(0.5, play_res_y / 720.0)
    scaled_font = max(14, int(round(settings.font_size * scale_factor)))
    scaled_secondary_font = max(12, int(round(scaled_font * 0.78)))
    margin_v = max(12, int(round(settings.margin_v * scale_factor)))

    primary_col = hex_to_ass_color(settings.primary_color, 1.0)
    secondary_col = hex_to_ass_color(settings.secondary_color, 1.0)
    outline_col = hex_to_ass_color(settings.outline_color, 1.0)
    back_col = hex_to_ass_color(
        settings.background_color,
        settings.background_opacity if settings.background_enabled else 0.0,
    )
    outline_w = max(0, int(settings.outline_width))

    header = [
        "[Script Info]",
        "Title: Zack AI Video Translator Studio Subtitles",
        "ScriptType: v4.00+",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Primary,{settings.font_name},{scaled_font},{primary_col},{primary_col},{outline_col},{back_col},0,0,0,0,100,100,0,0,{border_style},{outline_w},1,{alignment},40,40,{margin_v},1",
        f"Style: Secondary,{settings.font_name},{scaled_secondary_font},{secondary_col},{secondary_col},{outline_col},{back_col},0,0,0,0,100,100,0,0,{border_style},{max(1, outline_w - 1)},1,{alignment},40,40,{margin_v + scaled_font + 8},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    events: list[str] = []
    for seg in segments:
        primary, secondary = _segment_text_for_track(seg, mode)
        if not primary:
            continue
        start, end = _segment_unified_window(seg, offset)
        s_str = format_ass_time(start)
        e_str = format_ass_time(end)

        p_clean = primary.replace("\r", "").replace("\n", "\\N")
        events.append(f"Dialogue: 1,{s_str},{e_str},Primary,{seg.speaker_id},0,0,0,,{p_clean}")
        if secondary:
            sec_clean = secondary.replace("\r", "").replace("\n", "\\N")
            events.append(f"Dialogue: 0,{s_str},{e_str},Secondary,{seg.speaker_id},0,0,0,,{sec_clean}")

    return "\n".join(header + events) + "\n"


def write_project_subtitles(
    subtitles_dir: Path,
    segments: list[Segment],
    settings: SubtitleSettings,
    width: int = 1920,
    height: int = 1080,
) -> dict[str, str]:
    """Generate and save SRT, ASS, and VTT subtitle tracks inside project subtitles/ folder."""
    subtitles_dir.mkdir(parents=True, exist_ok=True)
    w = width if width > 0 else 1920
    h = height if height > 0 else 1080

    paths: dict[str, str] = {}
    srt_path = subtitles_dir / "translated.srt"
    ass_path = subtitles_dir / "translated.ass"
    vtt_path = subtitles_dir / "translated.vtt"
    orig_srt_path = subtitles_dir / "original.srt"

    srt_path.write_text(generate_srt(segments, settings), encoding="utf-8")
    ass_path.write_text(generate_ass(segments, settings, w, h), encoding="utf-8")
    vtt_path.write_text(generate_vtt(segments, settings), encoding="utf-8")
    orig_srt_path.write_text(generate_srt(segments, settings, track_mode="original"), encoding="utf-8")

    paths["srt"] = str(srt_path)
    paths["ass"] = str(ass_path)
    paths["vtt"] = str(vtt_path)
    paths["original_srt"] = str(orig_srt_path)
    return paths
