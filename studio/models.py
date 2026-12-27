"""Pydantic data schemas for Projects, Segments, Speakers, Voice Templates, and Settings."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class VideoMetadata(BaseModel):
    source_path: str = ""
    playable_path: str = ""
    filename: str = ""
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    video_codec: str = ""
    audio_codec: str = ""
    audio_sample_rate: int = 0
    audio_channels: int = 0
    file_size_bytes: int = 0
    has_audio: bool = True
    video_fingerprint: str = ""
    audio_fingerprint: str = ""


class SceneInfo(BaseModel):
    scene_id: str
    index: int = 1
    start: float = 0.0
    end: float = 0.0
    duration: float = 0.0
    visual_change_score: float = 0.0
    shot_count: int = 1
    visual_activity_score: float = 0.0
    estimated_visible_people: int = 0
    speaker_ids: list[str] = Field(default_factory=list)
    character_ids: list[str] = Field(default_factory=list)
    segment_ids: list[int] = Field(default_factory=list)
    summary: str = ""


class CharacterProfile(BaseModel):
    character_id: str
    display_name: str
    primary_speaker_id: str = ""
    speaker_ids: list[str] = Field(default_factory=list)
    gender: str = "uncertain"  # female | male | uncertain
    relationship: str = ""  # e.g. Protagonist, Boss, Mother, Brother, Narrator
    pronoun_preference: str = "auto"  # auto | male (គាត់/បាទ) | female (នាង/ចាស) | neutral (គាត់)
    voice_profile_id: Optional[str] = None
    voice_profile_name: str = ""
    voice_engine: str = "edge_tts"  # edge_tts | voxcpm2
    first_appearance: float = 0.0
    last_appearance: float = 0.0
    scene_ids: list[str] = Field(default_factory=list)
    segment_ids: list[int] = Field(default_factory=list)
    reference_audio_path: Optional[str] = None
    confidence: float = 0.5
    locked: bool = False
    color: str = "#3b82f6"
    notes: str = ""


class Segment(BaseModel):
    id: int
    speaker_id: str = "SPEAKER_01"
    start: float
    end: float
    original_language: str = "auto"
    original_text: str = ""
    confidence: float = 0.0
    translated_text: str = ""
    voice_assignment: str = ""
    status: str = "transcribed"  # transcribed | translated | edited | synthesizing | voiced | error
    user_edited_orig: bool = False
    user_edited_trans: bool = False
    incomplete_sentence: bool = False
    timing_offset_ms: int = 0
    speed_override: Optional[float] = None
    overlap_detected: bool = False
    overlap_with: list[int] = Field(default_factory=list)
    speaker_confidence: float = 1.0
    manual_speaker_override: bool = False
    words: list[dict[str, Any]] = Field(default_factory=list)
    confidence_color: str = "green"  # green | yellow | red
    speech_speed_wps: float = 0.0
    speed_label: str = "normal"  # slow | normal | fast | very_fast
    audio_quality: str = "good"  # good | fair | noisy
    missing_speech_warning: bool = False
    unclear_words: list[str] = Field(default_factory=list)
    needs_review: bool = False
    refined_pass2: bool = False
    voice_audio_path: Optional[str] = None
    voice_duration: Optional[float] = None
    voice_engine_used: Optional[str] = None
    tts_engine_override: Optional[str] = None  # None (use speaker/project default) | edge_tts | voxcpm2
    character_id_used: Optional[str] = None
    validation_status: str = ""  # ok | unassigned | incompatible_gender | missing_speaker | missing_reference | engine_unavailable | model_missing
    generation_time_ms: Optional[int] = None
    selection_reason: str = ""
    applied_tts_rate_pct: int = 0
    sync_overflow: bool = False
    sync_drift_ms: int = 0
    duplicate_suspect: bool = False
    autofit_status: str = ""  # "" | MATCHED | AUTO-FITTED | OVERFLOW | NEEDS REVIEW
    autofit_available_sec: float = 0.0
    autofit_adjusted_duration: Optional[float] = None
    autofit_applied_speed: float = 1.0
    autofit_overflow_sec: float = 0.0
    autofit_audio_path: Optional[str] = None
    autofit_steps_applied: list[str] = Field(default_factory=list)
    autofit_text_hash: str = ""
    scheduled_start: Optional[float] = None
    scheduled_end: Optional[float] = None
    actual_playback_speed: float = 1.0
    required_playback_speed: float = 1.0
    gap_after_sec: float = 0.0
    overlap_risk: str = "none"  # none | low | high | genuine_overlap
    timing_adjustment_needed_sec: float = 0.0
    timing_locked: bool = False
    original_start_locked: Optional[float] = None
    original_end_locked: Optional[float] = None
    subtitle_id: int = 0
    ai_shortened_suggestion: str = ""
    scene_id: str = ""
    character_id: str = ""
    source_text_hash: str = ""
    cache_key: str = ""
    emotion: str = "neutral"  # happy | sad | angry | excited | calm | surprised | serious | fearful | neutral
    emotion_confidence: float = 0.5
    language_warning: str = ""
    duplicate_transcript_warning: bool = False
    unclear_flag: bool = False
    voice_classification: str = ""  # female | male | neutral | uncertain
    classification_confidence: float = 0.0
    verification_status: str = ""  # verified | needs_review | low_confidence | uncertain_speaker
    audio_event_class: str = "HUMAN_SPEECH"  # HUMAN_SPEECH | OVERLAPPING_SPEECH | UNCERTAIN
    detected_segment_lang: str = ""  # km | en | zh-CN | km-en | zh-en
    literal_translation: str = ""
    full_translation: str = ""
    shortened_dubbing_translation: str = ""
    use_shortened_for_dub: bool = False
    est_full_speech_sec: float = 0.0
    est_short_speech_sec: float = 0.0
    alternative_translation: str = ""
    translation_qa_warnings: list[str] = Field(default_factory=list)
    translation_qa_score: int = 100
    translation_approved: bool = False
    translation_history: list[str] = Field(default_factory=list)
    repair_history: list[dict[str, Any]] = Field(default_factory=list)
    previous_voice_audio_path: Optional[str] = None
    candidate_voice_audio_path: Optional[str] = None
    voice_cache_key: str = ""
    voice_approved: bool = False
    manually_verified: bool = False
    error_message: Optional[str] = None


class SpeakerProfile(BaseModel):
    speaker_id: str
    display_name: str
    detected_gender: str = "uncertain"  # female | male | uncertain
    gender: str = "uncertain"  # effective gender: female | male | neutral | uncertain
    gender_confidence: float = 0.5
    confidence_level: str = "medium"  # high | medium | low
    avg_pitch_hz: float = 0.0
    first_appearance: float = 0.0
    last_appearance: float = 0.0
    segment_count: int = 0
    total_duration: float = 0.0
    voice_characteristics: dict[str, Any] = Field(default_factory=dict)
    voice_embedding: list[float] = Field(default_factory=list)
    color: str = "#3b82f6"
    reference_audio_path: Optional[str] = None
    reference_text: str = ""
    voice_engine: str = "edge_tts"  # edge_tts (PRIMARY) | voxcpm2 (SECONDARY)
    voxcpm_mode: str = "clone"  # clone | ultimate_clone | voice_design
    voxcpm_style_prompt: str = ""
    voice_template_id: Optional[str] = None
    voice_character_id: Optional[str] = None
    assigned_character_name: str = ""
    assignment_status: str = "unassigned"  # assigned | unassigned | incompatible | needs_review
    needs_review: bool = False
    manual_override: bool = False
    recommendation: str = ""
    fallback_voice_id: str = ""
    pitch_shift_hz: int = 0
    rate_percent: int = 0
    preview_audio_path: Optional[str] = None
    character_id: str = ""
    scene_ids: list[str] = Field(default_factory=list)
    locked: bool = False


class VoiceTemplate(BaseModel):
    id: str
    name: str
    gender: str = "female"
    language: str = "km"
    engine: str = "voxcpm2"  # voxcpm2 | edge_tts
    voxcpm_mode: str = "clone"
    reference_audio_path: Optional[str] = None
    reference_text: str = ""
    style_prompt: str = ""
    cfg_value: float = 2.0
    inference_timesteps: int = 10
    fallback_voice_id: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    notes: str = ""


class AudioMixSettings(BaseModel):
    original_audio_enabled: bool = False
    original_audio_volume: float = 0.0
    original_vocals_enabled: bool = False
    original_vocals_volume: float = 0.15
    bgm_enabled: bool = True
    bgm_volume: float = 0.35
    sfx_enabled: bool = True
    sfx_volume: float = 0.55
    ambient_enabled: bool = True
    ambient_volume: float = 0.45
    dub_voice_enabled: bool = True
    dub_voice_volume: float = 1.15
    auto_duck_background: bool = True
    duck_strength: float = 0.45
    duck_sfx_strength: float = 0.25
    duck_attack_ms: int = 120
    duck_release_ms: int = 340
    duck_fade_ms: int = 180
    duck_manual_override: bool = False
    normalize_dub_loudness: bool = True
    fade_in_sec: float = 0.0
    fade_out_sec: float = 0.0
    # V3 Professional Audio Mastering (3-Band EQ + Dynamic Range Compressor)
    eq_enabled: bool = False
    eq_highpass_hz: int = 80
    eq_low_db: float = 0.0
    eq_mid_db: float = 0.0
    eq_high_db: float = 0.0
    compressor_enabled: bool = False
    compressor_threshold_db: float = -16.0
    compressor_ratio: float = 3.0
    compressor_makeup_db: float = 2.0
    mixing_mode: str = "auto"  # auto | manual
    original_dialogue_mode: str = "removed"  # removed (A: Original Voice Removed) | background (B: Original Voice Background)
    master_volume: float = 1.0
    original_vocals_muted: bool = False
    dub_voice_muted: bool = False
    bgm_muted: bool = False
    sfx_muted: bool = False
    ambient_muted: bool = False
    solo_track: str = ""  # "" | original_vocals | dub_voice | bgm | sfx | ambient
    original_voice_denoise: bool = False
    bgm_fade_in_sec: float = 0.0
    bgm_fade_out_sec: float = 0.0
    bgm_loop_enabled: bool = False
    separation_model: str = "auto"  # auto | hdemucs_neural | spectral_hpss
    sync_mode: str = "auto"  # auto | manual | none
    max_speed_factor: float = 2.20
    min_speed_factor: float = 0.90
    autofit_preset: str = "timeline_lock"  # timeline_lock (Fit Video) | natural (1.05x) | balanced (1.10x) | maximum (1.15x)
    autofit_natural_speed_limit: float = 1.35
    autofit_safety_margin_ms: int = 80
    autofit_allow_gap_extension: bool = True
    autofit_allow_tts_regen: bool = True
    autofit_allow_auto_rephrase: bool = True
    global_offset_ms: int = 0
    preserve_silence: bool = True
    use_demucs: bool = True


class SubtitleSettings(BaseModel):
    enabled: bool = False
    burn_into_video: bool = False
    track_mode: str = "translated"  # translated | original | bilingual
    font_name: str = "Noto Sans Khmer"
    font_size: int = 24
    primary_color: str = "#FFFFFF"
    secondary_color: str = "#FFD54F"
    outline_color: str = "#000000"
    outline_width: int = 2
    background_enabled: bool = True
    background_color: str = "#000000"
    background_opacity: float = 0.55
    position: str = "bottom"  # bottom | top | middle
    margin_v: int = 28
    timing_offset_ms: int = 0


class RenderSettings(BaseModel):
    profile: str = "balanced"
    export_format: str = "mp4"  # mp4 | mkv | wav | mp3 | srt | ass | vtt
    also_export_subtitles: list[str] = Field(default_factory=list)
    resolution: str = "original"
    fps: str = "original"
    video_codec: str = "auto"  # auto | h264_nvenc | libx264 | hevc_nvenc | libx265 | copy
    audio_codec: str = "aac"  # aac | libopus | flac | pcm_s16le | libmp3lame
    audio_bitrate: str = "192k"
    trim_start: float = 0.0
    trim_end: float = 0.0
    output_dir: str = ""


class MaskBox(BaseModel):
    """Multi-Box Blur / Pixel Mosaic / Solid Blackout video mask with optional keyframe tracking."""
    id: str
    label: str = "Mask 1"
    enabled: bool = True
    mode: str = "blur"  # blur | mosaic | blackout
    x: float = 0.10  # normalized 0..1 left
    y: float = 0.80  # normalized 0..1 top
    w: float = 0.80  # normalized 0..1 width
    h: float = 0.14  # normalized 0..1 height
    blur_strength: int = 20  # 2..50
    mosaic_size: int = 16  # 4..48 px
    start_sec: float = 0.0
    end_sec: float = 0.0  # 0.0 = full video duration
    keyframes: list[dict[str, float]] = Field(default_factory=list)  # [{t, x, y, w, h}]


class LogoOverlay(BaseModel):
    """Logo image overlay (PNG/JPG/transparent) with optional Chroma Key background removal."""
    id: str
    label: str = "Logo 1"
    enabled: bool = True
    image_path: str = ""
    x: float = 0.82
    y: float = 0.04
    w: float = 0.14
    h: float = 0.0  # 0 = preserve aspect ratio from w
    opacity: float = 0.95
    preset: str = "top_right"  # custom | top_left | top_right | bottom_left | bottom_right | center
    start_sec: float = 0.0
    end_sec: float = 0.0  # 0.0 = full video duration
    chroma_key_enabled: bool = False
    chroma_color: str = "#00ff00"
    chroma_similarity: float = 0.18
    chroma_blend: float = 0.08
    chroma_smoothness: float = 0.20


class KolOverlay(BaseModel):
    """Green-screen / blue-screen KOL presenter video banner with Chroma Key, Despill, Feathering & Loop."""
    id: str
    label: str = "KOL Banner 1"
    enabled: bool = True
    video_path: str = ""
    x: float = 0.68
    y: float = 0.56
    scale: float = 0.30  # width fraction relative to main video width (0.10..1.20)
    start_sec: float = 0.0
    end_sec: float = 0.0  # 0.0 = full video duration
    loop_enabled: bool = True
    chroma_key_enabled: bool = True
    chroma_color: str = "#00ff00"  # #00ff00 (green) | #0000ff (blue) | custom hex
    chroma_similarity: float = 0.22
    chroma_blend: float = 0.10
    despill_enabled: bool = True
    despill_type: str = "green"  # green | blue
    edge_feather: float = 1.5  # 0..8 px alpha smoothing
    audio_enabled: bool = False
    audio_volume: float = 0.80
    opacity: float = 1.0


class SponsorAd(BaseModel):
    """Mid-roll sponsor advertisement clip inserted cleanly WITHOUT masks, logos, or KOL overlays."""
    id: str
    label: str = "Sponsor Ad 1"
    enabled: bool = True
    video_path: str = ""
    insert_mode: str = "auto"  # auto | manual
    insert_count: int = 1  # 1 | 2 | 3
    insert_timestamps: list[float] = Field(default_factory=list)  # manual insertion times (s)
    duration_sec: float = 0.0  # 0.0 = full sponsor clip duration
    audio_volume: float = 1.0
    preserve_aspect: bool = True


class VideoEnhanceSettings(BaseModel):
    """V3 AI Video Quality Enhancement: denoise, sharpen, upscale, color grade, aspect ratio & stabilization."""
    enabled: bool = False
    denoise_strength: float = 0.0  # 0.0..1.0 -> hqdn3d
    sharpen_strength: float = 0.0  # 0.0..1.0 -> unsharp
    upscale_mode: str = "original"  # original | 1080p | 1440p | 2160p (Lanczos)
    brightness: float = 0.0  # -0.50..+0.50
    contrast: float = 1.0  # 0.50..2.00
    saturation: float = 1.0  # 0.00..2.50
    aspect_ratio: str = "original"  # original | 16:9 | 9:16 | 1:1 | 4:5
    aspect_fill_mode: str = "pad_black"  # pad_black | pad_blur | crop_fill
    stabilize: bool = False  # single-pass FFmpeg deshake stabilizer


class CompositingConfig(BaseModel):
    """Unified video compositing, masking, logo, KOL, sponsor ad & video quality enhancement settings."""
    masks: list[MaskBox] = Field(default_factory=list)
    logos: list[LogoOverlay] = Field(default_factory=list)
    kols: list[KolOverlay] = Field(default_factory=list)
    sponsors: list[SponsorAd] = Field(default_factory=list)
    enhance: VideoEnhanceSettings = Field(default_factory=VideoEnhanceSettings)
    exclude_overlays_during_sponsors: bool = True
    stage_order: list[str] = Field(
        default_factory=lambda: [
            "masks",
            "subtitles",
            "logos",
            "kols",
            "sponsors",
        ]
    )


class EpisodeItem(BaseModel):
    episode_id: str
    title: str
    video_path: str
    child_project_id: str = ""
    status: str = "queued"  # queued | processing | paused | completed | failed | stopped
    current_stage: str = "queued"  # queued | audio | transcribe | verify | translate | repair | voice | autofit | mix | export | completed
    last_completed_stage: str = "queued"
    progress: float = 0.0
    export_path: str = ""
    error_message: str = ""
    updated_at: str = Field(default_factory=utc_now_iso)


class ExportRecord(BaseModel):
    id: str
    filename: str
    path: str
    format: str
    size_bytes: int = 0
    profile: str = "balanced"
    created_at: str = Field(default_factory=utc_now_iso)


class Project(BaseModel):
    id: str
    name: str
    project_dir: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    status: str = "created"  # created | imported | transcribed | translated | voiced | rendered | interrupted
    last_completed_stage: str = "created"
    source_language: str = "auto"
    detected_language: str = ""
    target_language: str = "km"
    whisper_model: str = "large-v3-turbo"
    processing_profile: str = "balanced"  # fast | balanced | high_accuracy
    transcription_mode: str = "balanced"  # fast | balanced | high_accuracy
    speech_isolation_mode: str = "standard"  # standard | advanced
    transcribe_singing: bool = False
    translation_style: str = "movie_dubbing"
    auto_translation_style: bool = False
    khmer_numeral_style: str = "khmer"  # khmer (១ លាន) | western (1 លាន)
    vad_threshold: float = 0.24
    vad_min_speech_ms: int = 100
    vad_min_silence_ms: int = 200
    vad_speech_pad_ms: int = 320
    vad_low_volume_boost: bool = True
    workflow_mode: str = "auto_review"  # auto | auto_review | manual
    diarization_done: bool = False
    review_approved: bool = False
    transcript_completeness_approved: bool = False
    translation_review_approved: bool = False
    separation_report: dict[str, Any] = Field(default_factory=dict)
    audio_event_report: dict[str, Any] = Field(default_factory=dict)
    transcription_qc: dict[str, Any] = Field(default_factory=dict)
    sync_report: dict[str, Any] = Field(default_factory=dict)
    voice_mode: str = "multi"  # multi | single
    speaker_similarity_threshold: float = 0.50  # 0.35..0.75 cosine merge threshold (lower = merge more aggressively)
    speaker_temporal_smoothing: bool = True  # eliminate A->B->A single-line speaker flicker across short pauses
    default_tts_engine: str = "edge_tts"  # edge_tts (PRIMARY) | voxcpm2 (SECONDARY)
    single_voice_character_id: str = "km_m_piseth_natural"
    single_voice_engine: str = "edge_tts"  # edge_tts (PRIMARY) | voxcpm2 (SECONDARY)
    glossary: dict[str, str] = Field(default_factory=dict)
    video: VideoMetadata = Field(default_factory=VideoMetadata)
    video_fingerprint: str = ""
    audio_fingerprint: str = ""
    cache_version: str = "v4"
    segments: list[Segment] = Field(default_factory=list)
    speakers: list[SpeakerProfile] = Field(default_factory=list)
    scenes: list[SceneInfo] = Field(default_factory=list)
    characters: list[CharacterProfile] = Field(default_factory=list)
    audio_mix: AudioMixSettings = Field(default_factory=AudioMixSettings)
    subtitles: SubtitleSettings = Field(default_factory=SubtitleSettings)
    compositing: CompositingConfig = Field(default_factory=CompositingConfig)
    render: RenderSettings = Field(default_factory=RenderSettings)
    exports: list[ExportRecord] = Field(default_factory=list)
    episodes: list[EpisodeItem] = Field(default_factory=list)
    series_voice_map: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stems_ready: bool = False
    waveform_ready: bool = False
    notes: str = ""


class AppSettings(BaseModel):
    # AI Settings
    whisper_model: str = "large-v3-turbo"
    processing_profile: str = "balanced"  # fast | balanced | high_accuracy
    separation_model: str = "auto"  # auto | hdemucs_neural | spectral_hpss
    ai_device: str = "auto"  # auto | cuda | cpu
    whisper_compute_type: str = "auto"  # auto | float16 | int8_float16 | int8
    whisper_vad_filter: bool = True
    vad_threshold: float = 0.24
    vad_min_speech_ms: int = 100
    vad_min_silence_ms: int = 200
    vad_speech_pad_ms: int = 320
    vad_low_volume_boost: bool = True
    khmer_numeral_style: str = "khmer"  # khmer | western
    translation_provider: str = "smart_free"  # smart_free | openai_compatible | ollama
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_api_key: str = ""
    llm_model: str = "qwen2.5:7b"
    voxcpm2_model_id: str = "openbmb/VoxCPM2"
    voxcpm2_device: str = "auto"  # auto | cuda | cpu
    voxcpm2_cfg_value: float = 2.0
    voxcpm2_inference_timesteps: int = 4
    voxcpm2_load_denoiser: bool = False
    voxcpm2_optimize: bool = False
    voxcpm2_allow_fallback: bool = False  # Never silently swap TTS engines on failure!
    default_tts_engine: str = "edge_tts"  # edge_tts (PRIMARY) | voxcpm2 (SECONDARY)
    voxcpm2_prefer_engine: str = "edge_tts"  # Legacy alias kept in sync with default_tts_engine
    model_storage_dir: str = ""
    # Audio Settings
    audio_sample_rate: int = 24000
    audio_format: str = "wav"
    voice_quality: str = "high"  # fast | balanced | high
    default_speech_speed: float = 1.0
    default_voice_volume: float = 1.2
    # Video Settings
    default_resolution: str = "original"
    default_fps: str = "original"
    default_encoder: str = "auto"
    default_render_profile: str = "balanced"
    default_output_dir: str = ""
    # Interface Settings
    theme: str = "dark"  # dark | light
    ui_language: str = "en"
    notifications_enabled: bool = True
    autosave_enabled: bool = True


class JobStatus(BaseModel):
    job_id: str
    project_id: str
    task_type: str
    status: str = "queued"  # queued | running | completed | failed | cancelled
    progress: float = 0.0  # 0..100
    stage: str = ""
    message: str = ""
    speed: str = ""
    eta_seconds: Optional[float] = None
    started_at: str = Field(default_factory=utc_now_iso)
    finished_at: Optional[str] = None
    error: Optional[str] = None
    stage_history: dict[str, dict[str, Any]] = Field(default_factory=dict)
    logs: list[str] = Field(default_factory=list)
    result: dict[str, Any] = Field(default_factory=dict)
