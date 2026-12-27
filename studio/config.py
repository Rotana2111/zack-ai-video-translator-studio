"""Central configuration, constants, language tables, and default directories."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Register bundled binaries (FFmpeg/FFprobe) and NVIDIA CUDA 12/13 DLL directories on Windows
if os.name == "nt":
    _dll_search_roots: list[str] = []
    if getattr(sys, "frozen", False):
        _exe_dir = str(Path(sys.executable).resolve().parent)
        _meipass = str(getattr(sys, "_MEIPASS", _exe_dir))
        _dll_search_roots.extend([_exe_dir, _meipass])
        for _sub in (
            os.path.join("torch", "lib"),
            os.path.join("nvidia", "cublas", "bin"),
            os.path.join("nvidia", "cudnn", "bin"),
            os.path.join("nvidia", "cuda_nvrtc", "bin"),
            os.path.join("nvidia", "cuda_runtime", "bin"),
            os.path.join("ctranslate2"),
        ):
            _dll_search_roots.append(os.path.join(_meipass, _sub))
            _dll_search_roots.append(os.path.join(_exe_dir, _sub))
    else:
        for _sub in (
            os.path.join("torch", "lib"),
            os.path.join("nvidia", "cublas", "bin"),
            os.path.join("nvidia", "cudnn", "bin"),
            os.path.join("nvidia", "cuda_nvrtc", "bin"),
            os.path.join("nvidia", "cuda_runtime", "bin"),
        ):
            _dll_search_roots.append(os.path.join(sys.prefix, "Lib", "site-packages", _sub))

    for _dll_dir in _dll_search_roots:
        if os.path.isdir(_dll_dir):
            try:
                os.add_dll_directory(_dll_dir)
            except OSError:
                pass
            if _dll_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = _dll_dir + os.pathsep + os.environ.get("PATH", "")

    # Pre-initialize torch DLLs before ctranslate2 loads so cuDNN 9 symbols never conflict with VoxCPM2
    try:
        import torch  # noqa: F401
    except Exception:
        pass


def get_app_root() -> Path:
    """Return the executable/install root directory."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_bundle_dir() -> Path:
    """Return read-only bundled resource root (_MEIPASS when frozen, repo root in dev)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


def get_studio_data_dir() -> Path:
    """
    Return writable data directory for projects, Voice Library DB, settings & logs.
      - Source/dev mode: <repo>/studio_data
      - Standalone frozen EXE: %LOCALAPPDATA%\\ZackAIVideoTranslatorStudio\\studio_data
        (or sibling studio_data if a 'portable.flag' file sits next to the EXE)
    """
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "portable.flag").exists():
            return exe_dir / "studio_data"
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(local_app) / "ZackAIVideoTranslatorStudio" / "studio_data"
    return Path(__file__).resolve().parent.parent / "studio_data"


APP_ROOT = get_app_root()
BUNDLE_DIR = get_bundle_dir()
STUDIO_DATA_DIR = get_studio_data_dir()
PROJECTS_DIR = STUDIO_DATA_DIR / "projects"
TEMPLATES_DIR = STUDIO_DATA_DIR / "voice_templates"
LOGS_DIR = STUDIO_DATA_DIR / "logs"
CACHE_DIR = STUDIO_DATA_DIR / "cache"
SETTINGS_FILE = STUDIO_DATA_DIR / "settings.json"
TM_FILE = STUDIO_DATA_DIR / "translation_memory.json"
DEFAULT_EXPORTS_DIR = STUDIO_DATA_DIR / "exports"

for _d in (STUDIO_DATA_DIR, PROJECTS_DIR, TEMPLATES_DIR, LOGS_DIR, CACHE_DIR, DEFAULT_EXPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# Supported languages across Whisper, Translation, VoxCPM2, and Edge-TTS fallback
LANGUAGES: dict[str, dict[str, str | bool]] = {
    "auto": {"label": "Auto-Detect", "whisper": None, "translator": "auto", "voxcpm2": True},
    "km": {"label": "Khmer (ខ្មែរ)", "whisper": "km", "translator": "km", "voxcpm2": True},
    "en": {"label": "English", "whisper": "en", "translator": "en", "voxcpm2": True},
    "zh-CN": {"label": "Chinese Simplified (中文)", "whisper": "zh", "translator": "zh-CN", "voxcpm2": True},
    "zh-TW": {"label": "Chinese Traditional (繁體中文)", "whisper": "zh", "translator": "zh-TW", "voxcpm2": True},
    "th": {"label": "Thai (ไทย)", "whisper": "th", "translator": "th", "voxcpm2": True},
    "vi": {"label": "Vietnamese (Tiếng Việt)", "whisper": "vi", "translator": "vi", "voxcpm2": True},
    "ja": {"label": "Japanese (日本語)", "whisper": "ja", "translator": "ja", "voxcpm2": True},
    "ko": {"label": "Korean (한국어)", "whisper": "ko", "translator": "ko", "voxcpm2": True},
    "fr": {"label": "French (Français)", "whisper": "fr", "translator": "fr", "voxcpm2": True},
    "es": {"label": "Spanish (Español)", "whisper": "es", "translator": "es", "voxcpm2": True},
    "de": {"label": "German (Deutsch)", "whisper": "de", "translator": "de", "voxcpm2": True},
    "id": {"label": "Indonesian (Bahasa Indonesia)", "whisper": "id", "translator": "id", "voxcpm2": True},
    "ms": {"label": "Malay (Bahasa Melayu)", "whisper": "ms", "translator": "ms", "voxcpm2": True},
    "hi": {"label": "Hindi (हिन्दी)", "whisper": "hi", "translator": "hi", "voxcpm2": True},
    "ta": {"label": "Tamil (தமிழ்)", "whisper": "ta", "translator": "ta", "voxcpm2": True},
    "te": {"label": "Telugu (తెలుగు)", "whisper": "te", "translator": "te", "voxcpm2": True},
    "bn": {"label": "Bengali (বাংলা)", "whisper": "bn", "translator": "bn", "voxcpm2": True},
    "ar": {"label": "Arabic (العربية)", "whisper": "ar", "translator": "ar", "voxcpm2": True},
    "ru": {"label": "Russian (Русский)", "whisper": "ru", "translator": "ru", "voxcpm2": True},
    "pt": {"label": "Portuguese (Português)", "whisper": "pt", "translator": "pt", "voxcpm2": True},
    "it": {"label": "Italian (Italiano)", "whisper": "it", "translator": "it", "voxcpm2": True},
    "lo": {"label": "Lao (ລາວ)", "whisper": "lo", "translator": "lo", "voxcpm2": True},
    "my": {"label": "Burmese (မြန်မာ)", "whisper": "my", "translator": "my", "voxcpm2": True},
    "tl": {"label": "Filipino / Tagalog", "whisper": "tl", "translator": "tl", "voxcpm2": True},
}

# Whisper model catalog (includes large-v3 and large-v3-turbo)
WHISPER_MODELS: list[dict[str, str | int]] = [
    {"id": "tiny", "label": "Whisper Tiny (Fastest, ~75MB)", "vram_mb": 400},
    {"id": "base", "label": "Whisper Base (Fast, ~145MB)", "vram_mb": 600},
    {"id": "small", "label": "Whisper Small (Balanced, ~480MB)", "vram_mb": 1200},
    {"id": "medium", "label": "Whisper Medium (High Accuracy, ~1.5GB)", "vram_mb": 2500},
    {
        "id": "large-v3-turbo",
        "hf_repo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "label": "Whisper Large-v3-Turbo (Fast + Studio Accuracy, ~1.6GB)",
        "vram_mb": 2800,
    },
    {
        "id": "whisper-khmer",
        "hf_repo": "PhanithLIM/whisper-small-khmer-ct2",
        "label": "Whisper Khmer Specialist (Best for Khmer ASR, ~480MB)",
        "vram_mb": 1200,
    },
    {"id": "large-v3", "label": "Whisper Large-v3 (Maximum Accuracy, ~3GB)", "vram_mb": 4500},
]

TRANSLATION_STYLES: dict[str, dict[str, str]] = {
    "natural": {
        "label": "Natural Everyday Khmer",
        "guidance": "Translate into natural, everyday spoken dialogue with smooth phrasing, authentic particles, and warmth.",
    },
    "professional": {
        "label": "Professional Khmer",
        "guidance": "Polished, respectful, business-appropriate language without sounding stiff or robotic.",
    },
    "formal": {
        "label": "Formal Khmer",
        "guidance": "Courteous, dignified formal Khmer suitable for ceremonies, news, speeches, and official address.",
    },
    "subtitle_friendly": {
        "label": "Subtitle-Friendly Khmer",
        "guidance": "Crisp, scannable, grammatically clean Khmer optimized for fast subtitle reading without losing meaning, names, or gender pronouns.",
    },
    "casual": {
        "label": "Casual Conversational Khmer",
        "guidance": "Lively, modern, expressive casual speech suitable for friends, vlogs, comedy, and social videos.",
    },
    "movie_dubbing": {
        "label": "Cinematic Storytelling Khmer",
        "guidance": (
            "Translate for cinematic storytelling and movie dubbing: vivid, concise spoken dialogue that matches "
            "character emotion, rhythm, humor, and roughly the original speaking duration."
        ),
    },
    "emotional": {
        "label": "Emotional Dialogue Khmer",
        "guidance": "Deeply expressive, heartfelt spoken dialogue capturing raw feelings, intimacy, conflict, and drama.",
    },
    "documentary": {
        "label": "Documentary Narration Khmer",
        "guidance": "Clear, authoritative, engaging narration preserving factual precision, numbers, and smooth cadence.",
    },
    "educational": {
        "label": "Educational",
        "guidance": "Clear, easy-to-follow instructional phrasing keeping technical terms and examples consistent.",
    },
}

# Curated Multilingual Voice Characters Catalog (45+ Distinct Female & Male Characters)
# Works seamlessly with BOTH Edge-TTS (instant) AND VoxCPM2 (Voice Design / Controllable Cloning).
VOICE_CHARACTERS: list[dict[str, str | int]] = [
    # --- KHMER (ខ្មែរ) — 10 Distinct Characters (5 Female, 5 Male) ---
    {
        "id": "km_f_sreymom_natural", "name": "Sreymom (Natural)", "gender": "female", "language": "km",
        "role": "Conversational", "description": "Clear, natural everyday Khmer female voice.",
        "edge_voice_id": "km-KH-SreymomNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Khmer female voice, warm everyday conversational tone",
        "sample_text": "សួស្តី! ខ្ញុំឈ្មោះស្រីមុំ។ សំឡេងនេះសមស្របសម្រាប់ការសន្ទនាធម្មជាតិ។",
    },
    {
        "id": "km_f_bopha_warm", "name": "Bopha (Warm Storyteller)", "gender": "female", "language": "km",
        "role": "Storyteller", "description": "Soft, warm, gentle female voice ideal for drama & narration.",
        "edge_voice_id": "km-KH-SreymomNeural", "pitch": -5, "rate": -6,
        "voxcpm_prompt": "warm gentle mature female storyteller voice, calm emotional pacing",
        "sample_text": "សួស្តី! ខ្ញុំឈ្មោះបុប្ផា។ ខ្ញុំនឹងនិទានរឿងនេះជូនអ្នកដោយភាពកក់ក្តៅ។",
    },
    {
        "id": "km_f_dara_bright", "name": "Dara (Young & Energetic)", "gender": "female", "language": "km",
        "role": "Youthful", "description": "Bright, lively young female voice for comedy, vlogs & social videos.",
        "edge_voice_id": "km-KH-SreymomNeural", "pitch": 8, "rate": 6,
        "voxcpm_prompt": "young bright cheerful female voice, lively energetic tone",
        "sample_text": "សួស្តីអ្នកទាំងអស់គ្នា! ថ្ងៃនេះពិតជាសប្បាយខ្លាំងណាស់!",
    },
    {
        "id": "km_f_kanya_news", "name": "Kanya (News & Documentary)", "gender": "female", "language": "km",
        "role": "Documentary", "description": "Crisp, steady, articulate female voice for documentary & education.",
        "edge_voice_id": "km-KH-SreymomNeural", "pitch": -2, "rate": -2,
        "voxcpm_prompt": "professional articulate female documentary narrator voice, steady clear diction",
        "sample_text": "សូមស្វាគមន៍មកកាន់កម្មវិធីឯកសារ និងចំណេះដឹងទូទៅរបស់យើង។",
    },
    {
        "id": "km_f_mealea_dramatic", "name": "Mealea (Movie Heroine)", "gender": "female", "language": "km",
        "role": "Movie Dubbing", "description": "Expressive cinematic female voice for films and TV series.",
        "edge_voice_id": "km-KH-SreymomNeural", "pitch": 3, "rate": 2,
        "voxcpm_prompt": "expressive emotional female movie actress voice, cinematic dubbing style",
        "sample_text": "តើអ្នកដឹងទេថា ពេលវេលានេះសំខាន់ប៉ុណ្ណាសម្រាប់ពួកយើង?",
    },
    {
        "id": "km_m_piseth_natural", "name": "Piseth (Natural)", "gender": "male", "language": "km",
        "role": "Conversational", "description": "Clear, balanced everyday Khmer male voice.",
        "edge_voice_id": "km-KH-PisethNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Khmer male voice, friendly conversational tone",
        "sample_text": "សួស្តី! ខ្ញុំឈ្មោះពិសិដ្ឋ។ នេះជាសំឡេងប្រុសបែបធម្មជាតិ។",
    },
    {
        "id": "km_m_veasna_deep", "name": "Veasna (Deep Cinematic)", "gender": "male", "language": "km",
        "role": "Movie Hero", "description": "Deep, resonant male voice for movie trailers, heroes & recaps.",
        "edge_voice_id": "km-KH-PisethNeural", "pitch": -8, "rate": -5,
        "voxcpm_prompt": "deep resonant baritone male voice, cinematic movie narrator tone",
        "sample_text": "នៅក្នុងពិភពមួយដែលពោរពេញដោយអាថ៌កំបាំង រឿងរ៉ាវថ្មីបានចាប់ផ្តើម។",
    },
    {
        "id": "km_m_sokha_energetic", "name": "Sokha (Young & Lively)", "gender": "male", "language": "km",
        "role": "Youthful", "description": "Upbeat, fast-paced young male voice for comedy & commentary.",
        "edge_voice_id": "km-KH-PisethNeural", "pitch": 7, "rate": 7,
        "voxcpm_prompt": "young energetic male voice, enthusiastic casual social media tone",
        "sample_text": "ហេ! មើលនេះសិន វាពិតជាអស្ចារ្យហើយគួរឱ្យភ្ញាក់ផ្អើលមែន!",
    },
    {
        "id": "km_m_ratha_doc", "name": "Ratha (Documentary Host)", "gender": "male", "language": "km",
        "role": "Documentary", "description": "Calm, authoritative male voice for explainers and documentaries.",
        "edge_voice_id": "km-KH-PisethNeural", "pitch": -4, "rate": -3,
        "voxcpm_prompt": "calm authoritative mature male documentary narrator voice",
        "sample_text": "តាមការសិក្សាស្រាវជ្រាវ ប្រវត្តិសាស្ត្រនេះមានអាយុកាលរាប់រយឆ្នាំ។",
    },
    {
        "id": "km_m_vireak_warm", "name": "Vireak (Warm Storyteller)", "gender": "male", "language": "km",
        "role": "Storyteller", "description": "Gentle, friendly male voice for long-form storytelling.",
        "edge_voice_id": "km-KH-PisethNeural", "pitch": 2, "rate": -4,
        "voxcpm_prompt": "warm gentle friendly male storyteller voice, relaxed pacing",
        "sample_text": "សូមអង្គុយសម្រាក ហើយស្តាប់រឿងរ៉ាវដ៏ជក់ចិត្តនេះទាំងអស់គ្នា។",
    },

    # --- ENGLISH — 10 Distinct Characters (5 Female, 5 Male) ---
    {
        "id": "en_f_jenny", "name": "Jenny (Natural US)", "gender": "female", "language": "en",
        "role": "Conversational", "description": "Friendly, natural American female voice.",
        "edge_voice_id": "en-US-JennyNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "warm natural American female voice, friendly conversational tone",
        "sample_text": "Hi there! I'm Jenny, ready to bring your video dialogue to life naturally.",
    },
    {
        "id": "en_f_aria", "name": "Aria (Expressive Movie)", "gender": "female", "language": "en",
        "role": "Movie Dubbing", "description": "Dynamic, expressive female voice great for acting & dialogue.",
        "edge_voice_id": "en-US-AriaNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "expressive cinematic American female voice, rich emotional range",
        "sample_text": "Wait a second—you actually believed that was going to work?",
    },
    {
        "id": "en_f_michelle", "name": "Michelle (Warm Narrator)", "gender": "female", "language": "en",
        "role": "Storyteller", "description": "Smooth, comforting female narrator voice.",
        "edge_voice_id": "en-US-MichelleNeural", "pitch": -2, "rate": -3,
        "voxcpm_prompt": "smooth calm female storyteller voice, warm intimate tone",
        "sample_text": "Every great story begins with a single unexpected moment.",
    },
    {
        "id": "en_f_ana", "name": "Ana (Young & Bright)", "gender": "female", "language": "en",
        "role": "Youthful", "description": "Youthful, cheerful voice for kids, animation & upbeat characters.",
        "edge_voice_id": "en-US-AnaNeural", "pitch": 0, "rate": 2,
        "voxcpm_prompt": "bright cheerful young girl voice, playful animated tone",
        "sample_text": "Oh wow, look at that! Tomorrow is going to be the best day ever!",
    },
    {
        "id": "en_f_sonia", "name": "Sonia (British Documentary)", "gender": "female", "language": "en",
        "role": "Documentary", "description": "Refined British female voice for documentaries & education.",
        "edge_voice_id": "en-GB-SoniaNeural", "pitch": 0, "rate": -2,
        "voxcpm_prompt": "refined British female documentary narrator, articulate poised delivery",
        "sample_text": "Across centuries of history, this remarkable tradition has endured.",
    },
    {
        "id": "en_m_guy", "name": "Guy (Natural US)", "gender": "male", "language": "en",
        "role": "Conversational", "description": "Balanced, engaging American male voice.",
        "edge_voice_id": "en-US-GuyNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural engaging American male voice, clear conversational delivery",
        "sample_text": "Hey everyone, welcome back! Let's jump right into today's story.",
    },
    {
        "id": "en_m_christopher", "name": "Christopher (Deep Cinematic)", "gender": "male", "language": "en",
        "role": "Movie Hero", "description": "Deep, rich baritone male voice for movies & recaps.",
        "edge_voice_id": "en-US-ChristopherNeural", "pitch": -3, "rate": -4,
        "voxcpm_prompt": "deep cinematic baritone male voice, dramatic movie narrator",
        "sample_text": "In a city that never sleeps, one decision changed everything forever.",
    },
    {
        "id": "en_m_eric", "name": "Eric (Friendly Casual)", "gender": "male", "language": "en",
        "role": "Casual", "description": "Relaxed, approachable male voice for vlogs & dialogue.",
        "edge_voice_id": "en-US-EricNeural", "pitch": 0, "rate": 2,
        "voxcpm_prompt": "relaxed approachable young male voice, casual friendly tone",
        "sample_text": "Honestly, I had no idea that twist was coming until the very end!",
    },
    {
        "id": "en_m_andrew", "name": "Andrew (Warm Multilingual)", "gender": "male", "language": "en",
        "role": "Storyteller", "description": "Smooth, ultra-natural male voice for long-form narration.",
        "edge_voice_id": "en-US-AndrewNeural", "pitch": 0, "rate": -2,
        "voxcpm_prompt": "warm confident male storyteller voice, natural smooth rhythm",
        "sample_text": "Take a breath and listen closely to what happens next.",
    },
    {
        "id": "en_m_ryan", "name": "Ryan (British Host)", "gender": "male", "language": "en",
        "role": "Documentary", "description": "Polished British male narrator for explainers & news.",
        "edge_voice_id": "en-GB-RyanNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "polished British male documentary host, clear authoritative tone",
        "sample_text": "Let's examine how this breakthrough reshaped modern technology.",
    },

    # --- CHINESE MANDARIN (中文) — 8 Distinct Characters (4 Female, 4 Male) ---
    {
        "id": "zh_f_xiaoxiao", "name": "Xiaoxiao 晓晓 (Natural)", "gender": "female", "language": "zh-CN",
        "role": "Conversational", "description": "Warm, lively standard Mandarin female voice.",
        "edge_voice_id": "zh-CN-XiaoxiaoNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural warm Mandarin female voice, expressive conversational tone",
        "sample_text": "你好！我是晓晓，很高兴为你的视频配音。",
    },
    {
        "id": "zh_f_xiaoyi", "name": "Xiaoyi 晓伊 (Gentle Drama)", "gender": "female", "language": "zh-CN",
        "role": "Movie Dubbing", "description": "Sweet, expressive female voice ideal for TV drama & comedy.",
        "edge_voice_id": "zh-CN-XiaoyiNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "gentle expressive young Mandarin actress voice, cinematic tone",
        "sample_text": "真的吗？想到明天我就觉得特别兴奋！",
    },
    {
        "id": "zh_f_xiaobei", "name": "Xiaobei 晓北 (Lively Regional)", "gender": "female", "language": "zh-CN",
        "role": "Casual", "description": "Playful, humorous character voice for comedy & commentary.",
        "edge_voice_id": "zh-CN-liaoning-XiaobeiNeural", "pitch": 0, "rate": 2,
        "voxcpm_prompt": "playful humorous lively Chinese female character voice",
        "sample_text": "哈哈，这主意也太好玩了吧，咱们赶紧试试！",
    },
    {
        "id": "zh_f_hsiaochen", "name": "HsiaoChen 曉臻 (Soft Story)", "gender": "female", "language": "zh-CN",
        "role": "Storyteller", "description": "Soft, soothing Taiwanese-style Mandarin female voice.",
        "edge_voice_id": "zh-TW-HsiaoChenNeural", "pitch": 0, "rate": -3,
        "voxcpm_prompt": "soft soothing Mandarin female storyteller voice, gentle warmth",
        "sample_text": "在这个安静的夜晚，让我们一起听完这个温暖的故事。",
    },
    {
        "id": "zh_m_yunxi", "name": "Yunxi 云希 (Young Hero)", "gender": "female" if False else "male", "language": "zh-CN",
        "role": "Movie Dubbing", "description": "Clear, spirited young Mandarin male voice.",
        "edge_voice_id": "zh-CN-YunxiNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "clear spirited young Mandarin male voice, expressive drama tone",
        "sample_text": "你好！我是云希，声音自然流畅，适合电影和故事配音。",
    },
    {
        "id": "zh_m_yunjian", "name": "Yunjian 云健 (Deep Action)", "gender": "male", "language": "zh-CN",
        "role": "Movie Hero", "description": "Strong, deep male voice for movie recaps, sports & action.",
        "edge_voice_id": "zh-CN-YunjianNeural", "pitch": -2, "rate": 0,
        "voxcpm_prompt": "strong deep resonant Mandarin male voice, dramatic movie recap style",
        "sample_text": "关键时刻到了，接下来发生的一切超出了所有人的想象！",
    },
    {
        "id": "zh_m_yunyang", "name": "Yunyang 云扬 (Documentary)", "gender": "male", "language": "zh-CN",
        "role": "Documentary", "description": "Broadcast-grade professional male narrator.",
        "edge_voice_id": "zh-CN-YunyangNeural", "pitch": 0, "rate": -2,
        "voxcpm_prompt": "professional broadcast Mandarin male documentary narrator",
        "sample_text": "欢迎收看本期节目，今天我们一起探索背后的真实故事。",
    },
    {
        "id": "zh_m_yunxia", "name": "Yunxia 云夏 (Youthful)", "gender": "male", "language": "zh-CN",
        "role": "Youthful", "description": "Youthful boyish voice for younger male characters.",
        "edge_voice_id": "zh-CN-YunxiaNeural", "pitch": 0, "rate": 2,
        "voxcpm_prompt": "youthful bright teenage boy Mandarin voice, energetic",
        "sample_text": "妈妈，这是你做过最好吃的年夜饭！",
    },

    # --- THAI (ไทย) — 4 Distinct Characters ---
    {
        "id": "th_f_premwadee", "name": "Premwadee (Natural Thai)", "gender": "female", "language": "th",
        "role": "Conversational", "description": "Clear, natural Thai female voice.",
        "edge_voice_id": "th-TH-PremwadeeNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Thai female voice, friendly tone",
        "sample_text": "สวัสดีค่ะ ยินดีต้อนรับสู่สตูดิโอแปลวิดีโอด้วย AI ค่ะ",
    },
    {
        "id": "th_f_premwadee_warm", "name": "Nara (Warm Thai Story)", "gender": "female", "language": "th",
        "role": "Storyteller", "description": "Soft, expressive Thai female voice for dramas.",
        "edge_voice_id": "th-TH-PremwadeeNeural", "pitch": -5, "rate": -5,
        "voxcpm_prompt": "warm gentle Thai female storyteller voice",
        "sample_text": "เรื่องราวนี้เริ่มต้นขึ้นในค่ำคืนที่แสนพิเศษค่ะ",
    },
    {
        "id": "th_m_niwat", "name": "Niwat (Natural Thai)", "gender": "male", "language": "th",
        "role": "Conversational", "description": "Balanced Thai male voice for dialogue & narration.",
        "edge_voice_id": "th-TH-NiwatNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Thai male voice, warm delivery",
        "sample_text": "สวัสดีครับ นี่คือตัวอย่างเสียงพากย์ภาษาไทยครับ",
    },
    {
        "id": "th_m_niwat_deep", "name": "Arthit (Deep Cinematic Thai)", "gender": "male", "language": "th",
        "role": "Movie Hero", "description": "Deep Thai male narrator for movie recaps.",
        "edge_voice_id": "th-TH-NiwatNeural", "pitch": -7, "rate": -4,
        "voxcpm_prompt": "deep resonant Thai male cinematic narrator voice",
        "sample_text": "และนี่คือจุดเริ่มต้นของเหตุการณ์ที่เปลี่ยนทุกสิ่งไปตลอดกาล",
    },

    # --- VIETNAMESE (Tiếng Việt) — 4 Distinct Characters ---
    {
        "id": "vi_f_hoaimy", "name": "Hoai My (Natural Vietnamese)", "gender": "female", "language": "vi",
        "role": "Conversational", "description": "Clear, expressive Vietnamese female voice.",
        "edge_voice_id": "vi-VN-HoaiMyNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Vietnamese female voice",
        "sample_text": "Xin chào! Đây là giọng đọc tiếng Việt tự nhiên của chúng tôi.",
    },
    {
        "id": "vi_f_linh_bright", "name": "Linh (Youthful Vietnamese)", "gender": "female", "language": "vi",
        "role": "Youthful", "description": "Bright, lively young Vietnamese female voice.",
        "edge_voice_id": "vi-VN-HoaiMyNeural", "pitch": 6, "rate": 5,
        "voxcpm_prompt": "bright energetic young Vietnamese female voice",
        "sample_text": "Tuyệt vời quá! Hôm nay chắc chắn sẽ rất vui đấy!",
    },
    {
        "id": "vi_m_namminh", "name": "Nam Minh (Natural Vietnamese)", "gender": "male", "language": "vi",
        "role": "Conversational", "description": "Warm Vietnamese male voice for dubbing.",
        "edge_voice_id": "vi-VN-NamMinhNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural warm Vietnamese male voice",
        "sample_text": "Xin chào các bạn, chào mừng đến với chương trình hôm nay.",
    },
    {
        "id": "vi_m_khoa_deep", "name": "Khoa (Deep Movie Vietnamese)", "gender": "male", "language": "vi",
        "role": "Movie Hero", "description": "Deep cinematic Vietnamese male narrator.",
        "edge_voice_id": "vi-VN-NamMinhNeural", "pitch": -7, "rate": -4,
        "voxcpm_prompt": "deep cinematic Vietnamese male narrator voice",
        "sample_text": "Một bí mật lớn sắp được hé lộ ngay sau đây.",
    },

    # --- JAPANESE (日本語) — 4 Distinct Characters ---
    {
        "id": "ja_f_nanami", "name": "Nanami 七海 (Natural)", "gender": "female", "language": "ja",
        "role": "Conversational", "description": "Clear, natural Japanese female voice.",
        "edge_voice_id": "ja-JP-NanamiNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural gentle Japanese female voice",
        "sample_text": "こんにちは！自然な日本語の吹き替え音声のサンプルです。",
    },
    {
        "id": "ja_f_shiori", "name": "Shiori 栞 (Young Expressive)", "gender": "female", "language": "ja",
        "role": "Youthful", "description": "Lively youthful Japanese female voice.",
        "edge_voice_id": "ja-JP-NanamiNeural", "pitch": 6, "rate": 4,
        "voxcpm_prompt": "bright youthful Japanese female anime-style voice",
        "sample_text": "わあ、すごい！明日が本当に楽しみだね！",
    },
    {
        "id": "ja_m_keita", "name": "Keita 圭太 (Natural)", "gender": "male", "language": "ja",
        "role": "Conversational", "description": "Friendly, clear Japanese male voice.",
        "edge_voice_id": "ja-JP-KeitaNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Japanese male voice",
        "sample_text": "こんにちは、圭太です。自然な吹き替え音声をお届けします。",
    },
    {
        "id": "ja_m_daichi", "name": "Daichi 大地 (Deep Narrator)", "gender": "male", "language": "ja",
        "role": "Movie Hero", "description": "Deep dramatic Japanese male narrator.",
        "edge_voice_id": "ja-JP-KeitaNeural", "pitch": -7, "rate": -5,
        "voxcpm_prompt": "deep dramatic Japanese male movie narrator voice",
        "sample_text": "すべてを変える運命の瞬間が、今始まろうとしている。",
    },

    # --- KOREAN (한국어) — 4 Distinct Characters ---
    {
        "id": "ko_f_sunhi", "name": "SunHi 선희 (Natural)", "gender": "female", "language": "ko",
        "role": "Conversational", "description": "Warm, natural Korean female voice.",
        "edge_voice_id": "ko-KR-SunHiNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural warm Korean female voice",
        "sample_text": "안녕하세요! 자연스러운 한국어 더빙 음성 미리듣기입니다.",
    },
    {
        "id": "ko_f_jiyoon", "name": "JiYoon 지윤 (Bright Drama)", "gender": "female", "language": "ko",
        "role": "Youthful", "description": "Bright, lively Korean drama female character.",
        "edge_voice_id": "ko-KR-SunHiNeural", "pitch": 6, "rate": 4,
        "voxcpm_prompt": "bright lively young Korean female drama voice",
        "sample_text": "정말요? 내일이 너무 기대돼요!",
    },
    {
        "id": "ko_m_injoon", "name": "InJoon 인준 (Natural)", "gender": "male", "language": "ko",
        "role": "Conversational", "description": "Clear, engaging Korean male voice.",
        "edge_voice_id": "ko-KR-InJoonNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Korean male voice",
        "sample_text": "안녕하세요, 오늘 이야기를 함께 들려드릴 인준입니다.",
    },
    {
        "id": "ko_m_minho", "name": "MinHo 민호 (Deep Cinematic)", "gender": "male", "language": "ko",
        "role": "Movie Hero", "description": "Deep resonant Korean male narrator for films.",
        "edge_voice_id": "ko-KR-InJoonNeural", "pitch": -7, "rate": -5,
        "voxcpm_prompt": "deep resonant Korean male cinematic narrator voice",
        "sample_text": "모든 것을 뒤바꿀 결정적인 순간이 다가오고 있습니다.",
    },

    # --- GERMAN (Deutsch) — 4 Distinct Characters ---
    {
        "id": "de_f_katja_natural", "name": "Katja (Natural German)", "gender": "female", "language": "de",
        "role": "Conversational", "description": "Clear, natural everyday German female voice.",
        "edge_voice_id": "de-DE-KatjaNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear German female voice, warm conversational tone",
        "sample_text": "Hallo zusammen! Dies ist eine natürliche deutsche Sprachprobe.",
    },
    {
        "id": "de_f_amala_drama", "name": "Amala (Expressive German)", "gender": "female", "language": "de",
        "role": "Movie Dubbing", "description": "Expressive German female voice for films and series.",
        "edge_voice_id": "de-DE-AmalaNeural", "pitch": 2, "rate": 2,
        "voxcpm_prompt": "expressive cinematic German female actress voice",
        "sample_text": "Glaubst du wirklich, dass wir das heute noch schaffen können?",
    },
    {
        "id": "de_m_conrad_natural", "name": "Conrad (Natural German)", "gender": "male", "language": "de",
        "role": "Conversational", "description": "Clear, balanced German male voice for dialogue & narration.",
        "edge_voice_id": "de-DE-ConradNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear German male voice, friendly articulate tone",
        "sample_text": "Guten Tag! Willkommen zu unserer heutigen Videopräsentation.",
    },
    {
        "id": "de_m_killian_cinematic", "name": "Killian (Deep German Hero)", "gender": "male", "language": "de",
        "role": "Movie Hero", "description": "Deep, authoritative German male voice for cinema & documentary.",
        "edge_voice_id": "de-DE-KillianNeural", "pitch": -5, "rate": -3,
        "voxcpm_prompt": "deep authoritative German male documentary and movie narrator voice",
        "sample_text": "In einer Welt voller Geheimnisse beginnt jetzt ein neues Kapitel.",
    },

    # --- HINDI / INDIAN LANGUAGES (हिन्दी / தமிழ் / తెలుగు) — 6 Distinct Characters ---
    {
        "id": "hi_f_swara_natural", "name": "Swara स्वरा (Natural Hindi)", "gender": "female", "language": "hi",
        "role": "Conversational", "description": "Warm, clear natural Hindi female voice.",
        "edge_voice_id": "hi-IN-SwaraNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural warm Hindi female conversational voice",
        "sample_text": "नमस्ते दोस्तों! यह एक प्राकृतिक हिंदी आवाज़ का नमूना है।",
    },
    {
        "id": "hi_f_ananya_story", "name": "Ananya अनन्या (Warm Storyteller)", "gender": "female", "language": "hi",
        "role": "Storyteller", "description": "Expressive Hindi female voice for drama & storytelling.",
        "edge_voice_id": "hi-IN-SwaraNeural", "pitch": -4, "rate": -4,
        "voxcpm_prompt": "warm expressive Hindi female drama storyteller voice",
        "sample_text": "आज हम एक बेहद दिलचस्प कहानी सुनने जा रहे हैं।",
    },
    {
        "id": "hi_m_madhur_natural", "name": "Madhur मधुर (Natural Hindi)", "gender": "male", "language": "hi",
        "role": "Conversational", "description": "Clear, natural everyday Hindi male voice.",
        "edge_voice_id": "hi-IN-MadhurNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Hindi male voice, friendly conversational tone",
        "sample_text": "नमस्ते! हमारे स्टूडियो में आपका हार्दिक स्वागत है।",
    },
    {
        "id": "hi_m_arjun_cinematic", "name": "Arjun अर्जुन (Deep Hindi Hero)", "gender": "male", "language": "hi",
        "role": "Movie Hero", "description": "Deep resonant Hindi male voice for movie dubbing & trailers.",
        "edge_voice_id": "hi-IN-MadhurNeural", "pitch": -6, "rate": -4,
        "voxcpm_prompt": "deep resonant Hindi male cinematic movie narrator voice",
        "sample_text": "यह कहानी अब एक नए और रोमांचक मोड़ पर आ चुकी है।",
    },
    {
        "id": "ta_f_pallavi", "name": "Pallavi பல்லவி (Tamil Female)", "gender": "female", "language": "ta",
        "role": "Conversational", "description": "Clear, natural Tamil female voice.",
        "edge_voice_id": "ta-IN-PallaviNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Tamil female voice",
        "sample_text": "வணக்கம்! இது தமிழ் குரல் மாதிரி.",
    },
    {
        "id": "ta_m_valluvar", "name": "Valluvar வள்ளுவர் (Tamil Male)", "gender": "male", "language": "ta",
        "role": "Conversational", "description": "Clear, natural Tamil male voice.",
        "edge_voice_id": "ta-IN-ValluvarNeural", "pitch": 0, "rate": 0,
        "voxcpm_prompt": "natural clear Tamil male voice",
        "sample_text": "வணக்கம்! எங்கள் ஒலிப்பதிவு ஸ்டுடியோவிற்கு நல்வரவு.",
    },
]

VOICE_CHARACTERS_BY_ID: dict[str, dict[str, str | int]] = {c["id"]: c for c in VOICE_CHARACTERS}


# Multi-speaker distinct Edge-TTS fallback pools strictly separated by gender.
# Multiple speakers of the same gender get distinct voices and subtle pitch/timbre offsets when needed.
FALLBACK_VOICE_POOLS: dict[str, dict[str, list[dict[str, str | int]]]] = {
    "km": {
        "female": [
            {"id": "km-KH-SreymomNeural", "label": "Khmer Female 1 (Sreymom)", "pitch": 0, "rate": 0},
            {"id": "km-KH-SreymomNeural", "label": "Khmer Female 2 (Sreymom Warm)", "pitch": -6, "rate": -3},
            {"id": "km-KH-SreymomNeural", "label": "Khmer Female 3 (Sreymom Bright)", "pitch": 6, "rate": 3},
        ],
        "male": [
            {"id": "km-KH-PisethNeural", "label": "Khmer Male 1 (Piseth)", "pitch": 0, "rate": 0},
            {"id": "km-KH-PisethNeural", "label": "Khmer Male 2 (Piseth Deep)", "pitch": -6, "rate": -3},
            {"id": "km-KH-PisethNeural", "label": "Khmer Male 3 (Piseth Crisp)", "pitch": 5, "rate": 3},
        ],
    },
    "en": {
        "female": [
            {"id": "en-US-JennyNeural", "label": "English Female 1 (Jenny)", "pitch": 0, "rate": 0},
            {"id": "en-US-AriaNeural", "label": "English Female 2 (Aria)", "pitch": 0, "rate": 0},
            {"id": "en-US-MichelleNeural", "label": "English Female 3 (Michelle)", "pitch": 0, "rate": 0},
            {"id": "en-GB-SoniaNeural", "label": "English Female 4 (Sonia)", "pitch": 0, "rate": 0},
        ],
        "male": [
            {"id": "en-US-GuyNeural", "label": "English Male 1 (Guy)", "pitch": 0, "rate": 0},
            {"id": "en-US-ChristopherNeural", "label": "English Male 2 (Christopher)", "pitch": 0, "rate": 0},
            {"id": "en-US-EricNeural", "label": "English Male 3 (Eric)", "pitch": 0, "rate": 0},
            {"id": "en-GB-RyanNeural", "label": "English Male 4 (Ryan)", "pitch": 0, "rate": 0},
        ],
    },
    "zh-CN": {
        "female": [
            {"id": "zh-CN-XiaoxiaoNeural", "label": "Chinese Female 1 (Xiaoxiao)", "pitch": 0, "rate": 0},
            {"id": "zh-CN-XiaoyiNeural", "label": "Chinese Female 2 (Xiaoyi)", "pitch": 0, "rate": 0},
            {"id": "zh-CN-liaoning-XiaobeiNeural", "label": "Chinese Female 3 (Xiaobei)", "pitch": 0, "rate": 0},
        ],
        "male": [
            {"id": "zh-CN-YunxiNeural", "label": "Chinese Male 1 (Yunxi)", "pitch": 0, "rate": 0},
            {"id": "zh-CN-YunjianNeural", "label": "Chinese Male 2 (Yunjian)", "pitch": 0, "rate": 0},
            {"id": "zh-CN-YunyangNeural", "label": "Chinese Male 3 (Yunyang)", "pitch": 0, "rate": 0},
        ],
    },
    "zh-TW": {
        "female": [
            {"id": "zh-TW-HsiaoChenNeural", "label": "Chinese TW Female 1 (HsiaoChen)", "pitch": 0, "rate": 0},
            {"id": "zh-TW-HsiaoYuNeural", "label": "Chinese TW Female 2 (HsiaoYu)", "pitch": 0, "rate": 0},
        ],
        "male": [
            {"id": "zh-TW-YunJheNeural", "label": "Chinese TW Male 1 (YunJhe)", "pitch": 0, "rate": 0},
            {"id": "zh-TW-YunJheNeural", "label": "Chinese TW Male 2 (YunJhe Deep)", "pitch": -5, "rate": -2},
        ],
    },
    "th": {
        "female": [
            {"id": "th-TH-PremwadeeNeural", "label": "Thai Female 1 (Premwadee)", "pitch": 0, "rate": 0},
            {"id": "th-TH-PremwadeeNeural", "label": "Thai Female 2 (Premwadee Warm)", "pitch": -5, "rate": -2},
        ],
        "male": [
            {"id": "th-TH-NiwatNeural", "label": "Thai Male 1 (Niwat)", "pitch": 0, "rate": 0},
            {"id": "th-TH-NiwatNeural", "label": "Thai Male 2 (Niwat Deep)", "pitch": -5, "rate": -2},
        ],
    },
    "vi": {
        "female": [
            {"id": "vi-VN-HoaiMyNeural", "label": "Vietnamese Female 1 (HoaiMy)", "pitch": 0, "rate": 0},
            {"id": "vi-VN-HoaiMyNeural", "label": "Vietnamese Female 2 (HoaiMy Bright)", "pitch": 5, "rate": 2},
        ],
        "male": [
            {"id": "vi-VN-NamMinhNeural", "label": "Vietnamese Male 1 (NamMinh)", "pitch": 0, "rate": 0},
            {"id": "vi-VN-NamMinhNeural", "label": "Vietnamese Male 2 (NamMinh Deep)", "pitch": -5, "rate": -2},
        ],
    },
    "ja": {
        "female": [
            {"id": "ja-JP-NanamiNeural", "label": "Japanese Female 1 (Nanami)", "pitch": 0, "rate": 0},
            {"id": "ja-JP-NanamiNeural", "label": "Japanese Female 2 (Nanami Soft)", "pitch": -5, "rate": -2},
        ],
        "male": [
            {"id": "ja-JP-KeitaNeural", "label": "Japanese Male 1 (Keita)", "pitch": 0, "rate": 0},
            {"id": "ja-JP-KeitaNeural", "label": "Japanese Male 2 (Keita Deep)", "pitch": -5, "rate": -2},
        ],
    },
    "ko": {
        "female": [
            {"id": "ko-KR-SunHiNeural", "label": "Korean Female 1 (SunHi)", "pitch": 0, "rate": 0},
            {"id": "ko-KR-SunHiNeural", "label": "Korean Female 2 (SunHi Soft)", "pitch": -5, "rate": -2},
        ],
        "male": [
            {"id": "ko-KR-InJoonNeural", "label": "Korean Male 1 (InJoon)", "pitch": 0, "rate": 0},
            {"id": "ko-KR-InJoonNeural", "label": "Korean Male 2 (InJoon Deep)", "pitch": -5, "rate": -2},
        ],
    },
    "fr": {
        "female": [{"id": "fr-FR-DeniseNeural", "label": "French Female (Denise)", "pitch": 0, "rate": 0}],
        "male": [{"id": "fr-FR-HenriNeural", "label": "French Male (Henri)", "pitch": 0, "rate": 0}],
    },
    "es": {
        "female": [{"id": "es-ES-ElviraNeural", "label": "Spanish Female (Elvira)", "pitch": 0, "rate": 0}],
        "male": [{"id": "es-ES-AlvaroNeural", "label": "Spanish Male (Alvaro)", "pitch": 0, "rate": 0}],
    },
    "de": {
        "female": [
            {"id": "de-DE-KatjaNeural", "label": "German Female 1 (Katja)", "pitch": 0, "rate": 0},
            {"id": "de-DE-AmalaNeural", "label": "German Female 2 (Amala)", "pitch": 0, "rate": 0},
            {"id": "de-DE-KatjaNeural", "label": "German Female 3 (Katja Warm)", "pitch": -5, "rate": -2},
        ],
        "male": [
            {"id": "de-DE-ConradNeural", "label": "German Male 1 (Conrad)", "pitch": 0, "rate": 0},
            {"id": "de-DE-KillianNeural", "label": "German Male 2 (Killian)", "pitch": 0, "rate": 0},
            {"id": "de-DE-ConradNeural", "label": "German Male 3 (Conrad Deep)", "pitch": -6, "rate": -3},
        ],
    },
    "id": {
        "female": [{"id": "id-ID-GadisNeural", "label": "Indonesian Female (Gadis)", "pitch": 0, "rate": 0}],
        "male": [{"id": "id-ID-ArdiNeural", "label": "Indonesian Male (Ardi)", "pitch": 0, "rate": 0}],
    },
    "ms": {
        "female": [{"id": "ms-MY-YasminNeural", "label": "Malay Female (Yasmin)", "pitch": 0, "rate": 0}],
        "male": [{"id": "ms-MY-OsmanNeural", "label": "Malay Male (Osman)", "pitch": 0, "rate": 0}],
    },
    "hi": {
        "female": [
            {"id": "hi-IN-SwaraNeural", "label": "Hindi Female 1 (Swara)", "pitch": 0, "rate": 0},
            {"id": "hi-IN-SwaraNeural", "label": "Hindi Female 2 (Swara Warm)", "pitch": -5, "rate": -3},
            {"id": "hi-IN-SwaraNeural", "label": "Hindi Female 3 (Swara Bright)", "pitch": 5, "rate": 3},
        ],
        "male": [
            {"id": "hi-IN-MadhurNeural", "label": "Hindi Male 1 (Madhur)", "pitch": 0, "rate": 0},
            {"id": "hi-IN-MadhurNeural", "label": "Hindi Male 2 (Madhur Deep)", "pitch": -6, "rate": -3},
            {"id": "hi-IN-MadhurNeural", "label": "Hindi Male 3 (Madhur Crisp)", "pitch": 5, "rate": 3},
        ],
    },
    "ta": {
        "female": [{"id": "ta-IN-PallaviNeural", "label": "Tamil Female (Pallavi)", "pitch": 0, "rate": 0}],
        "male": [{"id": "ta-IN-ValluvarNeural", "label": "Tamil Male (Valluvar)", "pitch": 0, "rate": 0}],
    },
    "te": {
        "female": [{"id": "te-IN-ShrutiNeural", "label": "Telugu Female (Shruti)", "pitch": 0, "rate": 0}],
        "male": [{"id": "te-IN-MohanNeural", "label": "Telugu Male (Mohan)", "pitch": 0, "rate": 0}],
    },
    "bn": {
        "female": [{"id": "bn-IN-TanishaaNeural", "label": "Bengali Female (Tanishaa)", "pitch": 0, "rate": 0}],
        "male": [{"id": "bn-IN-BashkarNeural", "label": "Bengali Male (Bashkar)", "pitch": 0, "rate": 0}],
    },
    "ar": {
        "female": [{"id": "ar-SA-ZariyahNeural", "label": "Arabic Female (Zariyah)", "pitch": 0, "rate": 0}],
        "male": [{"id": "ar-SA-HamedNeural", "label": "Arabic Male (Hamed)", "pitch": 0, "rate": 0}],
    },
    "ru": {
        "female": [{"id": "ru-RU-SvetlanaNeural", "label": "Russian Female (Svetlana)", "pitch": 0, "rate": 0}],
        "male": [{"id": "ru-RU-DmitryNeural", "label": "Russian Male (Dmitry)", "pitch": 0, "rate": 0}],
    },
    "pt": {
        "female": [{"id": "pt-BR-FranciscaNeural", "label": "Portuguese Female (Francisca)", "pitch": 0, "rate": 0}],
        "male": [{"id": "pt-BR-AntonioNeural", "label": "Portuguese Male (Antonio)", "pitch": 0, "rate": 0}],
    },
    "it": {
        "female": [{"id": "it-IT-ElsaNeural", "label": "Italian Female (Elsa)", "pitch": 0, "rate": 0}],
        "male": [{"id": "it-IT-DiegoNeural", "label": "Italian Male (Diego)", "pitch": 0, "rate": 0}],
    },
    "lo": {
        "female": [{"id": "lo-LA-KeomanyNeural", "label": "Lao Female (Keomany)", "pitch": 0, "rate": 0}],
        "male": [{"id": "lo-LA-ChanthavongNeural", "label": "Lao Male (Chanthavong)", "pitch": 0, "rate": 0}],
    },
    "my": {
        "female": [{"id": "my-MM-NilarNeural", "label": "Burmese Female (Nilar)", "pitch": 0, "rate": 0}],
        "male": [{"id": "my-MM-ThihaNeural", "label": "Burmese Male (Thiha)", "pitch": 0, "rate": 0}],
    },
    "tl": {
        "female": [{"id": "fil-PH-BlessicaNeural", "label": "Filipino Female (Blessica)", "pitch": 0, "rate": 0}],
        "male": [{"id": "fil-PH-AngeloNeural", "label": "Filipino Male (Angelo)", "pitch": 0, "rate": 0}],
    },
}

SPEAKER_COLORS: list[str] = [
    "#ec4899",  # Pink (Female 1)
    "#3b82f6",  # Blue (Male 1)
    "#a855f7",  # Purple
    "#10b981",  # Emerald
    "#f59e0b",  # Amber
    "#06b6d4",  # Cyan
    "#ef4444",  # Rose/Red
    "#84cc16",  # Lime
]

RENDER_PROFILES: dict[str, dict[str, str | int]] = {
    "fast_preview": {
        "label": "Fast Preview",
        "description": "Quick draft render (720p, fast encode) for checking sync and subtitles.",
        "cpu_preset": "ultrafast",
        "nvenc_preset": "p1",
        "crf": 27,
        "cq": 29,
        "max_height": 720,
        "audio_bitrate": "128k",
    },
    "balanced": {
        "label": "Balanced",
        "description": "Optimal speed and crisp quality for everyday publishing.",
        "cpu_preset": "fast",
        "nvenc_preset": "p3",
        "crf": 21,
        "cq": 23,
        "max_height": 0,
        "audio_bitrate": "192k",
    },
    "high_quality": {
        "label": "High Quality",
        "description": "Broadcast-grade clarity with higher bitrate audio.",
        "cpu_preset": "medium",
        "nvenc_preset": "p5",
        "crf": 18,
        "cq": 19,
        "max_height": 0,
        "audio_bitrate": "256k",
    },
    "maximum_quality": {
        "label": "Maximum Quality",
        "description": "Near-lossless archival quality.",
        "cpu_preset": "slow",
        "nvenc_preset": "p6",
        "crf": 15,
        "cq": 16,
        "max_height": 0,
        "audio_bitrate": "320k",
    },
}
