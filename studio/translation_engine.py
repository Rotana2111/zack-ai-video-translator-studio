"""
Context-Aware Natural Dialogue AI Translation Engine (v2.0).

Features:
  - Natural Spoken Dialogue Pre-Normalization (fixes idioms, slang & MT double-pivot traps)
  - Conversational Utterance Grouping (joins mid-sentence fragments so MT sees full clause context)
  - Fast batched Google GTX JSON endpoint (20+ lines per HTTP call, ~0.4s/batch) + parallel MyMemory fallback
  - Style-Aware & Speaker-Gender-Aware Natural Post-Processor (transforms stiff textbook Khmer/multilingual
    output into natural spoken movie/conversational dubbing, strips zero-width spaces, fixes family pronouns
    and male/female particles បាទ / ចាស, prevents English title leakage)
  - Full-Story Context LLM Mode (Google Gemini, Groq, DeepSeek, OpenRouter, OpenAI, Local Ollama)
  - Versioned Translation Memory (v2) with strict protection of user-edited lines
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import httpx
from deep_translator import MyMemoryTranslator

from studio.cache_manager import (
    CACHE_SCHEMA_VERSION,
    ProjectCacheStore,
    compute_text_hash,
    make_cache_key,
)
from studio.config import LANGUAGES, TM_FILE, TRANSLATION_STYLES
from studio.emotion_engine import analyze_segments_emotions
from studio.khmer_localizer import (
    CONTEXTUAL_EN_IDIOM_REPLACEMENTS,
    CONTEXTUAL_ZH_IDIOM_REPLACEMENTS,
    auto_detect_translation_style,
    check_khmer_pronoun_consistency,
    compress_khmer_for_dubbing,
    enforce_khmer_pronoun_consistency,
    estimate_spoken_duration_sec,
    localize_khmer_numbers_and_units,
    resolve_contextual_khmer_idiom,
    run_translation_qa,
)
from studio.logging_utils import get_logger
from studio.models import AppSettings, CharacterProfile, Segment, SpeakerProfile

log = get_logger("translation")

# Circuit breaker timestamp: if GTX ever returns 429, pause GTX for 60s instead of wasting time per line
_GTX_COOLDOWN_UNTIL = 0.0
_HTTP_CLIENT: httpx.Client | None = None
_TM_VERSION = "v4"

_CASUAL_STYLES = {"movie_dubbing", "natural", "casual", "emotional"}
_TERMINAL_PUNCT = re.compile(r"[.!?។៕。！？…\"'”’)\]]\s*$")


def _get_http_client() -> httpx.Client:
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        _HTTP_CLIENT = httpx.Client(
            timeout=httpx.Timeout(20.0, connect=6.0),
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            follow_redirects=True,
        )
    return _HTTP_CLIENT


# ---------------------------------------------------------------------------
# Persistent Translation Memory (Versioned v2 so old literal v1 entries don't override)
# ---------------------------------------------------------------------------
class TranslationMemory:
    def __init__(self, path: Path = TM_FILE):
        self.path = path
        self._data: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                self._data = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def _make_key(src_lang: str, tgt_lang: str, style: str, text: str) -> str:
        norm = re.sub(r"\s+", " ", (text or "").strip().lower())
        return f"{_TM_VERSION}|{src_lang}|{tgt_lang}|{style}|{norm}"

    def lookup(self, src_lang: str, tgt_lang: str, style: str, text: str) -> str | None:
        return self._data.get(self._make_key(src_lang, tgt_lang, style, text))

    def store(self, src_lang: str, tgt_lang: str, style: str, source_text: str, translated_text: str) -> None:
        if not source_text.strip() or not translated_text.strip():
            return
        self._data[self._make_key(src_lang, tgt_lang, style, source_text)] = translated_text.strip()

    def count(self) -> int:
        return len(self._data)


_TM = TranslationMemory()


def record_user_translation_edit(
    src_lang: str,
    tgt_lang: str,
    style: str,
    orig_text: str,
    edited_trans: str,
    project_id: str = "",
    project_dir: str | Path | None = None,
    video_fingerprint: str = "",
    audio_fingerprint: str = "",
    segment_id: int = 0,
    speaker_id: str = "",
) -> None:
    """
    Persist user-corrected translations STRICTLY inside the owning project's isolated cache.
    Never writes to a cross-project global TM so Project A edits can NEVER contaminate Project B.
    """
    if not project_id or not project_dir:
        return
    store = ProjectCacheStore(project_dir, project_id)
    ck = make_cache_key(
        project_id=project_id,
        video_fingerprint=video_fingerprint,
        audio_fingerprint=audio_fingerprint,
        segment_id=segment_id,
        source_text=orig_text,
        target_language=tgt_lang,
        voice_profile_id=speaker_id,
        model_version=f"{CACHE_SCHEMA_VERSION}|user_edit|{style}",
    )
    store.put("translation", ck, edited_trans.strip())
    store.save()


def get_tm_stats() -> dict[str, int]:
    return {"entries": 0, "isolated_per_project": 1}


# ---------------------------------------------------------------------------
# Glossary Protection Helpers
# ---------------------------------------------------------------------------
def _protect_glossary(text: str, glossary: dict[str, str]) -> tuple[str, dict[str, str]]:
    if not glossary:
        return text, {}
    protected = text
    tokens: dict[str, str] = {}
    for idx, (src_term, tgt_term) in enumerate(sorted(glossary.items(), key=lambda kv: len(kv[0]), reverse=True)):
        if not src_term.strip() or not tgt_term.strip():
            continue
        pattern = re.compile(re.escape(src_term.strip()), re.IGNORECASE)
        if pattern.search(protected):
            token = f"GLOSSX{idx}X"
            protected = pattern.sub(token, protected)
            tokens[token] = tgt_term.strip()
    return protected, tokens


def _restore_glossary(text: str, tokens: dict[str, str]) -> str:
    out = text
    for token, replacement in tokens.items():
        out = re.sub(re.escape(token), replacement, out, flags=re.IGNORECASE)
    return out


# ---------------------------------------------------------------------------
# Natural Spoken Dialogue Pre-Normalization (Fixes Idioms & Pivot Traps)
# ---------------------------------------------------------------------------
_SPECIAL_EXPRESSIONS: dict[str, dict[str, str]] = {
    "EXPRPHONEHELLO": {
        "km": "អាឡូ!",
        "en": "Hello?",
        "zh-CN": "喂？",
        "th": "ฮัลโหล",
        "vi": "Alo?",
    },
    "EXPROMG": {
        "km": "ឱព្រះអើយ!",
        "en": "Oh my God!",
        "zh-CN": "我的天呐！",
        "th": "โอ้พระเจ้า!",
        "vi": "Trời ơi!",
    },
    "EXPROUCH": {
        "km": "អូយ! ឈឺណាស់!",
        "en": "Ouch, that hurts!",
        "zh-CN": "好痛啊！",
        "th": "โอ๊ย เจ็บจัง!",
        "vi": "Ui da, đau quá!",
    },
    "EXPRFREEZE": {
        "km": "កុំកម្រើក!",
        "en": "Freeze! Don't move!",
        "zh-CN": "别动！",
        "th": "อย่าขยับ!",
        "vi": "Đứng yên!",
    },
    "EXPRSETTLED": {
        "km": "សម្រេចចឹងចុះ!",
        "en": "It's settled then!",
        "zh-CN": "就这么定了！",
        "th": "ตกลงตามนี้เลย!",
        "vi": "Quyết định vậy đi!",
    },
    "EXPRITSTRUE": {
        "km": "ពិតមែនហើយ!",
        "en": "It's true!",
        "zh-CN": "是真的！",
        "th": "เรื่องจริงนะ!",
        "vi": "Thật đấy!",
    },
    "EXPRYEAHYEAH": {
        "km": "មែនហើយៗ!",
        "en": "Yeah, yeah, right!",
        "zh-CN": "对对对！",
        "th": "ใช่ๆ ถูกต้อง!",
        "vi": "Đúng rồi, đúng rồi!",
    },
    "EXPRVICK": {
        "km": "ឈាងក្បាលទំពែក",
        "en": "Logger Vick",
        "zh-CN": "光头强",
        "th": "เฉียงหัวโล้น",
        "vi": "Trọc Cường",
    },
}

_EN_IDIOM_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bscrew it\b", re.I), "forget it"),
    (re.compile(r"\bpass me them dumps\b|\bgive me them dumps\b", re.I), "pass me those dumplings"),
    (re.compile(r"\bi'?m out\b(?=[.!?\s]*$)", re.I), "I quit"),
    (re.compile(r"\bmy bad\b", re.I), "my fault"),
    (re.compile(r"\bno way\b", re.I), "unbelievable"),
    (re.compile(r"\bpiece of cake\b", re.I), "super easy"),
    (re.compile(r"\bcut it out\b|\bknock it off\b", re.I), "stop doing that"),
    (re.compile(r"\bhang on\b|\bhold on\b", re.I), "wait a second"),
    (re.compile(r"\bbeats me\b", re.I), "I have no idea"),
    (re.compile(r"\bfreak(?:ing)? out\b", re.I), "panicking"),
    (re.compile(r"\bchill out\b", re.I), "calm down"),
    (re.compile(r"\bwhat'?s up\b", re.I), "how is it going"),
    (re.compile(r"\byou bet\b", re.I), "of course"),
    (re.compile(r"\bin mandarin\b", re.I), "in Chinese"),
]

_ZH_IDIOM_SUBS: list[tuple[re.Pattern[str], str]] = [
    # Common cartoon/character Whisper homophones & proper names
    (re.compile(r"光[头刀]墙|王头墙|光头强"), "EXPRVICK"),
    (re.compile(r"强哥"), "阿强哥"),
    (re.compile(r"李老板"), "李总老板"),
    (re.compile(r"刘老板"), "刘总老板"),
    # Spoken idioms that pivot badly through English
    (re.compile(r"我的天[呐啊呀]!|我的天[呐啊呀]|天[呐啊]"), "EXPROMG"),
    (re.compile(r"^[好很]?痛[啊呀啦]!|^[好很]?痛[啊呀啦]$"), "EXPROUCH"),
    (re.compile(r"^别动[啊呀啦!！]*$"), "EXPRFREEZE"),
    (re.compile(r"就这么定了"), "EXPRSETTLED"),
    (re.compile(r"^是真的[吗呢啊呀!！。]*$"), "EXPRITSTRUE"),
    (re.compile(r"^对对对[啊呀!！。]*$"), "EXPRYEAHYEAH"),
    (re.compile(r"^喂[\s,，!！?？]*$"), "EXPRPHONEHELLO"),
    (re.compile(r"^喂[\s,，]+"), "EXPRPHONEHELLO "),
    (re.compile(r"国语"), "中文"),
    (re.compile(r"第一时间"), "马上"),
    (re.compile(r"货比三家"), "多问几家比比价"),
    (re.compile(r"有点常识|有一点常识"), "懂点道理"),
    (re.compile(r"来追啊"), "快来追我呀"),
    (re.compile(r"好嘞"), "好的没问题"),
    (re.compile(r"闪掉了"), "溜走了"),
    (re.compile(r"乌价之宝|无价之宝"), "无价之宝"),
    (re.compile(r"放财了|发财了"), "要发大财了"),
    (re.compile(r"平手"), "分数平局一样"),
    (re.compile(r"出局"), "输了"),
    (re.compile(r"早安"), "早上好"),
    (re.compile(r"幸运快乐"), "新年快乐"),
    # Documentary / story narration idioms & Whisper Chinese ASR homophones (kept concise for dubbing!)
    (re.compile(r"临门变了脸|临门变脸"), "突然反悔"),
    (re.compile(r"核荡|荷荡|核档|河荡"), "河塘"),
    (re.compile(r"贴进去|贴心去"), "投进"),
    (re.compile(r"翻了船"), "出了岔子"),
    (re.compile(r"卡咱们脖子|卡我们脖子|卡脖子"), "故意卡我们"),
    (re.compile(r"捏着我们"), "拿捏我们"),
    (re.compile(r"放话"), "放话说"),
    (re.compile(r"块把钱"), "一两块"),
    (re.compile(r"纹丝不动"), "一动不动"),
    (re.compile(r"压价"), "压低价格"),
    # Common Chinese story ASR homophone repairs (prevents absurd literal MT like "perfume" / "fuel tank"!)
    (re.compile(r"网香水"), "网箱水"),
    (re.compile(r"石口网箱"), "十口网箱"),
    (re.compile(r"洪峰条"), "红封条"),
    (re.compile(r"这果螺丝炒出油箱|螺丝炒出油箱"), "这锅螺蛳炒出油香"),
    (re.compile(r"河部头"), "河埠头"),
    (re.compile(r"按弯"), "暗湾"),
    (re.compile(r"按闸"), "暗闸"),
    (re.compile(r"动品货源"), "冻品货源"),
    (re.compile(r"运费现节"), "运费现结"),
]

_KHMER_SURNAMES: dict[str, str] = {
    "li": "លី",
    "lee": "លី",
    "liu": "លីវ",
    "wang": "វ៉ាង",
    "zhang": "ចាង",
    "chen": "ចេន",
    "cheng": "ឆឹង",
    "du": "ឌូ",
    "wansan": "វ៉ាន់សាន",
    "lin": "លីន",
    "huang": "ហួង",
    "qiang": "ឈាង",
    "ming": "មីង",
    "wei": "វៃ",
    "vick": "វីក",
}


def _preprocess_source_for_natural_mt(text: str, style_key: str) -> str:
    """Normalize spoken idioms & phone greetings before MT so translations sound natural, not literal."""
    t = (text or "").strip()
    if not t:
        return t

    if style_key not in _CASUAL_STYLES:
        return t

    # Standalone English phone "Hello?"
    if re.fullmatch(r"hello\s*\??", t, flags=re.IGNORECASE):
        return "EXPRPHONEHELLO"
    if re.fullmatch(r"(?:oh\s+)?my\s+god[!.\s]*", t, flags=re.IGNORECASE):
        return "EXPROMG"

    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", t))
    if has_cjk:
        for pat, rep in CONTEXTUAL_ZH_IDIOM_REPLACEMENTS:
            t = pat.sub(rep, t)
        for pat, rep in _ZH_IDIOM_SUBS:
            t = pat.sub(rep, t)
    else:
        for pat, rep in CONTEXTUAL_EN_IDIOM_REPLACEMENTS:
            t = pat.sub(rep, t)
        for pat, rep in _EN_IDIOM_SUBS:
            t = pat.sub(rep, t)
    return t


def _restore_special_expressions(text: str, tgt_code: str) -> str:
    out = text
    base_lang = tgt_code if tgt_code in ("zh-CN", "zh-TW") else tgt_code.split("-")[0]
    for token, lang_map in _SPECIAL_EXPRESSIONS.items():
        val = lang_map.get(tgt_code) or lang_map.get(base_lang) or lang_map.get("en", "")
        if val:
            out = re.sub(re.escape(token), val, out, flags=re.IGNORECASE)
    return out


# ---------------------------------------------------------------------------
# Natural Spoken Post-Processor (Khmer + Multilingual Dubbing Polish)
# ---------------------------------------------------------------------------
def _naturalize_khmer_dialogue(
    text: str,
    orig_text: str,
    style_key: str,
    speaker_gender: str = "uncertain",
    duration_sec: float = 0.0,
    numeral_style: str = "khmer",
    pronoun_preference: str = "auto",
    prev_orig_text: str = "",
) -> str:
    """
    Transform stiff, textbook Google-Translate Khmer into genuine natural spoken Khmer
    appropriate for movie dubbing and everyday conversation, with semantic Khmer number & unit localization.
    """
    # 1. Strip invisible zero-width spaces (\u200b) & BOM that Google Translate inserts in Khmer!
    t = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", text or "")
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return t

    # 1B. Semantic Khmer Number & Unit Localization (1,000->១ ពាន់, 10,000->១ ម៉ឺន, 100,000->១ សែន, 1M->១ លាន, 1B->១ ពាន់លាន)
    #     Strictly protects phone numbers, account numbers, IDs, serial numbers, model numbers & years!
    t = localize_khmer_numbers_and_units(t, orig_text=orig_text, numeral_style=numeral_style)
    t = t.replace("កន្លះគីឡូ", "ជីន")

    # 2. Fix leaked English titles/names inside Khmer (e.g. "Boss Li", "Boss Liu", "Brother Qiang", "Mama")
    def _kh_boss(m: re.Match[str]) -> str:
        raw_name = m.group(1).strip()
        kh_name = _KHMER_SURNAMES.get(raw_name.lower(), raw_name)
        return f"ថៅកែ{kh_name}"

    t = re.sub(r"\bBoss\s+([A-Za-z]+)\b", _kh_boss, t, flags=re.IGNORECASE)
    t = re.sub(r"\bMr\.?\s+([A-Za-z]+)\b", lambda m: f"លោក{_KHMER_SURNAMES.get(m.group(1).lower(), m.group(1))}", t, flags=re.I)
    t = re.sub(r"\b(?:Mama|Mom)\b", "ម៉ាក់", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(?:Papa|Dad)\b", "ប៉ា", t, flags=re.IGNORECASE)
    t = re.sub(r"\bSeafood\b", "គ្រឿងសមុទ្រ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bWansan\b", "វ៉ាន់សាន", t, flags=re.IGNORECASE)
    t = re.sub(r"\bCheng\b", "ឆឹង", t, flags=re.IGNORECASE)
    t = re.sub(r"\bDu\b", "ឌូ", t)
    t = re.sub(r"\bWang\b", "វ៉ាង", t, flags=re.IGNORECASE)
    t = re.sub(r"\bQiang\b", "ឈាង", t, flags=re.IGNORECASE)
    t = re.sub(r"\bGuo\s+Shoucheng\b", "ហ្គួ ស៊ូឆឹង", t, flags=re.IGNORECASE)
    t = re.sub(r"\bShoucheng\b", "ស៊ូឆឹង", t, flags=re.IGNORECASE)
    t = re.sub(r"\bGuo\b", "ហ្គួ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bXiaoman\b", "សៀវម៉ាន់", t, flags=re.IGNORECASE)
    t = re.sub(r"\bFan\s+Guodong\b", "ហ្វាន ហ្គួដុង", t, flags=re.IGNORECASE)
    t = re.sub(r"\bZou\s+Dawei\b", "ជូ តាវៃ", t, flags=re.IGNORECASE)
    t = re.sub(r"\bLila\b", "លីឡា", t, flags=re.IGNORECASE)
    t = re.sub(r"\bLi\b", "លី", t)
    t = re.sub(r"\bLiu\b", "លីវ", t)
    t = re.sub(r"ថៅកែ\s*([A-Za-z]+)", lambda m: f"ថៅកែ{_KHMER_SURNAMES.get(m.group(1).lower(), m.group(1))}", t)
    t = re.sub(r"លោក\s+([A-Za-z]+)", lambda m: f"លោក {_KHMER_SURNAMES.get(m.group(1).lower(), m.group(1))}", t)
    t = re.sub(r"លោកលីវ\s*ចៅហ្វាយនាយ|លោក\s*លីវ\s*ចៅហ្វាយនាយ|ចៅហ្វាយ\s*លីវ", "ថៅកែលីវ", t)
    t = re.sub(r"លោកលី\s*ចៅហ្វាយនាយ|លោក\s*លី\s*ចៅហ្វាយនាយ|ចៅហ្វាយ\s*លី", "ថៅកែលី", t)
    t = re.sub(r"លោកថៅកែ|ចៅហ្វាយនាយ", "ថៅកែ", t)
    t = re.sub(r"ប្រធាន\s*(លី|លីវ)", r"ថៅកែ\1", t)
    t = re.sub(r"បងប្រុស\s*ឈាង|បងប្រុសឈាង", "បងឈាង", t)

    # Fix known literal mistranslations regardless of style
    t = t.replace("វីសវា", "ឈប់ខ្វល់ហើយ")
    t = t.replace("ភ្លេចវា! ខ្ញុំឈប់", "ឈប់ខ្វល់ហើយ! ខ្ញុំលែងលេងហើយ")
    t = t.replace("ឆ្លងនំប៉ាវ", "ហុចនំប៉ាវ")
    t = t.replace("ធ្វើដូចម្តេចឱ្យខ្ញុំហុច", "និយាយយ៉ាងម៉េចថាហុច")
    t = t.replace("នេះជាអ្វីដែលអ្នកធ្វើ", "នេះជាអ្វីដែលម៉ាក់ធ្វើ" if "ម៉ាក់" in t else "នេះជា")
    t = t.replace("ព្រះរបស់ខ្ញុំ", "ឱព្រះអើយ")
    t = t.replace("កុំផ្លាស់ទី", "កុំកម្រើក")
    t = t.replace("សុភវិនិច្ឆ័យ", "ហេតុផល")

    if style_key not in _CASUAL_STYLES:
        return re.sub(r"\s+", " ", t).strip()

    # 3. Spoken Khmer conversational phrasing (replaces rigid news/textbook grammar!)
    spoken_replacements: list[tuple[str, str]] = [
        ("អាហារដ៏ល្អបំផុត", "ម្ហូបឆ្ងាញ់ជាងគេ"),
        ("អាហារល្អបំផុត", "ម្ហូបឆ្ងាញ់ជាងគេ"),
        ("អាហារឆ្ងាញ់បំផុត", "ម្ហូបឆ្ងាញ់ជាងគេ"),
        ("អាហារពេលល្ងាចថ្ងៃចូលឆ្នាំថ្មី", "បាយល្ងាចចូលឆ្នាំ"),
        ("អាហារពេលល្ងាចចូលឆ្នាំថ្មី", "បាយល្ងាចចូលឆ្នាំ"),
        ("អាហារពេលល្ងាចថ្ងៃចូលឆ្នាំ", "បាយល្ងាចចូលឆ្នាំ"),
        ("អាហារពេលល្ងាច", "បាយល្ងាច"),
        ("ភាសាចិនកុកងឺ", "ភាសាចិន"),
        ("ឱ្យបានឆាប់តាមដែលអាចធ្វើទៅបាន", "ភ្លាមៗ"),
        ("តាមដែលអាចធ្វើទៅបាន", "ឱ្យបានលឿនបំផុត"),
        ("ជូនដំណឹងដល់អ្នក", "ប្រាប់អ្នក"),
        ("ជូនដំណឹងដល់លោក", "ប្រាប់ថៅកែ"),
        ("ប្រសិនបើ", "បើ"),
        ("ដោយសារតែ", "ព្រោះ"),
        ("ពីព្រោះតែ", "ព្រោះ"),
        ("ពីព្រោះ", "ព្រោះ"),
        ("នោះគឺជា", "នោះជា"),
        ("នេះគឺជា", "នេះជា"),
        ("វាគឺជា", "វាជា"),
        ("នោះជាការពិត", "ពិតមែនហើយ"),
        ("គឺពិត", "ពិតមែនហើយ"),
        ("ហេតុអ្វីបានជា", "ម៉េចបាន"),
        ("ដោយរបៀបណា", "ម៉េចទៅ"),
        ("ខ្ញុំមិនដឹងថាតើ", "ខ្ញុំអត់ដឹងថា"),
        ("មិនដឹងថាតើ", "អត់ដឹងថា"),
        ("ដឹងថាតើ", "ដឹងថា"),
        ("ថាតើ", "ថា"),
        ("នរណាម្នាក់", "អ្នកណាគេ"),
        ("នៅពេលដែល", "ពេល"),
        ("នៅក្នុងពេលដែល", "ពេល"),
        ("យ៉ាងណាក៏ដោយ", "ទោះយ៉ាងណា"),
        ("រយៈពេលកន្លះម៉ោង", "កន្លះម៉ោងហើយ"),
        ("ជាមួយគ្នា។", "ហើយ។"),
        ("ត្រូវហើយត្រូវ", "មែនហើយៗ"),
        ("យល់ព្រម", "អូខេ"),
        ("ត្រឡប់ទៅវិញ", "ទៅផ្ទះវិញ"),
        ("ទុកឱ្យពួកគេស្ងួត", "ពួកវារត់បាត់ហើយ"),
        ("ឈប់ហើយចាប់", "ឈប់សិន"),
        ("នោះហើយជាវា", "សម្រេចចឹងចុះ"),
        ("ខ្ញុំពិតជារំភើបណាស់ពេលគិតដល់ថ្ងៃស្អែក", "គិតដល់ថ្ងៃស្អែក ខ្ញុំរំភើបខ្លាំងណាស់"),
        ("ខ្ញុំពិតជារំភើបណាស់", "ខ្ញុំរំភើបណាស់"),
        ("ខ្ញុំចង់ឱ្យអ្នកណាគេ", "ខ្ញុំចង់ឱ្យគេ"),
        ("តោះត្រឡប់ទៅវិញ", "តោះ! ទៅវិញ"),
        # Concise natural Movie-Dubbing Khmer tightening (reduces bloated Google-Translate syllables by 25-40%!)
        ("ខ្ញុំបានធ្វើការយ៉ាងលំបាក", "ខំធ្វើការ"),
        ("បានធ្វើការយ៉ាងលំបាក", "ខំធ្វើការ"),
        ("វាត្រូវចំណាយពេល", "ចំណាយពេល"),
        ("អស់រយៈពេល", "អស់"),
        ("ដោយមិនខ្ជះខ្ជាយពេលណាមួយឡើយ", "មិនបង្អង់ឡើយ"),
        ("រហូតដល់វាធាត់ពេញខ្លួន", "ដល់ធាត់ល្អ"),
        ("ដល់កម្រិតកំពូលនៃខ្លាញ់", "ដល់ធាត់ល្អ"),
        ("រហូតដល់វា", "ដល់"),
        ("ទ្រព្យសម្បត្តិចំនួន", "ទ្រព្យ"),
        ("ភ្លាមៗនោះបានផ្លាស់ប្តូរចិត្ត", "ស្រាប់តែដូរចិត្ត"),
        ("ក្នុងរយៈពេលត្រឹមតែ", "ត្រឹមតែ"),
        ("ប៉ុណ្ណោះក្នុងចំណោម", "ពី"),
        ("ប្រញាប់ប្រញាល់ដឹកជញ្ជូន", "ប្រញាប់ដឹក"),
    ]
    for old, new in spoken_replacements:
        if old in t:
            t = t.replace(old, new)

    # Duration-aware extra condensation when Movie Dubbing line is still significantly longer than its slot
    if duration_sec > 0.4 and len(t) > max(48, int(duration_sec * 16.5)):
        for old, new in (
            ("នៅក្នុង", "ក្នុង"),
            ("ដើម្បីចិញ្ចឹម", "ចិញ្ចឹម"),
            ("ដែលមាន", "មាន"),
            ("បានផ្លាស់ប្តូរ", "ដូរ"),
            ("បានធ្វើការ", "ធ្វើការ"),
            ("ហើយសោកស្ដាយចំពោះ", "សោកស្ដាយ"),
            ("ទាំងអស់គ្នា", "ទាំងអស់"),
            ("ពួកយើង", "យើង"),
            ("ពួកគេ", "គេ"),
        ):
            if old in t:
                t = t.replace(old, new)

    # 4. Family pronoun naturalization: never call Mom/Dad formal "អ្នក" ("you") in Khmer!
    if "ម៉ាក់" in t and "អ្នក" in t:
        t = t.replace("ដែលអ្នកមិនធ្លាប់ធ្វើ", "ដែលម៉ាក់ធ្លាប់ធ្វើ")
        t = t.replace("ដែលអ្នកបានធ្វើ", "ដែលម៉ាក់ធ្លាប់ធ្វើ")
        t = t.replace("ដែលអ្នកធ្វើ", "ដែលម៉ាក់ធ្វើ")
        t = t.replace("អ្នកបានធ្វើ", "ម៉ាក់ធ្វើ")
        t = t.replace("របស់អ្នក", "របស់ម៉ាក់")
        t = t.replace("ឃើញអ្នក", "ឃើញម៉ាក់")
    if "ប៉ា" in t and "អ្នក" in t:
        t = t.replace("ដែលអ្នកមិនធ្លាប់ធ្វើ", "ដែលប៉ាធ្លាប់ធ្វើ")
        t = t.replace("ដែលអ្នកធ្វើ", "ដែលប៉ាធ្វើ")
        t = t.replace("របស់អ្នក", "របស់ប៉ា")
        t = t.replace("អ្នកបានធ្វើ", "ប៉ាធ្វើ")
    if "ការចាប់ឆ្នោត" in t and ("平手" in orig_text or "tie" in orig_text.lower() or "draw" in orig_text.lower()):
        t = t.replace("មានការចាប់ឆ្នោត", "ស្មើគ្នា").replace("ការចាប់ឆ្នោត", "ស្មើគ្នា")

    # 5. Remove stiff textbook question prefix "តើ..." -> natural spoken "...អត់?" / "...ទេ?"
    if t.startswith("តើ"):
        # "តើយើងអាច...ម៉េចទៅ?" -> "យើងម៉េចនឹងអាច...ទៅ?"
        m_how = re.match(r"^តើ(យើង|អ្នក|ខ្ញុំ|គាត់)អាច(.+?)ម៉េចទៅ\??$", t)
        if m_how:
            t = f"{m_how.group(1)}ម៉េចនឹងអាច{m_how.group(2).strip()}ទៅ?"
        else:
            # Drop leading "តើ" and convert trailing "ឬទេ?" / "ទេ?" -> "អត់?" for casual naturalness
            t = re.sub(r"^តើ\s*", "", t)
            t = re.sub(r"(?:ឬទេ|ទេ)\s*\?$", "អត់?", t)
            # Clean redundant "អ្នក" at start of short questions (use len("អ្នក")==4 in Khmer Unicode!)
            if len(t) <= 30 and t.startswith("អ្នក") and not t.startswith("អ្នកណា"):
                t = t[len("អ្នក") :].lstrip()

    # 6. Gender-Aware Khmer Pronoun (គាត់ vs នាង) & Polite Particle (បាទ vs ចាស) Consistency + Anti-Calque
    t, _, _ = enforce_khmer_pronoun_consistency(
        t,
        orig_text=orig_text,
        speaker_gender=speaker_gender,
        pronoun_preference=pronoun_preference,
        prev_orig_text=prev_orig_text,
        style_key=style_key,
    )

    # 7. Punctuation polish: remove stiff formal period "។" on short conversational utterances
    t = re.sub(r"។\s*([!?])", r"\1", t)
    t = re.sub(r"([!?])\s*។", r"\1", t)
    if len(t) <= 32 and t.endswith("។") and not t.endswith("..."):
        t = t[:-1].rstrip()

    # 8. If source was an exclamation / emotional line, keep lively cadence
    if orig_text.strip().endswith(("!", "！", "啊", "呀", "啦")) and not t.endswith(("!", "?", "។")):
        t = t + "!"

    return re.sub(r"\s+", " ", t).strip()


def _naturalize_translation(
    translated: str,
    orig_text: str,
    tgt_code: str,
    style_key: str,
    speaker_gender: str = "uncertain",
    duration_sec: float = 0.0,
    numeral_style: str = "khmer",
    pronoun_preference: str = "auto",
    prev_orig_text: str = "",
) -> str:
    t = _restore_special_expressions(translated, tgt_code)
    t = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()

    if tgt_code == "km":
        return _naturalize_khmer_dialogue(
            t,
            orig_text,
            style_key,
            speaker_gender,
            duration_sec,
            numeral_style=numeral_style,
            pronoun_preference=pronoun_preference,
            prev_orig_text=prev_orig_text,
        )

    # Light conversational polish for English dubbing
    if tgt_code == "en" and style_key in _CASUAL_STYLES:
        t = re.sub(r"\bdo not\b", "don't", t, flags=re.I)
        t = re.sub(r"\bcannot\b", "can't", t, flags=re.I)
        t = re.sub(r"\bI am\b", "I'm", t)
        t = re.sub(r"\bit is\b", "it's", t, flags=re.I)
        t = re.sub(r"\bthat is\b", "that's", t, flags=re.I)
        t = re.sub(r"\bwe are\b", "we're", t, flags=re.I)
        t = re.sub(r"\byou are\b", "you're", t, flags=re.I)

    # Light polish for natural spoken Chinese dubbing
    if tgt_code in ("zh-CN", "zh-TW"):
        t = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", t)
        t = re.sub(r"[，,]{2,}", "，", t)
        t = re.sub(r"[。\.]{2,}", "。", t)

    return t


def _norm_for_dup_check(text: str) -> str:
    s = re.sub(r"[\u200b\u200c\u200d\ufeff\s.,!?;:។៕،、。！？「」\"'()\[\]—–-]+", "", (text or "").lower())
    return s


def refine_translated_dialogue(
    segments: list[Segment],
    target_language: str,
    style_key: str = "movie_dubbing",
    respect_user_edits: bool = True,
) -> dict[str, Any]:
    """
    Phase 2 Translation Refinement Stage:
    Reviews all translated segments for spoken naturalness, pronunciation clarity,
    consistent punctuation/units, stutter cleanup, and suspected duplicate lines.
    - Never deletes dialogue automatically (characters may legitimately repeat words);
      instead marks suspected unintended duplicates with `duplicate_suspect=True`.
    - Never removes meaning just to shorten text.
    - Respects `user_edited_trans` when `respect_user_edits=True`.
    """
    tgt_info = LANGUAGES.get(target_language, LANGUAGES["km"])
    tgt_code = str(tgt_info["translator"])
    refined_count = 0
    dup_suspects: list[int] = []

    ordered = sorted(segments, key=lambda s: (s.start, s.id))
    prev_seg: Segment | None = None

    for seg in ordered:
        seg.duplicate_suspect = False
        raw_t = seg.translated_text or ""
        if not raw_t.strip():
            prev_seg = seg
            continue

        if not (respect_user_edits and seg.user_edited_trans):
            t = raw_t
            # Strip invisible zero-width chars, stray translator bracket artifacts
            t = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", t)
            t = re.sub(r"^\s*\[\d+\]\s*", "", t)
            t = re.sub(r"\s+", " ", t).strip()

            # Remove accidental word stutter ("the the ", "ខ្ញុំ ខ្ញុំ")
            t = re.sub(r"\b(\w{2,})\s+\1\b", r"\1", t, flags=re.IGNORECASE)

            if tgt_code == "km":
                orig = seg.original_text or ""
                # Chinese weight unit 斤 (500g) gets mistranslated as "ផោន" (pound) or "គីឡូក្រាម" (1kg) by MT
                if "斤" in orig:
                    if "ផោន" in t:
                        t = t.replace("ផោន", "កន្លះគីឡូ")
                    elif "គីឡូក្រាម" in t and "公斤" not in orig:
                        t = t.replace("គីឡូក្រាម", "កន្លះគីឡូ")
                # Clean spoken currency & punctuation for crisp Khmer TTS pronunciation
                t = re.sub(r"\bRMB\b", "យ័ន", t, flags=re.I)
                t = re.sub(r"\bUSD\b", "ដុល្លារ", t, flags=re.I)
                t = t.replace("ទោះបីជាយ៉ាងណាក៏ដោយ", "ទោះយ៉ាងណា")
                t = t.replace("ជាពិសេសគឺ", "ពិសេសគឺ")
                t = t.replace("នៅក្នុងករណីនេះ", "ក្នុងករណីនេះ")
                t = re.sub(r"\s*,\s*", ", ", t)
                t = re.sub(r"([!?]){2,}", r"\1", t)
                t = re.sub(r"។\s*។+", "។", t)
                # Remove hanging leading comma/period
                t = re.sub(r"^[,،.។\s]+", "", t)
            elif tgt_code == "en":
                t = re.sub(r"\s+([,.!?;:])", r"\1", t)
                t = re.sub(r"([,.!?;:])([^\s\"'\d])", r"\1 \2", t)
                t = re.sub(r"([!?]){2,}", r"\1", t)
            elif tgt_code in ("zh-CN", "zh-TW"):
                t = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", t)
                t = re.sub(r"[，,]{2,}", "，", t)
                t = re.sub(r"[。\.]{2,}", "。", t)

            t = re.sub(r"\s+", " ", t).strip()
            if t != raw_t:
                seg.translated_text = t
                refined_count += 1

        # Flag suspected unintended duplicate consecutive segments (NEVER auto-delete!)
        if prev_seg is not None and (prev_seg.translated_text or "").strip():
            gap = seg.start - prev_seg.end
            if seg.speaker_id == prev_seg.speaker_id and gap <= 3.5:
                a = _norm_for_dup_check(prev_seg.translated_text)
                b = _norm_for_dup_check(seg.translated_text)
                if len(a) >= 6 and len(b) >= 6 and (a == b or (min(len(a), len(b)) >= 12 and (a in b or b in a))):
                    seg.duplicate_suspect = True
                    seg.needs_review = True
                    dup_suspects.append(seg.id)

        prev_seg = seg

    return {
        "refined_count": refined_count,
        "duplicate_suspects": dup_suspects,
    }


# ---------------------------------------------------------------------------
# Fast Google GTX JSON Endpoint (Handles 20-25 lines in ~0.35s in 1 HTTP call!)
# ---------------------------------------------------------------------------
def _gtx_translate_single_raw(text: str, src_code: str, tgt_code: str) -> str:
    global _GTX_COOLDOWN_UNTIL
    if time.time() < _GTX_COOLDOWN_UNTIL:
        raise RuntimeError("GTX cooldown active")

    client = _get_http_client()
    endpoints = [
        ("https://translate.googleapis.com/translate_a/single", {"client": "gtx", "sl": src_code, "tl": tgt_code, "dt": "t"}),
        ("https://clients5.google.com/translate_a/t", {"client": "dict-chrome-ex", "sl": src_code, "tl": tgt_code}),
    ]
    last_err: Exception | None = None
    for url, params in endpoints:
        try:
            resp = client.post(url, params=params, data={"q": text})
            if resp.status_code == 429:
                last_err = RuntimeError("429 rate limited")
                continue
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list) and data:
                if isinstance(data[0], list) and data[0] and isinstance(data[0][0], list):
                    return "".join(seg[0] for seg in data[0] if seg and seg[0])
                if isinstance(data[0], str):
                    return data[0]
                if isinstance(data[0], list) and data[0] and isinstance(data[0][0], str):
                    return data[0][0]
        except Exception as exc:
            last_err = exc

    if last_err and "429" in str(last_err):
        _GTX_COOLDOWN_UNTIL = time.time() + 60.0
    raise RuntimeError(f"Google batch endpoints unavailable: {last_err}")


def _gtx_translate_text(text: str, src_code: str, tgt_code: str) -> str:
    """
    Anti-truncation GTX wrapper:
    For long single-line paragraphs (>85 CJK chars or >240 chars without newlines),
    splits cleanly on sentence boundaries so Google's free endpoint NEVER silently drops
    the second half of a long segment!
    """
    if "\n" not in text:
        cjk_n = len(re.findall(r"[\u4e00-\u9fff]", text))
        if cjk_n > 85 or len(text) > 240:
            clauses = [c.strip() for c in re.split(r"(?<=[。！？.!?，,])\s*", text) if c.strip()]
            if len(clauses) >= 2:
                chunks: list[str] = []
                buf = ""
                for cl in clauses:
                    if buf and (len(buf) + len(cl) > 75):
                        chunks.append(buf)
                        buf = cl
                    else:
                        buf = f"{buf}{cl}" if cjk_n > 20 else f"{buf} {cl}".strip()
                if buf:
                    chunks.append(buf)
                if len(chunks) >= 2:
                    return " ".join(_gtx_translate_single_raw(ch, src_code, tgt_code).strip() for ch in chunks)
    return _gtx_translate_single_raw(text, src_code, tgt_code)


# ---------------------------------------------------------------------------
# LLM Context-Aware Full-Story Dubbing Translation (Gemini / Groq / OpenAI / Ollama)
# ---------------------------------------------------------------------------
def _build_character_context_map(
    speakers: list[SpeakerProfile],
    characters: list[CharacterProfile] | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """
    Build unified per-speaker character metadata (Name, Gender, Relationship, Pronoun Preference, Notes)
    plus a concise character directory block injected into context-aware LLM prompts and Khmer pronoun checks.
    """
    char_by_spk: dict[str, CharacterProfile] = {}
    for ch in (characters or []):
        if ch.primary_speaker_id:
            char_by_spk[ch.primary_speaker_id] = ch
        for sid in (ch.speaker_ids or []):
            char_by_spk[sid] = ch

    info_map: dict[str, dict[str, Any]] = {}
    summary_lines: list[str] = []
    for spk in (speakers or []):
        ch = char_by_spk.get(spk.speaker_id)
        eff_gender = (ch.gender if (ch and ch.gender in ("male", "female")) else spk.gender) or "uncertain"
        pron_pref = (getattr(ch, "pronoun_preference", "auto") if ch else "auto") or "auto"
        rel = (getattr(ch, "relationship", "") if ch else "") or ""
        cname = (ch.display_name if ch else spk.display_name) or spk.speaker_id
        notes = (ch.notes if ch else "") or ""
        info_map[spk.speaker_id] = {
            "character_id": ch.character_id if ch else "",
            "name": cname,
            "gender": eff_gender,
            "relationship": rel,
            "pronoun_preference": pron_pref,
            "confidence": round(float(ch.confidence if ch else spk.gender_confidence), 2),
            "notes": notes,
        }
        rel_txt = f", role={rel}" if rel else ""
        pron_txt = f", pronoun={pron_pref}" if pron_pref != "auto" else ""
        summary_lines.append(f"- {spk.speaker_id} ({cname}): gender={eff_gender}{rel_txt}{pron_txt}")

    return info_map, ("\n".join(summary_lines) or "No confirmed character profiles yet.")


def _translate_batch_via_llm(
    batch: list[Segment],
    speakers_map: dict[str, SpeakerProfile],
    src_lang_label: str,
    tgt_lang_label: str,
    tgt_code: str,
    style_key: str,
    glossary: dict[str, str],
    settings: AppSettings,
    prev_context: list[Segment],
    next_context: list[Segment] | None = None,
    story_context: str = "",
    char_info_map: dict[str, dict[str, Any]] | None = None,
    character_directory_txt: str = "",
    rolling_summary: str = "",
) -> dict[int, str]:
    style_info = TRANSLATION_STYLES.get(style_key, TRANSLATION_STYLES["movie_dubbing"])
    glossary_txt = "\n".join(f"- {k} => {v}" for k, v in glossary.items() if k.strip() and v.strip()) or "None"
    prev_txt = "\n".join(
        f"[{s.speaker_id}] {s.original_text} -> {s.translated_text}" for s in prev_context[-6:] if s.translated_text
    ) or "None (start of conversation)"
    next_txt = "\n".join(
        f"[{s.speaker_id}] {s.original_text}" for s in (next_context or [])[:4] if s.original_text
    ) or "None"
    story_txt = (story_context or "").strip()[:360] or "Infer from dialogue context."
    char_dir = (character_directory_txt or "").strip() or "No confirmed character profiles yet."
    roll_txt = (rolling_summary or "").strip()[:480] or "Start of video."

    lines_payload = []
    for s in batch:
        cinfo = (char_info_map or {}).get(s.speaker_id)
        spk = speakers_map.get(s.speaker_id)
        gender = (cinfo["gender"] if cinfo else (spk.gender if spk else "unknown"))
        name = (cinfo["name"] if cinfo else (spk.display_name if spk else s.speaker_id))
        rel = cinfo["relationship"] if cinfo else ""
        pron = cinfo["pronoun_preference"] if cinfo else "auto"
        dur = round(max(0.3, s.end - s.start), 2)
        lines_payload.append({
            "id": s.id,
            "speaker": f"{name} ({gender}{', ' + rel if rel else ''})",
            "pronoun_pref": pron,
            "emotion": getattr(s, "emotion", "neutral") or "neutral",
            "duration_sec": dur,
            "text": s.original_text,
        })

    khmer_extra = ""
    if tgt_code == "km":
        khmer_extra = (
            "\nKhmer Native Dubbing, Gender-Aware Pronoun & Number Localization Rules:\n"
            "- Write 100% natural, idiomatic Cambodian Khmer matching the requested style — NEVER literal Chinese/English sentence structures!\n"
            "- GENDER & PRONOUN RULES (CRITICAL):\n"
            "  * Male character/referent -> ALWAYS use 'គាត់' (NEVER 'នាង') and male polite particle 'បាទ'.\n"
            "  * Female character/referent -> use 'នាង' and female polite particle 'ចាស'.\n"
            "  * Unknown/uncertain gender -> use neutral natural Khmer 'គាត់' (NEVER guess 'នាង' without clear female evidence).\n"
            "  * NEVER confuse the speaker with the person being discussed (e.g. a man talking about a woman still uses 'នាង' for her; a woman talking about a man uses 'គាត់' for him).\n"
            "  * NEVER assume a narrator's gender is the same as the character they are describing.\n"
            "- Convert spoken quantities semantically: 1,000->១ ពាន់, 10,000->១ ម៉ឺន, 100,000->១ សែន, 1,000,000->១ លាន, 1,000,000,000->១ ពាន់លាន, 1.5 million->១.៥ លាន, $50->៥០ ដុល្លារ, 25%->២៥ ភាគរយ, 100km->១០០ គីឡូម៉ែត្រ, 30 min->៣០ នាទី, 2 hr->២ ម៉ោង, year 2026->២០២៦.\n"
            "- NEVER convert phone numbers, account numbers, IDs, serial numbers, or model numbers into spoken quantities!\n"
            "- Do NOT insert zero-width spaces (\\u200b)."
        )

    system_prompt = (
        f"You are a master audiovisual dubbing scriptwriter translating dialogue from {src_lang_label} "
        f"into ultra-natural, idiomatic spoken {tgt_lang_label}.\n"
        f"Style: {style_info['label']} — {style_info['guidance']}\n"
        "Core Rules:\n"
        "1. Understand the WHOLE story, character profiles, relationships, scene, humor, sarcasm, and emotion before translating.\n"
        "2. Silently repair obvious speech-recognition homophone typos using story context (including Mandarin 他/她 homophones when context proves male/female).\n"
        "3. Translate MEANING and FEELING for the scene, NEVER word-for-word literal idioms, and NEVER invent absent facts.\n"
        "4. Keep EVERY translated line strictly aligned to its own segment id — never bleed words into the next segment.\n"
        "5. Match spoken pacing to duration_sec and keep character names, relationships, and pronouns 100% consistent across all scenes.\n"
        "6. Output ONLY a valid JSON object mapping each segment id (as string) to its translated text string."
        f"{khmer_extra}"
    )

    user_prompt = (
        f"Story / Video Topic:\n{story_txt}\n\n"
        f"Persistent Character Profiles:\n{char_dir}\n\n"
        f"Rolling Earlier-Scenes Context Summary:\n{roll_txt}\n\n"
        f"Glossary / Character Names:\n{glossary_txt}\n\n"
        f"Previous dialogue context:\n{prev_txt}\n\n"
        f"Upcoming scene lookahead (for context only, do NOT include in output JSON):\n{next_txt}\n\n"
        f"Translate these segments into natural spoken {tgt_lang_label} as JSON {{\"<id>\": \"<translation>\"}}:\n"
        f"{json.dumps(lines_payload, ensure_ascii=False)}"
    )

    base_url = settings.llm_base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if settings.llm_api_key.strip():
        headers["Authorization"] = f"Bearer {settings.llm_api_key.strip()}"

    body = {
        "model": settings.llm_model,
        "temperature": 0.4,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    with httpx.Client(timeout=90.0) as client:
        resp = client.post(f"{base_url}/chat/completions", headers=headers, json=body)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()

    match = re.search(r"\{[\s\S]*\}", content)
    if not match:
        raise ValueError("LLM response did not contain valid JSON mapping")
    parsed = json.loads(match.group(0))
    out: dict[int, str] = {}
    for k, v in parsed.items():
        val = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", str(v)).replace("\n", " ").strip()
        if val:
            out[int(k)] = val
    return out


# ---------------------------------------------------------------------------
# Smart Context-Grouped Free Translator (GTX Batch + Natural Post-Processing)
# ---------------------------------------------------------------------------
def _group_split_utterances(items: list[tuple[Segment, str, dict[str, str]]]) -> list[list[tuple[Segment, str, dict[str, str]]]]:
    """
    Only group genuinely tiny orphaned fragment lines (<= 10 chars, gap <= 0.22s, no punctuation).
    Larger clauses stay 1:1 per line inside the multi-line scene batch so Google's encoder sees
    full multi-line context WITHOUT slicing words/names across segment boundaries!
    """
    groups: list[list[tuple[Segment, str, dict[str, str]]]] = []
    for item in items:
        seg, p_txt, _ = item
        if groups:
            prev_group = groups[-1]
            prev_seg, prev_txt, _ = prev_group[-1]
            gap = seg.start - prev_seg.end
            prev_is_tiny = len(prev_txt.strip()) <= 10
            if (
                len(prev_group) < 2
                and prev_is_tiny
                and seg.speaker_id == prev_seg.speaker_id
                and 0.0 <= gap <= 0.22
                and not _TERMINAL_PUNCT.search(prev_txt.strip())
                and len(prev_txt) + len(p_txt) <= 45
                and "EXPR" not in prev_txt
                and "EXPR" not in p_txt
            ):
                prev_group.append(item)
                continue
        groups.append([item])
    return groups


def _split_translated_group(full_tr: str, parts_orig: list[str]) -> list[str]:
    """Split a context-merged translation back cleanly across its original 2 segments."""
    if len(parts_orig) == 1:
        return [full_tr.strip()]

    # First check if a clear clause delimiter (comma / semicolon / em-dash) exists near the proportional split point
    total_len = max(1, sum(len(p) for p in parts_orig))
    ratio = len(parts_orig[0]) / float(total_len)
    target_pos = int(len(full_tr) * ratio)

    # Look for natural clause punctuation near target_pos
    best_split = -1
    best_dist = 10**9
    for m in re.finditer(r"[,，;；—\-]|(?:\s+(?:ដែល|ហើយ|តែ|ប៉ុន្តែ|ព្រោះ|ដើម្បី|មិន|កុំ|and|but|so|because)\s+)", full_tr):
        pos = m.start()
        if 3 <= pos <= len(full_tr) - 3:
            dist = abs(pos - target_pos)
            if dist < best_dist and dist <= max(14, int(len(full_tr) * 0.28)):
                best_dist = dist
                best_split = m.end() if full_tr[m.start()] in ",，;；—" else m.start()

    if best_split > 0:
        left = full_tr[:best_split].strip(" ,，;；—-")
        right = full_tr[best_split:].strip(" ,，;；—-")
        if left and right:
            return [left, right]

    # Fallback: split cleanly at nearest space/Khmer syllable boundary around target_pos
    spaces = [m.start() for m in re.finditer(r"\s+", full_tr) if 3 <= m.start() <= len(full_tr) - 3]
    if spaces:
        cut = min(spaces, key=lambda idx: abs(idx - target_pos))
        left = full_tr[:cut].strip()
        right = full_tr[cut:].strip()
        if left and right:
            return [left, right]

    return [full_tr.strip(), ""]


def _translate_batch_smart_free(
    batch: list[Segment],
    speakers_map: dict[str, SpeakerProfile],
    src_code: str,
    tgt_code: str,
    style_key: str,
    glossary: dict[str, str],
    numeral_style: str = "khmer",
    all_segments: list[Segment] | None = None,
    char_info_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[int, str], set[int]]:
    """
    Context-aware fast translator:
      1. Resolves standalone ambiguous idioms contextually (using prev/next lines & emotion!)
      2. Pre-normalizes in-sentence spoken idioms & protects glossary terms
      3. Groups split mid-sentence utterances so MT sees complete clauses
      4. Translates entire batch in ONE HTTP call via Google GTX JSON (with MyMemory fallback)
      5. Captures `literal_translation` reference & applies natural Khmer/multilingual dubbing
         + semantic number/unit localization
    """
    results: dict[int, str] = {}
    succeeded: set[int] = set()

    ordered_all = sorted(all_segments or batch, key=lambda s: (s.start, s.id))
    pos_map = {s.id: i for i, s in enumerate(ordered_all)}

    protected_items: list[tuple[Segment, str, dict[str, str]]] = []
    for seg in batch:
        idx_a = pos_map.get(seg.id, -1)
        prev_txt = ordered_all[idx_a - 1].original_text if idx_a > 0 else ""
        next_txt = ordered_all[idx_a + 1].original_text if (0 <= idx_a < len(ordered_all) - 1) else ""
        if tgt_code == "km":
            idiom_kh = resolve_contextual_khmer_idiom(
                seg.original_text,
                prev_text=prev_txt,
                next_text=next_txt,
                emotion=getattr(seg, "emotion", "neutral") or "neutral",
                style_key=style_key,
            )
            if idiom_kh:
                seg.literal_translation = seg.original_text
                results[seg.id] = idiom_kh
                succeeded.add(seg.id)
                continue
        norm_src = _preprocess_source_for_natural_mt(seg.original_text, style_key)
        p_txt, tok = _protect_glossary(norm_src, glossary)
        protected_items.append((seg, p_txt, tok))

    def _finalize(seg: Segment, raw_tr: str, tok: dict[str, str]) -> str:
        cinfo = (char_info_map or {}).get(seg.speaker_id)
        spk = speakers_map.get(seg.speaker_id)
        gender = (cinfo["gender"] if cinfo else (spk.gender if spk else "uncertain"))
        pron_pref = (cinfo["pronoun_preference"] if cinfo else "auto")
        idx_a = pos_map.get(seg.id, -1)
        prev_orig = ordered_all[idx_a - 1].original_text if idx_a > 0 else ""
        restored = _restore_glossary(raw_tr, tok)
        seg.literal_translation = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", restored).strip()
        return _naturalize_translation(
            restored,
            orig_text=seg.original_text,
            tgt_code=tgt_code,
            style_key=style_key,
            speaker_gender=gender,
            duration_sec=max(0.2, seg.end - seg.start),
            numeral_style=numeral_style,
            pronoun_preference=pron_pref,
            prev_orig_text=prev_orig,
        )

    # Check if any segment is already a pure special expression token (instant, zero MT errors!)
    pending_items: list[tuple[Segment, str, dict[str, str]]] = []
    for seg, p_txt, tok in protected_items:
        stripped = p_txt.strip()
        if stripped in _SPECIAL_EXPRESSIONS:
            results[seg.id] = _finalize(seg, stripped, tok)
            succeeded.add(seg.id)
        else:
            pending_items.append((seg, p_txt, tok))

    if not pending_items:
        return results, succeeded

    # Group split mid-sentence utterances into complete sentences for better MT grammar!
    groups = _group_split_utterances(pending_items)
    group_lines: list[str] = []
    for grp in groups:
        if len(grp) == 1:
            group_lines.append(grp[0][1].replace("\n", " ").strip())
        else:
            p0 = grp[0][1].replace("\n", " ").strip()
            p1 = grp[1][1].replace("\n", " ").strip()
            joiner = ", " if (p0 and p1 and p0[-1].isascii() and p1[0].isascii()) else "，"
            group_lines.append(f"{p0}{joiner}{p1}")

    # 1. Fast single-request batch via GTX (entire scene in one call -> MT preserves cross-line context!)
    if len(groups) == 1:
        try:
            tr = _gtx_translate_text(group_lines[0], src_code, tgt_code)
            if tr and tr.strip():
                grp = groups[0]
                parts = _split_translated_group(tr, [x[1] for x in grp])
                for (seg, _, tok), tr_part in zip(grp, parts):
                    if tr_part:
                        results[seg.id] = _finalize(seg, tr_part, tok)
                        succeeded.add(seg.id)
                if all(seg.id in succeeded for seg, _, _ in pending_items):
                    return results, succeeded
        except Exception as exc:
            log.debug("GTX single-group failed: %s", exc)
    else:
        joined = "\n".join(group_lines)
        try:
            translated_block = _gtx_translate_text(joined, src_code, tgt_code)
            out_lines = [ln.strip() for ln in translated_block.splitlines() if ln.strip()]
            if len(out_lines) == len(groups):
                for grp, tr_ln in zip(groups, out_lines):
                    parts = _split_translated_group(tr_ln, [x[1] for x in grp])
                    if len(grp) == 2 and not parts[1]:
                        # If clean split wasn't possible, fall through to per-segment translation for this pair
                        continue
                    for (seg, _, tok), tr_part in zip(grp, parts):
                        results[seg.id] = _finalize(seg, tr_part, tok)
                        succeeded.add(seg.id)
                if all(seg.id in succeeded for seg, _, _ in pending_items):
                    return results, succeeded

            # Retry with numbered markers if line count shifted slightly
            numbered_in = "\n".join(f"[{idx}] {ln}" for idx, ln in enumerate(group_lines, start=1))
            numbered_out = _gtx_translate_text(numbered_in, src_code, tgt_code)
            parsed_map: dict[int, str] = {}
            for line in numbered_out.splitlines():
                m = re.match(r"^\s*[\[\(【]\s*(\d+)\s*[\]\)】]\s*(.+)$", line.strip())
                if m:
                    parsed_map[int(m.group(1))] = m.group(2).strip()
            if len(parsed_map) >= max(1, int(len(groups) * 0.75)):
                for idx, grp in enumerate(groups, start=1):
                    if idx in parsed_map:
                        parts = _split_translated_group(parsed_map[idx], [x[1] for x in grp])
                        if len(grp) == 2 and not parts[1]:
                            continue
                        for (seg, _, tok), tr_part in zip(grp, parts):
                            results[seg.id] = _finalize(seg, tr_part, tok)
                            succeeded.add(seg.id)
                if all(seg.id in succeeded for seg, _, _ in pending_items):
                    return results, succeeded
        except Exception as exc:
            log.info("GTX batch failed (%s); switching to concurrent fallback", exc)

    # 2. Concurrent fallback for any remaining lines (GTX single or MyMemory in parallel)
    remaining = [(seg, p_txt, tok) for seg, p_txt, tok in pending_items if seg.id not in succeeded]
    mm_map = {
        "auto": "autodetect",
        "km": "km-KH",
        "en": "en-US",
        "zh-CN": "zh-CN",
        "zh-TW": "zh-TW",
        "th": "th-TH",
        "vi": "vi-VN",
        "ja": "ja-JP",
        "ko": "ko-KR",
    }
    mm_src = mm_map.get(src_code, src_code)
    mm_tgt = mm_map.get(tgt_code, tgt_code)

    def _translate_one(item: tuple[Segment, str, dict[str, str]]) -> tuple[int, str, bool]:
        seg, p_txt, tok = item
        if time.time() >= _GTX_COOLDOWN_UNTIL:
            try:
                tr = _gtx_translate_text(p_txt, src_code, tgt_code)
                if tr and tr.strip():
                    return seg.id, _finalize(seg, tr, tok), True
            except Exception:
                pass
        if mm_src != "autodetect":
            try:
                mm = MyMemoryTranslator(source=mm_src, target=mm_tgt)
                out = mm.translate(p_txt)
                if out and out.strip():
                    return seg.id, _finalize(seg, out, tok), True
            except Exception:
                pass
        return seg.id, seg.original_text, False

    with ThreadPoolExecutor(max_workers=min(10, max(1, len(remaining)))) as pool:
        for seg_id, tr_val, ok in pool.map(_translate_one, remaining):
            results[seg_id] = tr_val
            if ok:
                succeeded.add(seg_id)

    return results, succeeded


def translate_segments(
    segments: list[Segment],
    speakers: list[SpeakerProfile],
    source_language: str,
    target_language: str,
    style_key: str,
    glossary: dict[str, str],
    settings: AppSettings,
    respect_user_edits: bool = True,
    use_tm: bool = True,
    story_context: str = "",
    project_id: str = "",
    project_dir: str | Path | None = None,
    video_fingerprint: str = "",
    audio_fingerprint: str = "",
    numeral_style: str | None = None,
    auto_select_style: bool = False,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    characters: list[CharacterProfile] | None = None,
) -> tuple[list[Segment], dict[str, Any]]:
    """
    High-speed context-aware natural dialogue translation with:
      - Automatic style detection (7 Khmer styles) when `auto_select_style=True`
      - Semantic Khmer number & unit localization (`numeral_style='khmer'|'western'`)
      - Contextual idiom resolution + 9-point Translation QA + Alternatives + Version History
      - STRICT project-scoped cache isolation (NEVER reads another project's translations!)
    """
    if not segments:
        return segments, {"provider": settings.translation_provider, "translated": 0, "skipped_edited": 0, "tm_hits": 0}

    from studio.perf_monitor import perf_monitor

    _t_perf = perf_monitor.start_stage("translation", f"Translate {len(segments)} segments -> {target_language}")
    t0 = time.time()
    eff_style = auto_detect_translation_style(segments) if auto_select_style else (style_key or "movie_dubbing")
    eff_numeral_style = (numeral_style or getattr(settings, "khmer_numeral_style", "khmer") or "khmer").lower()
    src_info = LANGUAGES.get(source_language, LANGUAGES["auto"])
    tgt_info = LANGUAGES.get(target_language, LANGUAGES["km"])
    src_code = str(src_info["translator"])
    tgt_code = str(tgt_info["translator"])
    src_label = str(src_info["label"])
    tgt_label = str(tgt_info["label"])

    # If video mixes scripts (e.g. Mandarin + English in same clip), use sl=auto for GTX so
    # English segments inside a zh-CN detected video still get translated instead of passed through!
    has_cjk_any = any(bool(re.search(r"[\u4e00-\u9fff]", s.original_text or "")) for s in segments)
    has_en_any = any(bool(re.search(r"[A-Za-z]{4,}", s.original_text or "")) for s in segments)
    effective_mt_src = "auto" if (has_cjk_any and has_en_any) else src_code

    speakers_map = {s.speaker_id: s for s in speakers}
    char_info_map, char_dir_txt = _build_character_context_map(speakers, characters)
    provider_used = settings.translation_provider
    model_ver = f"{CACHE_SCHEMA_VERSION}|{_TM_VERSION}|{provider_used}|{settings.llm_model if provider_used != 'smart_free' else 'gtx'}|{eff_style}|{eff_numeral_style}"
    proj_cache = ProjectCacheStore(project_dir, project_id) if (use_tm and project_id and project_dir) else None

    to_translate: list[Segment] = []
    skipped_edited = 0
    tm_hits = 0

    for seg in segments:
        seg.source_text_hash = compute_text_hash(seg.original_text)
        if respect_user_edits and seg.user_edited_trans and seg.translated_text.strip():
            skipped_edited += 1
            continue

        if proj_cache is not None:
            ck = make_cache_key(
                project_id=project_id,
                video_fingerprint=video_fingerprint,
                audio_fingerprint=audio_fingerprint,
                segment_id=seg.id,
                source_text=seg.original_text,
                target_language=tgt_code,
                voice_profile_id=seg.speaker_id,
                model_version=model_ver,
            )
            hit = proj_cache.get("translation", ck)
            if isinstance(hit, str) and hit.strip():
                seg.translated_text = hit
                seg.status = "translated"
                tm_hits += 1
                continue

        if effective_mt_src != "auto" and effective_mt_src.split("-")[0] == tgt_code.split("-")[0]:
            seg.translated_text = seg.original_text
            seg.status = "translated"
            continue

        to_translate.append(seg)

    # Pre-analyze emotions from original dialogue so context-aware LLM/dubbing preserves tone
    analyze_segments_emotions(segments)

    # Deduplicate by segment ID so no segment is ever translated twice in one run
    seen_tr_ids: set[int] = set()
    to_translate_dedup: list[Segment] = []
    for seg in to_translate:
        if seg.id not in seen_tr_ids:
            seen_tr_ids.add(seg.id)
            to_translate_dedup.append(seg)
    to_translate = to_translate_dedup

    batch_size = 20 if provider_used in ("openai_compatible", "ollama") else 24
    total = max(1, len(to_translate))
    done_count = 0
    rolling_notes: list[str] = []

    for start_idx in range(0, len(to_translate), batch_size):
        if cancel_check and cancel_check():
            raise RuntimeError("Translation cancelled by user.")

        batch = to_translate[start_idx : start_idx + batch_size]
        first_id = batch[0].id
        last_id = batch[-1].id
        prev_ctx = [s for s in segments if s.id < first_id and s.translated_text][-6:]
        next_ctx = [s for s in segments if s.id > last_id and s.original_text][:4]
        rolling_summary_txt = " | ".join(rolling_notes[-6:])

        mapped: dict[int, str] = {}
        succeeded_ids: set[int] = set()
        if provider_used in ("openai_compatible", "ollama"):
            try:
                mapped = _translate_batch_via_llm(
                    batch,
                    speakers_map,
                    src_label,
                    tgt_label,
                    tgt_code,
                    eff_style,
                    glossary,
                    settings,
                    prev_ctx,
                    next_context=next_ctx,
                    story_context=story_context,
                    char_info_map=char_info_map,
                    character_directory_txt=char_dir_txt,
                    rolling_summary=rolling_summary_txt,
                )
                # Ensure semantic Khmer numbers & gender-aware pronouns stay 100% consistent even on LLM output!
                if tgt_code == "km":
                    seg_by_id = {s.id: s for s in batch}
                    ordered_all = sorted(segments, key=lambda s: (s.start, s.id))
                    pos_all = {s.id: idx_p for idx_p, s in enumerate(ordered_all)}
                    for sid, val in list(mapped.items()):
                        s_obj = seg_by_id.get(sid)
                        orig_t = s_obj.original_text if s_obj else ""
                        cinfo = char_info_map.get(s_obj.speaker_id) if s_obj else None
                        g_eff = cinfo["gender"] if cinfo else "uncertain"
                        p_pref = cinfo["pronoun_preference"] if cinfo else "auto"
                        p_idx = pos_all.get(sid, -1)
                        prev_o = ordered_all[p_idx - 1].original_text if p_idx > 0 else ""
                        val_loc = localize_khmer_numbers_and_units(val, orig_text=orig_t, numeral_style=eff_numeral_style)
                        val_loc, _, _ = enforce_khmer_pronoun_consistency(
                            val_loc, orig_text=orig_t, speaker_gender=g_eff, pronoun_preference=p_pref, prev_orig_text=prev_o, style_key=eff_style
                        )
                        mapped[sid] = val_loc
                succeeded_ids = set(mapped.keys())
            except Exception as exc:
                log.warning("LLM translation provider (%s) failed (%s); falling back to Natural v2 Free Translator", provider_used, exc)
                provider_used = "smart_free (LLM fallback)"
                mapped, succeeded_ids = _translate_batch_smart_free(
                    batch, speakers_map, effective_mt_src, tgt_code, eff_style, glossary, numeral_style=eff_numeral_style, all_segments=segments, char_info_map=char_info_map
                )
        else:
            mapped, succeeded_ids = _translate_batch_smart_free(
                batch, speakers_map, effective_mt_src, tgt_code, eff_style, glossary, numeral_style=eff_numeral_style, all_segments=segments, char_info_map=char_info_map
            )

        # Update rolling persistent conversation summary for long videos (preserves names & scene continuity!)
        batch_snippets = [
            f"{(char_info_map.get(s.speaker_id) or {}).get('name', s.speaker_id)}: {(s.original_text or '')[:42]}"
            for s in batch[:2]
            if (s.original_text or "").strip()
        ]
        if batch_snippets:
            rolling_notes.append("; ".join(batch_snippets))

        for seg in batch:
            tr = mapped.get(seg.id)
            if tr:
                prev_val = (seg.translated_text or "").strip()
                if prev_val and prev_val != tr.strip():
                    hist = list(getattr(seg, "translation_history", []) or [])
                    if not hist or hist[-1] != prev_val:
                        hist.append(prev_val)
                        seg.translation_history = hist[-8:]
                seg.translated_text = tr
                seg.status = "translated" if seg.id in succeeded_ids else "transcribed"
                if proj_cache is not None and seg.id in succeeded_ids and tr.strip() != seg.original_text.strip():
                    ck = make_cache_key(
                        project_id=project_id,
                        video_fingerprint=video_fingerprint,
                        audio_fingerprint=audio_fingerprint,
                        segment_id=seg.id,
                        source_text=seg.original_text,
                        target_language=tgt_code,
                        voice_profile_id=seg.speaker_id,
                        model_version=model_ver,
                    )
                    proj_cache.put("translation", ck, tr)
            done_count += 1

        if progress_cb:
            pct = min(98.0, (done_count / total) * 100.0)
            progress_cb(round(pct, 1), f"Translated {done_count}/{len(to_translate)} segments ({provider_used})")

    # Phase 2 Refinement pass: spoken naturalness, pronunciation clarity & duplicate flagging
    refine_stats = refine_translated_dialogue(
        segments,
        target_language=target_language,
        style_key=eff_style,
        respect_user_edits=respect_user_edits,
    )

    # Final emotion pass combining original + translated cues
    emo_counts = analyze_segments_emotions(segments)

    # 9-Point Translation QA, Alternative Generation & Dual Full/Shortened Khmer Dubbing (Part 1 + Sec 5)
    qa_warn_total = 0
    qa_scores: list[int] = []
    ordered_segs = sorted(segments, key=lambda s: (s.start, s.id))
    next_start_map: dict[int, float] = {}
    for idx_o, s_o in enumerate(ordered_segs):
        nxt_s = ordered_segs[idx_o + 1].start if idx_o + 1 < len(ordered_segs) else (s_o.end + 1.5)
        next_start_map[s_o.id] = max(s_o.end - s_o.start, nxt_s - s_o.start - 0.08)

    for seg in segments:
        spk = speakers_map.get(seg.speaker_id)
        g = spk.gender if spk else "uncertain"
        qa = run_translation_qa(
            seg,
            target_language=tgt_code,
            style_key=eff_style,
            speaker_gender=g,
            numeral_style=eff_numeral_style,
            glossary=glossary,
        )
        seg.translation_qa_score = qa["score"]
        seg.translation_qa_warnings = qa["warnings"]
        if not seg.alternative_translation or not (respect_user_edits and seg.user_edited_trans):
            seg.alternative_translation = qa["alternative"]

        # Dual Full vs Shortened Dubbing Translation (NEVER modifies original_text!)
        if seg.translated_text.strip():
            seg.full_translation = seg.translated_text
            avail_w = next_start_map.get(seg.id, max(0.4, seg.end - seg.start))
            if tgt_code == "km":
                comp = compress_khmer_for_dubbing(
                    seg.full_translation,
                    orig_text=seg.original_text,
                    available_sec=avail_w,
                    numeral_style=eff_numeral_style,
                    settings=settings,
                )
                seg.shortened_dubbing_translation = comp["shortened_dubbing_translation"]
                seg.est_full_speech_sec = comp["est_full_sec"]
                seg.est_short_speech_sec = comp["est_short_sec"]
                if not seg.user_edited_trans and comp["safe_to_shorten"] and comp["est_full_sec"] > avail_w * 1.12:
                    seg.use_shortened_for_dub = True
            else:
                seg.est_full_speech_sec = estimate_spoken_duration_sec(seg.full_translation, tgt_code)
                if not seg.shortened_dubbing_translation:
                    seg.shortened_dubbing_translation = seg.full_translation
                    seg.est_short_speech_sec = seg.est_full_speech_sec

        qa_scores.append(qa["score"])
        qa_warn_total += len(qa["warnings"])

    if proj_cache is not None:
        proj_cache.save()
    elapsed = round(time.time() - t0, 2)
    avg_qa_score = round(sum(qa_scores) / max(1, len(qa_scores)), 1)
    perf_monitor.record_cache("translation", hits=tm_hits, misses=done_count)
    perf_monitor.finish_stage("translation", _t_perf, items=len(segments))
    log.info(
        "Translated %d segments (%d TM hits, %d refined, avg_qa=%.1f, %d qa_warns, style=%s, num=%s) in %.2fs via %s",
        done_count,
        tm_hits,
        refine_stats["refined_count"],
        avg_qa_score,
        qa_warn_total,
        eff_style,
        eff_numeral_style,
        elapsed,
        provider_used,
    )

    if progress_cb:
        progress_cb(100.0, f"Translation complete in {elapsed}s ({done_count} new, QA {avg_qa_score}/100).")

    return segments, {
        "provider": provider_used,
        "style_used": eff_style,
        "numeral_style": eff_numeral_style,
        "translated": done_count,
        "skipped_edited": skipped_edited,
        "tm_hits": tm_hits,
        "refined": refine_stats["refined_count"],
        "duplicate_suspects": refine_stats["duplicate_suspects"],
        "avg_qa_score": avg_qa_score,
        "qa_warnings_count": qa_warn_total,
        "emotions": emo_counts,
        "elapsed_sec": elapsed,
    }


def suggest_concise_rewrite(
    seg: Segment,
    target_language: str,
    available_sec: float,
    actual_dur_sec: float,
    settings: AppSettings,
    story_context: str = "",
) -> dict[str, Any]:
    """
    Generate an OPTIONAL concise rewrite proposal for an OVERFLOW segment so it can fit
    naturally within `available_sec` while preserving core meaning.
    NEVER overwrites `seg.translated_text` automatically — requires explicit user approval!
    """
    current = (seg.translated_text or seg.original_text or "").strip()
    if not current:
        return {"suggestion": "", "method": "none", "changed": False}

    tgt_info = LANGUAGES.get(target_language, LANGUAGES["km"])
    tgt_code = str(tgt_info["translator"])
    tgt_label = str(tgt_info["label"])
    shrink_pct = max(12, min(45, int(round((1.0 - (available_sec / max(0.3, actual_dur_sec))) * 100.0))))

    # 1. Use LLM when configured (full meaning-preserving concise dubbing rewrite)
    if settings.translation_provider in ("openai_compatible", "ollama"):
        try:
            base_url = settings.llm_base_url.rstrip("/")
            headers = {"Content-Type": "application/json"}
            if settings.llm_api_key.strip():
                headers["Authorization"] = f"Bearer {settings.llm_api_key.strip()}"
            prompt = (
                f"Rewrite this {tgt_label} dubbing line to be ~{shrink_pct}% more concise so it can be spoken "
                f"naturally within {available_sec:.1f}s (currently {actual_dur_sec:.1f}s).\n"
                f"Rules: Keep ALL core facts, names, and emotion. Use crisp natural spoken {tgt_label}. "
                f"Output ONLY the rewritten line with no quotes or explanations.\n"
                f"Story context: {(story_context or '')[:200]}\n"
                f"Original source: {seg.original_text}\n"
                f"Current translation: {current}"
            )
            with httpx.Client(timeout=40.0) as client:
                resp = client.post(
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json={
                        "model": settings.llm_model,
                        "temperature": 0.35,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
                resp.raise_for_status()
                cand = resp.json()["choices"][0]["message"]["content"].strip().strip('"').strip("'")
                cand = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", cand).replace("\n", " ").strip()
                if cand:
                    return {"suggestion": cand, "method": f"llm ({settings.llm_model})", "changed": cand != current}
        except Exception as exc:
            log.info("LLM concise rewrite fallback to spoken condensation: %s", exc)

    # 2. Spoken filler condensation (preserves all core meaning & names, tightens verbose phrases)
    cand = current
    if tgt_code == "km":
        _kh_d = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")
        cand = re.sub(r"([០-៩0-9]+)\s*,\s*([០-៩0-9]{3})", lambda m: (m.group(1) + m.group(2)).translate(_kh_d), cand)
        cand = re.sub(r"([0-9])(?=[\u1780-\u17FF])", r"\1 ", cand)
        condense_pairs = [
            ("កន្លះគីឡូ", "ជីន"),
            ("ខ្ញុំបានធ្វើការយ៉ាងលំបាក", "ខំធ្វើការ"),
            ("បានធ្វើការយ៉ាងលំបាក", "ខំធ្វើការ"),
            ("វាត្រូវចំណាយពេល", "ចំណាយពេល"),
            ("អស់រយៈពេល", "អស់"),
            ("រហូតដល់វាធាត់ពេញខ្លួន", "ដល់ធាត់ល្អ"),
            ("ដល់កម្រិតកំពូលនៃខ្លាញ់", "ដល់ធាត់ល្អ"),
            ("រហូតដល់វា", "ដល់"),
            ("ទ្រព្យសម្បត្តិចំនួន", "ទ្រព្យ"),
            ("ដោយមើលថែគ្រួសារមួយដែលមាន", "ដាក់"),
            ("ដោយមិនខ្ជះខ្ជាយពេលណាមួយឡើយ", "មិនបង្អង់ឡើយ"),
            ("កាលពីយប់មិញ", "យប់មិញ"),
            ("នៅក្នុងពេលដែល", "ពេល"),
            ("នៅក្នុងស្រុក", "ក្នុងស្រុក"),
            ("នៅក្នុង", "ក្នុង"),
            ("ដោយសារតែ", "ព្រោះ"),
            ("ពីព្រោះតែ", "ព្រោះ"),
            ("ប្រសិនបើ", "បើ"),
            ("ទោះបីជាយ៉ាងណាក៏ដោយ", "ទោះយ៉ាងណា"),
            ("យ៉ាងណាក៏ដោយ", "តែ"),
            ("បានខិតខំប្រឹងប្រែង", "ខំប្រឹង"),
            ("ខិតខំប្រឹងប្រែង", "ខំប្រឹង"),
            ("មិនអាចឱ្យពួកគេ", "មិនឱ្យគេ"),
            ("ឱ្យពួកយើង", "ឱ្យយើង"),
            ("សម្រាប់ពួកយើង", "ឱ្យយើង"),
            ("ពួកយើង", "យើង"),
            ("ពួកគេ", "គេ"),
            ("ទាំងអស់គ្នា", "ទាំងអស់"),
            ("បានទិញ", "ទិញ"),
            ("បាននិយាយថា", "ថា"),
            ("គឺជា", "ជា"),
            ("ដែលមាន", "មាន"),
            ("ភ្លាមៗតែម្ដង", "ភ្លាមៗ"),
            ("នឹងត្រូវ", "ត្រូវ"),
        ]
        for old, new in condense_pairs:
            if old in cand:
                cand = cand.replace(old, new)
    elif tgt_code == "en":
        for pat, rep in (
            (r"\bin order to\b", "to"),
            (r"\bgoing to\b", "gonna"),
            (r"\bright now\b", "now"),
            (r"\bactually\b", ""),
            (r"\bbasically\b", ""),
            (r"\bthat is why\b", "so"),
        ):
            cand = re.sub(pat, rep, cand, flags=re.IGNORECASE)

    cand = re.sub(r"\s+", " ", cand).strip()
    return {
        "suggestion": cand,
        "method": "spoken_condensation (configure LLM in Settings for AI rewrite)",
        "changed": cand != current,
    }


# ---------------------------------------------------------------------------
# Translation Verify -> Repair -> 5-Level Fallback (Section 4 of Master Prompt)
# ---------------------------------------------------------------------------
def _apply_deterministic_khmer_fixes(
    text: str,
    orig_text: str,
    speaker_gender: str,
    style_key: str,
    numeral_style: str,
    pronoun_preference: str = "auto",
    prev_orig_text: str = "",
) -> str:
    """Fix deterministic Khmer QA defects (gender pronouns គាត់/នាង, particles បាទ/ចាស, zero-width chars, numbers, formal prefix)."""
    t = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", (text or "")).strip()
    if not t:
        return t
    t, _, _ = enforce_khmer_pronoun_consistency(
        t,
        orig_text=orig_text,
        speaker_gender=speaker_gender,
        pronoun_preference=pronoun_preference,
        prev_orig_text=prev_orig_text,
        style_key=style_key,
    )
    if style_key in ("natural", "casual", "movie_dubbing", "emotional", "subtitle_friendly") and t.startswith("តើ") and len(t) <= 45:
        t = re.sub(r"^តើ\s*", "", t).strip()
    t = localize_khmer_numbers_and_units(t, orig_text=orig_text, numeral_style=numeral_style)
    return t


def _split_source_into_clauses(text: str) -> list[str]:
    """Split a long/complex source sentence cleanly into natural clauses for Level-3 fallback translation."""
    t = (text or "").strip()
    if not t:
        return []
    parts = re.split(r"(?<=[,，;；.!?。！？])\s*", t)
    cleaned = [p.strip() for p in parts if p and p.strip()]
    if len(cleaned) <= 1 and len(t) > 65:
        words = t.split()
        mid = len(words) // 2
        if mid > 2:
            return [" ".join(words[:mid]).strip(), " ".join(words[mid:]).strip()]
    return cleaned


def verify_and_repair_translations(
    segments: list[Segment],
    speakers: list[SpeakerProfile],
    source_language: str,
    target_language: str,
    style_key: str,
    glossary: dict[str, str],
    settings: AppSettings,
    numeral_style: str = "khmer",
    story_context: str = "",
    project_id: str = "",
    project_dir: str | Path | None = None,
    segment_ids: list[int] | None = None,
    auto_compress_khmer: bool = True,
    respect_user_edits: bool = True,
) -> dict[str, Any]:
    """
    Automated Translation Verify -> Repair -> 5-Level Fallback Engine:
      Workflow: Original Transcript -> Verify (9-pt QA) -> Detect Errors -> Repair -> Retry with Fallback -> Score Guard -> Approve/Flag
      5-Level Fallback Chain:
        L1. Deterministic QA repair (gender particles, numbers, idiom check) + Expanded surrounding context retry (±3 lines)
        L2. Alternative configured engine (LLM <-> GTX <-> MyMemory)
        L3. Simplified clause-by-clause translation & reassembly
        L4. Quality-Score Guard — NEVER replaces a valid translation with a lower-scoring candidate!
        L5. Mark unresolved segments `needs_review = True` for manual review
      Also updates dual Full vs Shortened Dubbing Translation for every checked Khmer segment!
    """
    if not segments:
        return {
            "checked": 0,
            "repaired": 0,
            "unchanged": 0,
            "skipped_edited": 0,
            "unresolved_ids": [],
            "avg_score_before": 100.0,
            "avg_score_after": 100.0,
            "compressed_count": 0,
            "details": [],
        }

    src_info = LANGUAGES.get(source_language, LANGUAGES["auto"])
    tgt_info = LANGUAGES.get(target_language, LANGUAGES["km"])
    src_code = str(src_info["translator"])
    tgt_code = str(tgt_info["translator"])
    src_label = str(src_info["label"])
    tgt_label = str(tgt_info["label"])
    eff_num = (numeral_style or getattr(settings, "khmer_numeral_style", "khmer") or "khmer").lower()

    speakers_map = {s.speaker_id: s for s in (speakers or [])}
    ordered = sorted(segments, key=lambda s: (s.start, s.id))
    pos_map = {s.id: i for i, s in enumerate(ordered)}
    id_filter = set(int(x) for x in segment_ids) if segment_ids else None

    next_start_map: dict[int, float] = {}
    for idx_o, s_o in enumerate(ordered):
        nxt_s = ordered[idx_o + 1].start if idx_o + 1 < len(ordered) else (s_o.end + 1.5)
        next_start_map[s_o.id] = max(s_o.end - s_o.start, nxt_s - s_o.start - 0.08)

    checked = 0
    repaired = 0
    unchanged = 0
    skipped_edited = 0
    compressed_count = 0
    unresolved_ids: list[int] = []
    scores_before: list[int] = []
    scores_after: list[int] = []
    details: list[dict[str, Any]] = []

    mm_map = {
        "auto": "autodetect",
        "km": "km-KH",
        "en": "en-US",
        "zh-CN": "zh-CN",
        "zh-TW": "zh-TW",
        "th": "th-TH",
        "vi": "vi-VN",
        "ja": "ja-JP",
        "ko": "ko-KR",
    }

    def _eval_candidate(seg: Segment, cand_text: str, gender: str) -> tuple[str, dict[str, Any]]:
        clean_c = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", (cand_text or "")).strip()
        if not clean_c:
            return "", {"score": 0, "warnings": ["Empty candidate"], "accuracy_warnings": ["Empty"], "khmer_warnings": [], "number_warnings": [], "alternative": ""}
        old_val = seg.translated_text
        seg.translated_text = clean_c
        qa_res = run_translation_qa(
            seg,
            target_language=tgt_code,
            style_key=style_key,
            speaker_gender=gender,
            numeral_style=eff_num,
            glossary=glossary,
        )
        seg.translated_text = old_val
        return clean_c, qa_res

    for seg in ordered:
        if id_filter is not None and seg.id not in id_filter:
            continue
        checked += 1
        spk = speakers_map.get(seg.speaker_id)
        gender = spk.gender if spk else "uncertain"

        orig_qa = run_translation_qa(
            seg,
            target_language=tgt_code,
            style_key=style_key,
            speaker_gender=gender,
            numeral_style=eff_num,
            glossary=glossary,
        )
        best_text = (seg.translated_text or "").strip()
        best_qa = orig_qa
        scores_before.append(orig_qa["score"])

        # Detect duplicate with immediately preceding segment (only when original texts differ!)
        idx_p = pos_map.get(seg.id, 0)
        is_dup_error = False
        if idx_p > 0 and best_text:
            prev_s = ordered[idx_p - 1]
            if (prev_s.translated_text or "").strip() == best_text and (prev_s.original_text or "").strip().lower() != (seg.original_text or "").strip().lower():
                is_dup_error = True
                if "Duplicated adjacent translation." not in best_qa["warnings"]:
                    best_qa["warnings"].append("Duplicated adjacent translation.")
                    best_qa["score"] = max(0, best_qa["score"] - 20)

        needs_repair = bool(best_qa["score"] < 92 or best_qa["warnings"] or is_dup_error or not best_text)
        applied_level = "none"

        if needs_repair and respect_user_edits and seg.user_edited_trans and best_text:
            skipped_edited += 1
        elif needs_repair:
            # --- LEVEL 1A: Deterministic Khmer QA & Contextual Idiom Repair ---
            if tgt_code == "km":
                prev_txt = ordered[idx_p - 1].original_text if idx_p > 0 else ""
                next_txt = ordered[idx_p + 1].original_text if idx_p + 1 < len(ordered) else ""
                idiom_hit = resolve_contextual_khmer_idiom(
                    seg.original_text,
                    prev_text=prev_txt,
                    next_text=next_txt,
                    emotion=getattr(seg, "emotion", "neutral") or "neutral",
                    style_key=style_key,
                )
                if idiom_hit:
                    c_txt, c_qa = _eval_candidate(seg, idiom_hit, gender)
                    if c_qa["score"] > best_qa["score"] or (not best_text and c_txt):
                        best_text, best_qa, applied_level = c_txt, c_qa, "L1_contextual_idiom"

                if best_text and best_qa["score"] < 95:
                    fixed = _apply_deterministic_khmer_fixes(best_text, seg.original_text, gender, style_key, eff_num)
                    if fixed != best_text:
                        c_txt, c_qa = _eval_candidate(seg, fixed, gender)
                        if c_qa["score"] > best_qa["score"]:
                            best_text, best_qa, applied_level = c_txt, c_qa, "L1_deterministic_qa_fix"

            # --- LEVEL 1B: Expanded Surrounding Context Retry (±3 lines) ---
            if best_qa["score"] < 90:
                prev_ctx = ordered[max(0, idx_p - 3) : idx_p]
                next_ctx = ordered[idx_p + 1 : min(len(ordered), idx_p + 4)]
                try:
                    if settings.translation_provider in ("openai_compatible", "ollama"):
                        mapped = _translate_batch_via_llm(
                            [seg], speakers_map, src_label, tgt_label, tgt_code, style_key, glossary, settings, prev_ctx, next_context=next_ctx, story_context=story_context
                        )
                        cand = mapped.get(seg.id, "")
                    else:
                        mapped, _ = _translate_batch_smart_free(
                            [seg], speakers_map, "auto" if src_code == "auto" else src_code, tgt_code, style_key, glossary, numeral_style=eff_num, all_segments=ordered
                        )
                        cand = mapped.get(seg.id, "")
                    if cand:
                        if tgt_code == "km":
                            cand = _apply_deterministic_khmer_fixes(cand, seg.original_text, gender, style_key, eff_num)
                        c_txt, c_qa = _eval_candidate(seg, cand, gender)
                        if c_qa["score"] > best_qa["score"] or (not best_text and c_txt):
                            best_text, best_qa, applied_level = c_txt, c_qa, "L1_expanded_context"
                except Exception as exc:
                    log.debug("Verify-repair L1 context retry seg #%d skipped: %s", seg.id, exc)

            # --- LEVEL 2: Alternative Engine Fallback (LLM <-> GTX <-> MyMemory) ---
            if best_qa["score"] < 85:
                try:
                    alt_cand = ""
                    if settings.translation_provider in ("openai_compatible", "ollama"):
                        mapped, _ = _translate_batch_smart_free(
                            [seg], speakers_map, "auto", tgt_code, style_key, glossary, numeral_style=eff_num, all_segments=ordered
                        )
                        alt_cand = mapped.get(seg.id, "")
                    else:
                        mm_src = mm_map.get(src_code, "en-US" if re.search(r"[A-Za-z]", seg.original_text) else "zh-CN")
                        mm_tgt = mm_map.get(tgt_code, tgt_code)
                        if mm_src != "autodetect":
                            mm = MyMemoryTranslator(source=mm_src, target=mm_tgt)
                            raw_mm = mm.translate(seg.original_text)
                            if raw_mm and raw_mm.strip():
                                alt_cand = _naturalize_translation(
                                    raw_mm,
                                    orig_text=seg.original_text,
                                    tgt_code=tgt_code,
                                    style_key=style_key,
                                    speaker_gender=gender,
                                    duration_sec=max(0.3, seg.end - seg.start),
                                    numeral_style=eff_num,
                                )
                    if alt_cand:
                        if tgt_code == "km":
                            alt_cand = _apply_deterministic_khmer_fixes(alt_cand, seg.original_text, gender, style_key, eff_num)
                        c_txt, c_qa = _eval_candidate(seg, alt_cand, gender)
                        if c_qa["score"] > best_qa["score"] or (not best_text and c_txt):
                            best_text, best_qa, applied_level = c_txt, c_qa, "L2_alt_engine"
                except Exception as exc:
                    log.debug("Verify-repair L2 alt engine seg #%d skipped: %s", seg.id, exc)

            # --- LEVEL 3: Simplified Clause-by-Clause Translation ---
            if best_qa["score"] < 82:
                clauses = _split_source_into_clauses(seg.original_text)
                if len(clauses) >= 2:
                    try:
                        tr_clauses: list[str] = []
                        for cl in clauses:
                            norm_cl = _preprocess_source_for_natural_mt(cl, style_key)
                            p_cl, tok_cl = _protect_glossary(norm_cl, glossary)
                            raw_cl = _gtx_translate_text(p_cl, "auto", tgt_code)
                            if raw_cl and raw_cl.strip():
                                tr_clauses.append(_restore_glossary(raw_cl.strip(), tok_cl))
                        if tr_clauses:
                            joined_cl = " ".join(tr_clauses)
                            nat_cl = _naturalize_translation(
                                joined_cl,
                                orig_text=seg.original_text,
                                tgt_code=tgt_code,
                                style_key=style_key,
                                speaker_gender=gender,
                                duration_sec=max(0.3, seg.end - seg.start),
                                numeral_style=eff_num,
                            )
                            if tgt_code == "km":
                                nat_cl = _apply_deterministic_khmer_fixes(nat_cl, seg.original_text, gender, style_key, eff_num)
                            c_txt, c_qa = _eval_candidate(seg, nat_cl, gender)
                            if c_qa["score"] > best_qa["score"] or (not best_text and c_txt):
                                best_text, best_qa, applied_level = c_txt, c_qa, "L3_clause_split"
                    except Exception as exc:
                        log.debug("Verify-repair L3 clause split seg #%d skipped: %s", seg.id, exc)

            # --- LEVEL 4: Quality-Score Guard (ONLY apply if strictly improved or filled missing!) ---
            if best_text and (best_text != (seg.translated_text or "").strip()) and (best_qa["score"] > orig_qa["score"] or not (seg.translated_text or "").strip()):
                prev_t = (seg.translated_text or "").strip()
                if prev_t:
                    hist = list(getattr(seg, "translation_history", []) or [])
                    if not hist or hist[-1] != prev_t:
                        hist.append(prev_t)
                        seg.translation_history = hist[-8:]
                seg.translated_text = best_text
                seg.status = "translated"
                repaired += 1
            else:
                unchanged += 1

            # --- LEVEL 5: Mark Unresolved for Manual Review ---
            if best_qa["score"] < 82 or bool(best_qa.get("accuracy_warnings")):
                seg.needs_review = True
                unresolved_ids.append(seg.id)
        else:
            unchanged += 1

        seg.translation_qa_score = best_qa["score"]
        seg.translation_qa_warnings = best_qa["warnings"]
        if best_qa.get("alternative"):
            seg.alternative_translation = best_qa["alternative"]
        scores_after.append(best_qa["score"])

        # Always keep dual Full vs Shortened Dubbing Translation synchronized (NEVER touches original_text!)
        if seg.translated_text.strip():
            seg.full_translation = seg.translated_text
            avail_w = next_start_map.get(seg.id, max(0.4, seg.end - seg.start))
            if tgt_code == "km":
                comp = compress_khmer_for_dubbing(
                    seg.full_translation,
                    orig_text=seg.original_text,
                    available_sec=avail_w,
                    numeral_style=eff_num,
                    settings=settings,
                )
                seg.shortened_dubbing_translation = comp["shortened_dubbing_translation"]
                seg.est_full_speech_sec = comp["est_full_sec"]
                seg.est_short_speech_sec = comp["est_short_sec"]
                if comp["changed"]:
                    compressed_count += 1
                if auto_compress_khmer and not seg.user_edited_trans and comp["safe_to_shorten"] and comp["est_full_sec"] > avail_w * 1.12:
                    seg.use_shortened_for_dub = True
            else:
                seg.est_full_speech_sec = estimate_spoken_duration_sec(seg.full_translation, tgt_code)
                if not seg.shortened_dubbing_translation:
                    seg.shortened_dubbing_translation = seg.full_translation
                    seg.est_short_speech_sec = seg.est_full_speech_sec

        if applied_level != "none" or seg.id in unresolved_ids:
            details.append({
                "segment_id": seg.id,
                "score_before": orig_qa["score"],
                "score_after": best_qa["score"],
                "fallback_level": applied_level,
                "unresolved": seg.id in unresolved_ids,
                "warnings": best_qa["warnings"],
            })

    return {
        "checked": checked,
        "repaired": repaired,
        "unchanged": unchanged,
        "skipped_edited": skipped_edited,
        "unresolved_ids": unresolved_ids,
        "avg_score_before": round(sum(scores_before) / max(1, len(scores_before)), 1),
        "avg_score_after": round(sum(scores_after) / max(1, len(scores_after)), 1),
        "compressed_count": compressed_count,
        "details": details[:100],
    }


def run_project_quality_audit(project: Any) -> dict[str, Any]:
    """
    Comprehensive 9-Category Transcription & Translation Quality Control Audit (Requirement #8):
      1. Male/female pronoun inconsistency (`pronoun_inconsistency`)
      2. Suspicious speaker identity switching (`speaker_switching`)
      3. Duplicate sentences (`duplicate_sentence`)
      4. Missing speech / untranslated text (`missing_speech`)
      5. Suspiciously short transcription (`suspicious_short_transcript`)
      6. Unnatural or literal translation (`unnatural_translation`)
      7. Inconsistent character / glossary names (`inconsistent_character_name`)
      8. Incorrect subtitle timing (`timing_error`)
      9. Unusually long/short or mid-sentence subtitle segmentation (`segmentation_warning`)
    """
    segments: list[Segment] = sorted(project.segments or [], key=lambda s: (s.start, s.id))
    speakers = project.speakers or []
    characters = getattr(project, "characters", None) or []
    glossary = getattr(project, "glossary", None) or {}
    tgt_code = str(LANGUAGES.get(project.target_language, LANGUAGES["km"])["translator"])
    style_key = project.translation_style or "movie_dubbing"
    num_style = getattr(project, "khmer_numeral_style", "khmer") or "khmer"

    char_info_map, _ = _build_character_context_map(speakers, characters)
    issues: list[dict[str, Any]] = []
    counts: dict[str, int] = {
        "pronoun_inconsistency": 0,
        "speaker_switching": 0,
        "duplicate_sentence": 0,
        "missing_speech": 0,
        "suspicious_short_transcript": 0,
        "unnatural_translation": 0,
        "inconsistent_character_name": 0,
        "timing_error": 0,
        "segmentation_warning": 0,
    }

    def _add(cat: str, seg: Segment, severity: str, msg: str):
        counts[cat] = counts.get(cat, 0) + 1
        issues.append({
            "category": cat,
            "segment_id": seg.id,
            "speaker_id": seg.speaker_id,
            "start": round(float(seg.start), 2),
            "end": round(float(seg.end), 2),
            "severity": severity,
            "message": msg,
        })

    pronoun_checked = 0
    pronoun_consistent = 0

    for i, seg in enumerate(segments):
        orig = (seg.original_text or "").strip()
        trans = (seg.translated_text or "").strip()
        dur = float(seg.end) - float(seg.start)
        cinfo = char_info_map.get(seg.speaker_id) or {}
        gender = cinfo.get("gender", "uncertain")
        pron_pref = cinfo.get("pronoun_preference", "auto")
        prev_orig = segments[i - 1].original_text if i > 0 else ""

        # 1. Pronoun consistency check (Khmer)
        if tgt_code == "km" and trans:
            pronoun_checked += 1
            pchk = check_khmer_pronoun_consistency(
                trans, orig_text=orig, speaker_gender=gender, pronoun_preference=pron_pref, prev_orig_text=prev_orig
            )
            if pchk["has_mismatch"]:
                _add("pronoun_inconsistency", seg, "high", pchk["warning"])
            else:
                pronoun_consistent += 1

        # 2. Suspicious A -> B -> A single-line speaker switching across short pauses
        if 0 < i < len(segments) - 1:
            prev_s = segments[i - 1]
            next_s = segments[i + 1]
            if (
                prev_s.speaker_id == next_s.speaker_id
                and seg.speaker_id != prev_s.speaker_id
                and not seg.overlap_detected
                and (seg.start - prev_s.end) <= 1.8
                and (next_s.start - seg.end) <= 1.8
                and dur <= 3.5
            ):
                _add(
                    "speaker_switching",
                    seg,
                    "medium",
                    f"Single-line speaker flip ({prev_s.speaker_id} -> {seg.speaker_id} -> {next_s.speaker_id}); verify if same speaker.",
                )

        # 3. Duplicate consecutive sentence
        if i > 0 and trans and _norm_for_dup_check(trans) and _norm_for_dup_check(trans) == _norm_for_dup_check(segments[i - 1].translated_text or ""):
            if _norm_for_dup_check(orig) != _norm_for_dup_check(prev_orig):
                _add("duplicate_sentence", seg, "high", f"Translated text duplicates segment #{segments[i - 1].id}.")
            elif (seg.start - segments[i - 1].end) <= 1.5:
                _add("duplicate_sentence", seg, "medium", f"Repeated consecutive utterance with segment #{segments[i - 1].id}.")

        # 4. Missing speech / missing translation
        if not orig or getattr(seg, "missing_speech_warning", False):
            _add("missing_speech", seg, "high", "Missing or flagged speech gap.")
        elif orig and not trans:
            _add("missing_speech", seg, "high", "Segment has transcription but no translation yet.")

        # 5. Suspiciously short transcription on long audio
        if orig and ((dur >= 1.8 and len(orig) <= 2) or (dur < 0.25 and len(orig) >= 15)):
            _add("suspicious_short_transcript", seg, "medium", f"Suspicious text length ({len(orig)} chars) for {dur:.2f}s duration.")

        # 6 & 7. Unnatural translation & inconsistent character/glossary names
        if trans:
            qa = run_translation_qa(
                seg,
                target_language=tgt_code,
                style_key=style_key,
                speaker_gender=gender,
                numeral_style=num_style,
                glossary=glossary,
            )
            for w in qa["warnings"]:
                if "Glossary term" in w:
                    _add("inconsistent_character_name", seg, "medium", w)
                elif "Pronoun gender mismatch" not in w and "Uncertain gender guessed" not in w:
                    _add("unnatural_translation", seg, "medium" if qa["score"] >= 75 else "high", w)

        # 8. Subtitle timing checks
        if dur <= 0.02:
            _add("timing_error", seg, "high", f"Invalid timing (start={seg.start:.2f}s >= end={seg.end:.2f}s).")
        if i > 0 and not seg.overlap_detected and seg.start < segments[i - 1].end - 0.15:
            _add("timing_error", seg, "medium", f"Timestamp overlaps previous segment #{segments[i - 1].id} by {segments[i - 1].end - seg.start:.2f}s.")

        # 9. Subtitle segmentation checks (unusually long/short boxes)
        if dur > 9.5 or len(trans or orig) > 125:
            _add("segmentation_warning", seg, "low", f"Unusually long subtitle box ({dur:.1f}s, {len(trans or orig)} chars) — consider splitting.")
        elif 0.02 < dur < 0.35 and len(orig) >= 4:
            _add("segmentation_warning", seg, "low", f"Very short subtitle box ({dur:.2f}s) — consider merging with neighbor.")

    pron_pct = round((pronoun_consistent / float(max(1, pronoun_checked))) * 100.0, 1) if pronoun_checked else 100.0
    return {
        "total_segments": len(segments),
        "total_issues": len(issues),
        "high_severity": sum(1 for x in issues if x["severity"] == "high"),
        "pronoun_consistency_pct": pron_pct,
        "counts": counts,
        "issues": issues[:250],
    }
