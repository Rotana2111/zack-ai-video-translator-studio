"""
Multilingual Dialogue Emotion Analyzer & Subtle TTS Prosody Mapper.

Supports the 9 standard emotional speaking styles across Khmer, English, and Chinese:
  - happy, sad, angry, excited, calm, surprised, serious, fearful, neutral

Design principles:
  - Never exaggerates emotions or applies robotic pitch/rate distortion.
  - Only applies gentle, bounded prosody adjustments when confidence >= 0.65.
  - Feeds BOTH Primary Standard Neural TTS (subtle pitch/rate offsets) and
    Secondary VoxCPM2 (natural vocal-expression prompt cues).
"""

from __future__ import annotations

import re
from typing import Any

SUPPORTED_EMOTIONS: tuple[str, ...] = (
    "happy",
    "sad",
    "angry",
    "excited",
    "calm",
    "surprised",
    "serious",
    "fearful",
    "neutral",
)

# Subtle, natural prosody deltas (never exaggerated or robotic!)
EMOTION_PROSODY: dict[str, dict[str, Any]] = {
    "neutral": {"pitch_hz": 0, "rate_pct": 0, "voxcpm_cue": "natural conversational tone"},
    "happy": {"pitch_hz": 2, "rate_pct": 2, "voxcpm_cue": "warm, cheerful, smiling voice"},
    "excited": {"pitch_hz": 3, "rate_pct": 4, "voxcpm_cue": "energetic, enthusiastic, lively voice"},
    "surprised": {"pitch_hz": 3, "rate_pct": 2, "voxcpm_cue": "genuinely surprised, expressive voice"},
    "angry": {"pitch_hz": -1, "rate_pct": 3, "voxcpm_cue": "firm, tense, frustrated emotional voice"},
    "sad": {"pitch_hz": -2, "rate_pct": -4, "voxcpm_cue": "soft, melancholic, gentle emotional voice"},
    "fearful": {"pitch_hz": 2, "rate_pct": 2, "voxcpm_cue": "anxious, tense, urgent voice"},
    "serious": {"pitch_hz": -2, "rate_pct": -1, "voxcpm_cue": "steady, serious, composed voice"},
    "calm": {"pitch_hz": -1, "rate_pct": -3, "voxcpm_cue": "calm, soothing, unhurried voice"},
}

_EMOTION_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    (
        "angry",
        re.compile(
            r"(?:shut up|how dare|damn|idiot|ridiculous|unacceptable|get out|enough!|stop it|"
            r"滚|混蛋|岂有此理|胡说|闭嘴|生气|气死|可恶|居然敢|太过分|王八蛋|找死|放屁|"
            r"ខឹង|បិទមាត់|ឆ្កួត|ហ៊ានណាស់|ឈប់ភ្លាម|ស្អប់|គួរឱ្យខឹង|អាក្រក់ណាស់)",
            re.IGNORECASE,
        ),
        0.82,
    ),
    (
        "fearful",
        re.compile(
            r"(?:help!|watch out|careful!|scared|afraid|terrified|run away|oh no!|danger|"
            r"救命|小心|害怕|完了|糟糕|快跑|别过来|可怕|吓死|危险|"
            r"ជួយផង|ប្រយ័ត្ន|ខ្លាច|ភ័យ|គ្រោះថ្នាក់|រត់ទៅ|ចប់ហើយ)",
            re.IGNORECASE,
        ),
        0.80,
    ),
    (
        "sad",
        re.compile(
            r"(?:sorry|forgive me|miss you|heartbroken|tears|crying|lost everything|unfortunately|regret|died|passed away|"
            r"对不起|难过|伤心|哭|遗憾|可惜|后悔|失去|心痛|眼泪|再见了|"
            r"សុំទោស|សោកស្ដាយ|ឈឺចិត្ត|យំ|ទឹកភ្នែក|នឹក|បាត់បង់|អាណិត|ពិបាកចិត្ត)",
            re.IGNORECASE,
        ),
        0.78,
    ),
    (
        "surprised",
        re.compile(
            r"(?:what\?!|no way|are you serious|seriously\?|oh my god|unbelievable|wait what|really\?!|"
            r"什么[？?!！]|真的吗|不会吧|天呐|我的天|居然|竟然|不可能吧|吓我一跳|"
            r"ឱព្រះអើយ|ពិតមែនឬ|មិនគួរឱ្យជឿ|អីគេ|មែនអត់|ភ្ញាក់ផ្អើល)",
            re.IGNORECASE,
        ),
        0.80,
    ),
    (
        "excited",
        re.compile(
            r"(?:awesome|amazing|let'?s go|we did it|incredible|woohoo|fantastic|victory|jackpot|can'?t wait|"
            r"太好了|太棒了|发财了|成功了|赢了|冲呀|太牛了|爽|精彩|太厉害了|"
            r"អស្ចារ្យណាស់|ល្អណាស់|ជោគជ័យហើយ|ឈ្នះហើយ|រំភើបណាស់|សប្បាយខ្លាំងណាស់)",
            re.IGNORECASE,
        ),
        0.80,
    ),
    (
        "happy",
        re.compile(
            r"(?:happy|glad|thank you|thanks|wonderful|love it|smile|delicious|great news|congratulations|"
            r"开心|高兴|谢谢|快乐|恭喜|真好|好吃|喜欢|太开心|哈哈|"
            r"សប្បាយចិត្ត|អរគុណ|រីករាយ|អបអរសាទរ|ឆ្ងាញ់ណាស់|ពេញចិត្ត)",
            re.IGNORECASE,
        ),
        0.74,
    ),
    (
        "serious",
        re.compile(
            r"(?:listen carefully|important|remember this|contract|law|warning|promise me|truth is|fact is|must not|"
            r"记住|听好了|严肃|合同|规矩|必须|警告|真相|法律|白纸黑字|后果|"
            r"ស្តាប់ឱ្យច្បាស់|សំខាន់ណាស់|កិច្ចសន្យា|ច្បាប់|ត្រូវតែ|ព្រមាន|ការពិត)",
            re.IGNORECASE,
        ),
        0.72,
    ),
    (
        "calm",
        re.compile(
            r"(?:don'?t worry|take it easy|relax|calm down|slowly|it'?s okay|peaceful|no rush|breathe|"
            r"别担心|别急|慢慢来|放心|没事的|冷静|稳住|不着急|"
            r"កុំបារម្ភ|កុំប្រញាប់|ត្រជាក់ចិត្ត|អត់អីទេ|យឺតៗ|សម្រាក)",
            re.IGNORECASE,
        ),
        0.72,
    ),
]


def detect_dialogue_emotion(
    original_text: str = "",
    translated_text: str = "",
    prev_emotion: str = "neutral",
) -> tuple[str, float]:
    """
    Analyze original + translated dialogue to detect natural emotional tone.
    Returns (emotion_label, confidence_0_to_1). Defaults cleanly to ('neutral', 0.6)
    when no strong cue exists so emotions are NEVER forced inappropriately.
    """
    combined = f"{(original_text or '').strip()} {(translated_text or '').strip()}".strip()
    if not combined:
        return "neutral", 0.5

    best_emotion = "neutral"
    best_conf = 0.55

    for emo, pat, base_conf in _EMOTION_PATTERNS:
        hits = pat.findall(combined)
        if hits:
            score = min(0.95, base_conf + 0.05 * (len(hits) - 1))
            if score > best_conf:
                best_emotion = emo
                best_conf = score

    # Punctuation reinforcement (only nudges mild cues, never overrides lexical emotion)
    excl = combined.count("!") + combined.count("！")
    quest = combined.count("?") + combined.count("？")
    if best_emotion == "neutral":
        if excl >= 1 and quest >= 1:
            return "surprised", 0.72
        if excl >= 2:
            return "excited", 0.70
        # Gentle conversational continuity only when previous line was calm/serious
        if prev_emotion in ("calm", "serious") and len(combined) > 35 and excl == 0:
            return prev_emotion, 0.58
    elif excl >= 1 and best_emotion in ("angry", "excited", "surprised", "fearful"):
        best_conf = min(0.96, best_conf + 0.06)

    return best_emotion, round(best_conf, 2)


def get_emotion_prosody(emotion: str, confidence: float = 0.75) -> dict[str, Any]:
    """
    Return subtle, non-exaggerated TTS prosody deltas for an emotion.
    When confidence < 0.65, returns neutral (0 pitch / 0 rate) to prevent artificial effects.
    """
    key = (emotion or "neutral").strip().lower()
    if key not in EMOTION_PROSODY or float(confidence or 0.0) < 0.65:
        return dict(EMOTION_PROSODY["neutral"])
    return dict(EMOTION_PROSODY[key])


def analyze_segments_emotions(segments: list[Any]) -> dict[str, int]:
    """Analyze and stamp emotion + confidence onto every segment in chronological order."""
    counts: dict[str, int] = {}
    prev_emo = "neutral"
    for seg in sorted(segments or [], key=lambda s: (s.start, s.id)):
        emo, conf = detect_dialogue_emotion(
            getattr(seg, "original_text", ""),
            getattr(seg, "translated_text", ""),
            prev_emotion=prev_emo,
        )
        seg.emotion = emo
        seg.emotion_confidence = conf
        counts[emo] = counts.get(emo, 0) + 1
        prev_emo = emo
    return counts
