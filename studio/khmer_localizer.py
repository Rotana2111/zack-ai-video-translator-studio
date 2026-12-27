"""
Native Khmer Linguistics, Semantic Number & Unit Localization, Contextual Idioms,
Auto-Style Selection, and 9-Point Translation Quality Assurance Engine.

Key guarantees:
  - Semantic number conversion:
      1,000 -> ១ ពាន់ | 10,000 -> ១ ម៉ឺន | 100,000 -> ១ សែន
      1,000,000 -> ១ លាន | 2,000,000 -> ២ លាន | 10,000,000 -> ១០ លាន | 100,000,000 -> ១០០ លាន
      1,000,000,000 -> ១ ពាន់លាន | 1.5 million -> ១.៥ លាន | 2.5 billion -> ២.៥ ពាន់លាន
  - Natural Khmer units & currencies:
      50 dollars / $50 -> ៥០ ដុល្លារ | 25% -> ២៥ ភាគរយ | 100 km -> ១០០ គីឡូម៉ែត្រ
      30 minutes -> ៣០ នាទី | 2 hours -> ២ ម៉ោង | year 2026 -> ២០២៦
  - STRICT non-quantity protection:
      NEVER converts phone numbers, account numbers, IDs, serial numbers, model numbers,
      timestamps, or technical codes into spoken quantities!
  - Configurable numeral style: 'khmer' (០-៩) vs 'western' (0-9), consistent project-wide.
"""

from __future__ import annotations

import re
from typing import Any

_WESTERN_TO_KHMER = str.maketrans("0123456789", "០១២៣៤៥៦៧៨៩")
_KHMER_TO_WESTERN = str.maketrans("០១២៣៤៥៦៧៨៩", "0123456789")


def to_khmer_digits(s: str) -> str:
    return (s or "").translate(_WESTERN_TO_KHMER)


def to_western_digits(s: str) -> str:
    return (s or "").translate(_KHMER_TO_WESTERN)


def _fmt_digits(s: str, numeral_style: str = "khmer") -> str:
    clean = to_western_digits(s)
    return to_khmer_digits(clean) if (numeral_style or "khmer").lower() == "khmer" else clean


def _strip_trailing_zero_decimal(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.3f}".rstrip("0").rstrip(".")


def format_khmer_quantity(value: float, numeral_style: str = "khmer") -> str:
    """
    Convert a numerical quantity semantically into natural Cambodian Khmer spoken expression.
      1,000 -> ១ ពាន់
      10,000 -> ១ ម៉ឺន
      100,000 -> ១ សែន
      1,000,000 -> ១ លាន
      10,000,000 -> ១០ លាន
      100,000,000 -> ១០០ លាន
      1,000,000,000 -> ១ ពាន់លាន
      1,500,000 -> ១.៥ លាន
      2,500,000,000 -> ២.៥ ពាន់លាន
    """
    if value < 0:
        return f"-{format_khmer_quantity(-value, numeral_style)}"

    # Billions (>= 1,000,000,000) -> ពាន់លាន
    if value >= 1_000_000_000:
        b = value / 1_000_000_000.0
        if abs(b - round(b, 2)) < 1e-6:
            return f"{_fmt_digits(_strip_trailing_zero_decimal(round(b, 2)), numeral_style)} ពាន់លាន"
        return f"{_fmt_digits(_strip_trailing_zero_decimal(round(b, 2)), numeral_style)} ពាន់លាន"

    # Millions (>= 1,000,000) -> លាន
    if value >= 1_000_000:
        m = value / 1_000_000.0
        # Exact integer or clean 1-2 decimal millions (1M, 1.5M, 2M, 10M, 100M, 2.25M)
        if abs(m * 100 - round(m * 100)) < 1e-4:
            return f"{_fmt_digits(_strip_trailing_zero_decimal(round(m, 2)), numeral_style)} លាន"
        whole_m = int(value // 1_000_000)
        rem = int(round(value % 1_000_000))
        parts = [f"{_fmt_digits(str(whole_m), numeral_style)} លាន"]
        if rem >= 100_000:
            parts.append(format_khmer_quantity(rem, numeral_style))
        return " ".join(parts)

    # Exact integer breakdown below 1,000,000
    if abs(value - round(value)) < 1e-6:
        n = int(round(value))
        if n < 1000:
            return _fmt_digits(str(n), numeral_style)

        # Pure multiples or crisp natural Khmer compound units (សែន 100k, ម៉ឺន 10k, ពាន់ 1k, រយ 100)
        if n % 100_000 == 0:
            return f"{_fmt_digits(str(n // 100_000), numeral_style)} សែន"
        if n % 10_000 == 0 and n < 100_000:
            return f"{_fmt_digits(str(n // 10_000), numeral_style)} ម៉ឺន"
        if n % 1_000 == 0 and n < 10_000:
            return f"{_fmt_digits(str(n // 1_000), numeral_style)} ពាន់"

        parts: list[str] = []
        rem = n
        if rem >= 100_000:
            s = rem // 100_000
            parts.append(f"{_fmt_digits(str(s), numeral_style)} សែន")
            rem %= 100_000
        if rem >= 10_000:
            mn = rem // 10_000
            parts.append(f"{_fmt_digits(str(mn), numeral_style)} ម៉ឺន")
            rem %= 10_000
        if rem >= 1_000:
            th = rem // 1_000
            parts.append(f"{_fmt_digits(str(th), numeral_style)} ពាន់")
            rem %= 1_000
        if rem >= 100 and rem % 100 == 0:
            parts.append(f"{_fmt_digits(str(rem // 100), numeral_style)} រយ")
            rem = 0
        if rem > 0:
            parts.append(_fmt_digits(str(rem), numeral_style))
        return " ".join(parts)

    return _fmt_digits(_strip_trailing_zero_decimal(value), numeral_style)


# Patterns for non-quantity identifiers that MUST NEVER be converted to spoken quantities!
_PROTECTED_ID_PATTERNS: list[re.Pattern[str]] = [
    # International / local phone numbers (+855 12 345 678, 012-345-678, (555) 123-4567, 012 345 6789)
    re.compile(r"(?:\+\d{1,3}[\s\-]?)?(?:\(\d{2,4}\)[\s\-]?|\b0\d{1,2}[\s\-])\d{3,4}[\s\-]\d{3,4}\b"),
    re.compile(r"\b\d{3,4}-\d{3,4}(?:-\d{3,4})+\b"),
    re.compile(r"\b\d{3}-\d{4}\b"),
    # Timestamps (12:30, 08:45:12) and IP addresses
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b"),
    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
    # Explicit ID / account / serial / code / model / flight / room prefixes (English & Khmer)
    re.compile(
        r"(?:(?:\b(?:account|acct|phone|tel|mobile|id|no\.?|num|number|serial|s/n|sku|model|code|pin|otp|order|invoice|case|flight|room|gate|version|ver|iso|port|ext)\s*[:#\-]?\s*)|"
        r"(?:(?:លេខគណនី|គណនីលេខ|លេខទូរស័ព្ទ|ទូរស័ព្ទលេខ|លេខសម្គាល់|លេខកូដ|កូដលេខ|លេខស៊េរី|ម៉ូដែល|លេខបន្ទប់|ជើងហោះហើរ)\s*[:#\-]?\s*))"
        r"[A-Za-z0-9០-៩][A-Za-z0-9០-៩\-/\.]{2,}",
        re.IGNORECASE,
    ),
    # Famous technical / product model numbers (RTX 4050, GTX 1080, iPhone 16, Boeing 747, GPT-4, A320, USB-3)
    re.compile(
        r"\b(?:RTX|GTX|RX|iPhone|iPad|Galaxy|Pixel|MacBook|Windows|Boeing|Airbus|GPT|Llama|Qwen|Whisper|VoxCPM|Model|Series|Type|Class|MK|M|A|B|C|X|S|V)\s*[\-]?\s*\d{1,5}[A-Za-z0-9]*\b",
        re.IGNORECASE,
    ),
    # Alphanumeric serial / product codes (AB-12345, SN100000, #10000)
    re.compile(r"(?:#\s*\d{2,}\b|\b[A-Z]{2,5}[\-_]?\d{3,}[A-Z0-9\-]*\b|\b\d{2,}[A-Z]{1,4}\d*\b)"),
]

_YEAR_CTX_BEFORE = re.compile(
    r"(?:ឆ្នាំ|ក្នុងឆ្នាំ|នៅឆ្នាំ|តាំងពីឆ្នាំ|ដល់ឆ្នាំ|ចាប់ពីឆ្នាំ|\bin\s+|\byear\s+|\bsince\s+|\buntil\s+|\bby\s+)$",
    re.IGNORECASE,
)
_QUANTITY_UNIT_AFTER = re.compile(
    r"^\s*(?:ដុល្លារ|រៀល|យ័ន|បាត|អឺរ៉ូ|ផោន|ភាគរយ|គីឡូម៉ែត្រ|គីឡូក្រាម|ម៉ែត្រ|សង់ទីម៉ែត្រ|នាទី|ម៉ោង|វិនាទី|ថ្ងៃ|ខែ|ឆ្នាំ|នាក់|គ្រឿង|ក្បាល|ដង|ជីន|ពាន់|ម៉ឺន|សែន|លាន|dollars?|usd|percent|%|km|kilometers?|meters?|minutes?|hours?|people)\b",
    re.IGNORECASE,
)


def localize_khmer_numbers_and_units(
    khmer_text: str,
    orig_text: str = "",
    numeral_style: str = "khmer",
) -> str:
    """
    Intelligently localize numbers, large quantities, decimals, currencies, percentages,
    measurements, time units, and years into authentic Khmer expressions while strictly
    protecting phone numbers, account numbers, IDs, serial numbers, and model codes!
    """
    t = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", khmer_text or "")
    if not t.strip():
        return t

    style = "western" if (numeral_style or "khmer").lower() == "western" else "khmer"

    # 1. Shield non-quantity identifiers (phone, account, ID, serial, model, timestamps) FIRST!
    protected: dict[str, str] = {}
    counter = 0

    def _shield(m: re.Match[str]) -> str:
        nonlocal counter
        tok = f"__NUMID_{counter}__"
        counter += 1
        # Keep protected identifiers in Western digits (universal for phone/ID/model codes)
        protected[tok] = to_western_digits(m.group(0))
        return tok

    for pat in _PROTECTED_ID_PATTERNS:
        t = pat.sub(_shield, t)

    # Also shield any phone/account/model codes explicitly present in orig_text if echoed in Khmer
    if orig_text:
        for pat in _PROTECTED_ID_PATTERNS:
            for om in pat.finditer(orig_text):
                raw_code = om.group(0).strip()
                digits_only = re.sub(r"[^\d]", "", raw_code)
                if len(digits_only) >= 4:
                    kh_code = to_khmer_digits(raw_code)
                    for variant in (raw_code, kh_code):
                        if variant in t and "__NUMID_" not in variant:
                            tok = f"__NUMID_{counter}__"
                            counter += 1
                            protected[tok] = raw_code
                            t = t.replace(variant, tok)

    # 2. Normalize all non-protected Khmer digits temporarily to Western for clean mathematical parsing
    t = to_western_digits(t)
    # Fix spaced thousands separators produced by Google Translate (e.g. "1, 000, 000" -> "1,000,000")
    t = re.sub(r"(\d)\s*,\s*(\d{3})", r"\1,\2", t)
    t = re.sub(r"(\d)\s*,\s*(\d{3})", r"\1,\2", t)
    t = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", t)

    # 3. Currency symbol prefixes ($50, $1.5 million, $1,000,000) -> natural Khmer order (<qty> ដុល្លារ)
    def _conv_dollar_prefix(m: re.Match[str]) -> str:
        num_s = m.group(1).replace(",", "")
        scale = (m.group(2) or "").strip().lower()
        val = float(num_s)
        if scale in ("billion", "b", "ពាន់លាន", "ប៊ីលាន"):
            return f"{_fmt_digits(_strip_trailing_zero_decimal(val), style)} ពាន់លាន ដុល្លារ"
        if scale in ("million", "m", "លាន"):
            return f"{_fmt_digits(_strip_trailing_zero_decimal(val), style)} លាន ដុល្លារ"
        if scale in ("thousand", "k", "ពាន់"):
            return f"{format_khmer_quantity(val * 1000.0, style)} ដុល្លារ"
        return f"{format_khmer_quantity(val, style)} ដុល្លារ"

    t = re.sub(
        r"\$\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(billion|million|thousand|ពាន់លាន|ប៊ីលាន|លាន|ពាន់)?",
        _conv_dollar_prefix,
        t,
        flags=re.IGNORECASE,
    )

    # 4. Explicit scale phrases ("1.5 million", "2.5 billion", "2.5 ប៊ីលាន", "1.5 លាន", "2000 លាន")
    def _conv_explicit_scale(m: re.Match[str]) -> str:
        num_s = m.group(1).replace(",", "")
        scale_raw = m.group(2).strip().lower()
        val = float(num_s)
        if scale_raw in ("billion", "billions", "ប៊ីលាន", "ពាន់លាន", "ពាន់ លាន"):
            return f"{_fmt_digits(_strip_trailing_zero_decimal(val), style)} ពាន់លាន"
        if scale_raw in ("million", "millions", "លាន"):
            if val >= 1000 and abs(val % 1000) < 1e-6:
                return f"{_fmt_digits(_strip_trailing_zero_decimal(val / 1000.0), style)} ពាន់លាន"
            return f"{_fmt_digits(_strip_trailing_zero_decimal(val), style)} លាន"
        if scale_raw in ("hundred thousand", "សែន"):
            return f"{_fmt_digits(_strip_trailing_zero_decimal(val), style)} សែន"
        if scale_raw in ("ten thousand", "ម៉ឺន"):
            return f"{_fmt_digits(_strip_trailing_zero_decimal(val), style)} ម៉ឺន"
        if scale_raw in ("thousand", "thousands", "ពាន់"):
            return format_khmer_quantity(val * 1000.0, style)
        return m.group(0)

    t = re.sub(
        r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(billions?|millions?|thousands?|ពាន់\s*លាន|ប៊ីលាន|លាន|សែន|ម៉ឺន|ពាន់)(?![\u1780-\u17FF\w])",
        _conv_explicit_scale,
        t,
        flags=re.IGNORECASE,
    )

    # 5. Units, percentages, currencies & time expressions
    unit_map = [
        (r"%", "ភាគរយ"),
        (r"\b(?:percent|per\s+cent)\b", "ភាគរយ"),
        (r"\b(?:us\s*dollars?|dollars?|usd)\b", "ដុល្លារ"),
        (r"\b(?:riels?|khr)\b", "រៀល"),
        (r"\b(?:kilometers?|kilometres?|kms?|km)\b", "គីឡូម៉ែត្រ"),
        (r"\b(?:kilograms?|kgs?|kg)\b", "គីឡូក្រាម"),
        (r"\b(?:meters?|metres?)\b", "ម៉ែត្រ"),
        (r"\b(?:minutes?|mins?)\b", "នាទី"),
        (r"\b(?:hours?|hrs?)\b", "ម៉ោង"),
        (r"\b(?:seconds?|secs?)\b", "វិនាទី"),
    ]
    for u_pat, kh_u in unit_map:
        t = re.sub(
            rf"(?<![A-Za-z0-9_])(\d{{1,3}}(?:,\d{{3}})+|\d+(?:\.\d+)?)\s*{u_pat}",
            lambda m, ku=kh_u: f"{format_khmer_quantity(float(m.group(1).replace(',', '')), style)} {ku}",
            t,
            flags=re.IGNORECASE,
        )

    # 6. Remaining standalone numbers: distinguish years (1900-2099) from spoken quantities!
    orig_has_year = bool(re.search(r"\b(?:19\d{2}|20\d{2})\b", orig_text or ""))

    def _conv_standalone_num(m: re.Match[str]) -> str:
        raw_tok = m.group(0)
        start_pos, end_pos = m.start(), m.end()
        before = t[max(0, start_pos - 18) : start_pos]
        after = t[end_pos : min(len(t), end_pos + 22)]

        clean_num = raw_tok.replace(",", "")
        has_comma = "," in raw_tok
        has_dot = "." in raw_tok

        if has_dot:
            val = float(clean_num)
            if val >= 1000:
                return format_khmer_quantity(val, style)
            return _fmt_digits(clean_num, style)

        n = int(clean_num)
        # Year guard: 4-digit year 1900..2099 without commas (e.g., 2026 -> ២០២៦, NEVER ២ ពាន់ ២៦!)
        if not has_comma and 1900 <= n <= 2099:
            is_year_ctx = bool(_YEAR_CTX_BEFORE.search(before)) or (
                not bool(_QUANTITY_UNIT_AFTER.match(after)) and (orig_has_year or (2000 <= n <= 2050))
            )
            if is_year_ctx:
                return _fmt_digits(clean_num, style)

        # Numbers >= 1,000 -> semantic Khmer quantity (១ ពាន់, ១ ម៉ឺន, ១ សែន, ១ លាន, ១ ពាន់លាន)
        trail = " " if (after and re.match(r"[\u1780-\u17DD]", after)) else ""
        if n >= 1000:
            return format_khmer_quantity(float(n), style) + trail

        return _fmt_digits(clean_num, style) + trail

    t = re.sub(r"(?<![A-Za-z0-9_])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![A-Za-z0-9_])", _conv_standalone_num, t)

    # Ensure crisp spacing between localized numbers and following Khmer letters (NEVER split Khmer digits \u17E0-\u17E9!)
    t = re.sub(r"([០-៩0-9])(?=[\u1780-\u17DD])", r"\1 ", t)
    t = re.sub(r"(?<=[០-៩0-9])\s+(ភាគរយ|ដុល្លារ|រៀល|យ័ន|គីឡូម៉ែត្រ|គីឡូក្រាម|ម៉ែត្រ|នាទី|ម៉ោង|វិនាទី|ពាន់លាន|ពាន់|ម៉ឺន|សែន|លាន)", r" \1", t)

    # 7. Restore all protected non-quantity identifiers (phone, account, ID, serial, model codes) untouched!
    for tok, orig_val in protected.items():
        t = t.replace(tok, orig_val)

    return re.sub(r"\s{2,}", " ", t).strip()


# ---------------------------------------------------------------------------
# Contextual Idiom, Slang & Ambiguous Expression Resolution (Part 1 Section 4)
# ---------------------------------------------------------------------------
def resolve_contextual_khmer_idiom(
    orig_text: str,
    prev_text: str = "",
    next_text: str = "",
    emotion: str = "neutral",
    style_key: str = "movie_dubbing",
) -> str | None:
    """
    Resolve common ambiguous English/conversational idioms directly into natural contextual Khmer
    when the whole line is an idiomatic expression (returns None for full sentences so MT translates
    the full sentence with pre-normalized idioms).
    """
    raw = (orig_text or "").strip()
    low = re.sub(r"[!?.,'\"’]+", "", raw.lower()).strip()
    ctx = f"{prev_text} {raw} {next_text}".lower()
    emo = (emotion or "neutral").lower()

    # 1. "What's up?" — context decides greeting vs concern/urgent inquiry
    if low in ("whats up", "what is up", "sup", "wassup"):
        if emo in ("angry", "fearful", "sad", "serious") or any(k in ctx for k in ("wrong", "problem", "matter", "happened", "hurry", "trouble")):
            return "មានរឿងអីហ្នឹង?"
        return "សុខសប្បាយទេ?" if style_key in ("professional", "formal") else "ម៉េចដែរ? សុខសប្បាយទេ?"

    # 2. "I got you" / "I've got you" — understanding vs helping vs protecting vs caught!
    if low in ("i got you", "ive got you", "got you", "gotcha"):
        if emo == "angry" or any(k in ctx for k in ("catch", "caught", "trap", "freeze", "run", "thief", "finally")):
            return "ចាប់បានហើយ!"
        if emo == "fearful" or any(k in ctx for k in ("safe", "protect", "behind", "fall", "hold on", "don't worry", "scared")):
            return "កុំបារម្ភ ខ្ញុំការពារឯង!"
        if any(k in ctx for k in ("help", "pay", "bill", "buy", "favor", "need", "cover", "handle")):
            return "ទុកឱ្យខ្ញុំចាត់ការ!"
        return "ខ្ញុំយល់ហើយ។"

    # 3. "No way!" — surprise/disbelief vs refusal
    if low in ("no way", "no freaking way", "no way man"):
        if emo in ("angry", "serious") or any(k in ctx for k in ("never", "won't", "refuse", "forget it", "not doing", "don't ask", "allow")):
            return "គ្មានផ្លូវទេ!"
        return "ពិតមែនហ្អី?! មិនអាចទេ!"

    # 4. Crisp standalone spoken idioms (exact natural Cambodian Khmer, never literal!)
    standalone_map = {
        "are you kidding me": "និយាយលេងមែនទេ?",
        "are you serious": "និយាយមែនហ្អី?",
        "whats going on": "មានរឿងអីកើតឡើង?",
        "what is going on": "មានរឿងអីកើតឡើង?",
        "i dont believe it": "ខ្ញុំមិនជឿទេ!",
        "i do not believe it": "ខ្ញុំមិនជឿទេ!",
        "leave me alone": "ទុកខ្ញុំឱ្យនៅម្នាក់ឯងទៅ!",
        "screw it im out": "ឈប់ខ្វល់ហើយ! ខ្ញុំលែងលេងហើយ!",
        "wait who was on the phone": "ឈប់សិន អ្នកណាគេខលមក?",
        "who was on the phone": "អ្នកណាគេខលមក?",
        "piece of cake": "ងាយស្រួលដូចបកចេក!",
        "its a piece of cake": "ងាយស្រួលដូចបកចេក!",
        "break a leg": "សូមឱ្យជោគជ័យណា!",
        "hang in there": "ស៊ូឡើងណា កុំបោះបង់!",
        "give me a break": "សូមមេត្តាចុះ! ឈប់និយាយចឹងទៅ!",
        "for real": "និយាយមែនហ្អី?",
        "fair enough": "អូខេ សមហេតុផលដែរ។",
        "makes sense": "ស្តាប់ទៅសមហេតុផលណាស់។",
        "that makes sense": "ស្តាប់ទៅសមហេតុផលណាស់។",
        "never mind": "អត់អីទេ ភ្លេចវាចោលទៅ។",
        "no big deal": "មិនមែនជារឿងធំដុំទេ។",
        "long time no see": "ខានជួបគ្នាយូរហើយ!",
        "count me in": "ដាក់ឈ្មោះខ្ញុំផង!",
        "up to you": "តាមចិត្តឯងចុះ។",
        "its up to you": "តាមចិត្តឯងចុះ។",
        "take it easy": "សម្រួលអារម្មណ៍សិនទៅ។",
        "you nailed it": "ធ្វើបានល្អឥតខ្ចោះ!",
        "lets hit the road": "តោះ ចេញដំណើរទៅ!",
        "hit the road": "តោះ ចេញដំណើរទៅ!",
        "its on the house": "ហាងខ្ញុំជូនដោយឥតគិតថ្លៃ។",
        "lets call it a day": "ថ្ងៃនេះប៉ុណ្ណឹងសិនចុះ។",
        "thank you i know": "អរគុណ ខ្ញុំដឹងហើយ!",
        "thats true": "ពិតមែនហើយ!",
        "that is true": "ពិតមែនហើយ!",
    }
    if low in standalone_map:
        return standalone_map[low]
    return None


# Context-aware in-sentence idiom normalization (before MT)
CONTEXTUAL_EN_IDIOM_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bare you kidding me\b", re.I), "are you joking with me"),
    (re.compile(r"\bwhat'?s going on\b", re.I), "what is happening"),
    (re.compile(r"\bleave me alone\b", re.I), "let me stay by myself"),
    (re.compile(r"\bpass me (?:those|them) (?:dumplings|dumps)\b|\bgive me (?:those|them) (?:dumplings|dumps)\b", re.I), "hand me those dumplings"),
    (re.compile(r"\bwho was on the phone\b", re.I), "who called on the phone"),
    (re.compile(r"\bunder the weather\b", re.I), "feeling sick"),
    (re.compile(r"\bspill the beans\b", re.I), "tell the secret"),
    (re.compile(r"\bbreak a leg\b", re.I), "good luck"),
    (re.compile(r"\bhang in there\b", re.I), "stay strong and don't give up"),
    (re.compile(r"\bgive me a break\b", re.I), "stop being ridiculous"),
    (re.compile(r"\bhit the road\b", re.I), "leave and start the trip"),
    (re.compile(r"\bcall it a day\b", re.I), "stop working for today"),
    (re.compile(r"\bon the house\b", re.I), "free of charge"),
    (re.compile(r"\bat the end of the day\b", re.I), "ultimately"),
    (re.compile(r"\bcost an arm and a leg\b", re.I), "be extremely expensive"),
    (re.compile(r"\bonce in a blue moon\b", re.I), "very rarely"),
    (re.compile(r"\bmissed the boat\b", re.I), "missed the opportunity"),
    (re.compile(r"\bcut corners\b", re.I), "do things cheaply and carelessly"),
    (re.compile(r"\bget out of hand\b", re.I), "get out of control"),
    (re.compile(r"\bmake a long story short\b", re.I), "to summarize briefly"),
    (re.compile(r"\bno way\b(?=\s+(?:i'?m|i\s+will|we|you|that\s+happens))", re.I), "absolutely not"),
    (re.compile(r"(\b(?:bill|pay|help|worry|cost|dinner|lunch|coffee)[^.!?]{0,30})\bi(?:'ve)?\s+got\s+you\b", re.I), r"\1I will take care of it"),
    (re.compile(r"\bi(?:'ve)?\s+got\s+you\b", re.I), "I understand you"),
    (re.compile(r"\bfor real\b", re.I), "seriously"),
    (re.compile(r"\byou nailed it\b", re.I), "you did an amazing job"),
]


# High-frequency spoken Chinese drama/conversational idiom pre-normalizers
# (Prevents catastrophic zh -> en -> km double-pivot mistranslations like 'I will bite you' or 'Six billion people'!)
CONTEXTUAL_ZH_IDIOM_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"一人十亿|一人十億"), "每个人分十亿元"),
    (re.compile(r"一分不少"), "一分钱也不会少给"),
    (re.compile(r"有一口吃的[，,\s]*就有你一口"), "只要我有饭吃，绝对少不了你那份"),
    (re.compile(r"亲闺女|親閨女"), "亲生女儿"),
    (re.compile(r"亲嫂子|親嫂子"), "亲大嫂"),
    (re.compile(r"就你扫兴|就你掃興"), "就你最破坏气氛"),
    (re.compile(r"来[，,\s]*干杯|來[，,\s]*乾杯"), "来，大家一起干杯祝酒！"),
    (re.compile(r"这十亿[，,\s]*一个都不会少|這十億[，,\s]*一個都不會少"), "这十亿元一分钱都不会少"),
    (re.compile(r"一个都不会少|一個都不會少"), "一分钱都不会少"),
    (re.compile(r"你输了|你輸了"), "你输掉游戏了"),
    (re.compile(r"今晚我请|今晚我請"), "今晚我请客"),
    (re.compile(r"第一个上|第一個上"), "第一个站出来帮忙"),
    (re.compile(r"上铺的兄弟|上鋪的兄弟"), "宿舍上铺的好兄弟"),
    (re.compile(r"送了十年外卖|送了十年外賣"), "当了十年外卖骑手"),
    (re.compile(r"跑单挣的|跑單掙的"), "跑外卖辛苦赚的"),
    (re.compile(r"说给就给|說給就給"), "说送就送"),
    (re.compile(r"以后你要是落难|以後你要是落難"), "以后你要是遇到困难"),
    (re.compile(r"敢不敢赌一把|敢不敢賭一把"), "敢不敢打个赌"),
    (re.compile(r"赌什么|賭什麼"), "赌什么呢"),
    (re.compile(r"你先死一次"), "你假装去世一次"),
    (re.compile(r"怎么个死法|怎麼個死法"), "怎么假装去世呢"),
    (re.compile(r"谁有事|誰有事"), "不管是谁遇到困难"),
    (re.compile(r"虎年来了|虎年來了"), "虎年马上到了"),
    (re.compile(r"这张纸做数|這張紙做數"), "这张字据算数有效"),
    (re.compile(r"资金两周后到账|資金兩週後到賬"), "这笔钱两周后到账"),
    (re.compile(r"当年的玩笑兑现了|當年的玩笑兌現了"), "当年的承诺真的兑现了"),
    (re.compile(r"全城都看看"), "让全城的人都看到"),
    (re.compile(r"祝我们一辈子的兄弟情|祝我們一輩子的兄弟情"), "敬我们一辈子的兄弟情谊！"),
]


# ---------------------------------------------------------------------------
# Automatic Style Selection from Full Video Content (Part 1 Section 2)
# ---------------------------------------------------------------------------
def auto_detect_translation_style(segments: list[Any]) -> str:
    """
    Analyze full conversation vocabulary, punctuation, numbers & emotional density to select
    the best of the 7 Khmer translation styles automatically:
      natural | professional | formal | casual | movie_dubbing | emotional | documentary
    """
    if not segments:
        return "natural"
    joined = " ".join((getattr(s, "original_text", "") or "") for s in segments[:120]).lower()
    if not joined.strip():
        return "natural"

    formal_hits = len(re.findall(r"\b(?:ladies and gentlemen|honorable|ceremony|official|ministry|hereby|distinguished|accordance)\b", joined))
    prof_hits = len(re.findall(r"\b(?:quarter|revenue|strategy|client|meeting|presentation|contract|stakeholder|report|business|company)\b", joined))
    doc_hits = len(re.findall(r"\b(?:century|species|research|scientists|history|million|billion|percent|kilometer|discovered|planet|ancient)\b", joined))
    emo_hits = len(re.findall(r"\b(?:love you|hate you|forgive|sorry|please don't|cry|heart|miss you|promise|forever|goodbye)\b", joined))
    casual_hits = len(re.findall(r"\b(?:bro|dude|guys|subscribe|vlog|awesome|crazy|lol|what's up|no way|chill|gonna|wanna)\b", joined))
    exclam_ratio = joined.count("!") / float(max(1, len(segments)))
    num_hits = len(re.findall(r"\b\d{3,}\b|\b(?:million|billion|percent|%)\b", joined))

    scores = {
        "formal": formal_hits * 3.0,
        "professional": prof_hits * 2.2,
        "documentary": doc_hits * 2.0 + num_hits * 0.6,
        "emotional": emo_hits * 2.5 + (2.0 if exclam_ratio > 0.35 else 0.0),
        "casual": casual_hits * 2.2,
        "movie_dubbing": 2.5 + (1.5 if len(set(getattr(s, "speaker_id", "S1") for s in segments)) >= 2 else 0.0),
        "natural": 2.0,
    }
    best = max(scores.items(), key=lambda kv: kv[1])[0]
    return best


# ---------------------------------------------------------------------------
# 9-Point Translation Quality Assurance & Alternative Generator (Part 1 Sec 5)
# ---------------------------------------------------------------------------
def generate_khmer_alternative(
    natural_kh: str,
    style_key: str = "movie_dubbing",
    speaker_gender: str = "uncertain",
) -> str:
    """
    Produce a helpful, genuinely distinct alternative Khmer phrasing (e.g. concise spoken dubbing
    variant vs slightly warmer/politer conversational phrasing) without changing meaning.
    """
    alt = (natural_kh or "").strip()
    if not alt:
        return ""
    if style_key in ("formal", "professional", "documentary"):
        # Provide a warmer everyday spoken alternative
        for old, new in (
            ("ប្រសិនបើ", "បើ"),
            ("ដោយសារតែ", "ព្រោះ"),
            ("ពីព្រោះ", "ព្រោះ"),
            ("នោះគឺជា", "នោះជា"),
            ("នេះគឺជា", "នេះជា"),
            ("ហេតុអ្វីបានជា", "ម៉េចបាន"),
        ):
            alt = alt.replace(old, new)
    else:
        # Provide a tighter / slightly cleaner alternative phrasing
        for old, new in (
            ("ពិតមែនហើយ", "ពិតមែន"),
            ("នៅក្នុង", "ក្នុង"),
            ("ពួកយើង", "យើង"),
            ("ពួកគេ", "គេ"),
            ("ទាំងអស់គ្នា", "ទាំងអស់"),
            ("អស់រយៈពេល", "អស់"),
            ("ខ្ញុំអត់ដឹងថា", "ខ្ញុំមិនដឹងថា"),
            ("ម៉េចបាន", "ហេតុអ្វី"),
        ):
            if old in alt:
                alt = alt.replace(old, new, 1)
                break
    if alt == natural_kh:
        # Add subtle natural gender-matched polite/conversational particle when appropriate
        if speaker_gender == "female" and not alt.endswith(("ចាស", "ចាស!", "ចាស។", "?")):
            alt = f"{alt.rstrip('។')} ចាស"
        elif speaker_gender == "male" and not alt.endswith(("បាទ", "បាទ!", "បាទ។", "?")):
            alt = f"{alt.rstrip('។')} បាទ"
    return alt.strip()


def run_translation_qa(
    seg: Any,
    target_language: str,
    style_key: str = "movie_dubbing",
    speaker_gender: str = "uncertain",
    numeral_style: str = "khmer",
    glossary: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    9-Point Automatic Translation Quality Assurance:
      1. Meaning preservation (non-empty, not untranslated copy)
      2. Khmer grammar & Unicode hygiene (zero-width chars, leaked raw English titles)
      3. Spoken naturalness for selected style
      4. Pronoun & gender particle consistency (បាទ vs ចាស)
      5. Number & unit localization consistency
      6. Speaking-length suitability for voice-over duration
      7. Character / glossary consistency
      8. Emotion & punctuation alignment
      9. Completeness check
    """
    orig = (getattr(seg, "original_text", "") or "").strip()
    trans = (getattr(seg, "translated_text", "") or "").strip()
    dur = max(0.3, float(getattr(seg, "end", 1.0)) - float(getattr(seg, "start", 0.0)))
    warnings: list[str] = []
    accuracy_warnings: list[str] = []
    khmer_warnings: list[str] = []
    number_warnings: list[str] = []

    if not orig:
        return {"score": 100, "warnings": [], "accuracy_warnings": [], "khmer_warnings": [], "number_warnings": [], "alternative": ""}

    # 1. Meaning / untranslated check
    if not trans:
        accuracy_warnings.append("Missing translation.")
    elif target_language == "km" and trans.lower() == orig.lower() and bool(re.search(r"[A-Za-z]{4,}|[\u4e00-\u9fff]{2,}", orig)):
        accuracy_warnings.append("Untranslated source text remained unchanged.")

    if target_language == "km" and trans:
        # 2. Zero-width / raw English title or leaked Pinyin check
        if re.search(r"[\u200b\u200c\u200d\ufeff]", trans):
            khmer_warnings.append("Contains invisible zero-width characters.")
        if re.search(r"\b(?:Boss|Mr\.|Mrs\.|Mama|Papa)\s+[A-Za-z]+", trans):
            khmer_warnings.append("Contains untranslated English honorific/title.")

        # 3. Literal / unnatural Khmer expression checks
        if style_key in ("natural", "casual", "movie_dubbing", "emotional") and trans.startswith("តើ") and len(trans) <= 45:
            khmer_warnings.append("Formal question prefix 'តើ' sounds textbook in spoken dialogue.")
        if "នេះជាអ្វីដែល" in trans or "ធ្វើដូចម្តេចឱ្យ" in trans or "ឆ្លងនំប៉ាវ" in trans:
            khmer_warnings.append("Overly literal foreign sentence structure detected in Khmer.")
        if ("ម៉ាក់" in trans or "ប៉ា" in trans) and "អ្នក" in trans and len(trans) <= 55:
            khmer_warnings.append("Informal family line addresses Mom/Dad using formal 'អ្នក'.")

        # 4. Gender particle & third-person pronoun consistency check
        if speaker_gender == "female" and re.search(r"(?:^|\s)បាទ(?=[,\s!?.។]|$)", trans):
            khmer_warnings.append("Male polite particle 'បាទ' used for female speaker (should be 'ចាស').")
        elif speaker_gender == "male" and re.search(r"(?:^|\s)ចាស(?=[,\s!?.។]|$)", trans):
            khmer_warnings.append("Female polite particle 'ចាស' used for male speaker (should be 'បាទ').")

        pron_check = check_khmer_pronoun_consistency(
            trans,
            orig_text=orig,
            speaker_gender=speaker_gender,
            pronoun_preference=getattr(seg, "pronoun_preference", "auto") or "auto",
        )
        if pron_check["warning"]:
            accuracy_warnings.append(pron_check["warning"])

        # 5. Semantic meaning-inversion alerts (known MT pivot traps)
        if "ខាំអ្នក" in trans and not any(k in orig.lower() for k in ("bite", "咬")):
            accuracy_warnings.append("Possible literal meaning inversion ('bite you' not in source).")
        if "កូនប្រសា" in trans and ("亲闺女" in orig or "親閨女" in orig or "my own daughter" in orig.lower()):
            accuracy_warnings.append("Family relation mismatch ('own daughter' mistranslated as 'daughter-in-law').")
        if ("一人十亿" in orig or "一人十億" in orig) and "ប្រាំមួយពាន់លាន" in trans:
            number_warnings.append("Number/meaning distortion: '1 billion each' merged into '6 billion'.")

        # 6. Number & unit consistency check
        orig_nums = re.findall(r"\d+(?:[,\.]\d+)?", to_western_digits(orig))
        if orig_nums and not re.search(r"[\d០-៩]|ពាន់|ម៉ឺន|សែន|លាន|មួយ|ពីរ|បី|បួន|ប្រាំ", trans):
            number_warnings.append("Source contains a number that may be missing in the Khmer translation.")
        if numeral_style == "khmer" and re.search(r"(?<![A-Za-z0-9#\-:])\b\d{1,3}(?:,\d{3})+\b", trans):
            number_warnings.append("Unlocalized Western comma-formatted quantity remains in Khmer mode.")

        # 7. Voice-over speaking length check
        if len(trans) > max(68, int(dur * 22.0)):
            khmer_warnings.append(f"Translation ({len(trans)} chars) may run long for {dur:.1f}s dialogue slot.")

        # 8. Glossary consistency
        if glossary:
            for src_term, tgt_term in glossary.items():
                if src_term.strip() and tgt_term.strip() and src_term.lower() in orig.lower() and tgt_term not in trans:
                    accuracy_warnings.append(f"Glossary term '{src_term}' -> '{tgt_term}' not found.")

        # 9. Emotion / punctuation & completeness check (detects silent GTX truncation!)
        if orig.endswith("?") and not (trans.endswith("?") or "ទេ" in trans or "អត់" in trans or "ណា" in trans or "អី" in trans):
            accuracy_warnings.append("Source is a question — verify interrogative meaning in Khmer.")
        cjk_orig_len = len(re.findall(r"[\u4e00-\u9fff]", orig))
        if (cjk_orig_len >= 25 and len(trans) < int(cjk_orig_len * 1.3)) or (len(orig) >= 40 and cjk_orig_len == 0 and len(trans) < max(10, int(len(orig) * 0.30))):
            accuracy_warnings.append("Translation looks truncated or missing clauses compared to source.")

    warnings = accuracy_warnings + number_warnings + khmer_warnings
    score = max(0, min(100, 100 - len(accuracy_warnings) * 18 - len(number_warnings) * 15 - len(khmer_warnings) * 10))
    alt = generate_khmer_alternative(trans, style_key=style_key, speaker_gender=speaker_gender) if (target_language == "km" and trans) else ""
    return {
        "score": score,
        "warnings": warnings,
        "accuracy_warnings": accuracy_warnings,
        "khmer_warnings": khmer_warnings,
        "number_warnings": number_warnings,
        "alternative": alt,
    }


# ---------------------------------------------------------------------------
# Smart Khmer Dubbing Sentence Compression (Section 5 of Master Prompt)
# ---------------------------------------------------------------------------
def estimate_spoken_duration_sec(text: str, lang: str = "km") -> float:
    """
    Pre-TTS spoken duration estimator for Khmer/English/Chinese dubbing compression guidance.
    NOTE: Actual audio fitting ALWAYS measures real generated WAV duration via soundfile/FFprobe;
    this estimate guides whether a full translation should also prepare a concise dubbing version.
    """
    t = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", (text or "")).strip()
    if not t:
        return 0.0
    pauses = len(re.findall(r"[,，;；.!?។?!]", t)) * 0.12
    base = (lang or "km").lower().split("-")[0]
    if base == "km":
        # Natural Cambodian Khmer TTS averages ~12.5-13.5 Unicode chars/sec (each syllable ~3-4 codepoints)
        n_kh = len(re.findall(r"[\u1780-\u17FF]", t))
        n_other = len(re.findall(r"[A-Za-z0-9]", t))
        return round(max(0.45, (n_kh / 12.8) + (n_other / 10.0) + pauses), 2)
    if base == "zh":
        n_cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
        return round(max(0.45, (n_cjk / 4.2) + pauses), 2)
    words = len(re.findall(r"\S+", t))
    return round(max(0.45, (words / 2.6) + pauses), 2)


def _extract_critical_tokens(text: str) -> list[str]:
    """Extract numeric values & Latin proper names/IDs that smart compression MUST NEVER drop."""
    if not text:
        return []
    norm = to_western_digits(text)
    nums = re.findall(r"\d+(?:[,\.]\d+)?", norm)
    # Also preserve Khmer quantity scale keywords if present
    scales = re.findall(r"(?:ពាន់លាន|លាន|សែន|ម៉ឺន|ពាន់|ដុល្លារ|រៀល|ភាគរយ|គីឡូម៉ែត្រ|ម៉ោង|នាទី)", text)
    # Preserve capitalized Latin acronyms / brand / model codes
    codes = re.findall(r"\b[A-Z][A-Za-z0-9\-]{2,}\b", text)
    return list(dict.fromkeys(nums + scales + codes))


def compress_khmer_for_dubbing(
    full_khmer: str,
    orig_text: str = "",
    available_sec: float = 0.0,
    numeral_style: str = "khmer",
    settings: Any = None,
) -> dict[str, Any]:
    """
    Create a natural, concise Khmer dubbing version alongside the full translation:
      - NEVER alters original_text
      - Keeps Full Translation untouched
      - Preserves ALL critical numbers, scales, currencies, names & core emotion
      - Estimates spoken duration before and after compression
      - Flags `needs_manual_review=True` if speech still cannot fit naturally within available_sec
    """
    full_clean = re.sub(r"[\u200b\u200c\u200d\ufeff]+", "", (full_khmer or "")).strip()
    est_full = estimate_spoken_duration_sec(full_clean, "km")
    avail = max(0.0, float(available_sec or 0.0))

    if not full_clean:
        return {
            "full_translation": "",
            "shortened_dubbing_translation": "",
            "est_full_sec": 0.0,
            "est_short_sec": 0.0,
            "available_sec": round(avail, 2),
            "fits_window": True,
            "safe_to_shorten": False,
            "needs_manual_review": False,
            "changed": False,
        }

    critical = _extract_critical_tokens(full_clean)
    cand = full_clean

    # Tier 1: Natural spoken Cambodian contractions (zero meaning loss, cleaner voice-over rhythm)
    tier1_rules = [
        ("ខ្ញុំបានធ្វើការយ៉ាងលំបាក", "ខ្ញុំខំធ្វើការ"),
        ("បានធ្វើការយ៉ាងលំបាក", "ខំធ្វើការ"),
        ("ដោយមិនខ្ជះខ្ជាយពេលណាមួយឡើយ", "ភ្លាមៗ"),
        ("ទោះបីជាយ៉ាងណាក៏ដោយ", "ទោះយ៉ាងណា"),
        ("វាត្រូវចំណាយពេល", "ចំណាយពេល"),
        ("អស់រយៈពេល", "អស់"),
        ("រហូតដល់វាធាត់ពេញខ្លួន", "ដល់ធាត់ល្អ"),
        ("ដល់កម្រិតកំពូលនៃខ្លាញ់", "ដល់ធាត់ល្អ"),
        ("ទ្រព្យសម្បត្តិចំនួន", "ទ្រព្យ"),
        ("នៅក្នុងពេលដែល", "ពេល"),
        ("នៅក្នុងពេលនេះ", "ពេលនេះ"),
        ("កាលពីយប់មិញ", "យប់មិញ"),
        ("កាលពីម្សិលមិញ", "ម្សិលមិញ"),
        ("ដោយសារតែ", "ព្រោះ"),
        ("ពីព្រោះតែ", "ព្រោះ"),
        ("ពីព្រោះ", "ព្រោះ"),
        ("ប្រសិនបើ", "បើ"),
        ("ហេតុអ្វីបានជា", "ម៉េចបាន"),
        ("នោះគឺជា", "នោះជា"),
        ("នេះគឺជា", "នេះជា"),
        ("នៅក្នុង", "ក្នុង"),
        ("សម្រាប់ពួកយើង", "ឱ្យយើង"),
        ("ឱ្យពួកយើង", "ឱ្យយើង"),
        ("ពួកយើងទាំងអស់គ្នា", "យើងទាំងអស់គ្នា"),
        ("ពួកយើង", "យើង"),
        ("ពួកគេ", "គេ"),
        ("បានខិតខំប្រឹងប្រែង", "ខំប្រឹង"),
        ("ខិតខំប្រឹងប្រែង", "ខំប្រឹង"),
        ("បាននិយាយថា", "ថា"),
        ("ភ្លាមៗតែម្ដង", "ភ្លាមៗ"),
        ("យ៉ាងពិតប្រាកដ", "ពិតប្រាកដ"),
        ("ជាច្រើនណាស់", "ច្រើនណាស់"),
        ("គឺជា", "ជា"),
    ]
    for old, new in tier1_rules:
        if old in cand:
            cand = cand.replace(old, new)

    # Tier 2: Only apply tighter dubbing economy if still longer than available window!
    est_t1 = estimate_spoken_duration_sec(cand, "km")
    if avail > 0.3 and est_t1 > avail * 1.05:
        tier2_rules = [
            ("ដោយមើលថែគ្រួសារមួយដែលមាន", "ដាក់"),
            ("រហូតដល់វា", "ដល់"),
            ("ដែលមានឈ្មោះថា", "ឈ្មោះ"),
            ("ដែលមាន", "មាន"),
            ("មិនអាចឱ្យពួកគេ", "មិនឱ្យគេ"),
            ("មិនអាចឱ្យ", "មិនឱ្យ"),
            ("យ៉ាងណាក៏ដោយ", "តែ"),
            ("ទាំងអស់គ្នា", "ទាំងអស់"),
            ("ចាប់ផ្តើមធ្វើ", "ចាប់ផ្តើម"),
            ("កំពុងតែ", "កំពុង"),
            ("នឹងត្រូវ", "ត្រូវ"),
            ("បានទិញ", "ទិញ"),
            ("បានឃើញ", "ឃើញ"),
            ("បានដឹង", "ដឹង"),
            ("តើអ្នក", "អ្នក"),
            ("តើឯង", "ឯង"),
        ]
        for old, new in tier2_rules:
            if old in cand:
                cand = cand.replace(old, new)

    cand = re.sub(r"\s{2,}", " ", cand).strip()
    cand = localize_khmer_numbers_and_units(cand, orig_text=orig_text, numeral_style=numeral_style)

    # Safety Guard: verify ALL critical numbers, scales & proper codes survived intact!
    cand_norm = to_western_digits(cand)
    preserved_all = all((tok in cand or tok in cand_norm) for tok in critical)
    if not preserved_all or len(cand) < max(3, int(len(full_clean) * 0.42)):
        # Never risk losing critical numbers/facts — fall back safely to full translation
        cand = full_clean
        preserved_all = True

    est_short = estimate_spoken_duration_sec(cand, "km")
    fits = (avail <= 0.0) or (est_short <= avail * 1.15)
    needs_review = (avail > 0.3) and (est_short > avail * 1.25)

    return {
        "full_translation": full_clean,
        "shortened_dubbing_translation": cand,
        "est_full_sec": est_full,
        "est_short_sec": est_short,
        "available_sec": round(avail, 2),
        "fits_window": fits,
        "safe_to_shorten": bool(preserved_all and cand != full_clean and est_short < est_full),
        "needs_manual_review": needs_review,
        "changed": cand != full_clean,
    }


# ---------------------------------------------------------------------------
# Gender-Aware Khmer Pronoun & Referent Consistency Engine (V3.1)
# ---------------------------------------------------------------------------
_STRONG_FEMALE_REF_RE = re.compile(
    r"(?:\b(?:she|her|hers|herself|woman|women|girl|girls|lady|mother|mom|mama|sister|wife|daughter|aunt|grandma|grandmother|queen|princess|ms\.?|mrs\.?|miss|female|girlfriend|actress|bride|madam|frau|mutter|schwester|tochter|ehefrau)\b|"
    r"(?:女士|女人|女孩|女生|姑娘|妈妈|媽媽|母亲|母親|姐姐|妹妹|妻子|老婆|女儿|女兒|阿姨|奶奶|外婆|姑姑|皇后|公主|女朋友|小姐|太太|夫人)|"
    r"(?:लड़की|महिला|औरत|माँ|बहन|पत्नी|बेटी))",
    re.IGNORECASE,
)

_EXPLICIT_MALE_REF_RE = re.compile(
    r"(?:\b(?:he|him|his|himself|man|men|boy|boys|gentleman|father|dad|papa|brother|husband|son|uncle|grandpa|grandfather|king|prince|mr\.?|sir|male|boyfriend|actor|groom|boss|mann|vater|bruder|sohn|ehemann)\b|"
    r"(?:他|先生|男人|男孩|男生|小伙|爸爸|父亲|父親|哥哥|弟弟|丈夫|老公|儿子|兒子|叔叔|爷爷|爺爺|外公|国王|國王|王子|男朋友|老板|老闆|大哥|兄弟)|"
    r"(?:लड़का|आदमी|पुरुष|पिता|भाई|पति|बेटा))",
    re.IGNORECASE,
)

_WEAK_CN_SHE_RE = re.compile(r"她")
# Khmer has no spaces between words (e.g. 'នាងបានទៅទីនោះ' = 'she went there'), so never block following Khmer letters!
# Only exclude compound nouns like នាងរាំ (dancer), នាងល្ខោន, នាងនាដ, នាងកញ្ញា, នាងដៃ (ring finger), and coeng subscripts.
_KH_FEMALE_PRON_RE = re.compile(r"(?<!\u17D2)នាងខ្ញុំ|(?<!\u17D2)នាង(?!រាំ|ល្ខោន|នាដ|កញ្ញា|ដៃ)")


def _detect_source_referent_gender(orig_text: str, prev_text: str = "") -> dict[str, bool]:
    """
    Distinguish explicit person being discussed from speaker gender:
      - `strong_female`: source explicitly mentions she/her/woman/girl/mom/sister/etc.
      - `explicit_male`: source explicitly mentions he/him/his/man/boy/dad/brother/他/etc.
      - `bare_cn_she`: Chinese ASR transcribed '她' (homophonous with '他' in spoken Mandarin!)
      - `ctx_female`: immediately preceding line explicitly introduced a female character
    """
    src = orig_text or ""
    strong_female = bool(_STRONG_FEMALE_REF_RE.search(src))
    explicit_male = bool(_EXPLICIT_MALE_REF_RE.search(src))
    bare_cn_she = bool(_WEAK_CN_SHE_RE.search(src)) and not strong_female
    ctx_female = bool(_STRONG_FEMALE_REF_RE.search(prev_text or ""))
    return {
        "strong_female": strong_female,
        "explicit_male": explicit_male,
        "bare_cn_she": bare_cn_she,
        "ctx_female": ctx_female,
    }


def check_khmer_pronoun_consistency(
    khmer_text: str,
    orig_text: str,
    speaker_gender: str = "uncertain",
    pronoun_preference: str = "auto",
    prev_orig_text: str = "",
) -> dict[str, Any]:
    """Check whether Khmer text uses erroneous female pronoun 'នាង' for a male or unknown referent."""
    t = (khmer_text or "").strip()
    if not t or not _KH_FEMALE_PRON_RE.search(t):
        return {"has_mismatch": False, "warning": "", "reason": "ok"}

    refs = _detect_source_referent_gender(orig_text, prev_orig_text)
    pref = (pronoun_preference or "auto").lower()
    eff_g = pref if pref in ("male", "female", "neutral") else (speaker_gender or "uncertain").lower()

    # Never flag if source explicitly talks about a female person ("She went to the market" spoken by a man!)
    if refs["strong_female"] and not refs["explicit_male"]:
        return {"has_mismatch": False, "warning": "", "reason": "explicit_female_referent"}

    # Rule 1: Explicit male referent in source text -> 'នាង' is strictly wrong!
    if refs["explicit_male"] and not refs["strong_female"]:
        return {
            "has_mismatch": True,
            "warning": "Pronoun gender mismatch: female pronoun 'នាង' used for an explicit male referent (should be 'គាត់').",
            "reason": "explicit_male_referent",
        }

    # Rule 2: Male character/speaker (or male pronoun preference) with NO strong female referent (nor female ctx)
    if eff_g == "male" and not refs["strong_female"] and not (refs["bare_cn_she"] and refs["ctx_female"]):
        return {
            "has_mismatch": True,
            "warning": "Pronoun gender mismatch: female pronoun 'នាង' used for male character/speaker (should be 'គាត់').",
            "reason": "male_character_pronoun",
        }

    # Rule 3: Unknown / Neutral gender with NO female cue -> never guess 'នាង', prefer neutral 'គាត់'
    if eff_g in ("uncertain", "unknown", "neutral", "") and not refs["strong_female"] and not refs["bare_cn_she"]:
        return {
            "has_mismatch": True,
            "warning": "Uncertain gender guessed female pronoun 'នាង' without female evidence (use neutral 'គាត់').",
            "reason": "unknown_gender_default_neutral",
        }

    return {"has_mismatch": False, "warning": "", "reason": "ok"}


def enforce_khmer_pronoun_consistency(
    khmer_text: str,
    orig_text: str,
    speaker_gender: str = "uncertain",
    pronoun_preference: str = "auto",
    prev_orig_text: str = "",
    style_key: str = "movie_dubbing",
) -> tuple[str, bool, str]:
    """
    Gender-Aware Khmer Pronoun, Polite Particle & Anti-Calque Repair:
      - Repairs erroneous 'នាង' -> 'គាត់' and 'នាងខ្ញុំ' -> 'ខ្ញុំ' when referent is male or unknown
      - Strictly preserves 'នាង' when source explicitly discusses a female person (even if speaker is male!)
      - Repairs polite particles 'បាទ' (male) vs 'ចាស' (female)
      - Cleans unnatural Chinese-copied Khmer calques without removing meaning
    Returns (fixed_text, changed, reason).
    """
    t = (khmer_text or "").strip()
    if not t:
        return t, False, "empty"

    orig_t = t
    reason = "ok"
    pref = (pronoun_preference or "auto").lower()
    eff_g = pref if pref in ("male", "female", "neutral") else (speaker_gender or "uncertain").lower()

    chk = check_khmer_pronoun_consistency(
        t,
        orig_text=orig_text,
        speaker_gender=speaker_gender,
        pronoun_preference=pronoun_preference,
        prev_orig_text=prev_orig_text,
    )
    if chk["has_mismatch"]:
        # Replace female first-person 'នាងខ្ញុំ' -> 'ខ្ញុំ' and third-person 'នាង' -> 'គាត់'
        t = re.sub(r"(?<!\u17D2)នាងខ្ញុំ", "ខ្ញុំ", t)
        t = re.sub(r"(?<!\u17D2)នាង(?!រាំ|ល្ខោន|នាដ|កញ្ញា|ដៃ)", "គាត់", t)
        reason = chk["reason"]

    # Respect speaker polite particles: male -> បាទ, female -> ចាស
    if eff_g == "female":
        t = re.sub(r"(?:^|\s)បាទ(?=[,\s!?.។]|$)", lambda m: m.group(0).replace("បាទ", "ចាស"), t)
    elif eff_g == "male":
        t = re.sub(r"(?:^|\s)ចាស(?=[,\s!?.។]|$)", lambda m: m.group(0).replace("ចាស", "បាទ"), t)

    # Subtitle-friendly & natural anti-Chinese-calque cleanup (removes stiff double-pivot artifacts)
    if style_key in ("natural", "casual", "movie_dubbing", "emotional", "subtitle_friendly"):
        calques = (
            ("នៅពេលដែលគាត់បាន", "ពេលគាត់"),
            ("នៅពេលដែលនាងបាន", "ពេលនាង"),
            ("នៅពេលដែលខ្ញុំបាន", "ពេលខ្ញុំ"),
            ("វាគឺជាការពិតណាស់ដែល", "ពិតមែនហើយ"),
            ("ធ្វើឱ្យខ្ញុំមានអារម្មណ៍ថា", "ខ្ញុំមានអារម្មណ៍ថា"),
            ("គឺជាមនុស្សម្នាក់ដែល", "ជាមនុស្សដែល"),
            ("ដោយសារតែហេតុផលនេះ", "ព្រោះតែរឿងនេះ"),
        )
        for old, new in calques:
            if old in t:
                t = t.replace(old, new)

    t = re.sub(r"\s{2,}", " ", t).strip()
    return t, (t != orig_t), reason
