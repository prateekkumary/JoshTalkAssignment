"""Text normalization and cleanup utilities for Hindi ASR."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

try:
    from wordfreq import zipf_frequency
except Exception:  # pragma: no cover - optional at import time
    zipf_frequency = None


ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff]")
WHITESPACE_RE = re.compile(r"\s+")
PUNCT_RE = re.compile(r"[^\w\u0900-\u097f\s]")
TOKEN_RE = re.compile(r"[A-Za-z0-9\u0900-\u097f]+(?:-[A-Za-z0-9\u0900-\u097f]+)*")
LATIN_RE = re.compile(r"[A-Za-z]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")


def normalize_hindi_text(
    text: str | None,
    *,
    keep_punctuation: bool = False,
    lowercase_latin: bool = True,
) -> str:
    """Apply stable normalization before WER or lexical rules."""

    text = unicodedata.normalize("NFKC", text or "")
    text = ZERO_WIDTH_RE.sub("", text)
    text = text.replace("ऽ", "'")
    text = text.replace("–", "-").replace("—", "-")
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    text = WHITESPACE_RE.sub(" ", text).strip()
    if lowercase_latin:
        text = "".join(ch.lower() if "A" <= ch <= "Z" else ch for ch in text)
    if not keep_punctuation:
        text = PUNCT_RE.sub(" ", text)
        text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def tokenize_hindi_text(text: str | None) -> list[str]:
    """Tokenize normalized Hindi and mixed-script text."""

    return TOKEN_RE.findall(normalize_hindi_text(text, keep_punctuation=False))


def iter_words(texts: Iterable[str]) -> Iterable[str]:
    for text in texts:
        for token in tokenize_hindi_text(text):
            yield token


HINDI_CARDINALS = {
    "शून्य": 0,
    "जीरो": 0,
    "एक": 1,
    "दो": 2,
    "तीन": 3,
    "चार": 4,
    "पांच": 5,
    "पाँच": 5,
    "छह": 6,
    "छः": 6,
    "छे": 6,
    "सात": 7,
    "आठ": 8,
    "नौ": 9,
    "दस": 10,
    "ग्यारह": 11,
    "बारह": 12,
    "तेरह": 13,
    "चौदह": 14,
    "पंद्रह": 15,
    "पन्द्रह": 15,
    "सोलह": 16,
    "सत्रह": 17,
    "अठारह": 18,
    "उन्नीस": 19,
    "बीस": 20,
    "इक्कीस": 21,
    "बाईस": 22,
    "तेईस": 23,
    "चौबीस": 24,
    "पच्चीस": 25,
    "छब्बीस": 26,
    "सत्ताईस": 27,
    "अट्ठाईस": 28,
    "उनतीस": 29,
    "तीस": 30,
    "इकतीस": 31,
    "बत्तीस": 32,
    "तैंतीस": 33,
    "चौंतीस": 34,
    "चौतीस": 34,
    "पैंतीस": 35,
    "छत्तीस": 36,
    "सैंतीस": 37,
    "अड़तीस": 38,
    "अडतीस": 38,
    "उनतालीस": 39,
    "चालीस": 40,
    "इकतालीस": 41,
    "बयालीस": 42,
    "तैंतालीस": 43,
    "चवालीस": 44,
    "पैंतालीस": 45,
    "छियालीस": 46,
    "सैंतालीस": 47,
    "अड़तालीस": 48,
    "अडतालीस": 48,
    "उनचास": 49,
    "पचास": 50,
    "इक्यावन": 51,
    "बावन": 52,
    "तिरपन": 53,
    "चौवन": 54,
    "पचपन": 55,
    "छप्पन": 56,
    "सत्तावन": 57,
    "अट्ठावन": 58,
    "उनसठ": 59,
    "साठ": 60,
    "इकसठ": 61,
    "बासठ": 62,
    "तिरसठ": 63,
    "चौंसठ": 64,
    "चौसठ": 64,
    "पैंसठ": 65,
    "छियासठ": 66,
    "सड़सठ": 67,
    "सडसठ": 67,
    "अड़सठ": 68,
    "अडसठ": 68,
    "उनहत्तर": 69,
    "सत्तर": 70,
    "इकहत्तर": 71,
    "बहत्तर": 72,
    "तिहत्तर": 73,
    "चौहत्तर": 74,
    "पचहत्तर": 75,
    "छिहत्तर": 76,
    "सतहत्तर": 77,
    "अठहत्तर": 78,
    "उन्नासी": 79,
    "अस्सी": 80,
    "इक्यासी": 81,
    "बयासी": 82,
    "तिरासी": 83,
    "चौरासी": 84,
    "पचासी": 85,
    "छियासी": 86,
    "सत्तासी": 87,
    "अट्ठासी": 88,
    "नवासी": 89,
    "नब्बे": 90,
    "इक्यानवे": 91,
    "बानवे": 92,
    "तिरानवे": 93,
    "चौरानवे": 94,
    "पचानवे": 95,
    "छियानवे": 96,
    "सत्तानवे": 97,
    "अट्ठानवे": 98,
    "निन्यानवे": 99,
}

HINDI_MULTIPLIERS = {
    "सौ": 100,
    "हजार": 1000,
    "हज़ार": 1000,
    "लाख": 100000,
    "करोड़": 10000000,
    "करोड़": 10000000,
}

NUMBER_WORDS = set(HINDI_CARDINALS) | set(HINDI_MULTIPLIERS) | {"और"}
NUMBER_IDIOMS = {
    ("दो-चार",),
    ("दो", "चार"),
    ("एक", "दो"),
    ("नौ", "दो", "ग्यारह"),
    ("सौ", "बात", "की", "एक", "बात"),
}
QUANTITY_HINTS = {
    "साल",
    "वर्ष",
    "महीने",
    "महीना",
    "दिन",
    "घंटे",
    "घंटा",
    "मिनट",
    "सेकंड",
    "बजे",
    "रुपए",
    "रुपये",
    "रुपया",
    "किलो",
    "किलोमीटर",
    "किमी",
    "प्रतिशत",
    "बार",
}


def _is_number_token(token: str) -> bool:
    parts = token.split("-")
    return all(part in NUMBER_WORDS for part in parts)


def _parse_number_tokens(tokens: list[str]) -> int | None:
    if not tokens:
        return None

    total = 0
    current = 0
    seen = False

    for token in tokens:
        if token == "और":
            continue
        if token in HINDI_CARDINALS:
            current += HINDI_CARDINALS[token]
            seen = True
            continue
        multiplier = HINDI_MULTIPLIERS.get(token)
        if multiplier is None:
            return None
        seen = True
        if multiplier == 100:
            current = max(1, current) * multiplier
        else:
            total += max(1, current) * multiplier
            current = 0

    if not seen:
        return None
    return total + current


def _looks_like_range_or_sequence(span: list[str]) -> bool:
    normalized = [token for token in span if token != "और"]
    if len(normalized) <= 1:
        return False

    if not any(token in HINDI_MULTIPLIERS for token in normalized):
        return True

    first_multiplier_index = next(
        (index for index, token in enumerate(normalized) if token in HINDI_MULTIPLIERS),
        None,
    )
    if first_multiplier_index is None:
        return False

    leading_cardinals = [token for token in normalized[:first_multiplier_index] if token in HINDI_CARDINALS]
    return len(leading_cardinals) > 1


def _should_skip_number_span(span: list[str], prev_token: str | None, next_token: str | None) -> bool:
    lowered = tuple(span)
    if lowered in NUMBER_IDIOMS:
        return True
    if any("-" in token for token in span):
        return True
    if _looks_like_range_or_sequence(span):
        return True
    if span == ["एक"] and next_token not in QUANTITY_HINTS and prev_token not in QUANTITY_HINTS:
        return True
    return False


@dataclass(frozen=True)
class NumberNormalization:
    original: str
    normalized: str
    replacements: tuple[tuple[str, str], ...]


def normalize_hindi_numbers(text: str) -> NumberNormalization:
    """
    Convert spoken Hindi number words into digits conservatively.

    The function is intentionally conservative around idioms and the token
    `एक`, which is often used as an article rather than a numeral.
    """

    words = text.split()
    output: list[str] = []
    replacements: list[tuple[str, str]] = []
    index = 0

    while index < len(words):
        token = normalize_hindi_text(words[index], keep_punctuation=False)
        # Keep conjunctions outside number spans so phrases like "और एक" do
        # not get collapsed into spurious digits.
        if token == "और" or not _is_number_token(token):
            output.append(words[index])
            index += 1
            continue

        j = index
        normalized_span: list[str] = []
        original_span: list[str] = []
        while j < len(words):
            candidate = normalize_hindi_text(words[j], keep_punctuation=False)
            if not _is_number_token(candidate):
                break
            normalized_span.extend(candidate.split("-"))
            original_span.append(words[j])
            j += 1

        prev_token = normalize_hindi_text(words[index - 1], keep_punctuation=False) if index > 0 else None
        next_token = normalize_hindi_text(words[j], keep_punctuation=False) if j < len(words) else None

        if _should_skip_number_span(normalized_span, prev_token, next_token):
            output.extend(original_span)
            index = j
            continue

        value = _parse_number_tokens(normalized_span)
        if value is None:
            output.extend(original_span)
            index = j
            continue

        replacement = str(value)
        replacements.append((" ".join(original_span), replacement))
        output.append(replacement)
        index = j

    return NumberNormalization(
        original=text,
        normalized=" ".join(output),
        replacements=tuple(replacements),
    )


COMMON_ENGLISH_LOANWORDS = {
    "इंटरव्यू",
    "जॉब",
    "कंप्यूटर",
    "कम्प्यूटर",
    "मोबाइल",
    "फोन",
    "वीडियो",
    "ऑनलाइन",
    "ऑफलाइन",
    "फीडबैक",
    "फीड बैक",
    "फोटोज",
    "फोटो",
    "सेल्फी",
    "प्रॉब्लम",
    "प्राब्लम",
    "टेस्ट",
    "स्कूल",
    "कॉलेज",
    "फ्रेंड",
    "फ्रेंड्स",
    "टॉपिक",
    "क्लास",
    "क्लासेज",
    "ट्रेनर",
    "टीचर",
    "सोशल",
    "मीडिया",
    "वर्क",
    "वर्किंग",
    "फर्स्ट",
    "लास्ट",
    "चेंज",
    "फाइनल",
    "फील",
    "प्लान",
    "रिज्यूम",
    "डाटा",
    "डेटा",
    "कंटेंट",
    "ब्लॉक",
    "डाइट",
    "मोमेंट",
    "रनिंग",
    "मार्केटिंग",
    "मेंटल",
    "प्रोफेशनल",
    "प्रेजेंट",
    "क्राफ्ट",
    "ऐप",
    "ऐप्स",
    "इंस्टा",
    "फीड",
    "हार्ट",
    "प्योर",
    "फूड",
    "फिटनेस",
    "फुटबॉल",
    "इंग्लिश",
    "डिस्टेंस",
    "डिप्रेशन",
    "रिकॉर्डिंग",
    "कैंपस",
    "टूरिस्ट",
    "स्क्रिप्ट",
    "सिंपल",
    "फीडबैक",
    "फ्रूट",
    "ड्यूटी",
    "वॉटर",
    "बाइक",
    "पार्टी",
    "कॉल",
    "कॉलिंग",
    "रिस्क",
    "क्लब",
}

ASR_ENGLISH_LOANWORD_VARIANTS = {
    "तोपिक",
    "ठापिक",
    "दोपिक",
    "कोल",
    "फर्ष्ट",
    "नेक्स्ट",
    "नेक्स",
}

COMPOUND_LOANWORD_FIXES = {
    ("फीड", "बैक"): "फीडबैक",
    ("रक्षा", "बंधन"): "रक्षाबंधन",
    ("खेती", "बाड़ी"): "खेतीबाड़ी",
    ("जय", "सिया", "राम"): "जय सियाराम",
    ("प्योर", "हार्ट"): "प्योर हार्ट",
}


def is_probable_english_word(token: str) -> bool:
    token = normalize_hindi_text(token, keep_punctuation=False)
    if not token:
        return False
    if LATIN_RE.search(token):
        if zipf_frequency is None:
            return True
        return zipf_frequency(token.lower(), "en") >= 2.0 or len(token) <= 2
    return token in COMMON_ENGLISH_LOANWORDS or token in ASR_ENGLISH_LOANWORD_VARIANTS


def tag_english_words(text: str) -> str:
    tagged: list[str] = []
    for token in text.split():
        core = normalize_hindi_text(token, keep_punctuation=False)
        if is_probable_english_word(core):
            tagged.append(f"[EN]{token}[/EN]")
        else:
            tagged.append(token)
    return " ".join(tagged)


def merge_compound_loanwords(text: str) -> str:
    words = text.split()
    output: list[str] = []
    index = 0

    while index < len(words):
        matched = False
        for phrase, replacement in sorted(COMPOUND_LOANWORD_FIXES.items(), key=lambda item: len(item[0]), reverse=True):
            width = len(phrase)
            candidate = tuple(normalize_hindi_text(word, keep_punctuation=False) for word in words[index : index + width])
            if candidate == phrase:
                output.append(replacement)
                index += width
                matched = True
                break
        if not matched:
            output.append(words[index])
            index += 1

    return " ".join(output)


def has_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.search(text or ""))
