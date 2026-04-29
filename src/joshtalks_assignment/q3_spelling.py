"""Heuristic spelling classifier for Hindi conversational transcripts."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from statistics import median
from typing import Iterable

from rapidfuzz import fuzz, process

from .text import COMMON_ENGLISH_LOANWORDS, LATIN_RE, has_devanagari, normalize_hindi_text, tokenize_hindi_text

try:
    from wordfreq import zipf_frequency
except Exception:  # pragma: no cover - package is optional at import time
    zipf_frequency = None


VALID_WORD_RE = r"^[A-Za-z0-9\u0900-\u097f]+$"


def _char_ngrams(word: str, n: int = 3) -> list[str]:
    padded = f"^{word}$"
    return [padded[i : i + n] for i in range(max(1, len(padded) - n + 1))]


@dataclass(frozen=True)
class WordDecision:
    word: str
    normalized: str
    label: str
    confidence: str
    reason: str
    suggested_correction: str | None
    zipf_hi: float
    in_trusted_lexicon: bool
    trusted_frequency: int
    ngram_score: float


class HindiSpellingClassifier:
    def __init__(self, trusted_counts: Counter[str]):
        self.trusted_counts = trusted_counts
        self.trusted_words = set(trusted_counts)
        self.prefix_index: dict[str, list[str]] = defaultdict(list)
        self.ngram_counts: Counter[str] = Counter()
        self.total_ngrams = 0

        for word, freq in trusted_counts.items():
            prefix = word[:2] if len(word) >= 2 else word
            self.prefix_index[prefix].append(word)
            grams = _char_ngrams(word)
            for gram in grams:
                self.ngram_counts[gram] += freq
                self.total_ngrams += freq

        trusted_scores = sorted(self._raw_ngram_score(word) for word in self.trusted_words if word)
        midpoint = len(trusted_scores) // 2
        self.ngram_median = trusted_scores[midpoint] if trusted_scores else -20.0
        self.ngram_low = trusted_scores[max(0, int(len(trusted_scores) * 0.15) - 1)] if trusted_scores else -30.0

    def _raw_ngram_score(self, word: str) -> float:
        grams = _char_ngrams(word)
        if not grams or self.total_ngrams == 0:
            return -30.0
        score = 0.0
        denom = self.total_ngrams + len(self.ngram_counts)
        for gram in grams:
            score += math.log((self.ngram_counts[gram] + 1) / denom)
        return score / len(grams)

    def _lookup_zipf(self, word: str) -> float:
        if zipf_frequency is None:
            return 0.0
        try:
            return float(zipf_frequency(word, "hi"))
        except Exception:
            return 0.0

    def _best_correction(self, word: str) -> tuple[str | None, float]:
        if not word:
            return None, 0.0
        prefix = word[:2] if len(word) >= 2 else word
        candidates = self.prefix_index.get(prefix)
        if not candidates and word:
            candidates = self.prefix_index.get(word[:1], [])
        if not candidates:
            return None, 0.0
        match = process.extractOne(
            word,
            candidates,
            scorer=fuzz.ratio,
            score_cutoff=72,
        )
        if not match:
            return None, 0.0
        candidate, score, _ = match
        return candidate, float(score)

    def classify(self, word: str) -> WordDecision:
        normalized = normalize_hindi_text(word, keep_punctuation=False)
        trusted_freq = self.trusted_counts.get(normalized, 0)
        in_trusted = normalized in self.trusted_words
        zipf_hi = self._lookup_zipf(normalized)
        ngram_score = self._raw_ngram_score(normalized)

        if not normalized:
            return WordDecision(
                word=word,
                normalized=normalized,
                label="incorrect spelling",
                confidence="high",
                reason="The token becomes empty after normalization, so it is a formatting artifact rather than a valid word.",
                suggested_correction=None,
                zipf_hi=zipf_hi,
                in_trusted_lexicon=in_trusted,
                trusted_frequency=trusted_freq,
                ngram_score=ngram_score,
            )

        if LATIN_RE.search(normalized):
            return WordDecision(
                word=word,
                normalized=normalized,
                label="incorrect spelling",
                confidence="high",
                reason="The token uses Roman script, but the guideline says spoken English should still be transcribed in Devanagari.",
                suggested_correction=None,
                zipf_hi=zipf_hi,
                in_trusted_lexicon=in_trusted,
                trusted_frequency=trusted_freq,
                ngram_score=ngram_score,
            )

        if normalized in COMMON_ENGLISH_LOANWORDS:
            return WordDecision(
                word=word,
                normalized=normalized,
                label="correct spelling",
                confidence="high",
                reason="This is a common English loanword already written in Devanagari, which matches the transcription guideline.",
                suggested_correction=None,
                zipf_hi=zipf_hi,
                in_trusted_lexicon=in_trusted,
                trusted_frequency=trusted_freq,
                ngram_score=ngram_score,
            )

        if in_trusted and trusted_freq >= 2:
            return WordDecision(
                word=word,
                normalized=normalized,
                label="correct spelling",
                confidence="high",
                reason="The word appears repeatedly in trusted Hindi transcripts, so it has direct corpus support.",
                suggested_correction=None,
                zipf_hi=zipf_hi,
                in_trusted_lexicon=in_trusted,
                trusted_frequency=trusted_freq,
                ngram_score=ngram_score,
            )

        if zipf_hi >= 3.4 and has_devanagari(normalized):
            return WordDecision(
                word=word,
                normalized=normalized,
                label="correct spelling",
                confidence="high",
                reason="The word has strong external Hindi frequency support, so it is likely a valid lexical form.",
                suggested_correction=None,
                zipf_hi=zipf_hi,
                in_trusted_lexicon=in_trusted,
                trusted_frequency=trusted_freq,
                ngram_score=ngram_score,
            )

        suggestion, similarity = self._best_correction(normalized)
        if suggestion and suggestion != normalized:
            suggestion_freq = self.trusted_counts.get(suggestion, 1)
            if similarity >= 90 and suggestion_freq >= max(3, trusted_freq * 2):
                return WordDecision(
                    word=word,
                    normalized=normalized,
                    label="incorrect spelling",
                    confidence="high" if similarity >= 95 else "medium",
                    reason=f"The word is very close to the more common form `{suggestion}`, which makes a transcription typo more likely than a rare valid form.",
                    suggested_correction=suggestion,
                    zipf_hi=zipf_hi,
                    in_trusted_lexicon=in_trusted,
                    trusted_frequency=trusted_freq,
                    ngram_score=ngram_score,
                )

        if ngram_score >= self.ngram_median:
            return WordDecision(
                word=word,
                normalized=normalized,
                label="correct spelling",
                confidence="medium",
                reason="The character pattern looks normal for Hindi words, but corpus evidence is weaker than the high-confidence bucket.",
                suggested_correction=None,
                zipf_hi=zipf_hi,
                in_trusted_lexicon=in_trusted,
                trusted_frequency=trusted_freq,
                ngram_score=ngram_score,
            )

        if suggestion and similarity >= 80:
            return WordDecision(
                word=word,
                normalized=normalized,
                label="incorrect spelling",
                confidence="low",
                reason=f"The form looks suspicious and the nearest trusted candidate is `{suggestion}`, but evidence is not strong enough for high confidence.",
                suggested_correction=suggestion,
                zipf_hi=zipf_hi,
                in_trusted_lexicon=in_trusted,
                trusted_frequency=trusted_freq,
                ngram_score=ngram_score,
            )

        label = "correct spelling" if ngram_score >= self.ngram_low else "incorrect spelling"
        reason = (
            "The form follows plausible Hindi orthography, but it is rare and weakly supported."
            if label == "correct spelling"
            else "The form is rare and its character pattern is unusual, so it is likely a spelling error."
        )
        return WordDecision(
            word=word,
            normalized=normalized,
            label=label,
            confidence="low",
            reason=reason,
            suggested_correction=suggestion,
            zipf_hi=zipf_hi,
            in_trusted_lexicon=in_trusted,
            trusted_frequency=trusted_freq,
            ngram_score=ngram_score,
        )


def build_trusted_counts(texts: Iterable[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for text in texts:
        for token in tokenize_hindi_text(text):
            counts[token] += 1
    return counts


def classify_words(words: Iterable[str], classifier: HindiSpellingClassifier) -> list[WordDecision]:
    return [classifier.classify(word) for word in words]


def summarize_decisions(decisions: list[WordDecision]) -> dict[str, int]:
    return {
        "correct": sum(decision.label == "correct spelling" for decision in decisions),
        "incorrect": sum(decision.label == "incorrect spelling" for decision in decisions),
        "high_confidence": sum(decision.confidence == "high" for decision in decisions),
        "medium_confidence": sum(decision.confidence == "medium" for decision in decisions),
        "low_confidence": sum(decision.confidence == "low" for decision in decisions),
    }


def sample_low_confidence(decisions: list[WordDecision], size: int = 50, seed: int = 42) -> list[WordDecision]:
    low_conf = [decision for decision in decisions if decision.confidence == "low"]
    rng = random.Random(seed)
    if len(low_conf) <= size:
        return low_conf
    return rng.sample(low_conf, size)


def decisions_to_dicts(decisions: list[WordDecision]) -> list[dict[str, object]]:
    return [asdict(decision) for decision in decisions]
