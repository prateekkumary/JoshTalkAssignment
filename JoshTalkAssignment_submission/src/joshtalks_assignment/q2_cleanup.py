"""Cleanup pipeline for raw Hindi ASR output."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from jiwer import wer

from .text import NumberNormalization, normalize_hindi_numbers, normalize_hindi_text, tag_english_words


@dataclass(frozen=True)
class CleanupRecord:
    reference: str
    reference_number_normalized: str
    raw_prediction: str
    number_normalized: str
    english_tagged: str
    raw_wer: float
    number_norm_wer: float
    improved_by_number_norm: bool
    worsened_by_number_norm: bool
    replacements: tuple[tuple[str, str], ...]


def cleanup_prediction(text: str) -> tuple[NumberNormalization, str]:
    number_result = normalize_hindi_numbers(text)
    tagged = tag_english_words(number_result.normalized)
    return number_result, tagged


def build_cleanup_records(pairs: Iterable[tuple[str, str]]) -> list[CleanupRecord]:
    records: list[CleanupRecord] = []
    for reference, prediction in pairs:
        normalized_reference = normalize_hindi_text(reference, keep_punctuation=False)
        reference_number_normalized = normalize_hindi_numbers(normalized_reference).normalized
        normalized_prediction = normalize_hindi_text(prediction, keep_punctuation=False)
        number_result, tagged = cleanup_prediction(normalized_prediction)
        raw_score = wer(normalized_reference, normalized_prediction)
        normalized_score = wer(reference_number_normalized, number_result.normalized)
        records.append(
            CleanupRecord(
                reference=normalized_reference,
                reference_number_normalized=reference_number_normalized,
                raw_prediction=normalized_prediction,
                number_normalized=number_result.normalized,
                english_tagged=tagged,
                raw_wer=raw_score,
                number_norm_wer=normalized_score,
                improved_by_number_norm=normalized_score < raw_score,
                worsened_by_number_norm=normalized_score > raw_score,
                replacements=number_result.replacements,
            )
        )
    return records


def summarize_number_normalization(records: list[CleanupRecord]) -> dict[str, float | int]:
    changed = [record for record in records if record.replacements]
    improved = [record for record in changed if record.improved_by_number_norm]
    worsened = [record for record in changed if record.worsened_by_number_norm]
    unchanged = len(changed) - len(improved) - len(worsened)

    return {
        "utterances_total": len(records),
        "utterances_with_replacements": len(changed),
        "improved": len(improved),
        "worsened": len(worsened),
        "unchanged_after_change": unchanged,
        "raw_wer": wer(
            [record.reference for record in records],
            [record.raw_prediction for record in records],
        ),
        "number_norm_wer": wer(
            [record.reference_number_normalized for record in records],
            [record.number_normalized for record in records],
        ),
    }


def records_to_dicts(records: list[CleanupRecord]) -> list[dict[str, object]]:
    return [asdict(record) for record in records]


def select_examples(
    records: list[CleanupRecord],
    *,
    improved_only: bool | None = None,
    min_replacements: int = 1,
    limit: int = 5,
) -> list[CleanupRecord]:
    selected: list[CleanupRecord] = []
    for record in records:
        if len(record.replacements) < min_replacements:
            continue
        if improved_only is True and not record.improved_by_number_norm:
            continue
        if improved_only is False and not record.worsened_by_number_norm:
            continue
        selected.append(record)
        if len(selected) >= limit:
            break
    return selected
