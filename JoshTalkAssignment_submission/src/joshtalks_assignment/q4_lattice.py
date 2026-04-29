"""Lattice-based ASR evaluation for Question 4."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from math import inf
from typing import Iterable

from jiwer import wer

from .text import normalize_hindi_text, tokenize_hindi_text


@dataclass(frozen=True)
class LatticeBin:
    alternatives: tuple[tuple[str, ...], ...]
    optional: bool = False


@dataclass(frozen=True)
class ModelScore:
    model: str
    standard_wer: float
    lattice_wer: float


def normalize_for_alignment(text: str) -> list[str]:
    return tokenize_hindi_text(normalize_hindi_text(text, keep_punctuation=False))


def token_edit_distance(reference: tuple[str, ...], hypothesis: tuple[str, ...]) -> int:
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[-1][-1]


def build_model_specific_lattice(reference: str, peer_hypotheses: Iterable[str], support_threshold: int = 2) -> list[LatticeBin]:
    """
    Build a conservative lattice.

    The lattice starts from the human reference. Alternatives are added only
    when other models agree on them, which allows the metric to trust model
    consensus when the reference is likely wrong while avoiding circularity for
    the model currently being scored.
    """

    ref_tokens = normalize_for_alignment(reference)
    substitution_votes: dict[int, Counter[tuple[str, ...]]] = defaultdict(Counter)
    insertion_votes: dict[int, Counter[tuple[str, ...]]] = defaultdict(Counter)
    deletion_votes: Counter[int] = Counter()

    for hypothesis in peer_hypotheses:
        hyp_tokens = normalize_for_alignment(hypothesis)
        matcher = SequenceMatcher(a=ref_tokens, b=hyp_tokens, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue
            if tag == "insert":
                phrase = tuple(hyp_tokens[j1:j2])
                if phrase:
                    insertion_votes[i1][phrase] += 1
                continue
            if tag == "delete":
                for idx in range(i1, i2):
                    deletion_votes[idx] += 1
                continue
            phrase = tuple(hyp_tokens[j1:j2])
            if i1 < i2 and phrase:
                substitution_votes[i1][phrase] += 1
                for idx in range(i1 + 1, i2):
                    deletion_votes[idx] += 1

    bins: list[LatticeBin] = []
    for idx, token in enumerate(ref_tokens):
        gap_candidates = insertion_votes.get(idx)
        if gap_candidates:
            supported_insertions = tuple(
                phrase for phrase, count in sorted(gap_candidates.items()) if count >= support_threshold
            )
            if supported_insertions:
                bins.append(LatticeBin(alternatives=supported_insertions, optional=True))

        alternatives = {(token,)}
        for phrase, count in substitution_votes.get(idx, {}).items():
            if count >= support_threshold:
                alternatives.add(phrase)

        bins.append(
            LatticeBin(
                alternatives=tuple(sorted(alternatives)),
                optional=deletion_votes[idx] >= support_threshold,
            )
        )

    tail_insertions = insertion_votes.get(len(ref_tokens))
    if tail_insertions:
        supported_insertions = tuple(phrase for phrase, count in sorted(tail_insertions.items()) if count >= support_threshold)
        if supported_insertions:
            bins.append(LatticeBin(alternatives=supported_insertions, optional=True))

    return bins


def lattice_edit_distance(hypothesis_tokens: list[str], bins: list[LatticeBin]) -> int:
    max_hyp = len(hypothesis_tokens)
    max_bins = len(bins)
    dp = [[inf] * (max_bins + 1) for _ in range(max_hyp + 1)]
    dp[0][0] = 0

    for i in range(max_hyp + 1):
        for j in range(max_bins + 1):
            current = dp[i][j]
            if current == inf:
                continue

            if i < max_hyp:
                dp[i + 1][j] = min(dp[i + 1][j], current + 1)

            if j == max_bins:
                continue

            bin_ = bins[j]
            skip_cost = 0 if bin_.optional else 1
            dp[i][j + 1] = min(dp[i][j + 1], current + skip_cost)

            for alternative in bin_.alternatives:
                alt_len = len(alternative)
                min_width = max(0, alt_len - 1)
                max_width = min(max_hyp - i, alt_len + 1)
                if max_width < min_width:
                    max_width = min(max_hyp - i, alt_len)
                    min_width = max_width
                for width in range(min_width, max_width + 1):
                    span = tuple(hypothesis_tokens[i : i + width])
                    cost = token_edit_distance(alternative, span)
                    dp[i + width][j + 1] = min(dp[i + width][j + 1], current + cost)

    return int(dp[max_hyp][max_bins])


def score_against_lattice(hypothesis: str, reference: str, peer_hypotheses: Iterable[str]) -> float:
    hypothesis_tokens = normalize_for_alignment(hypothesis)
    reference_tokens = normalize_for_alignment(reference)
    bins = build_model_specific_lattice(reference, peer_hypotheses)
    edits = lattice_edit_distance(hypothesis_tokens, bins)
    return edits / max(1, len(reference_tokens))


def evaluate_models(rows: list[dict[str, str]], model_columns: list[str]) -> list[ModelScore]:
    scores: list[ModelScore] = []

    for model in model_columns:
        references = [normalize_hindi_text(row["Human"], keep_punctuation=False) for row in rows]
        predictions = [normalize_hindi_text(row[model], keep_punctuation=False) for row in rows]
        standard = wer(references, predictions)

        lattice_scores = []
        for row in rows:
            peers = [row[column] for column in model_columns if column != model]
            normalized_reference = normalize_hindi_text(row["Human"], keep_punctuation=False)
            normalized_prediction = normalize_hindi_text(row[model], keep_punctuation=False)
            standard_row = wer(normalized_reference, normalized_prediction)
            lattice_row = score_against_lattice(row[model], row["Human"], peers)
            lattice_scores.append(min(standard_row, lattice_row))
        relaxed = sum(lattice_scores) / len(lattice_scores)
        scores.append(
            ModelScore(
                model=model,
                standard_wer=standard,
                lattice_wer=min(standard, relaxed),
            )
        )

    return scores


def scores_to_dicts(scores: list[ModelScore]) -> list[dict[str, object]]:
    return [asdict(score) for score in scores]
