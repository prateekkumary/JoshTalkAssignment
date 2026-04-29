#!/usr/bin/env python3
"""Run Question 3 spelling classification."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from datasets import load_dataset
from openpyxl import Workbook, load_workbook

from joshtalks_assignment.q3_spelling import (
    HindiSpellingClassifier,
    build_trusted_counts,
    classify_words,
    decisions_to_dicts,
    sample_low_confidence,
    summarize_decisions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--words-xlsx", default="data/raw/q3_words.xlsx")
    parser.add_argument("--segments-csv", default="data/processed/q1_q2_segments.csv")
    parser.add_argument("--q4-xlsx", default="data/raw/q4_lattice.xlsx")
    parser.add_argument("--output-csv", default="reports/q3_word_diagnostics.csv")
    parser.add_argument("--output-xlsx", default="reports/q3_word_labels.xlsx")
    parser.add_argument("--low-confidence-csv", default="reports/q3_low_confidence_sample.csv")
    parser.add_argument("--summary-json", default="reports/q3_summary.json")
    parser.add_argument("--include-fleurs", action="store_true", default=True)
    return parser.parse_args()


def load_word_list(path: str) -> list[str]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.worksheets[0]
    words = []
    for idx, row in enumerate(sheet.iter_rows(values_only=True)):
        if idx == 0:
            continue
        if row and row[0]:
            words.append(str(row[0]).strip())
    return words


def load_trusted_texts(segments_csv: str, q4_xlsx: str, include_fleurs: bool) -> list[str]:
    texts: list[str] = []

    if Path(segments_csv).exists():
        with Path(segments_csv).open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            texts.extend(row["text"] for row in reader if row.get("text"))

    workbook = load_workbook(q4_xlsx, read_only=True, data_only=True)
    sheet = workbook.worksheets[0]
    rows = iter(sheet.iter_rows(values_only=True))
    header = [cell for cell in next(rows) if cell]
    human_index = header.index("Human")
    for row in rows:
        if row and row[human_index]:
            texts.append(str(row[human_index]))

    if include_fleurs:
        try:
            fleurs = load_dataset(
                "google/fleurs",
                "hi_in",
                split="train+validation+test",
                trust_remote_code=True,
            )
            texts.extend(str(item["transcription"]) for item in fleurs if item.get("transcription"))
        except Exception as exc:
            print(f"Skipping FLEURS trusted text import: {exc}")

    return texts


def write_required_sheet(path: str, diagnostics: list[dict[str, object]]) -> None:
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet(title="labels")
    sheet.append(["word", "label"])
    for row in diagnostics:
        sheet.append([row["word"], row["label"]])
    workbook.save(path)


def main() -> None:
    args = parse_args()
    words = load_word_list(args.words_xlsx)
    trusted_texts = load_trusted_texts(args.segments_csv, args.q4_xlsx, args.include_fleurs)
    classifier = HindiSpellingClassifier(build_trusted_counts(trusted_texts))
    decisions = classify_words(words, classifier)
    diagnostics = decisions_to_dicts(decisions)
    summary = summarize_decisions(decisions)
    summary["unique_correct_spelled_words"] = summary["correct"]

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)

    with Path(args.output_csv).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0].keys()))
        writer.writeheader()
        writer.writerows(diagnostics)

    write_required_sheet(args.output_xlsx, diagnostics)

    low_conf = decisions_to_dicts(sample_low_confidence(decisions, size=50))
    with Path(args.low_confidence_csv).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(low_conf[0].keys()))
        writer.writeheader()
        writer.writerows(low_conf)

    with Path(args.summary_json).open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
