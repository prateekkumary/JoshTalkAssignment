#!/usr/bin/env python3
"""Build a targeted Q2 evaluation manifest from validation utterances."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from joshtalks_assignment.q2_cleanup import cleanup_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", default="data/processed/q1_q2_segments.csv")
    parser.add_argument("--output-manifest", default="data/processed/q2_targeted_validation12.csv")
    parser.add_argument("--summary-json", default="data/interim/q2_targeted_manifest_summary.json")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--max-duration", type=float, default=12.0)
    parser.add_argument("--exclude-redacted", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = Path(args.source_manifest)
    output_path = Path(args.output_manifest)
    summary_path = Path(args.summary_json)

    with source_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    selected: list[dict[str, str]] = []
    num_candidates = 0
    english_candidates = 0
    skipped_redacted = 0

    for row in rows:
        if row["split"] != args.split:
            continue
        if float(row["duration"]) > args.max_duration:
            continue
        if args.exclude_redacted and "redacted" in row["text"].lower():
            skipped_redacted += 1
            continue

        number_result, tagged = cleanup_prediction(row["text"])
        has_number_target = bool(number_result.replacements)
        has_english_target = tagged != number_result.normalized
        if not has_number_target and not has_english_target:
            continue

        selected.append(row)
        num_candidates += int(has_number_target)
        english_candidates += int(has_english_target)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(selected)

    summary = {
        "source_manifest": str(source_path),
        "output_manifest": str(output_path),
        "split": args.split,
        "max_duration": args.max_duration,
        "selected_rows": len(selected),
        "number_candidates": num_candidates,
        "english_candidates": english_candidates,
        "hours_total": sum(float(row["duration"]) for row in selected) / 3600,
        "exclude_redacted": args.exclude_redacted,
        "skipped_redacted_rows": skipped_redacted,
        "selection_rule": "keep utterances where cleanup_prediction(reference) produces number replacements or English tags",
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
