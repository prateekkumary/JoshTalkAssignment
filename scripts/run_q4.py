#!/usr/bin/env python3
"""Run Question 4 lattice-based evaluation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from openpyxl import load_workbook

from joshtalks_assignment.q4_lattice import evaluate_models, scores_to_dicts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/q4_lattice.xlsx")
    parser.add_argument("--output-csv", default="reports/q4_model_scores.csv")
    parser.add_argument("--output-json", default="reports/q4_model_scores.json")
    return parser.parse_args()


def load_rows(path: str) -> list[dict[str, str]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.worksheets[0]
    rows = iter(sheet.iter_rows(values_only=True))
    header = [cell for cell in next(rows) if cell]
    items = []
    for row in rows:
        if not row or row[0] is None:
            continue
        items.append({header[i]: row[i] for i in range(len(header))})
    return items


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    model_columns = [column for column in rows[0].keys() if column.startswith("Model")]
    scores = evaluate_models(rows, model_columns)
    payload = scores_to_dicts(scores)

    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output_json).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    with Path(args.output_csv).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(payload[0].keys()))
        writer.writeheader()
        writer.writerows(payload)

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
