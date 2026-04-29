#!/usr/bin/env python3
"""Evaluate pretrained and fine-tuned Whisper models for Q1 and Q2."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from datasets import concatenate_datasets
from openpyxl import load_workbook

from joshtalks_assignment.whisper_pipeline import (
    PredictionRecord,
    adapter_artifacts_exist,
    error_taxonomy,
    evaluate_post_fix_subset,
    load_fleurs_hi,
    load_model_and_processor,
    load_segment_dataset,
    predict_dataset,
    run_q2_cleanup_from_predictions,
    sample_error_records,
    save_prediction_records,
    summarize_predictions,
    taxonomy_examples,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/q1_q2_segments.csv")
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--adapter-path", default="models/whisper_small_lora")
    parser.add_argument("--fleurs-batch-size", type=int, default=4)
    parser.add_argument("--segments-batch-size", type=int, default=16)
    parser.add_argument("--fleurs-max-new-tokens", type=int, default=128)
    parser.add_argument("--segments-max-new-tokens", type=int, default=64)
    parser.add_argument("--template-xlsx", default="data/raw/q1_template.xlsx")
    parser.add_argument("--filled-template-xlsx", default="reports/q1_wer_table.xlsx")
    parser.add_argument("--baseline-csv", default="reports/q1_baseline_fleurs_predictions.csv")
    parser.add_argument("--force-baseline", action="store_true")
    parser.add_argument("--skip-q2", action="store_true")
    parser.add_argument("--skip-finetuned", action="store_true")
    return parser.parse_args()


def save_json(path: str, payload: object) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def fill_wer_template(template_path: str, output_path: str, baseline_wer: float, finetuned_wer: float | None) -> None:
    workbook = load_workbook(template_path)
    sheet = workbook.worksheets[0]
    sheet["B3"] = baseline_wer
    if finetuned_wer is not None:
        sheet["B4"] = finetuned_wer
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)


def save_error_samples(path: str, samples: list[object]) -> None:
    rows = [sample.__dict__ for sample in samples]
    if not rows:
        return
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_prediction_records_csv(path: str) -> list[PredictionRecord]:
    records: list[PredictionRecord] = []
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            records.append(
                PredictionRecord(
                    split=row["split"],
                    audio_path=row["audio_path"],
                    reference=row["reference"],
                    prediction=row["prediction"],
                    wer=float(row["wer"]),
                )
            )
    return records


def load_existing_q1_summary() -> dict | None:
    path = Path("reports/q1_summary.json")
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    args = parse_args()
    Path("reports").mkdir(parents=True, exist_ok=True)

    segment_dataset = load_segment_dataset(args.manifest)
    all_segments = concatenate_datasets([segment_dataset[split] for split in segment_dataset.keys()])
    fleurs = load_fleurs_hi()

    baseline_csv = Path(args.baseline_csv)
    if baseline_csv.exists() and not args.force_baseline:
        print("Reusing existing pretrained Whisper-small FLEURS predictions...")
        base_fleurs = load_prediction_records_csv(str(baseline_csv))
    else:
        print("Running pretrained Whisper-small on FLEURS Hindi...")
        base_processor, base_model = load_model_and_processor(args.base_model)
        base_fleurs = predict_dataset(
            model=base_model,
            processor=base_processor,
            dataset=fleurs,
            audio_column="audio",
            text_column="transcription",
            batch_size=args.fleurs_batch_size,
            max_new_tokens=args.fleurs_max_new_tokens,
            progress_label="Baseline FLEURS",
            progress_every_batches=1,
        )
        save_prediction_records(str(baseline_csv), base_fleurs)
    base_summary = summarize_predictions(base_fleurs)

    q2_cleanup = None
    if not args.skip_q2:
        print("Running pretrained Whisper-small on Josh Talks segments for Q2 cleanup...")
        base_processor, base_model = load_model_and_processor(args.base_model)
        q2_predictions = predict_dataset(
            model=base_model,
            processor=base_processor,
            dataset=all_segments,
            audio_column="audio",
            text_column="text",
            batch_size=args.segments_batch_size,
            max_new_tokens=args.segments_max_new_tokens,
            progress_label="Q2 segments",
            progress_every_batches=5,
        )
        save_prediction_records("reports/q2_raw_asr_predictions.csv", q2_predictions)
        q2_cleanup = run_q2_cleanup_from_predictions(q2_predictions)
        save_json("reports/q2_cleanup_summary.json", q2_cleanup["summary"])
        save_json("reports/q2_cleanup_examples.json", {
            "improved_examples": q2_cleanup["improved_examples"],
            "worsened_examples": q2_cleanup["worsened_examples"],
            "english_tag_examples": q2_cleanup["english_tag_examples"],
        })
        with Path("reports/q2_cleanup_records.csv").open("w", encoding="utf-8", newline="") as handle:
            rows = q2_cleanup["records"]
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    finetuned_summary = None
    if not args.skip_finetuned and adapter_artifacts_exist(args.adapter_path):
        print("Running fine-tuned Whisper-small on FLEURS Hindi...")
        ft_processor, ft_model = load_model_and_processor(args.base_model, adapter_path=args.adapter_path)
        ft_fleurs = predict_dataset(
            model=ft_model,
            processor=ft_processor,
            dataset=fleurs,
            audio_column="audio",
            text_column="transcription",
            batch_size=args.fleurs_batch_size,
            max_new_tokens=args.fleurs_max_new_tokens,
            progress_label="Fine-tuned FLEURS",
            progress_every_batches=1,
        )
        save_prediction_records("reports/q1_finetuned_fleurs_predictions.csv", ft_fleurs)
        finetuned_summary = summarize_predictions(ft_fleurs)

        error_samples = sample_error_records(ft_fleurs, sample_size=25)
        save_error_samples("reports/q1_error_samples.csv", error_samples)
        save_json("reports/q1_error_taxonomy.json", error_taxonomy(error_samples))
        save_json("reports/q1_error_examples.json", taxonomy_examples(error_samples))
        save_json("reports/q1_targeted_fix_eval.json", evaluate_post_fix_subset(error_samples))

    existing_q1_summary = load_existing_q1_summary()
    final_finetuned_summary = finetuned_summary
    if final_finetuned_summary is None and existing_q1_summary:
        final_finetuned_summary = existing_q1_summary.get("finetuned")

    fill_wer_template(
        args.template_xlsx,
        args.filled_template_xlsx,
        base_summary["wer"],
        None if final_finetuned_summary is None else final_finetuned_summary["wer"],
    )

    save_json(
        "reports/q1_summary.json",
        {
            "baseline": base_summary,
            "finetuned": final_finetuned_summary,
        },
    )
    print(
        json.dumps(
            {
                "baseline": base_summary,
                "finetuned": final_finetuned_summary,
                "q2_cleanup": None if q2_cleanup is None else q2_cleanup["summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
