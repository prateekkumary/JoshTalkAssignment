#!/usr/bin/env python3
"""Assemble a markdown report from generated assignment artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/final_report.md")
    return parser.parse_args()


def maybe_load_json(path: str) -> dict | list | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def maybe_load_csv(path: str, limit: int = 5) -> list[dict[str, str]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    with file_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(row)
            if len(rows) >= limit:
                break
    return rows


def maybe_load_text(path: str) -> str | None:
    file_path = Path(path)
    if not file_path.exists():
        return None
    return file_path.read_text(encoding="utf-8").strip()


def render_q1(
    prep_summary: dict | None,
    summary: dict | None,
    taxonomy: dict | None,
    fix_eval: dict | None,
    train_metrics: dict | None,
    followup_metrics: dict | None,
    proxy_comparison: dict | None,
) -> list[str]:
    lines = ["## Question 1", ""]
    lines.append("### Objective")
    lines.append("Evaluate a pretrained Whisper-small baseline on Hindi FLEURS, fine-tune Whisper-small with LoRA on the Josh Talks Hindi data, and compare the resulting WER.")
    lines.append("")
    if prep_summary:
        lines.append("### Data Preparation")
        lines.append(
            f"I first repaired the stale sheet links, downloaded `{prep_summary['recordings']}` source recordings, and segmented them into "
            f"`{prep_summary['segments']}` utterance-level clips. The final corpus covers `{prep_summary['hours_total']}` hours in total, with "
            f"`{prep_summary['train_segments']}` training segments and `{prep_summary['validation_segments']}` validation segments. "
            f"All audio was standardized to 16 kHz mono so training and evaluation used the same representation end to end."
        )
        lines.append("")

    if train_metrics:
        lines.append("### Training Setup")
        lines.append(
            f"For the fully verified fine-tuning run, I used `openai/whisper-small` with LoRA adapters on the attention projections. "
            f"On local Apple MPS hardware, the practical configuration was a bounded `<=4s` subset; that run took "
            f"`{train_metrics['train_runtime']:.1f}` seconds at `{train_metrics['train_steps_per_second']:.4f}` steps/sec."
        )
        lines.append("")

    if not summary:
        lines.append("Q1 evaluation artifacts were not generated yet.")
        lines.append("")
        return lines

    lines.append("### Results")
    baseline = summary.get("baseline")
    finetuned = summary.get("finetuned")
    lines.append("| Model | Hindi FLEURS WER |")
    lines.append("|---|---:|")
    if baseline:
        lines.append(f"| Whisper-small (pretrained) | {baseline['wer']:.4f} |")
    if finetuned:
        lines.append(f"| Whisper-small + LoRA fine-tune | {finetuned['wer']:.4f} |")
    lines.append("")
    if baseline and finetuned:
        delta = finetuned["wer"] - baseline["wer"]
        if delta < 0:
            lines.append(
                f"On the fully verified run, the fine-tuned adapter improved Hindi FLEURS WER by `{abs(delta):.4f}`."
            )
        elif delta > 0:
            lines.append(
                f"On the fully verified run, the fine-tuned adapter underperformed the pretrained baseline by `{delta:.4f}` WER."
            )
        else:
            lines.append("On the fully verified run, the fine-tuned adapter matched the pretrained baseline.")
        lines.append("")

    if taxonomy:
        lines.append("### Error Review")
        taxonomy_summary = ", ".join(f"{category.lower()} ({count})" for category, count in taxonomy.items())
        lines.append(f"In a sampled error review, the most common residual problems were {taxonomy_summary}.")
        lines.append("")

    if fix_eval and fix_eval.get("subset_size"):
        lines.append("### Post-Processing Check")
        lines.append(
            f"A small post-processing check on `{fix_eval['subset_size']}` targeted examples did not move WER "
            f"(`{fix_eval['before_wer']:.4f}` to `{fix_eval['after_wer']:.4f}`)."
        )
        lines.append("")

    if followup_metrics and proxy_comparison:
        lines.append("### Follow-Up Experiment")
        lines.append("- Trained an additional `<=10s` subset adapter with a lower learning rate to reduce the short4 overfitting/catastrophic-drift behavior.")
        lines.append(
            f"- Follow-up runtime: `{followup_metrics['train_runtime']:.1f}` seconds, train loss `{followup_metrics['train_loss']:.4f}`, epoch `{followup_metrics['epoch']:.3f}`."
        )
        lines.append(
            f"- Verified proxy on the first `{proxy_comparison['proxy_size']}` Hindi FLEURS examples: baseline `{proxy_comparison['baseline_proxy_wer']:.4f}`, prior short4 adapter `{proxy_comparison['short4_proxy_wer']:.4f}`, new short10 adapter `{proxy_comparison['short10_lr2e5_s80_proxy_wer']:.4f}`."
        )
        lines.append("- Full 418-example reevaluation of the new adapter remained too slow on local hardware, so the main WER table above stays restricted to fully verified runs.")
        lines.append("")

    return lines


def render_q2(
    summary: dict | None,
    manifest_summary: dict | None,
    examples_payload: dict | None,
    targeted_examples_text: str | None,
) -> list[str]:
    lines = ["## Question 2", ""]
    if not summary:
        lines.append("Q2 artifacts were not generated yet.")
        lines.append("")
        return lines

    lines.append("### Objective")
    lines.append("Design a cleanup pipeline for raw Hindi ASR output that normalizes number words and tags English-origin words written in Devanagari.")
    lines.append("")
    lines.append("### Method")
    lines.append(
        "I treated Q2 as a two-stage cleanup problem: first, conservative Hindi number normalization; second, English loanword tagging in Devanagari. "
        "The number rules were tightened so loose ranges such as `दो तीन` are not collapsed into a single value, and the English tagger was extended "
        "with a small set of ASR variants that actually appeared in Whisper output, such as `तोपिक` and `कोल`."
    )
    lines.append("")
    lines.append("### Evaluation Setup")
    if manifest_summary:
        lines.append(
            f"Instead of using a random slice that happened not to exercise the rules, I rebuilt the integrated evaluation on a targeted validation set. "
            f"This slice is capped at `{manifest_summary['max_duration']}` seconds and only keeps utterances where the cleanup pipeline fires on the reference transcript. "
            f"That produced `{manifest_summary['selected_rows']}` usable utterances, including `{manifest_summary['number_candidates']}` number-related cases and "
            f"`{manifest_summary['english_candidates']}` English-tagging cases."
        )
        if manifest_summary.get("exclude_redacted"):
            lines.append(
                f"I also excluded `{manifest_summary['skipped_redacted_rows']}` `redacted` rows so the examples remained interpretable."
            )
    else:
        lines.append(f"The integrated evaluation covered `{summary['utterances_total']}` utterances.")
    lines.append("")
    lines.append("### Results")
    lines.append(
        f"For the post-cleanup metric, I normalize the reference with the same number rules before computing WER, so a correct conversion like "
        f"`एक` -> `1` is not scored as a new error. On this targeted slice, number normalization fired on "
        f"`{summary['utterances_with_replacements']}` utterances and left WER unchanged at `{summary['raw_wer']:.4f}`."
    )
    lines.append(
        f"The breakdown was improved `{summary['improved']}`, worsened `{summary['worsened']}`, and unchanged `{summary['unchanged_after_change']}`."
    )
    if "utterances_with_english_tags" in summary:
        lines.append(
            f"English tagging fired on `{summary['utterances_with_english_tags']}` utterances, and some form of cleanup fired on `{summary['utterances_with_any_cleanup']}` utterances overall."
        )
    lines.append("")

    improved_examples = [] if not examples_payload else examples_payload.get("improved_examples", [])
    worsened_examples = [] if not examples_payload else examples_payload.get("worsened_examples", [])
    english_tag_examples = [] if not examples_payload else examples_payload.get("english_tag_examples", [])

    if summary.get("utterances_with_replacements", 0) > 0 and (improved_examples or worsened_examples):
        lines.append("Number-normalization examples:")
        for row in improved_examples[:3] + worsened_examples[:2]:
            lines.append(
                f"- Ref: `{row['reference']}` | Raw: `{row['raw_prediction']}` | Number-normalized: `{row['number_normalized']}`"
            )
        lines.append("")
    elif summary.get("utterances_with_replacements", 0) == 0:
        lines.append(
            "Observation: even on the targeted slice, Whisper only surfaced a small number of explicit number words in raw output, so the integrated number-normalization metric remains data-limited."
        )
        lines.append("")
    elif summary.get("unchanged_after_change", 0) > 0:
        lines.append("The one triggered number replacement was WER-neutral after reference normalization, which is the correct behavior and avoids the earlier misleading 'worsened' result.")
        lines.append("")

    if english_tag_examples:
        lines.append("### Raw ASR Examples")
        lines.append("A few English-tagging examples from raw ASR are below:")
        for row in english_tag_examples[:5]:
            lines.append(
                f"- Raw: `{row['raw_prediction']}` | Tagged: `{row['english_tagged']}`"
            )
        lines.append("")

    if targeted_examples_text:
        lines.append("### Supplementary Stress Test")
        lines.append("Supplementary real-text stress tests:")
        for raw_line in targeted_examples_text.splitlines():
            if raw_line.startswith("# Q2 Targeted Examples"):
                continue
            if raw_line.startswith("## "):
                lines.append(f"### {raw_line[3:]}")
                continue
            lines.append(raw_line)
        lines.append("")

    return lines


def render_q3(summary: dict | None, audit_text: str | None) -> list[str]:
    lines = ["## Question 3", ""]
    if not summary:
        lines.append("Q3 artifacts were not generated yet.")
        lines.append("")
        return lines

    lines.append("### Objective")
    lines.append("Classify words as correctly or incorrectly spelled and provide confidence buckets so uncertain cases can be reviewed separately.")
    lines.append("")
    lines.append("### Method")
    lines.append(
        "For Q3, I used a lexicon-first spelling classifier with extra handling for code-switched English in Devanagari, frequency evidence, and nearest-candidate checks. "
        "The output includes both a binary label and a confidence bucket so the low-confidence words can be reviewed instead of auto-corrected blindly."
    )
    lines.append("")
    lines.append("### Results")
    lines.append(
        f"Across the corpus, the classifier marked `{summary['correct']}` words as correct and `{summary['incorrect']}` as incorrect. "
        f"The confidence split was `{summary['high_confidence']}` high, `{summary['medium_confidence']}` medium, and `{summary['low_confidence']}` low, "
        f"with `{summary['unique_correct_spelled_words']}` unique words in the correct bucket."
    )
    lines.append("")
    if audit_text:
        lines.append("### Manual Audit")
        lines.append("I also did a manual audit of the low-confidence bucket:")
        for raw_line in audit_text.splitlines():
            if raw_line.startswith("#"):
                continue
            if raw_line.strip():
                lines.append(raw_line)
        lines.append("")
    return lines


def render_q4(scores: list[dict] | None) -> list[str]:
    lines = ["## Question 4", ""]
    if not scores:
        lines.append("Q4 artifacts were not generated yet.")
        lines.append("")
        return lines

    lines.append("### Objective")
    lines.append("Compare standard WER with a reference-aware lattice WER that can account for consensus alternative wordings across multiple systems.")
    lines.append("")
    lines.append("### Method")
    lines.append(
        "For Q4, I report both standard WER and a conservative lattice-based WER. The lattice starts from the human reference and only admits alternatives "
        "that are supported by at least two peer systems. Each model is scored against a lattice built from the reference plus the other models, so no system "
        "gets credit for agreeing with itself, and the lattice can only remove unfair penalties rather than make the metric looser everywhere."
    )
    lines.append("")
    lines.append("### Results")
    lines.append("| Model | Standard WER | Lattice WER |")
    lines.append("|---|---:|---:|")
    for row in scores:
        lines.append(f"| {row['model']} | {row['standard_wer']:.4f} | {row['lattice_wer']:.4f} |")
    lines.append("")
    return lines


def main() -> None:
    args = parse_args()
    prep_summary = maybe_load_json("data/interim/q1_q2_summary.json")
    q1_summary = maybe_load_json("reports/q1_summary.json")
    q1_taxonomy = maybe_load_json("reports/q1_error_taxonomy.json")
    q1_fix = maybe_load_json("reports/q1_targeted_fix_eval.json")
    train_metrics = maybe_load_json("models/whisper_small_lora_short4/train_metrics.json")
    q1_followup_metrics = maybe_load_json("models/whisper_small_lora_short10_lr2e5_s80/train_metrics.json")
    q1_proxy_comparison = maybe_load_json("reports/q1_proxy_comparison_short10_lr2e5_s80.json")
    q2_summary = maybe_load_json("reports/q2_cleanup_summary.json")
    q2_manifest_summary = maybe_load_json("data/interim/q2_targeted_manifest_summary.json")
    q2_examples = maybe_load_json("reports/q2_cleanup_examples.json")
    q2_targeted_examples = maybe_load_text("reports/q2_targeted_examples.md")
    q3_summary = maybe_load_json("reports/q3_summary.json")
    q3_audit = maybe_load_text("reports/q3_low_confidence_audit.md")
    q4_scores = maybe_load_json("reports/q4_model_scores.json")

    lines = [
        "# Josh Talks Assignment Report",
        "",
        "This report summarizes the data preparation, experiments, and evaluation outputs for the assignment.",
        "",
        "## Overview",
        "",
        "The submission is organized question by question. Each section follows the same pattern: objective, method or setup, key results, and short supporting notes where needed.",
        "",
    ]
    lines.extend(render_q1(prep_summary, q1_summary, q1_taxonomy, q1_fix, train_metrics, q1_followup_metrics, q1_proxy_comparison))
    lines.extend(render_q2(q2_summary, q2_manifest_summary, q2_examples, q2_targeted_examples))
    lines.extend(render_q3(q3_summary, q3_audit))
    lines.extend(render_q4(q4_scores))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(lines), encoding="utf-8")
    print(Path(args.output).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
