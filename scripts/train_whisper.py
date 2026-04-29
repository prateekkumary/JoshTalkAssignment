#!/usr/bin/env python3
"""Fine-tune Whisper-small with LoRA on the Josh Talks Hindi dataset."""

from __future__ import annotations

import argparse
import json

from joshtalks_assignment.whisper_pipeline import train_lora_whisper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="data/processed/q1_q2_segments.csv")
    parser.add_argument("--base-model", default="openai/whisper-small")
    parser.add_argument("--output-dir", default="models/whisper_small_lora")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train_lora_whisper(
        base_model=args.base_model,
        manifest_csv=args.manifest,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
