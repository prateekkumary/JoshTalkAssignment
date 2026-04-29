# Josh Talks Speech & Audio Assignment

This repository contains a reproducible solution scaffold for all four assignment questions:

- `Q1`: dataset preprocessing, Whisper-small fine-tuning, FLEURS Hindi evaluation, error sampling, taxonomy, and a targeted post-processing fix
- `Q2`: number normalization and English-word tagging over raw ASR output
- `Q3`: large-scale unique-word spelling classification with confidence labels
- `Q4`: lattice-based evaluation over multiple ASR model outputs

## Environment

Create and use the local virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

All scripts expect `PYTHONPATH=src`.

## Data Preparation

Build the utterance-level dataset from the Google Sheet and corrected `upload_goai` storage paths:

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_q1_q2_dataset.py
```

Outputs:

- `data/interim/q1_q2_recordings.json`
- `data/interim/q1_q2_summary.json`
- `data/processed/q1_q2_segments.csv`
- `data/processed/q1_q2_segments/{train,validation}/*.wav`

## Q1 / Q2

Create the bounded short-utterance manifest used for the final local fine-tuning run:

```bash
python3 - <<'PY'
import csv
from pathlib import Path

src = Path("data/processed/q1_q2_segments.csv")
dst = Path("data/processed/q1_q2_segments_short4.csv")

with src.open("r", encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))

fieldnames = rows[0].keys()
filtered = [row for row in rows if float(row["duration"]) <= 4.0]

with dst.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(filtered)
PY
```

Train Whisper-small with LoRA on that subset:

```bash
PYTHONPATH=src .venv/bin/python scripts/train_whisper.py \
  --manifest data/processed/q1_q2_segments_short4.csv \
  --output-dir models/whisper_small_lora_short4 \
  --train-batch-size 1 \
  --gradient-accumulation-steps 1 \
  --max-steps 300
```

Evaluate the pretrained and fine-tuned models, fill the WER template, and generate Q2 cleanup artifacts:

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_whisper.py \
  --adapter-path models/whisper_small_lora_short4
```

Primary outputs:

- `reports/q1_summary.json`
- `reports/q1_wer_table.xlsx`
- `reports/q1_baseline_fleurs_predictions.csv`
- `reports/q1_finetuned_fleurs_predictions.csv`
- `reports/q1_error_samples.csv`
- `reports/q1_error_taxonomy.json`
- `reports/q1_targeted_fix_eval.json`
- `reports/q2_raw_asr_predictions.csv`
- `reports/q2_cleanup_summary.json`
- `reports/q2_cleanup_records.csv`

## Q3

Run spelling classification and produce the required sheet:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_q3.py
```

Outputs:

- `reports/q3_word_labels.xlsx`
- `reports/q3_word_diagnostics.csv`
- `reports/q3_low_confidence_sample.csv`
- `reports/q3_summary.json`

## Q4

Run lattice-based evaluation:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_q4.py
```

Outputs:

- `reports/q4_model_scores.csv`
- `reports/q4_model_scores.json`

## Tests

Run the fast unit checks with:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```
