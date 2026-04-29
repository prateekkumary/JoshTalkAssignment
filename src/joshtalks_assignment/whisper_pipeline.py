"""Whisper training, inference, and error analysis utilities."""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import Audio, Dataset, DatasetDict, load_dataset
from jiwer import wer
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.models.whisper.english_normalizer import BasicTextNormalizer

from .q2_cleanup import (
    build_cleanup_records,
    records_to_dicts,
    select_examples,
    summarize_number_normalization,
)
from .text import COMMON_ENGLISH_LOANWORDS, merge_compound_loanwords, normalize_hindi_text, tokenize_hindi_text


NORMALIZER = BasicTextNormalizer()


@dataclass(frozen=True)
class PredictionRecord:
    split: str
    audio_path: str
    reference: str
    prediction: str
    wer: float


@dataclass(frozen=True)
class ErrorRecord:
    reference: str
    prediction: str
    wer: float
    category: str
    reason: str


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _normalize_for_wer(text: str) -> str:
    return NORMALIZER(normalize_hindi_text(text, keep_punctuation=False)).strip()


def compute_aggregate_wer(references: list[str], predictions: list[str]) -> float:
    return float(
        wer(
            [_normalize_for_wer(x) for x in references],
            [_normalize_for_wer(x) for x in predictions],
        )
    )


def read_manifest_csv(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            row["duration"] = float(row["duration"])
            row["start"] = float(row["start"])
            row["end"] = float(row["end"])
            row["recording_id"] = int(row["recording_id"])
            row["speaker_id"] = int(row["speaker_id"])
            row["audio"] = row["audio_path"]
            rows.append(row)
    return rows


def load_segment_dataset(path: str | Path) -> DatasetDict:
    rows = read_manifest_csv(path)
    dataset = Dataset.from_list(rows)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    return DatasetDict(
        {
            split: dataset.filter(lambda example, target=split: example["split"] == target)
            for split in sorted(set(dataset["split"]))
        }
    )


def load_fleurs_hi() -> Dataset:
    fleurs = load_dataset("google/fleurs", "hi_in", split="test", trust_remote_code=True)
    return fleurs.cast_column("audio", Audio(sampling_rate=16000))


def load_model_and_processor(base_model: str, adapter_path: str | None = None) -> tuple[WhisperProcessor, WhisperForConditionalGeneration]:
    processor = WhisperProcessor.from_pretrained(base_model, language="Hindi", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(base_model)
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = "hindi"
    model.generation_config.task = "transcribe"
    model.generation_config.suppress_tokens = []
    return processor, model


def adapter_artifacts_exist(path: str | Path) -> bool:
    adapter_dir = Path(path)
    required = ["adapter_config.json", "adapter_model.safetensors"]
    return adapter_dir.exists() and all((adapter_dir / name).exists() for name in required)


class DataCollatorSpeechSeq2SeqWithPadding:
    def __init__(self, processor: WhisperProcessor):
        self.processor = processor

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def prepare_dataset_for_training(dataset: DatasetDict, processor: WhisperProcessor) -> DatasetDict:
    def prepare(batch: dict[str, Any]) -> dict[str, Any]:
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
        ).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids
        return batch

    return dataset.map(
        prepare,
        remove_columns=dataset["train"].column_names,
    )


def create_lora_model(base_model: str) -> tuple[WhisperProcessor, WhisperForConditionalGeneration]:
    processor, model = load_model_and_processor(base_model)
    model.config.use_cache = False
    model.generation_config.use_cache = True
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    return processor, model


def train_lora_whisper(
    *,
    base_model: str,
    manifest_csv: str,
    output_dir: str,
    learning_rate: float = 1e-4,
    num_train_epochs: float = 1.0,
    max_steps: int = -1,
    train_batch_size: int = 4,
    eval_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
) -> dict[str, Any]:
    processor, model = create_lora_model(base_model)
    dataset = load_segment_dataset(manifest_csv)
    train_dataset = prepare_dataset_for_training(dataset, processor)
    collator = DataCollatorSpeechSeq2SeqWithPadding(processor)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=0,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        evaluation_strategy="no",
        save_strategy="no",
        logging_steps=1,
        generation_max_length=128,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        gradient_checkpointing=False,
        save_total_limit=1,
        load_best_model_at_end=False,
        report_to=[],
        optim="adamw_torch",
        use_mps_device=True,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset["train"],
        data_collator=collator,
        tokenizer=processor.feature_extractor,
    )

    train_result = trainer.train()
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)

    metrics = train_result.metrics
    with Path(output_dir, "train_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return metrics


@torch.inference_mode()
def predict_dataset(
    *,
    model: WhisperForConditionalGeneration,
    processor: WhisperProcessor,
    dataset: Dataset,
    audio_column: str,
    text_column: str,
    batch_size: int = 8,
    max_new_tokens: int = 128,
    progress_label: str | None = None,
    progress_every_batches: int = 10,
) -> list[PredictionRecord]:
    device = get_device()
    model.to(device)
    model.eval()

    records: list[PredictionRecord] = []
    total_batches = (len(dataset) + batch_size - 1) // batch_size
    for batch_index, start in enumerate(range(0, len(dataset), batch_size), start=1):
        batch = dataset[start : start + batch_size]
        audios = [sample["array"] for sample in batch[audio_column]]
        sampling_rate = batch[audio_column][0]["sampling_rate"]
        inputs = processor(
            audios,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        input_features = inputs.input_features.to(device)
        attention_mask = getattr(inputs, "attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        generated_ids = model.generate(input_features, attention_mask=attention_mask, max_new_tokens=max_new_tokens)
        predictions = processor.batch_decode(generated_ids, skip_special_tokens=True)

        for idx, prediction in enumerate(predictions):
            reference = batch[text_column][idx]
            normalized_ref = _normalize_for_wer(reference)
            normalized_pred = _normalize_for_wer(prediction)
            records.append(
                PredictionRecord(
                    split=batch.get("split", ["unknown"] * len(predictions))[idx],
                    audio_path=batch.get("audio_path", batch.get("path", [""] * len(predictions)))[idx],
                    reference=reference,
                    prediction=prediction,
                    wer=wer(normalized_ref, normalized_pred),
                )
            )
        if progress_label and (batch_index == 1 or batch_index % progress_every_batches == 0 or batch_index == total_batches):
            print(f"{progress_label}: batch {batch_index}/{total_batches}")
    return records


def save_prediction_records(path: str | Path, records: list[PredictionRecord]) -> None:
    rows = [asdict(record) for record in records]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_predictions(records: list[PredictionRecord]) -> dict[str, Any]:
    return {
        "num_examples": len(records),
        "wer": compute_aggregate_wer(
            [record.reference for record in records],
            [record.prediction for record in records],
        ),
    }


def categorize_error(reference: str, prediction: str) -> ErrorRecord:
    ref_tokens = tokenize_hindi_text(reference)
    pred_tokens = tokenize_hindi_text(prediction)
    ref_set = set(ref_tokens)
    pred_set = set(pred_tokens)

    if any(token in COMMON_ENGLISH_LOANWORDS for token in ref_set | pred_set):
        return ErrorRecord(
            reference=reference,
            prediction=prediction,
            wer=wer(_normalize_for_wer(reference), _normalize_for_wer(prediction)),
            category="Code-switched English / loanword handling",
            reason="The utterance contains English-origin vocabulary in Devanagari, which Whisper often spells inconsistently.",
        )

    if reference.replace(" ", "") == prediction.replace(" ", ""):
        return ErrorRecord(
            reference=reference,
            prediction=prediction,
            wer=wer(_normalize_for_wer(reference), _normalize_for_wer(prediction)),
            category="Compound split or merge",
            reason="The surface form matches after removing spaces, which indicates a segmentation rather than a lexical error.",
        )

    if len(pred_tokens) < len(ref_tokens) and len(ref_set & pred_set) >= max(1, len(ref_set) // 2):
        return ErrorRecord(
            reference=reference,
            prediction=prediction,
            wer=wer(_normalize_for_wer(reference), _normalize_for_wer(prediction)),
            category="Dropped function/content words",
            reason="Most surviving tokens match, but one or more words are missing entirely.",
        )

    if len(pred_tokens) == len(ref_tokens):
        return ErrorRecord(
            reference=reference,
            prediction=prediction,
            wer=wer(_normalize_for_wer(reference), _normalize_for_wer(prediction)),
            category="Lexical substitution or spelling variant",
            reason="Token count is stable, so the error is dominated by substitutions rather than insertions or deletions.",
        )

    return ErrorRecord(
        reference=reference,
        prediction=prediction,
        wer=wer(_normalize_for_wer(reference), _normalize_for_wer(prediction)),
        category="Insertion-heavy paraphrase",
        reason="The hypothesis adds extra material relative to the reference, usually filler or hallucinated context.",
    )


def sample_error_records(records: list[PredictionRecord], sample_size: int = 25) -> list[ErrorRecord]:
    errors = [record for record in records if record.wer > 0]
    if not errors:
        return []

    errors = sorted(errors, key=lambda item: (item.wer, len(item.reference.split())))
    low = [record for record in errors if record.wer <= 0.34]
    mid = [record for record in errors if 0.34 < record.wer <= 0.67]
    high = [record for record in errors if record.wer > 0.67]

    buckets = [low, mid, high]
    sampled: list[PredictionRecord] = []
    per_bucket = max(1, sample_size // len(buckets))
    for bucket in buckets:
        if not bucket:
            continue
        step = max(1, len(bucket) // per_bucket)
        sampled.extend(bucket[::step][:per_bucket])

    if len(sampled) < sample_size:
        remainder = [record for record in errors if record not in sampled]
        sampled.extend(remainder[: sample_size - len(sampled)])

    return [categorize_error(record.reference, record.prediction) for record in sampled[:sample_size]]


def error_taxonomy(samples: list[ErrorRecord]) -> dict[str, int]:
    counts = Counter(sample.category for sample in samples)
    return dict(counts.most_common())


def taxonomy_examples(samples: list[ErrorRecord], per_category: int = 4) -> dict[str, list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for sample in samples:
        bucket = grouped.setdefault(sample.category, [])
        if len(bucket) >= per_category:
            continue
        bucket.append(
            {
                "reference": sample.reference,
                "prediction": sample.prediction,
                "wer": sample.wer,
                "reason": sample.reason,
            }
        )
    return grouped


def evaluate_post_fix_subset(samples: list[ErrorRecord]) -> dict[str, Any]:
    targeted = [sample for sample in samples if sample.category in {"Compound split or merge", "Code-switched English / loanword handling"}]
    if not targeted:
        return {"subset_size": 0}

    before = compute_aggregate_wer([sample.reference for sample in targeted], [sample.prediction for sample in targeted])
    fixed_predictions = [merge_compound_loanwords(sample.prediction) for sample in targeted]
    after = compute_aggregate_wer([sample.reference for sample in targeted], fixed_predictions)
    return {
        "subset_size": len(targeted),
        "before_wer": before,
        "after_wer": after,
        "improvement": before - after,
        "examples": [
            {
                "reference": sample.reference,
                "before": sample.prediction,
                "after": fixed_predictions[idx],
                "category": sample.category,
            }
            for idx, sample in enumerate(targeted[:10])
        ],
    }


def run_q2_cleanup_from_predictions(records: list[PredictionRecord]) -> dict[str, Any]:
    cleanup_records = build_cleanup_records((record.reference, record.prediction) for record in records)
    summary = summarize_number_normalization(cleanup_records)
    english_tag_examples = [record for record in cleanup_records if record.english_tagged != record.number_normalized][:5]
    summary["utterances_with_english_tags"] = len(
        [record for record in cleanup_records if record.english_tagged != record.number_normalized]
    )
    summary["utterances_with_any_cleanup"] = len(
        [
            record
            for record in cleanup_records
            if record.replacements or record.english_tagged != record.number_normalized
        ]
    )
    return {
        "summary": summary,
        "records": records_to_dicts(cleanup_records),
        "improved_examples": records_to_dicts(select_examples(cleanup_records, improved_only=True, limit=5)),
        "worsened_examples": records_to_dicts(select_examples(cleanup_records, improved_only=False, limit=3)),
        "english_tag_examples": records_to_dicts(english_tag_examples),
    }
