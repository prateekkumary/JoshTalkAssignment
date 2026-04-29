"""Dataset download and preprocessing helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from openpyxl import load_workbook
from tqdm import tqdm

from .text import normalize_hindi_text


UPLOAD_BUCKET = "https://storage.googleapis.com/upload_goai"


@dataclass(frozen=True)
class RecordingEntry:
    user_id: int
    recording_id: int
    language: str
    duration: float
    folder_id: str
    audio_url: str
    transcription_url: str
    metadata_url: str


@dataclass(frozen=True)
class SegmentEntry:
    segment_id: str
    recording_id: int
    speaker_id: int
    split: str
    audio_path: str
    text: str
    start: float
    end: float
    duration: float
    metadata_path: str
    recording_path: str


def _stable_split(recording_id: int, validation_ratio: float = 0.1) -> str:
    value = int(hashlib.sha256(str(recording_id).encode("utf-8")).hexdigest(), 16) % 1000
    return "validation" if value < int(validation_ratio * 1000) else "train"


def rewrite_upload_goai_url(url: str) -> str:
    parsed = urlparse(url)
    filename = Path(parsed.path).name
    folder_id = Path(parsed.path).parent.name

    if filename.endswith("_audio.wav"):
        suffix = "audio.wav"
    elif filename.endswith("_transcription.json"):
        suffix = "transcription.json"
    elif filename.endswith("_metadata.json"):
        suffix = "metadata.json"
    else:
        raise ValueError(f"Unsupported asset URL: {url}")

    recording_id = filename.split("_")[0]
    return f"{UPLOAD_BUCKET}/{folder_id}/{recording_id}_{suffix}"


def load_q1_q2_entries(sheet_path: str | Path) -> list[RecordingEntry]:
    workbook = load_workbook(sheet_path, read_only=True, data_only=True)
    sheet = workbook.worksheets[0]
    rows = iter(sheet.iter_rows(values_only=True))
    header = [cell for cell in next(rows)]
    index = {name: idx for idx, name in enumerate(header) if name}
    entries: list[RecordingEntry] = []

    for row in rows:
        if not row or row[index["recording_id"]] is None:
            continue
        entries.append(
            RecordingEntry(
                user_id=int(row[index["user_id"]]),
                recording_id=int(row[index["recording_id"]]),
                language=str(row[index["language"]]),
                duration=float(row[index["duration"]]),
                folder_id=Path(urlparse(str(row[index["rec_url_gcp"]])).path).parent.name,
                audio_url=rewrite_upload_goai_url(str(row[index["rec_url_gcp"]])),
                transcription_url=rewrite_upload_goai_url(str(row[index["transcription_url_gcp"]])),
                metadata_url=rewrite_upload_goai_url(str(row[index["metadata_url_gcp"]])),
            )
        )
    return entries


def download_file(url: str, destination: str | Path, *, chunk_size: int = 1024 * 512) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
    return destination


def cache_recording_assets(entries: list[RecordingEntry], root_dir: str | Path) -> list[dict[str, Any]]:
    root_dir = Path(root_dir)
    manifest: list[dict[str, Any]] = []

    for entry in tqdm(entries, desc="Downloading source recordings"):
        recording_dir = root_dir / entry.folder_id
        audio_path = download_file(entry.audio_url, recording_dir / f"{entry.recording_id}_audio.wav")
        transcription_path = download_file(
            entry.transcription_url,
            recording_dir / f"{entry.recording_id}_transcription.json",
        )
        metadata_path = download_file(entry.metadata_url, recording_dir / f"{entry.recording_id}_metadata.json")

        manifest.append(
            {
                "recording_id": entry.recording_id,
                "folder_id": entry.folder_id,
                "audio_path": str(audio_path),
                "transcription_path": str(transcription_path),
                "metadata_path": str(metadata_path),
            }
        )
    return manifest


def load_transcription_segments(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Unexpected transcription schema in {path}")
    return data


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_segment_entries(
    *,
    cached_recordings: list[dict[str, Any]],
    segments_dir: str | Path,
) -> list[SegmentEntry]:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    segments_dir = Path(segments_dir)
    segments_dir.mkdir(parents=True, exist_ok=True)
    segment_entries: list[SegmentEntry] = []

    for recording in tqdm(cached_recordings, desc="Creating utterance segments"):
        audio_path = Path(recording["audio_path"])
        metadata_path = Path(recording["metadata_path"])
        transcription = load_transcription_segments(recording["transcription_path"])
        audio, sample_rate = sf.read(audio_path, dtype="float32")

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        for idx, segment in enumerate(transcription):
            start = float(segment["start"])
            end = float(segment["end"])
            text = normalize_hindi_text(str(segment["text"]), keep_punctuation=False)
            if not text:
                continue
            if end <= start:
                continue

            start_frame = max(0, math.floor(start * sample_rate))
            end_frame = min(len(audio), math.ceil(end * sample_rate))
            if end_frame <= start_frame:
                continue

            clip = audio[start_frame:end_frame]
            if sample_rate != 16000:
                clip = resample_poly(clip, 16000, sample_rate).astype("float32")
                target_rate = 16000
            else:
                target_rate = sample_rate

            if len(clip) < target_rate * 0.25:
                continue

            segment_id = f"{recording['recording_id']}_{idx:04d}"
            split = _stable_split(int(recording["recording_id"]))
            out_path = segments_dir / split / f"{segment_id}.wav"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out_path, clip, target_rate)

            segment_entries.append(
                SegmentEntry(
                    segment_id=segment_id,
                    recording_id=int(recording["recording_id"]),
                    speaker_id=int(segment["speaker_id"]),
                    split=split,
                    audio_path=str(out_path),
                    text=text,
                    start=start,
                    end=end,
                    duration=(end_frame - start_frame) / sample_rate,
                    metadata_path=str(metadata_path),
                    recording_path=str(audio_path),
                )
            )

    return segment_entries


def save_segment_manifest(path: str | Path, segment_entries: list[SegmentEntry]) -> None:
    rows = [asdict(entry) for entry in segment_entries]
    write_csv(path, rows)
