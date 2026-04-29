#!/usr/bin/env python3
"""Download the Josh Talks dataset and build utterance-level manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from joshtalks_assignment.data import (
    build_segment_entries,
    cache_recording_assets,
    load_q1_q2_entries,
    save_segment_manifest,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", default="data/raw/q1_q2_dataset.xlsx")
    parser.add_argument("--source-dir", default="data/interim/source_recordings")
    parser.add_argument("--segments-dir", default="data/processed/q1_q2_segments")
    parser.add_argument("--recordings-manifest", default="data/interim/q1_q2_recordings.json")
    parser.add_argument("--segments-manifest", default="data/processed/q1_q2_segments.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = load_q1_q2_entries(args.sheet)
    cached = cache_recording_assets(entries, args.source_dir)
    write_json(args.recordings_manifest, cached)
    segments = build_segment_entries(cached_recordings=cached, segments_dir=args.segments_dir)
    save_segment_manifest(args.segments_manifest, segments)

    summary = {
        "recordings": len(entries),
        "segments": len(segments),
        "train_segments": sum(segment.split == "train" for segment in segments),
        "validation_segments": sum(segment.split == "validation" for segment in segments),
        "hours_total": round(sum(segment.duration for segment in segments) / 3600, 2),
    }
    write_json("data/interim/q1_q2_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
