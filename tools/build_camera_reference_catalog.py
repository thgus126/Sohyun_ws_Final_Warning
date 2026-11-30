#!/usr/bin/env python3
"""Bind explicitly declared clean source images as frame-level references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.io_utils import exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--confirm-source-images-clean",
        action="store_true",
        help="Required acknowledgement; this tool cannot infer that source images are clean.",
    )
    args = parser.parse_args()
    if not args.confirm_source_images_clean:
        raise ValueError("--confirm-source-images-clean is required")
    source = Path(args.input).resolve(strict=True)
    references = []
    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            candidates = [
                item for item in record.get("evidence", [])
                if item.get("kind") == "SOURCE_IMAGE_REFERENCE"
                and item.get("generation_status") == "REFERENCED_EXISTING"
            ]
            if len(candidates) != 1:
                raise ValueError(f"line {line_number} does not contain exactly one source image")
            path = Path(candidates[0]["path"]).resolve(strict=True)
            references.append({
                "scene_id": str(record["identity"]["scene_id"]),
                "frame_id": str(record["identity"]["frame_id"]),
                "path": str(path),
                "kind": "FRAME_ALIGNED_CONFIRMED_CLEAN_RESEARCH_REFERENCE",
                "sha256": sha256_file(path),
                "byte_size": path.stat().st_size,
            })
    exclusive_write_json(Path(args.output), {
        "schema": "camera_reference_catalog.v1",
        "status": "USER_OR_WORKFLOW_CONFIRMED_SOURCE_IMAGES_CLEAN",
        "source_jsonl": str(source),
        "source_jsonl_sha256": sha256_file(source),
        "references": references,
        "claim_boundary": (
            "Frame-aligned clean research references. Identity comparisons are "
            "pipeline smoke tests, not independent camera-condition evaluation."
        ),
    })


if __name__ == "__main__":
    main()

