#!/usr/bin/env python3
"""Publish a no-clobber camera-state successor of perception JSONL."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import yaml

from final_warning.camera_state import apply_camera_state
from final_warning.io_utils import exclusive_write_json, exclusive_write_jsonl, sha256_file
from final_warning.perception_adapter import validate_perception_record


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                raise ValueError(f"invalid JSON at line {line_number}") from exc
            validate_perception_record(row)
            rows.append(row)
    return rows


def _load_catalog(path: Path) -> dict[tuple[str, str], dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != "camera_reference_catalog.v1":
        raise ValueError("invalid camera reference catalog schema")
    result = {}
    for row in document.get("references", []):
        key = (str(row["scene_id"]), str(row["frame_id"]))
        if key in result:
            raise ValueError(f"duplicate camera reference key: {key}")
        result[key] = {"path": str(Path(row["path"]).resolve(strict=True)), "kind": row["kind"]}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--reference-catalog", required=True)
    parser.add_argument("--config", default="configs/communication/camera_state_v1.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = Path(args.input).resolve(strict=True)
    source_before = sha256_file(source)
    catalog_path = Path(args.reference_catalog).resolve(strict=True)
    config_path = Path(args.config).resolve(strict=True)
    config_document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    outputs, summary = apply_camera_state(
        _load_jsonl(source),
        config=config_document["classifier"],
        references=_load_catalog(catalog_path),
        output_run_id=args.run_id,
    )
    source_after = sha256_file(source)
    if source_before != source_after:
        raise RuntimeError("source perception JSONL changed during camera-state grading")
    output = Path(args.output).resolve(strict=False)
    output.mkdir(parents=True, exist_ok=False)
    count, digest = exclusive_write_jsonl(output / "perception_camera_state.jsonl", outputs)
    exclusive_write_json(output / "run_manifest.json", {
        "schema": "camera_state_run.v1",
        "status": "PASS_DRAFT_REFERENCE_BOUND_CAMERA_STATE",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_jsonl": str(source),
        "source_sha256_before": source_before,
        "source_sha256_after": source_after,
        "source_unchanged": source_before == source_after,
        "reference_catalog": str(catalog_path),
        "reference_catalog_sha256": sha256_file(catalog_path),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "output_jsonl": "perception_camera_state.jsonl",
        "output_row_count": count,
        "output_sha256": digest,
        "summary": summary,
    })
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

