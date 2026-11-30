#!/usr/bin/env python3
"""Publish a no-clobber limited-support successor of perception.v1 JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.io_utils import exclusive_write_json, exclusive_write_jsonl, sha256_file
from final_warning.limited_support_geometry import apply_limited_support_geometry, load_limited_support_geometry
from final_warning.perception_adapter import validate_perception_record


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            except Exception as error:
                raise ValueError(f"invalid strict JSON at line {line_number}") from error
            validate_perception_record(row)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--geometry",
        default="outputs/geometry/limited_support_geometry_v1/limited_support_geometry.json",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.input).resolve(strict=True)
    geometry_path = Path(args.geometry).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    source_before = sha256_file(source)
    rows = load_rows(source)
    geometry = load_limited_support_geometry(geometry_path)
    adapted = [apply_limited_support_geometry(row, geometry) for row in rows]
    for row in adapted:
        validate_perception_record(row)
    if sha256_file(source) != source_before:
        raise RuntimeError("source perception JSONL changed during limited-support application")
    output.mkdir(parents=True)
    count, digest = exclusive_write_jsonl(output / "perception_limited_support.jsonl", adapted)
    reloaded = load_rows(output / "perception_limited_support.jsonl")
    source_ids = [[obj["detection_id"] for obj in row.get("objects", [])] for row in rows]
    output_ids = [[obj["detection_id"] for obj in row.get("objects", [])] for row in reloaded]
    if source_ids != output_ids:
        raise RuntimeError("object identity/order differs after JSONL reload")
    state_counts: dict[str, int] = {}
    warning_reasons: dict[str, int] = {}
    for row in reloaded:
        for key, value in row["limited_support"]["state_counts"].items():
            state_counts[key] = state_counts.get(key, 0) + int(value)
        for warning in row["limited_support"]["warnings"]:
            reason = str(warning["reason"])
            warning_reasons[reason] = warning_reasons.get(reason, 0) + 1
    manifest = {
        "schema": "limited_support_geometry_application.v1",
        "status": "PASS_RESEARCH_ONLY_OBJECTS_PRESERVED",
        "source_perception_jsonl": str(source),
        "source_sha256_before": source_before,
        "source_sha256_after": sha256_file(source),
        "source_unchanged": sha256_file(source) == source_before,
        "geometry": str(geometry_path),
        "geometry_sha256": sha256_file(geometry_path),
        "output": "perception_limited_support.jsonl",
        "output_sha256": digest,
        "frame_count": count,
        "source_object_count": sum(len(row.get("objects", [])) for row in rows),
        "output_object_count": sum(len(row.get("objects", [])) for row in reloaded),
        "deleted_object_count": 0,
        "state_counts": state_counts,
        "warning_reasons": warning_reasons,
        "existing_warnings_modified": False,
        "canonical_geometry_modified": False,
        "runtime_eligible": False,
        "claim_boundary": "Sidecar research assessment only; no operational safe OFF or railway safety claim.",
    }
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
