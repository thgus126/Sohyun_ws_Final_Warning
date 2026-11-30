#!/usr/bin/env python3
"""Train-split synthetic dirt/frost diagnostic for camera_state.v1."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from final_warning.camera_state import compare_camera_images, label_from_visual_score
from final_warning.io_utils import exclusive_write_json


def _relocate(path_text: str, project: Path) -> Path:
    path = Path(path_text)
    if path.is_file():
        return path.resolve()
    parts = path.parts
    if "Sohyun_ws_Final_Warning" in parts:
        suffix = parts[parts.index("Sohyun_ws_Final_Warning") + 1:]
        candidate = project.joinpath(*suffix)
    elif "Sohyun_Dataset" in parts:
        suffix = parts[parts.index("Sohyun_Dataset") + 1:]
        candidate = project.parent / "Sohyun_Dataset" / Path(*suffix)
    else:
        raise FileNotFoundError(path)
    return candidate.resolve(strict=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", default="configs/communication/camera_state_v1.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-per-condition", type=int, default=100)
    args = parser.parse_args()
    project = Path.cwd().resolve()
    config_path = Path(args.config).resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["classifier"]
    selected: dict[str, list[dict]] = {}
    with Path(args.manifest).resolve(strict=True).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train" or row["condition"] not in {"dirt_severe", "frost_severe"}:
                continue
            selected.setdefault(row["condition"], []).append(row)
    output_rows = []
    for condition, rows in sorted(selected.items()):
        if args.max_per_condition <= 0:
            raise ValueError("max-per-condition must be positive")
        indices = np.linspace(0, len(rows) - 1, min(args.max_per_condition, len(rows)), dtype=int)
        for index in indices.tolist():
            row = rows[index]
            current = _relocate(row["occluded_rgb_path"], project)
            reference = _relocate(row["clean_rgb_path"], project)
            signals = compare_camera_images(current, reference, config=config)
            score = float(signals["visual_condition_score"])
            output_rows.append({
                "scene_id": row["scene_id"],
                "frame_id": row["frame_id"],
                "condition": condition,
                "expected_label": "DEGRADED",
                "predicted_label": label_from_visual_score(score, config),
                "visual_condition_score": score,
            })
    output = Path(args.output).resolve(strict=False)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "synthetic_diagnostics.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    condition_summary = {}
    for condition in sorted(selected):
        rows = [item for item in output_rows if item["condition"] == condition]
        scores = np.asarray([item["visual_condition_score"] for item in rows], dtype=float)
        condition_summary[condition] = {
            "count": len(rows),
            "degraded_count": sum(item["predicted_label"] == "DEGRADED" for item in rows),
            "label_counts": {
                label: sum(item["predicted_label"] == label for item in rows)
                for label in ("CLEAN", "PARTIAL", "DEGRADED")
            },
            "score_min_median_p95_max": [
                float(scores.min()), float(np.median(scores)),
                float(np.percentile(scores, 95)), float(scores.max()),
            ],
        }
    exclusive_write_json(output / "summary.json", {
        "schema": "camera_state_synthetic_diagnostic.v1",
        "split_used": "train",
        "test_payload_access": 0,
        "validation_payload_access": 0,
        "sample_count": len(output_rows),
        "conditions": condition_summary,
        "status": "TRAIN_SYNTHETIC_DIAGNOSTIC_ONLY",
    })
    print(json.dumps(condition_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

