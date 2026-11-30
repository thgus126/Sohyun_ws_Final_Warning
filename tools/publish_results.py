#!/usr/bin/env python3
"""Publish human-readable tables/plots without inventing unavailable metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def _loss_plot(epochs: list[int], losses: list[float], path: Path) -> None:
    width, height = 1200, 675
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    margin = 90
    draw.line((margin, margin, margin, height - margin), fill="#23384d", width=3)
    draw.line((margin, height - margin, width - margin, height - margin), fill="#23384d", width=3)
    if epochs:
        low, high = min(losses), max(losses)
        span = max(high - low, 1e-8)
        points = []
        for epoch, loss in zip(epochs, losses, strict=True):
            x = margin + (epoch - min(epochs)) / max(1, max(epochs) - min(epochs)) * (width - 2 * margin)
            y = height - margin - (loss - low) / span * (height - 2 * margin)
            points.append((x, y))
        if len(points) == 1:
            draw.ellipse((points[0][0] - 4, points[0][1] - 4, points[0][0] + 4, points[0][1] + 4), fill="#1769aa")
        else:
            draw.line(points, fill="#1769aa", width=5)
        draw.text((margin, 28), f"Training loss | min={low:.4f}, max={high:.4f}", fill="#10263a")
    draw.text((width // 2 - 25, height - 48), "Epoch", fill="#10263a")
    image.save(path, optimize=True)


def _metric_plot(values: list[float | None], status: str, path: Path) -> None:
    width, height = 1200, 675
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 30), status, fill="#10263a")
    if any(value is None for value in values):
        draw.text((380, 300), "NOT EVALUABLE - PENDING HUMAN REVIEW", fill="#b26a00")
    else:
        baseline = 570
        positions = ((260, "Alarm F1", "#1769aa", 0.90), (720, "Joint Success@1m", "#00a6a6", 0.80))
        for value, (left, label, color, target) in zip(values, positions, strict=True):
            assert value is not None
            top = baseline - int(float(value) * 450)
            draw.rectangle((left, top, left + 260, baseline), fill=color)
            draw.text((left + 85, top - 28), f"{float(value):.3f}", fill="#10263a")
            draw.text((left + 55, baseline + 18), label, fill="#10263a")
            target_y = baseline - int(target * 450)
            draw.line((left - 20, target_y, left + 280, target_y), fill="#d33", width=3)
        draw.line((100, baseline, 1100, baseline), fill="#23384d", width=3)
    image.save(path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    history_path = Path(args.history).resolve(strict=True)
    metrics_path = Path(args.metrics).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    with history_path.open(encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    names = ["alarm_f1", "joint_object_location_success_at_1m"]
    if any(metrics.get(name) is None for name in names):
        status = "NOT_EVALUABLE_PENDING_HUMAN_REVIEW"
    else:
        status = str(metrics.get("evaluation_status", "PSEUDO_LABEL_DIAGNOSTIC_ONLY"))
    with (output / "metrics_table.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["evaluation_status", "metric", "value"])
        for name in names:
            writer.writerow([status, name, metrics.get(name)])
    epochs = [int(row["epoch"]) for row in history]
    loss = [float(row["train_loss"]) for row in history]
    _loss_plot(epochs, loss, output / "training_loss.png")
    values = [metrics.get(name) for name in names]
    _metric_plot(values, status, output / "metric_summary.png")
    report = f"""# Result summary

Evaluation status: `{status}`

| Metric | Value |
|---|---:|
| Alarm F1 | {metrics.get('alarm_f1')} |
| Joint Object-Location Success@1m | {metrics.get('joint_object_location_success_at_1m')} |

Only these two metrics are final-facing. Any other values in training logs are
debug diagnostics. This remains a research result and not an operational safety
claim.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "artifact_type": "human_readable_two_metric_result_package",
        "status": status,
        "history_sha256": sha256_file(history_path),
        "metrics_sha256": sha256_file(metrics_path),
        "files": {name: sha256_file(output / name) for name in ("metrics_table.csv", "training_loss.png", "metric_summary.png", "report.md")},
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
