#!/usr/bin/env python3
"""Train sequence-exclusive LightGBM delivery-latency quantile models."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

from final_warning.communication.evidence_policy_v2 import (
    DELIVERY_FEATURES,
    LightGBMQuantileBundle,
    quantile_key,
)
from final_warning.io_utils import exclusive_write_json


def _read(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _materialize(rows: list[dict[str, str]], target: str) -> list[dict[str, object]]:
    result = []
    for index, row in enumerate(rows, 2):
        parsed: dict[str, object] = {}
        for feature in DELIVERY_FEATURES:
            value = row.get(feature, "")
            parsed[feature] = None if value in {"", "null", "None"} else float(value)
        parsed[target] = float(row[target])
        if not math.isfinite(float(parsed[target])) or float(parsed[target]) < 0:
            raise ValueError(f"invalid target at CSV row {index}")
        result.append(parsed)
    return result


def _pinball(y: np.ndarray, prediction: np.ndarray, quantile: float) -> float:
    error = y - prediction
    return float(np.mean(np.maximum(quantile * error, (quantile - 1.0) * error)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-csv", required=True)
    parser.add_argument("--config", default="configs/communication/evidence_policy_v2.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sequence-column", default="scene_id")
    parser.add_argument("--train-sequence", action="append", required=True)
    parser.add_argument("--validation-sequence", action="append", required=True)
    args = parser.parse_args()

    train_sequences = set(args.train_sequence)
    validation_sequences = set(args.validation_sequence)
    if train_sequences & validation_sequences:
        raise ValueError("train/validation sequence sets overlap")
    rows = _read(Path(args.samples_csv).resolve(strict=True))
    train_raw = [row for row in rows if row.get(args.sequence_column) in train_sequences]
    validation_raw = [row for row in rows if row.get(args.sequence_column) in validation_sequences]
    if not train_raw or not validation_raw:
        raise ValueError("both sequence-exclusive partitions must be non-empty")

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_config = config["delivery_quantile_model"]
    target = str(model_config["target"])
    train = _materialize(train_raw, target)
    validation = _materialize(validation_raw, target)
    bundle = LightGBMQuantileBundle.fit(
        train,
        target_key=target,
        quantiles=model_config["quantiles"],
        params=model_config["parameters"],
    )
    output = Path(args.output).resolve(strict=False)
    manifest = bundle.save(output)
    y = np.asarray([row[target] for row in validation], dtype=np.float64)
    metrics = {}
    for quantile in bundle.quantiles:
        predictions = np.asarray([
            bundle.predict({name: row[name] for name in DELIVERY_FEATURES})[quantile_key(quantile)]
            for row in validation
        ])
        metrics[quantile_key(quantile)] = {
            "pinball_loss_ms": _pinball(y, predictions, quantile),
            "empirical_coverage": float(np.mean(y <= predictions)),
        }
    exclusive_write_json(output / "validation_report.json", {
        "schema": "delivery_quantile_validation.v1",
        "train_sequences": sorted(train_sequences),
        "validation_sequences": sorted(validation_sequences),
        "sequence_overlap": [],
        "train_rows": len(train),
        "validation_rows": len(validation),
        "metrics": metrics,
        "model_manifest": manifest,
    })
    print(json.dumps({"output": str(output), "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()

