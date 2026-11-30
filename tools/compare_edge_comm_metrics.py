#!/usr/bin/env python3
"""Publish a tidy CSV comparing fixed/adaptive and local/MEC metrics."""

from __future__ import annotations

import argparse
import csv
import json
from io import StringIO
from pathlib import Path
from typing import Any, Mapping

from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file


def _flatten(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            result.update(_flatten(item, name))
        elif isinstance(item, (int, float)) or item is None:
            result[name] = item
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", required=True)
    parser.add_argument("--adaptive", required=True)
    parser.add_argument("--local-only", required=True)
    parser.add_argument("--adaptive-mec", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    paths = {
        "FIXED_TRANSMISSION": Path(args.fixed).resolve(strict=True),
        "ADAPTIVE_TRANSMISSION": Path(args.adaptive).resolve(strict=True),
        "LOCAL_ONLY": Path(args.local_only).resolve(strict=True),
        "ADAPTIVE_LOCAL_MEC": Path(args.adaptive_mec).resolve(strict=True),
    }
    flattened = {
        name: _flatten(json.loads(path.read_text(encoding="utf-8")))
        for name, path in paths.items()
    }
    metric_names = sorted({key for values in flattened.values() for key in values})
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["metric", *paths.keys()])
    for metric in metric_names:
        writer.writerow([metric, *[flattened[name].get(metric) for name in paths]])
    exclusive_write_bytes(output / "comparison.csv", buffer.getvalue().encode("utf-8"))
    exclusive_write_json(output / "run_manifest.json", {
        "artifact_type": "edge_comm_v1_comparison",
        "status": "PASS",
        "inputs": {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()},
        "comparison_csv": "comparison.csv",
    })


if __name__ == "__main__":
    main()
