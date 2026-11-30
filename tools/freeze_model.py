#!/usr/bin/env python3
"""Freeze a validation-selected checkpoint and threshold before test access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest_path = Path(args.training_manifest).resolve(strict=True)
    checkpoint_path = Path(args.checkpoint).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS_TRAINING_PSEUDO_LABEL_DIAGNOSTIC_ONLY":
        raise ValueError("training manifest is not complete")
    if manifest.get("best_checkpoint_sha256") != sha256_file(checkpoint_path):
        raise ValueError("checkpoint is not the bound best validation checkpoint")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    receipt = {
        "schema_version": 1,
        "artifact_type": "final_model_and_validation_threshold_freeze_receipt",
        "status": "FROZEN_FOR_ONE_SHOT_TEST",
        "architecture_revision": manifest["revision"],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "alarm_threshold": float(checkpoint["alarm_threshold"]),
        "training_manifest_sha256": sha256_file(manifest_path),
        "geometry_receipt_sha256": checkpoint["metadata"]["geometry_receipt_sha256"],
        "static_background_sha256": checkpoint["metadata"]["static_background_sha256"],
        "selection_source": "VALIDATION_ONLY",
        "test_payload_access_before_this_receipt": 0,
        "test_runs_authorized": 1,
        "claim_boundary": "Freeze receipt authorizes one test pass; formal metrics still require human-reviewed test ground truth.",
    }
    receipt["logical_sha256"] = content_sha256(receipt)
    exclusive_write_json(output, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
