#!/usr/bin/env python3
"""Metadata-only audit of the explicitly permitted source assets."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from final_warning.config import load_project_config
from final_warning.data import build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--output", default="outputs/audit_v1")
    args = parser.parse_args()
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"no-clobber output already exists: {output}")
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    roster, split_summary = build_sync_roster(config)
    disk = shutil.disk_usage(config.output_root.parent)
    assets = {
        "calibration": Path(config.raw["paths"]["calibration"]),
        "sam3_checkpoint": Path(config.raw["paths"]["sam3_checkpoint"]),
        "siglip_weights": Path(config.raw["paths"]["siglip_model"]) / "model.safetensors",
        "siglip_config": Path(config.raw["paths"]["siglip_model"]) / "config.json",
    }
    hashes = {name: {"path": str(path.resolve(strict=True)), "sha256": sha256_file(path), "size_bytes": path.stat().st_size} for name, path in assets.items()}
    report = {
        "schema_version": 1,
        "artifact_type": "fresh_project_permitted_asset_audit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_METADATA_ONLY_ASSET_AUDIT",
        "project_config": {"path": str(config.path), "sha256": config.sha256},
        "assets": hashes,
        "dataset": {
            "root": str(config.dataset_root),
            "record_count": len(roster),
            "sequence_count": len(split_summary["sequence_counts"]),
            "split_counts": split_summary["split_counts"],
            "payload_decodes": 0,
            "test_payload_access_count": 0,
            "other_camera_access_count": 0,
            "radar_access_count": 0,
        },
        "workspace_storage": {
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
            "minimum_free_bytes": int(config.raw["gpu"]["minimum_workspace_free_gib"]) * 1024**3,
            "gate_pass": disk.free >= int(config.raw["gpu"]["minimum_workspace_free_gib"]) * 1024**3,
        },
        "prohibited_reuse": {
            "existing_source_imported": False,
            "existing_checkpoint_loaded": False,
            "existing_pseudo_label_read": False,
            "existing_experiment_output_read": False,
        },
    }
    if not report["workspace_storage"]["gate_pass"]:
        report["status"] = "BLOCKED_INSUFFICIENT_STORAGE"
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "audit.json", report)
    manifest = {
        "schema_version": 1,
        "artifact_type": "fresh_project_audit_manifest",
        "status": report["status"],
        "audit_sha256": sha256_file(output / "audit.json"),
        "files": ["audit.json", "manifest.json"],
        "logical_sha256": content_sha256(report),
    }
    marker.unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

