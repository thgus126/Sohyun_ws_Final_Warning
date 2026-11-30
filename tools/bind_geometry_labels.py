#!/usr/bin/env python3
"""Replay raw OS2 proposals and bind deterministic zone labels after approval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from final_warning.background import load_static_background
from final_warning.config import load_project_config
from final_warning.data import DatasetAccessGuard, build_sync_roster
from final_warning.io_utils import content_sha256, exclusive_write_json, exclusive_write_jsonl, sha256_file
from final_warning.lidar import class_agnostic_proposals, raw_geometry_digest
from final_warning.risk import load_geometry, polygon_intersects, proposal_footprint_track
from final_warning.contracts import GeometryApproval


def _jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--cache-index", required=True)
    parser.add_argument("--geometry-receipt", required=True)
    parser.add_argument("--static-background", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frozen-model-receipt")
    args = parser.parse_args()
    if args.split == "test" and not args.frozen_model_receipt:
        raise PermissionError("test geometry binding requires a frozen-model receipt")
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)
    geometry_path = Path(args.geometry_receipt).resolve(strict=True)
    geometry = load_geometry(geometry_path)
    if geometry.approval is not GeometryApproval.APPROVED:
        raise PermissionError("geometry receipt is not APPROVED")
    background_path = Path(args.static_background).resolve(strict=True)
    background = load_static_background(background_path)
    annotation_path = Path(args.annotations).resolve(strict=True)
    cache_path = Path(args.cache_index).resolve(strict=True)
    frames = _jsonl(annotation_path)
    cache_rows = _jsonl(cache_path)
    if any(frame.get("split") != args.split for frame in frames) or any(row.get("split") != args.split for row in cache_rows):
        raise ValueError("split mismatch in annotation/cache inputs")
    cache_by_frame: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in cache_rows:
        cache_by_frame.setdefault((str(row["sequence"]), str(row["sync_frame"])), []).append(row)
    roster, split_summary = build_sync_roster(config)
    roster_by_key = {(row.sequence, row.sync_frame): row for row in roster if row.split == args.split}
    stage = {"train": "train", "val": "validation", "test": "final_test"}[args.split]
    guard = DatasetAccessGuard(roster, stage)  # type: ignore[arg-type]
    object_labels: list[dict[str, object]] = []
    frame_labels: list[dict[str, object]] = []
    geometry_config = config.raw["geometry"]
    for frame in frames:
        key = (str(frame["sequence"]), str(frame["sync_frame"]))
        source = roster_by_key[key]
        points = guard.load_lidar(source.lidar_path)
        result = class_agnostic_proposals(
            points,
            frame_key=f"{key[0]}/{key[1]}",
            x_range=tuple(geometry_config["x_range_m"]),
            y_range=tuple(geometry_config["y_range_m"]),
            z_range=tuple(geometry_config["z_range_m"]),
            min_points=int(geometry_config["min_proposal_points"]),
            ground_clearance_m=float(geometry_config["ground_clearance_m"]),
        )
        proposal_map = {proposal.proposal_id: proposal for proposal in result.proposals}
        raw_intrusion = {
            proposal.proposal_id: polygon_intersects(proposal_footprint_track(proposal, geometry), geometry.core_polygon_xy)
            for proposal in result.proposals
        }
        static = {
            proposal.proposal_id: background.is_static_proposal(
                proposal.center_os2_m, points[proposal.raw_indices]
            )
            for proposal in result.proposals
        }
        risk_candidate = {
            proposal.proposal_id: raw_intrusion[proposal.proposal_id] and not static[proposal.proposal_id]
            for proposal in result.proposals
        }
        for row in cache_by_frame.get(key, []):
            proposal_id = str(row["proposal_id"])
            if proposal_id not in proposal_map:
                raise RuntimeError(f"proposal replay mismatch: {proposal_id}")
            object_labels.append({
                "object_id": row["object_id"],
                "proposal_id": proposal_id,
                "sequence": key[0],
                "sync_frame": key[1],
                "split": args.split,
                "alarm_target": int(risk_candidate[proposal_id]),
                "raw_core_intersection": bool(raw_intrusion[proposal_id]),
                "static_background": bool(static[proposal_id]),
                "label_source": "DETERMINISTIC_RAW_XYZ_APPROVED_CORE_INTERSECTION_AFTER_TRAIN_STATIC_BACKGROUND",
            })
        frame_labels.append({
            "sequence": key[0],
            "sync_frame": key[1],
            "split": args.split,
            "alarm_target": int(any(risk_candidate.values())),
            "proposal_count": len(result.proposals),
            "raw_intruding_proposal_count": sum(raw_intrusion.values()),
            "static_background_proposal_count": sum(static.values()),
            "risk_candidate_intruding_proposal_count": sum(risk_candidate.values()),
            "raw_geometry_digest": raw_geometry_digest(points, result.proposals),
        })
    object_count, object_sha = exclusive_write_jsonl(output / "object_labels.jsonl", object_labels)
    frame_count, frame_sha = exclusive_write_jsonl(output / "frame_labels.jsonl", frame_labels)
    manifest = {
        "schema_version": 1,
        "artifact_type": "approved_geometry_raw_replay_labels",
        "status": "PASS_APPROVED_GEOMETRY_LABEL_BINDING",
        "split": args.split,
        "object_count": object_count,
        "frame_count": frame_count,
        "positive_object_count": sum(int(row["alarm_target"]) for row in object_labels),
        "positive_frame_count": sum(int(row["alarm_target"]) for row in frame_labels),
        "geometry_receipt_sha256": sha256_file(geometry_path),
        "static_background_sha256": sha256_file(background_path),
        "annotations_sha256": sha256_file(annotation_path),
        "cache_index_sha256": sha256_file(cache_path),
        "object_labels_sha256": object_sha,
        "frame_labels_sha256": frame_sha,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "test_payload_access_count": sum(item["split"] == "test" for item in guard.access_log),
        "semantic_values_used_for_physical_label": False,
        "static_background_semantic_values_used": False,
        "claim_boundary": "Deterministic geometry/background labels are not human object ground truth or safety validation.",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
