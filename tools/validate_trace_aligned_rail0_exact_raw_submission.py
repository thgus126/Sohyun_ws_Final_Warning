#!/usr/bin/env python3
"""Validate trace-aligned rail0 review and replay every exact raw OS2 row."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


DECISIONS = {"ACCEPTED_RAIL_HEAD", "REJECTED_NOT_RAIL_HEAD", "UNCERTAIN", "UNOBSERVABLE"}


def main() -> None:
    parser = argparse.ArgumentParser()
    root = "outputs/human_review/trace_aligned_rail0_exact_raw_review_v1"
    parser.add_argument("--protocol", default=f"{root}/protocol.json")
    parser.add_argument("--points", default=f"{root}/points.json")
    parser.add_argument("--submission", default=f"{root}/trace_aligned_rail0_exact_raw_submission.json")
    parser.add_argument("--output", default=f"{root}/submission_validation.json")
    args = parser.parse_args()

    paths = {
        name: Path(value).resolve(strict=True)
        for name, value in {
            "protocol": args.protocol,
            "points": args.points,
            "submission": args.submission,
        }.items()
    }
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)

    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    payload = json.loads(paths["points"].read_text(encoding="utf-8"))
    submission = json.loads(paths["submission"].read_text(encoding="utf-8"))

    if submission.get("schema") != protocol.get("schema"):
        raise ValueError("schema mismatch")
    if submission.get("protocol_id") != protocol.get("protocol_id"):
        raise ValueError("protocol id mismatch")
    if submission.get("protocol_sha256") != protocol.get("logical_sha256"):
        raise ValueError("protocol logical SHA mismatch")
    if content_sha256(payload) != protocol.get("point_payload_sha256"):
        raise ValueError("current point payload does not match protocol")
    if submission.get("point_payload_sha256") != protocol.get("point_payload_sha256"):
        raise ValueError("submission point payload SHA mismatch")
    if submission.get("decision") != "SUBMITTED_FOR_RAW_REPLAY":
        raise ValueError("submission is not final")
    if not str(submission.get("reviewer_id", "")).strip():
        raise ValueError("reviewer id is required")
    if any(
        submission.get("confirmations", {}).get(name) is not True
        for name in protocol["required_confirmations"]
    ):
        raise ValueError("all confirmations are required")

    rows = {row["recommendation_id"]: row for row in payload["recommendations"]}
    decisions = submission.get("recommendations", {})
    if set(decisions) != set(rows):
        raise ValueError("submission recommendation inventory differs")

    counts = {name: 0 for name in sorted(DECISIONS)}
    sources: dict[str, dict[str, object]] = {}
    accepted = []
    for recommendation_id, row in rows.items():
        decision = str(decisions[recommendation_id].get("decision", ""))
        if decision not in DECISIONS:
            raise ValueError(f"invalid decision: {recommendation_id}")
        counts[decision] += 1

        source = Path(row["source_lidar_path"]).resolve(strict=True)
        cloud = np.load(source, allow_pickle=False)
        if cloud.dtype != np.float32 or cloud.ndim != 2 or cloud.shape[1] != 4:
            raise ValueError(f"invalid OS2 payload: {source}")
        raw_row = int(row["source_raw_row_index"])
        expected = np.asarray(row["point_os2_m"], dtype=np.float64)
        if (
            raw_row < 0
            or raw_row >= len(cloud)
            or not np.array_equal(cloud[raw_row, :3].astype(np.float64), expected)
        ):
            raise ValueError(f"exact raw replay mismatch: {recommendation_id}")
        sources[str(source)] = {
            "sha256": sha256_file(source),
            "size_bytes": source.stat().st_size,
        }
        if decision == "ACCEPTED_RAIL_HEAD":
            accepted.append(
                {
                    "recommendation_id": recommendation_id,
                    "station_index": int(row["station_index"]),
                    "point_os2_m": row["point_os2_m"],
                    "source_frame_id": row["source_frame_id"],
                    "source_raw_row_index": raw_row,
                }
            )

    report = {
        "schema": "trace_aligned_rail0_exact_raw_submission_validation.v1",
        "status": "PASS_STRUCTURE_AND_EXACT_RAW_REPLAY",
        "reviewer_id": submission["reviewer_id"],
        "decision_counts": counts,
        "accepted_count": len(accepted),
        "accepted_points": accepted,
        "exact_raw_replayed_count": len(rows),
        "source_file_count": len(sources),
        "source_files": sources,
        "protocol_file_sha256": sha256_file(paths["protocol"]),
        "points_file_sha256": sha256_file(paths["points"]),
        "submission_file_sha256": sha256_file(paths["submission"]),
        "canonical_geometry_or_calibration_modified": False,
        "runtime_eligible": False,
        "next_step": (
            "Combine accepted rail0 points with the separately reviewed corrected rail1 points, "
            "then evaluate count, span, common support, parallelism, gauge, and residual gates."
        ),
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output, report)
    print(
        json.dumps(
            {
                "output": str(output),
                "status": report["status"],
                "counts": counts,
                "accepted_count": len(accepted),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
