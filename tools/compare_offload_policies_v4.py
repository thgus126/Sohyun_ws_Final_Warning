#!/usr/bin/env python3
"""Compare LOCAL_ONLY, MEC_ONLY, and ADAPTIVE on completed ns-3 frame metrics."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from io import StringIO
import json
from pathlib import Path
from statistics import mean

from final_warning.communication.contract import load_jsonl
from final_warning.communication.measured_offload import measured_completion_estimate
from final_warning.io_utils import exclusive_write_bytes, exclusive_write_json, sha256_file


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0])
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader(); writer.writerows(rows)
    exclusive_write_bytes(path, buffer.getvalue().encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", required=True)
    parser.add_argument("--condition-dir", required=True)
    parser.add_argument("--processing-profile", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--condition", default="GZIP_CORE_DETAIL")
    parser.add_argument("--stage", action="append")
    parser.add_argument("--percentile", choices=["median_ms", "p95_ms"], default="p95_ms")
    parser.add_argument("--response-size-bytes", type=int, default=512)
    parser.add_argument("--task-deadline-ms", type=float, default=2000.0)
    parser.add_argument("--response-goodput-mbps", type=float)
    args = parser.parse_args()
    analysis = Path(args.analysis_dir).resolve(strict=True)
    condition_dir = Path(args.condition_dir).resolve(strict=True)
    profile_path = Path(args.processing_profile).resolve(strict=True)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    decisions = load_jsonl(condition_dir / "policy_decisions.jsonl")
    descriptors = {
        row["message_id"]: row["source_payload"]["evidence_paths"][0]
        for row in decisions
        if row["source_payload"].get("transport", {}).get("component") in {"CORE", "FULL"}
    }
    frames = [row for row in _csv(analysis / "frame_metrics.csv") if row["condition"] == args.condition]
    if args.stage:
        frames = [row for row in frames if row["stage"] in set(args.stage)]
    if not frames:
        raise ValueError("no matching frame metrics")
    rows: list[dict] = []
    for frame in frames:
        message_id = frame["verification_message_id"]
        if message_id not in descriptors:
            raise KeyError(f"missing descriptor for {message_id}")
        descriptor = descriptors[message_id]
        entry = profile["payload_profiles"].get(descriptor["sha256"])
        if entry is None:
            raise KeyError(f"processing profile lacks {descriptor['sha256']}")
        local_ms = float(entry["local"][args.percentile])
        mec_ms = float(entry["mec"][args.percentile])
        causal_goodput = None if not frame["causal_goodput_mbps"] else float(frame["causal_goodput_mbps"])
        response_goodput = args.response_goodput_mbps or causal_goodput
        handover = frame["causal_handover_active"] not in {"", "0", None}
        queue_ms = 0.0 if not frame["causal_queue_age_ms"] else float(frame["causal_queue_age_ms"])
        core_ready = None if not frame["core_ready_ms"] else float(frame["core_ready_ms"])
        actual_mec = None
        if core_ready is not None and response_goodput is not None and response_goodput > 0:
            response_ms = args.response_size_bytes * 8.0 / (response_goodput * 1000.0)
            actual_mec = core_ready + mec_ms + response_ms
        estimate = measured_completion_estimate(
            input_bytes=int(descriptor["byte_size"]), local_processing_ms=local_ms,
            mec_processing_ms=mec_ms, goodput_mbps=causal_goodput,
            queue_delay_ms=queue_ms, response_size_bytes=args.response_size_bytes,
            task_deadline_ms=args.task_deadline_ms, handover_active=handover,
        )
        for mode in ("LOCAL_ONLY", "MEC_ONLY", "ADAPTIVE"):
            target = "LOCAL" if mode == "LOCAL_ONLY" else "MEC"
            if mode == "ADAPTIVE":
                target = estimate["execution_target"]
            completion = local_ms if target == "LOCAL" else actual_mec
            rows.append({
                "experiment_id": frame["experiment_id"], "stage": frame["stage"],
                "condition": frame["condition"], "scene_id": frame["scene_id"],
                "frame_id": frame["frame_id"], "policy_mode": mode,
                "execution_target": target, "completion_ms": completion,
                "deadline_ms": args.task_deadline_ms,
                "deadline_met": int(completion is not None and completion <= args.task_deadline_ms),
                "evaluable": int(completion is not None),
                "local_processing_ms": local_ms, "mec_processing_ms": mec_ms,
                "observed_core_ready_ms": core_ready,
                "causal_goodput_mbps": causal_goodput,
                "causal_queue_age_ms": queue_ms,
                "causal_handover_active": int(handover),
                "response_goodput_source": "CLI_FIXED" if args.response_goodput_mbps else "CAUSAL_UPLINK_PROXY",
                "processing_profile_status": profile.get("status"),
            })
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["policy_mode"]].append(row)
    summary = []
    for mode, values in sorted(grouped.items()):
        completed = [float(row["completion_ms"]) for row in values if row["completion_ms"] is not None]
        summary.append({
            "policy_mode": mode, "task_count": len(values),
            "evaluable_count": sum(row["evaluable"] for row in values),
            "mec_selection_count": sum(row["execution_target"] == "MEC" for row in values),
            "deadline_success_rate": mean(row["deadline_met"] for row in values),
            "completion_mean_ms": None if not completed else mean(completed),
        })
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    _write(output / "offload_frame_metrics.csv", rows)
    _write(output / "offload_summary.csv", summary)
    exclusive_write_json(output / "run_manifest.json", {
        "artifact_type": "p1_offload_policy_comparison_v4",
        "status": "PASS_RESEARCH_DIAGNOSTIC",
        "analysis_frame_metrics_sha256": sha256_file(analysis / "frame_metrics.csv"),
        "processing_profile_sha256": sha256_file(profile_path),
        "processing_profile_status": profile.get("status"),
        "response_transport_status": "ESTIMATED_NOT_NS3_DOWNLINK_REPLAYED",
        "summary": summary,
        "claim_boundary": (
            "MEC response transfer is estimated and the current MEC profile may be same-host. "
            "This is not remote-MEC or railway-safety performance."
        ),
    })
    print({"status": "PASS_RESEARCH_DIAGNOSTIC", "frames": len(frames), "rows": len(rows)})


if __name__ == "__main__":
    main()
