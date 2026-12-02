#!/usr/bin/env python3
"""Build the immutable server-to-local communication interface freeze-v1."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

from final_warning.communication.evidence_bundle_v3 import (
    ACTION_IDS,
    DELIVERY_FEATURES,
    PPO_OBSERVATION_FEATURES,
    action_mapping_document,
    feature_schema_document,
)
from final_warning.communication.freeze_v1 import (
    BUNDLE_SCHEMA,
    CATALOG_SCHEMA,
    DEADLINE_SOURCE,
    ROLES,
    TIME_BASIS,
    sha256_file,
    validate_bundle,
    validate_catalog,
)
from final_warning.io_utils import (
    canonical_json_bytes,
    exclusive_write_bytes,
    exclusive_write_json,
    exclusive_write_jsonl,
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _source_rows(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = catalog.get("evidence")
    if not isinstance(rows, list):
        raise ValueError("source catalog has no evidence list")
    result = {str(row["evidence_id"]): row for row in rows}
    if set(result) != set(ROLES):
        raise ValueError("source catalog must contain E0--E4")
    return result


def _resolve_descriptor(descriptor: Mapping[str, Any], root: Path) -> Path:
    path = Path(str(descriptor.get("relative_path") or descriptor.get("path")))
    if not path.is_absolute():
        path = root / path
    path = path.resolve(strict=True)
    if descriptor.get("byte_size") is not None and path.stat().st_size != int(descriptor["byte_size"]):
        raise ValueError(f"source size mismatch: {path}")
    if descriptor.get("sha256") is not None and sha256_file(path) != descriptor["sha256"]:
        raise ValueError(f"source digest mismatch: {path}")
    return path


def _copy(source: Path, root: Path, relative: str) -> dict[str, Any]:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    shutil.copy2(source, target)
    return {
        "path": relative,
        "byte_size": target.stat().st_size,
        "sha256": sha256_file(target),
    }


def _tree(root: Path, excluded: set[str] | None = None) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted(value for value in root.rglob("*") if value.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in (excluded or set()):
            continue
        result[relative] = {"byte_size": path.stat().st_size, "sha256": sha256_file(path)}
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-bundle", required=True)
    parser.add_argument("--e3-benchmark", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-id", default="perception-communication-freeze-v1")
    parser.add_argument("--trigger-time-ms", required=True, type=float)
    args = parser.parse_args()
    if args.trigger_time_ms < 0:
        raise ValueError("trigger time must be non-negative")

    source_bundle = Path(args.source_bundle).resolve(strict=True)
    source_catalog_path = source_bundle / "evidence_catalog.json"
    source_catalog = _load_json(source_catalog_path)
    source_rows = _source_rows(source_catalog)
    benchmark_path = Path(args.e3_benchmark).resolve(strict=True)
    benchmark = _load_json(benchmark_path)
    if benchmark.get("schema") != "e3_standalone_encoding_benchmark.v1":
        raise ValueError("unexpected E3 benchmark schema")
    if benchmark.get("source_bundle_manifest_sha256") != sha256_file(source_bundle / "e3_bundle_manifest.json"):
        raise ValueError("E3 benchmark is not bound to this source bundle")
    if int(benchmark.get("sealed_test_payload_access_count", -1)) != 0:
        raise ValueError("E3 benchmark accessed sealed test payload")

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"no-clobber output exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    try:
        artifacts: dict[str, dict[str, Any]] = {}
        for evidence_id in ("E0", "E1", "E2"):
            descriptor = source_rows[evidence_id].get("artifact")
            if not isinstance(descriptor, Mapping):
                raise ValueError(f"source {evidence_id} has no artifact")
            source = _resolve_descriptor(descriptor, source_bundle)
            artifacts[evidence_id] = _copy(source, work, f"payloads/{evidence_id}/v1/{source.name}")

        canonical_e3 = benchmark.get("canonical_artifact")
        if not isinstance(canonical_e3, Mapping):
            raise ValueError("benchmark has no canonical E3 artifact")
        e3_source = _resolve_descriptor(canonical_e3, benchmark_path.parent)
        artifacts["E3"] = _copy(e3_source, work, "payloads/E3/v1/standalone_clip.mp4")

        e4_descriptor = source_rows["E4"].get("review_artifact_not_stream_accounting")
        if not isinstance(e4_descriptor, Mapping):
            raise ValueError("source E4 has no replay artifact")
        e4_source = _resolve_descriptor(e4_descriptor, source_bundle)
        artifacts["E4"] = _copy(e4_source, work, "payloads/E4/v1/best_effort_replay.mp4")

        trigger = float(args.trigger_time_ms)
        e3_ready_offset = float(benchmark["readiness_contract"]["ready_offset_ms"])
        versions = []
        formats = {
            "E0": source_rows["E0"]["format"],
            "E1": source_rows["E1"]["format"],
            "E2": source_rows["E2"]["format"],
            "E3": "H264_MP4_STANDALONE",
            "E4": "H264_MP4_REPLAY_SOURCE_BEST_EFFORT",
        }
        for evidence_id in ROLES:
            if evidence_id == "E0":
                offset = 0.0
                timing_source = "EVENT_TRIGGER_OUTPUT_READY"
            elif evidence_id == "E3":
                offset = e3_ready_offset
                timing_source = "CAPTURE_DURATION_PLUS_MEASURED_STANDALONE_ENCODE_P95"
            else:
                offset = float(source_rows[evidence_id].get("materialization_ms") or 0.0)
                timing_source = "SOURCE_MATERIALIZATION_MEASUREMENT_REUSED"
            artifact = artifacts[evidence_id]
            versions.append({
                "evidence_id": evidence_id,
                "version": 1,
                "evidence_key": f"{evidence_id}@1",
                "ready_time_ms": trigger + offset,
                "ready_offset_ms": offset,
                "timing_source": timing_source,
                "status": "STREAM_AVAILABLE_REPLAY_ONLY" if evidence_id == "E4" else "READY",
                "selection_role": ROLES[evidence_id],
                "actual_bytes": artifact["byte_size"],
                "format": formats[evidence_id],
                "codec_dependencies": [],
                "supersedes_evidence_key": None,
                "artifact": artifact,
                "source_status": source_rows[evidence_id]["status"],
            })

        event_id = str(source_catalog["identity"]["event_id"])
        scene_id = str(source_catalog["identity"]["scene_id"])
        catalog = {
            "schema": CATALOG_SCHEMA,
            "identity": {"run_id": args.run_id, "scene_id": scene_id, "event_id": event_id},
            "time": {
                "time_basis": TIME_BASIS,
                "trigger_time_ms": trigger,
                "decision_time_ms": None,
                "deadline_source": DEADLINE_SOURCE,
                "verification_deadline_time_ms": None,
                "deadline_status": "PENDING_NS3_RUNTIME_RESOLUTION",
            },
            "trigger": dict(source_catalog.get("trigger", {})),
            "camera_state": dict(source_catalog["camera_state"]),
            "channel": {"status": "TO_BE_OBSERVED_BY_LOCAL_NS3_AT_DECISION_TIME"},
            "evidence_versions": versions,
            "policy_gate": "DISALLOW_POLICY_ACTION_UNTIL_NS3_DEADLINE_IS_RESOLVED",
            "claim_boundary": (
                "Frozen research replay interface only; no operational railway-safety or LTE-R claim."
            ),
        }
        validate_catalog(catalog, work)

        scenario_requirements = {
            "schema": "scenario_kinematics_requirements.v1",
            "time_basis": TIME_BASIS,
            "deadline_source": DEADLINE_SOURCE,
            "deadline_status": "PENDING_NS3_RUNTIME_RESOLUTION",
            "verification_deadline_time_ms": None,
            "required_runtime_inputs": [
                "train_along_track_position_m",
                "conflict_point_along_track_m",
                "train_speed_mps",
                "braking_profile_id",
                "reaction_or_command_latency_s",
                "brake_deceleration_mps2",
                "safety_margin_m",
                "reader_decision_time_s",
            ],
            "required_runtime_outputs": [
                "verification_deadline_time_ms",
                "deadline_calculation_version",
                "deadline_input_snapshot",
            ],
            "runtime_rules": [
                "Resolve one absolute deadline before policy inference.",
                "Do not persist a made-up deadline when any required input is missing.",
                "Transmit E0 immediately even when the deadline is unavailable or already passed.",
                "E1 remains a fixed fallback; PPO selects only E2/E3.",
            ],
        }
        features = feature_schema_document()
        features["deadline_resolution_gate"] = (
            "deadline_slack_ms is computed only after ns-3 resolves the absolute runtime deadline"
        )
        actions = action_mapping_document()
        policy = {
            "schema": "evidence_policy_contract.freeze.v1",
            "time_basis": TIME_BASIS,
            "deadline_source": DEADLINE_SOURCE,
            "policy_inference_gate": "DEADLINE_RESOLVED_AND_CHANNEL_OBSERVED",
            "fixed_rule_order": ["E0_MANDATORY", "E1_FALLBACK"],
            "ppo_action_ids": list(ACTION_IDS),
            "e3_dependency_on_e2": False,
            "e4_controller": "BEST_EFFORT_OUTSIDE_PPO",
            "direction": "DOWNLINK",
            "destination": "TRAIN_UE",
        }
        model_registry = {
            "schema": "evidence_model_registry.freeze.v1",
            "lightgbm": {
                "status": "NOT_ATTACHED",
                "required_features": list(DELIVERY_FEATURES),
                "reason": "NO_TRAINED_FROZEN_MODEL_PRESENT_IN_SERVER_WORKSPACE",
            },
            "masked_ppo": {
                "status": "NOT_ATTACHED",
                "required_observation_features": list(PPO_OBSERVATION_FEATURES),
                "action_ids": list(ACTION_IDS),
                "reason": "NO_TRAINED_FROZEN_MODEL_PRESENT_IN_SERVER_WORKSPACE",
            },
            "production_models_attached": False,
        }

        exclusive_write_jsonl(work / "evidence_catalog.jsonl", [catalog])
        exclusive_write_jsonl(work / "hazard_events.jsonl", [{
            "schema": "hazard_event_replay.freeze.v1",
            "event_id": event_id,
            "scene_id": scene_id,
            "trigger_time_ms": trigger,
            "time_basis": TIME_BASIS,
            "deadline_source": DEADLINE_SOURCE,
            "verification_deadline_time_ms": None,
            "deadline_status": "PENDING_NS3_RUNTIME_RESOLUTION",
        }])
        exclusive_write_json(work / "scenario_requirements.json", scenario_requirements)
        exclusive_write_json(work / "contracts/feature_schema.json", features)
        exclusive_write_json(work / "contracts/action_mapping.json", actions)
        exclusive_write_json(work / "contracts/policy_contract.json", policy)
        exclusive_write_json(work / "models/model_registry.json", model_registry)
        exclusive_write_bytes(
            work / "source/e3_standalone_benchmark.json", benchmark_path.read_bytes()
        )
        exclusive_write_bytes(
            work / "source/source_evidence_catalog.json", source_catalog_path.read_bytes()
        )

        arrivals = [{
            "event_id": event_id,
            "evidence_id": row["evidence_id"],
            "version": row["version"],
            "evidence_key": row["evidence_key"],
            "ready_time_ms": row["ready_time_ms"],
            "deadline_source": DEADLINE_SOURCE,
            "verification_deadline_time_ms": "",
            "payload_size_bytes": row["actual_bytes"],
            "selection_role": row["selection_role"],
            "codec_dependency_keys": "",
            "direction": "DOWNLINK",
            "destination": "TRAIN_UE",
        } for row in versions]
        fields = list(arrivals[0])
        _write_csv(work / "ns3_candidate_arrivals.csv", arrivals, fields)

        validator_source = Path(__file__).resolve().parents[1] / "src/final_warning/communication/freeze_v1.py"
        _copy(validator_source, work, "tools/validate_bundle.py")
        readme = f"""# Frozen perception-to-communication interface v1

Event: `{event_id}` from validation scene `{scene_id}`.

- E0 is mandatory and available at the event trigger.
- E1 is a deterministic fallback outside PPO.
- E2 and standalone E3 are the only Masked-PPO evidence candidates.
- E3 has no E2 codec dependency.
- E4 is a replay source for a separate best-effort stream controller.
- Every trigger/ready value is absolute ns-3 simulation time in milliseconds.
- The verification deadline is intentionally `null`; local ns-3 must derive it
  from `scenario_requirements.json` before policy inference.
- LightGBM and PPO schemas/actions are frozen, but trained checkpoints are not
  present in this workspace. This bundle is therefore not production eligible.

Validate after transfer:

```bash
python3 tools/validate_bundle.py .
```
"""
        exclusive_write_bytes(work / "README.md", readme.encode("utf-8"))

        checksum_rows = _tree(work)
        checksum_text = "".join(
            f"{descriptor['sha256']}  {relative}\n"
            for relative, descriptor in sorted(checksum_rows.items())
        )
        exclusive_write_bytes(work / "checksums.sha256", checksum_text.encode("ascii"))
        files = _tree(work, {"run_manifest.json"})
        manifest = {
            "schema": BUNDLE_SCHEMA,
            "run_id": args.run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_bundle": str(source_bundle),
            "source_catalog_sha256": sha256_file(source_catalog_path),
            "e3_benchmark_sha256": sha256_file(benchmark_path),
            "time_basis": TIME_BASIS,
            "deadline_source": DEADLINE_SOURCE,
            "deadline_status": "PENDING_NS3_RUNTIME_RESOLUTION",
            "direction": "DOWNLINK",
            "event_count": 1,
            "evidence_version_count": len(versions),
            "models_attached": False,
            "production_eligible": False,
            "freeze_scope": [
                "E2_SAM3_CUTOUT_REPRESENTATION",
                "E3_STANDALONE_H264_CODEC_AND_MEASURED_READINESS",
                "E0_E1_FIXED_AND_E2_E3_PPO_ACTION_SEMANTICS",
                "ABSOLUTE_NS3_TRIGGER_AND_READY_TIMES",
                "NS3_RUNTIME_KINEMATICS_DEADLINE_CONTRACT",
                "FEATURE_SCHEMA_AND_ACTION_MAPPING",
                "SHA256_BOUND_TRANSFER_VALIDATOR",
            ],
            "files": files,
            "claim_boundary": catalog["claim_boundary"],
        }
        exclusive_write_json(work / "run_manifest.json", manifest)
        validation = validate_bundle(work)
        exclusive_write_json(work / "validation_report.json", validation)

        # Bind the validation report as well, then regenerate the final manifest.
        manifest["files"] = _tree(work, {"run_manifest.json"})
        (work / "run_manifest.json").unlink()
        exclusive_write_json(work / "run_manifest.json", manifest)
        validate_bundle(work)
        os.rename(work, output)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    print(json.dumps({"output": str(output), "status": "PASS"}, indent=2))


if __name__ == "__main__":
    main()
