#!/usr/bin/env python3
"""Build a no-clobber server-to-local ns-3 E0--E4 input bundle.

This adapter consumes an existing materialized E0--E4 directory.  It does not
rerun perception or alter evidence.  The current E3 review MP4 is copied as a
standalone H.264 payload, removing the legacy implicit E2-prefix dependency.
"""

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
    BUNDLE_SCHEMA_ID,
    CATALOG_SCHEMA_ID,
    DELIVERY_FEATURES,
    POLICY_SCHEMA_ID,
    PPO_OBSERVATION_FEATURES,
    ROLE_BY_EVIDENCE,
    TIME_BASIS,
    action_mapping_document,
    evidence_key,
    feature_schema_document,
    validate_catalog,
    validate_model_contract,
)
from final_warning.io_utils import (
    canonical_json_bytes,
    exclusive_write_bytes,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _source_path(descriptor: Mapping[str, Any], source_bundle: Path) -> Path:
    path_value = descriptor.get("path") or descriptor.get("relative_path")
    if not path_value:
        raise ValueError("source artifact descriptor has no path")
    path = Path(str(path_value))
    if not path.is_absolute():
        path = source_bundle / path
    path = path.resolve(strict=True)
    expected_size = descriptor.get("byte_size")
    expected_hash = descriptor.get("sha256")
    if expected_size is not None and path.stat().st_size != int(expected_size):
        raise ValueError(f"source size mismatch: {path}")
    if expected_hash is not None and sha256_file(path) != str(expected_hash):
        raise ValueError(f"source digest mismatch: {path}")
    return path


def _copy_artifact(source: Path, root: Path, relative: str) -> dict[str, Any]:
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


def _descriptor_by_id(source_catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = source_catalog.get("evidence")
    if not isinstance(rows, list):
        raise ValueError("source catalog has no evidence list")
    result = {str(row["evidence_id"]): row for row in rows}
    if set(result) != {"E0", "E1", "E2", "E3", "E4"}:
        raise ValueError("source catalog must contain E0--E4")
    return result


def _version_row(
    *, evidence_id: str, version: int, ready_time_ms: float, status: str,
    actual_bytes: int | None, format_name: str, artifact: Mapping[str, Any] | None,
    source_status: str, supersedes: str | None = None,
    codec_dependencies: list[dict[str, str]] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "evidence_id": evidence_id,
        "version": version,
        "evidence_key": evidence_key(evidence_id, version),
        "ready_time_ms": float(ready_time_ms),
        "status": status,
        "selection_role": ROLE_BY_EVIDENCE[evidence_id],
        "actual_bytes": actual_bytes,
        "format": format_name,
        "codec_dependencies": list(codec_dependencies or []),
        "supersedes_evidence_key": supersedes,
        "artifact": None if artifact is None else dict(artifact),
        "source_status": source_status,
    }
    row.update(dict(extra or {}))
    return row


def _copy_model_dir(source: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target, copy_function=shutil.copy2)


def _attach_models(
    root: Path, *, quantile_model_dir: Path | None,
    ppo_checkpoint: Path | None, ppo_manifest_path: Path | None,
    allow_missing: bool,
) -> dict[str, Any]:
    if not allow_missing and (quantile_model_dir is None or ppo_checkpoint is None or ppo_manifest_path is None):
        raise ValueError(
            "production bundle requires --quantile-model-dir, --ppo-checkpoint, and --ppo-manifest"
        )

    if quantile_model_dir is None:
        lightgbm: dict[str, Any] = {
            "status": "NOT_ATTACHED",
            "reason": "NO_TRAINED_V3_QUANTILE_MODEL_WAS_PROVIDED",
            "features": list(DELIVERY_FEATURES),
        }
    else:
        source = quantile_model_dir.resolve(strict=True)
        manifest = _load_json(source / "manifest.json")
        if manifest.get("features") != list(DELIVERY_FEATURES):
            raise ValueError("provided LightGBM model uses a different feature schema")
        target = root / "models/lightgbm"
        _copy_model_dir(source, target)
        lightgbm = {
            "status": "ATTACHED",
            "library": "lightgbm",
            "manifest_path": "models/lightgbm/manifest.json",
            "manifest_sha256": sha256_file(target / "manifest.json"),
            "features": list(DELIVERY_FEATURES),
        }

    if ppo_checkpoint is None or ppo_manifest_path is None:
        ppo: dict[str, Any] = {
            "status": "NOT_ATTACHED",
            "reason": "NO_TRAINED_V3_MASKED_PPO_MODEL_WAS_PROVIDED",
            "observation_features": list(PPO_OBSERVATION_FEATURES),
            "action_ids": list(ACTION_IDS),
        }
    else:
        source_checkpoint = ppo_checkpoint.resolve(strict=True)
        source_manifest = ppo_manifest_path.resolve(strict=True)
        manifest = _load_json(source_manifest)
        if manifest.get("observation_features") != list(PPO_OBSERVATION_FEATURES):
            raise ValueError("provided PPO model uses a different observation schema")
        if manifest.get("action_ids") != list(ACTION_IDS):
            raise ValueError("provided PPO model uses a different action mapping")
        checkpoint_hash = sha256_file(source_checkpoint)
        expected_hash = manifest.get("checkpoint_sha256")
        if expected_hash is not None and expected_hash != checkpoint_hash:
            raise ValueError("PPO checkpoint hash differs from its manifest")
        checkpoint_artifact = _copy_artifact(
            source_checkpoint, root, f"models/masked_ppo/{source_checkpoint.name}"
        )
        manifest_artifact = _copy_artifact(
            source_manifest, root, "models/masked_ppo/manifest.json"
        )
        ppo = {
            "status": "ATTACHED",
            "library": "pytorch",
            "checkpoint": checkpoint_artifact,
            "manifest": manifest_artifact,
            "observation_features": list(PPO_OBSERVATION_FEATURES),
            "action_ids": list(ACTION_IDS),
        }

    return {
        "schema": "evidence_model_registry.v1",
        "lightgbm": lightgbm,
        "masked_ppo": ppo,
        "production_models_attached": (
            lightgbm["status"] == "ATTACHED" and ppo["status"] == "ATTACHED"
        ),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _tree_manifest(root: Path, excluded: set[str] | None = None) -> dict[str, Any]:
    result = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in (excluded or set()):
            continue
        result[relative] = {"byte_size": path.stat().st_size, "sha256": sha256_file(path)}
    return result


def _read_refresh(path: Path) -> dict[str, Any]:
    value = _load_json(path.resolve(strict=True))
    required = {"artifact_path", "ready_time_ms", "format", "status"}
    missing = required - set(value)
    if missing:
        raise ValueError(f"E1 refresh descriptor missing: {sorted(missing)}")
    return value


def build(args: argparse.Namespace) -> Path:
    source_bundle = Path(args.source_bundle).resolve(strict=True)
    source_catalog_path = source_bundle / "evidence_catalog.json"
    source_catalog = _load_json(source_catalog_path)
    source_rows = _descriptor_by_id(source_catalog)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"no-clobber output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    try:
        trigger = float(args.trigger_time_ms)
        decision = trigger if args.decision_time_ms is None else float(args.decision_time_ms)
        deadline = float(args.verification_deadline_time_ms)

        exclusive_write_bytes(work / "source/source_evidence_catalog.json", source_catalog_path.read_bytes())

        artifacts: dict[str, dict[str, Any] | None] = {}
        for evidence_id in ("E0", "E1", "E2"):
            source = _source_path(source_rows[evidence_id]["artifact"], source_bundle)
            artifacts[evidence_id] = _copy_artifact(
                source, work, f"payloads/{evidence_id}/v1/{source.name}"
            )

        # E3 is intentionally a standalone full H.264 clip.  The legacy prefix
        # bundle remains in the source artifact but is not the communication payload.
        e3_review = source_rows["E3"].get("review_artifact_not_transmitted")
        if not isinstance(e3_review, Mapping):
            raise ValueError("source bundle has no standalone E3 review MP4")
        e3_source = _source_path(e3_review, source_bundle)
        artifacts["E3"] = _copy_artifact(
            e3_source, work, "payloads/E3/v1/standalone_clip.mp4"
        )
        artifacts["E4"] = None

        versions: list[dict[str, Any]] = []
        for evidence_id in ("E0", "E1", "E2", "E3", "E4"):
            source_row = source_rows[evidence_id]
            materialization_ms = float(source_row.get("materialization_ms") or 0.0)
            ready = trigger if evidence_id == "E0" else trigger + materialization_ms
            artifact = artifacts[evidence_id]
            if evidence_id == "E3":
                size = int(artifact["byte_size"])
                format_name = "H264_MP4_STANDALONE"
                dependencies: list[dict[str, str]] = []
                status = "READY"
            elif evidence_id == "E4":
                size = int(source_row["actual_bytes"])
                format_name = str(source_row["format"])
                dependencies = []
                status = str(source_row["status"])
            else:
                size = int(artifact["byte_size"])
                format_name = str(source_row["format"])
                dependencies = []
                status = str(source_row["status"])
            versions.append(_version_row(
                evidence_id=evidence_id,
                version=1,
                ready_time_ms=ready,
                status=status,
                actual_bytes=size,
                format_name=format_name,
                artifact=artifact,
                source_status=str(source_row["status"]),
                codec_dependencies=dependencies,
                extra={
                    "source_materialization_ms": materialization_ms,
                    "source_catalog_sha256": sha256_file(source_catalog_path),
                },
            ))

        previous_key = "E1@1"
        for version, descriptor_path in enumerate(args.e1_refresh_json or [], start=2):
            descriptor = _read_refresh(Path(descriptor_path))
            source = Path(descriptor["artifact_path"]).resolve(strict=True)
            artifact = _copy_artifact(
                source, work, f"payloads/E1/v{version}/{source.name}"
            )
            versions.append(_version_row(
                evidence_id="E1",
                version=version,
                ready_time_ms=float(descriptor["ready_time_ms"]),
                status=str(descriptor["status"]),
                actual_bytes=int(artifact["byte_size"]),
                format_name=str(descriptor["format"]),
                artifact=artifact,
                source_status=str(descriptor.get("source_status", descriptor["status"])),
                supersedes=previous_key,
                extra={"refresh_reason": descriptor.get("refresh_reason", "E1_REFRESH")},
            ))
            previous_key = evidence_key("E1", version)

        catalog = {
            "schema": CATALOG_SCHEMA_ID,
            "identity": {
                "run_id": args.run_id,
                "scene_id": source_catalog["identity"]["scene_id"],
                "event_id": source_catalog["identity"]["event_id"],
            },
            "time": {
                "time_basis": TIME_BASIS,
                "trigger_time_ms": trigger,
                "decision_time_ms": decision,
                "verification_deadline_time_ms": deadline,
                "deadline_expired_at_decision": decision > deadline,
            },
            "trigger": {
                "type": source_catalog.get("trigger", {}).get("type", "EVENT_STARTED"),
                "source_frame_id": source_catalog.get("trigger", {}).get("source_frame_id"),
            },
            "camera_state": dict(source_catalog["camera_state"]),
            "channel": {"status": "TO_BE_FILLED_BY_LOCAL_NS3_AT_DECISION_TIME"},
            "evidence_versions": sorted(
                versions, key=lambda row: (row["evidence_id"], int(row["version"]))
            ),
            "claim_boundary": (
                "Research replay input only; not measured LTE-R or an operational railway-safety claim."
            ),
        }
        validate_catalog(catalog, artifact_root=work, check_files=True)

        features = feature_schema_document()
        actions = action_mapping_document()
        policy = {
            "schema": POLICY_SCHEMA_ID,
            "time_basis": TIME_BASIS,
            "fixed_rule_order": ["E0_MANDATORY", "E1_FALLBACK"],
            "action_mapping_ref": "contracts/action_mapping.json",
            "feature_schema_ref": "contracts/feature_schema.json",
            "fallback_activation": actions["fixed_rules"]["E1"],
            "evidence_version_resolution": (
                "Use the highest contiguous version whose ready_time_ms is <= current ns-3 time."
            ),
            "direction": "DOWNLINK",
            "destination": "TRAIN_UE",
        }
        models = _attach_models(
            work,
            quantile_model_dir=None if args.quantile_model_dir is None else Path(args.quantile_model_dir),
            ppo_checkpoint=None if args.ppo_checkpoint is None else Path(args.ppo_checkpoint),
            ppo_manifest_path=None if args.ppo_manifest is None else Path(args.ppo_manifest),
            allow_missing=bool(args.allow_models_not_attached),
        )
        validate_model_contract(models, features, actions)

        exclusive_write_json(work / "contracts/feature_schema.json", features)
        exclusive_write_json(work / "contracts/action_mapping.json", actions)
        exclusive_write_json(work / "contracts/policy_contract.json", policy)
        exclusive_write_json(work / "models/model_registry.json", models)
        exclusive_write_jsonl(work / "evidence_catalog.jsonl", [catalog])
        event = {
            "schema": "hazard_event_replay.v1",
            "event_id": catalog["identity"]["event_id"],
            "scene_id": catalog["identity"]["scene_id"],
            "trigger_time_ms": trigger,
            "verification_deadline_time_ms": deadline,
            "time_basis": TIME_BASIS,
            "camera_state": catalog["camera_state"],
        }
        exclusive_write_jsonl(work / "hazard_events.jsonl", [event])
        exclusive_write_json(work / "scenario.json", {
            "schema": "scenario.v1",
            "time_basis": TIME_BASIS,
            "events": [{
                "event_id": event["event_id"],
                "trigger_time_ms": trigger,
                "verification_deadline_time_ms": deadline,
            }],
            "kinematics_status": "NOT_ATTACHED",
        })

        arrival_rows = []
        for row in catalog["evidence_versions"]:
            arrival_rows.append({
                "event_id": event["event_id"],
                "evidence_id": row["evidence_id"],
                "version": row["version"],
                "evidence_key": row["evidence_key"],
                "ready_time_ms": row["ready_time_ms"],
                "verification_deadline_time_ms": deadline,
                "payload_size_bytes": row["actual_bytes"],
                "selection_role": row["selection_role"],
                "codec_dependency_keys": "|".join(
                    dependency["evidence_key"] for dependency in row["codec_dependencies"]
                ),
                "direction": "DOWNLINK",
                "destination": "TRAIN_UE",
            })
        arrival_fields = [
            "event_id", "evidence_id", "version", "evidence_key", "ready_time_ms",
            "verification_deadline_time_ms", "payload_size_bytes", "selection_role",
            "codec_dependency_keys", "direction", "destination",
        ]
        _write_csv(work / "ns3_candidate_arrivals.csv", arrival_rows, arrival_fields)

        readme = f"""# E0--E4 ns-3 input bundle v1

This is a server-produced, local-ns-3 replay bundle for `{event['event_id']}`.

- E0: mandatory, sent first.
- E1: deterministic fallback, outside PPO; refreshes are versioned arrivals.
- E2/E3: Masked-PPO actions. E3 is a standalone H.264 payload in this bundle.
- E4: separate best-effort stream controller.
- All trigger/ready/deadline values are absolute ns-3 simulation milliseconds.
- Direction is LTE-R downlink to `TRAIN_UE`.

`ns3_candidate_arrivals.csv` is an arrival trace, not a preselected transmit
schedule. The local closed-loop controller must apply `contracts/` and record
its decisions separately.

Models attached: `{models['production_models_attached']}`. A bundle without
both trained models is development-only and must not be used as a policy result.
"""
        exclusive_write_bytes(work / "README.md", readme.encode("utf-8"))

        files = _tree_manifest(work, {"run_manifest.json"})
        manifest = {
            "schema": BUNDLE_SCHEMA_ID,
            "run_id": args.run_id,
            "created_at_utc": _utc_now(),
            "source_bundle": str(source_bundle),
            "source_catalog_sha256": sha256_file(source_catalog_path),
            "time_basis": TIME_BASIS,
            "direction": "DOWNLINK",
            "event_count": 1,
            "evidence_version_count": len(versions),
            "models_attached": models["production_models_attached"],
            "production_eligible": bool(models["production_models_attached"]),
            "files": files,
            "claim_boundary": catalog["claim_boundary"],
        }
        exclusive_write_json(work / "run_manifest.json", manifest)
        os.rename(work, output)
        return output
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--run-id", default="e0-e4-ns3-input-v1")
    parser.add_argument("--trigger-time-ms", type=float, required=True)
    parser.add_argument("--decision-time-ms", type=float)
    parser.add_argument("--verification-deadline-time-ms", type=float, required=True)
    parser.add_argument("--quantile-model-dir")
    parser.add_argument("--ppo-checkpoint")
    parser.add_argument("--ppo-manifest")
    parser.add_argument(
        "--allow-models-not-attached", action="store_true",
        help="Build a development-only contract bundle without trained model artifacts.",
    )
    parser.add_argument(
        "--e1-refresh-json", action="append",
        help=(
            "Optional descriptor with artifact_path, absolute ready_time_ms, format, "
            "status, and optional refresh_reason. Repeat in version order."
        ),
    )
    args = parser.parse_args()
    output = build(args)
    print(json.dumps({"output": str(output), "status": "PASS"}, indent=2))


if __name__ == "__main__":
    main()

