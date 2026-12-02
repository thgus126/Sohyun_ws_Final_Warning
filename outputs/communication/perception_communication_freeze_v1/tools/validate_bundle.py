"""Validation primitives for the frozen perception-to-communication interface.

The contract deliberately leaves the verification deadline unresolved.  The
local ns-3 runtime must derive it from one explicit train-kinematics scenario
before a policy action is allowed.
"""

from __future__ import annotations

import csv
import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


BUNDLE_SCHEMA = "perception_communication_freeze.v1"
CATALOG_SCHEMA = "event_evidence_catalog.freeze.v1"
TIME_BASIS = "NS3_SIMULATION_ABSOLUTE_MS"
DEADLINE_SOURCE = "NS3_KINEMATICS_RUNTIME"
ROLES = {
    "E0": "FIXED_MANDATORY",
    "E1": "FIXED_FALLBACK",
    "E2": "MASKED_PPO",
    "E3": "MASKED_PPO",
    "E4": "BEST_EFFORT_STREAM_OUTSIDE_PPO",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} cannot be bool")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


def validate_catalog(catalog: Mapping[str, Any], root: Path | None = None) -> None:
    if catalog.get("schema") != CATALOG_SCHEMA:
        raise ValueError("unexpected frozen catalog schema")
    time = catalog.get("time")
    if not isinstance(time, Mapping):
        raise ValueError("catalog.time must be an object")
    if time.get("time_basis") != TIME_BASIS:
        raise ValueError("catalog does not use absolute ns-3 simulation time")
    if time.get("deadline_source") != DEADLINE_SOURCE:
        raise ValueError("deadline source must be ns-3 runtime kinematics")
    if time.get("verification_deadline_time_ms") is not None:
        raise ValueError("frozen transfer bundle must not contain a fixed deadline")
    if time.get("deadline_status") != "PENDING_NS3_RUNTIME_RESOLUTION":
        raise ValueError("deadline status is not pending runtime resolution")
    trigger = _finite_nonnegative(time.get("trigger_time_ms"), "trigger_time_ms")

    rows = catalog.get("evidence_versions")
    if not isinstance(rows, list):
        raise ValueError("evidence_versions must be a list")
    seen: set[str] = set()
    by_id: dict[str, list[int]] = {key: [] for key in ROLES}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("evidence row must be an object")
        evidence_id = str(row.get("evidence_id"))
        version = int(row.get("version", 0))
        key = str(row.get("evidence_key"))
        if evidence_id not in ROLES or version < 1 or key != f"{evidence_id}@{version}":
            raise ValueError(f"invalid evidence identity: {key}")
        if key in seen:
            raise ValueError(f"duplicate evidence key: {key}")
        seen.add(key)
        by_id[evidence_id].append(version)
        if row.get("selection_role") != ROLES[evidence_id]:
            raise ValueError(f"selection role mismatch: {key}")
        ready = _finite_nonnegative(row.get("ready_time_ms"), f"{key}.ready_time_ms")
        if ready < trigger:
            raise ValueError(f"evidence precedes trigger: {key}")
        size = int(row.get("actual_bytes", 0))
        if size <= 0:
            raise ValueError(f"invalid evidence byte size: {key}")
        dependencies = row.get("codec_dependencies")
        if not isinstance(dependencies, list):
            raise ValueError(f"codec dependencies must be a list: {key}")
        if evidence_id == "E3" and dependencies:
            raise ValueError("E3 is frozen as a standalone codec payload")
        artifact = row.get("artifact")
        if not isinstance(artifact, Mapping):
            raise ValueError(f"missing artifact: {key}")
        if int(artifact.get("byte_size", 0)) != size:
            raise ValueError(f"artifact size differs from actual_bytes: {key}")
        if root is not None:
            path = root / str(artifact.get("path"))
            if not path.is_file() or path.stat().st_size != size:
                raise ValueError(f"artifact missing or wrong size: {key}")
            if sha256_file(path) != artifact.get("sha256"):
                raise ValueError(f"artifact digest mismatch: {key}")
    for evidence_id, versions in by_id.items():
        if sorted(versions) != list(range(1, len(versions) + 1)) or not versions:
            raise ValueError(f"{evidence_id} versions must be contiguous from one")


def validate_bundle(root: str | Path) -> dict[str, Any]:
    bundle = Path(root).resolve(strict=True)
    manifest = _load_json(bundle / "run_manifest.json")
    if manifest.get("schema") != BUNDLE_SCHEMA:
        raise ValueError("unexpected bundle schema")
    if manifest.get("deadline_source") != DEADLINE_SOURCE:
        raise ValueError("manifest deadline source mismatch")
    if manifest.get("time_basis") != TIME_BASIS:
        raise ValueError("manifest time basis mismatch")

    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise ValueError("manifest.files must be an object")
    for relative, descriptor in files.items():
        if not isinstance(descriptor, Mapping):
            raise ValueError(f"invalid file descriptor: {relative}")
        path = bundle / str(relative)
        if not path.is_file():
            raise ValueError(f"missing bound file: {relative}")
        if path.stat().st_size != int(descriptor.get("byte_size", -1)):
            raise ValueError(f"bound file size mismatch: {relative}")
        if sha256_file(path) != descriptor.get("sha256"):
            raise ValueError(f"bound file digest mismatch: {relative}")

    lines = [line for line in (bundle / "evidence_catalog.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if len(lines) != 1:
        raise ValueError("freeze-v1 contains exactly one pilot event")
    catalog = json.loads(lines[0])
    validate_catalog(catalog, bundle)

    scenario = _load_json(bundle / "scenario_requirements.json")
    required = scenario.get("required_runtime_inputs")
    if scenario.get("deadline_source") != DEADLINE_SOURCE or not isinstance(required, list):
        raise ValueError("invalid ns-3 scenario requirements")
    if not required:
        raise ValueError("kinematics input list is empty")

    with (bundle / "ns3_candidate_arrivals.csv").open("r", encoding="utf-8", newline="") as stream:
        arrivals = list(csv.DictReader(stream))
    if len(arrivals) != len(catalog["evidence_versions"]):
        raise ValueError("candidate-arrival row count mismatch")
    if any(row.get("verification_deadline_time_ms") not in ("", None) for row in arrivals):
        raise ValueError("candidate CSV must leave deadline empty for ns-3")
    if any(row.get("deadline_source") != DEADLINE_SOURCE for row in arrivals):
        raise ValueError("candidate CSV deadline source mismatch")

    return {
        "schema": "perception_communication_freeze_validation.v1",
        "status": "PASS",
        "file_count": len(files),
        "evidence_version_count": len(catalog["evidence_versions"]),
        "deadline_source": DEADLINE_SOURCE,
        "models_attached": bool(manifest.get("models_attached")),
        "production_eligible": bool(manifest.get("production_eligible")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", nargs="?", default=".")
    args = parser.parse_args()
    print(json.dumps(validate_bundle(args.bundle), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
