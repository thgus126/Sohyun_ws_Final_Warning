"""Versioned E0--E4 event catalog used by the server/local ns-3 bridge.

The v3 contract deliberately keeps transport policy separate from perception:

* E0 is mandatory and sent first.
* E1 is a deterministic LiDAR fallback and is never a PPO action.
* E2 and E3 are independent PPO candidates unless a concrete codec dependency
  is declared by an evidence version.
* E4 is controlled by a separate best-effort streaming controller.
* Trigger, arrival, decision, and deadline fields are absolute ns-3 simulation
  times in milliseconds.

Existing ``evidence_catalog.v2`` artifacts remain immutable.  This module is a
successor contract for communication bundles and does not reinterpret v2 files
in place.
"""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from final_warning.io_utils import canonical_json_bytes, sha256_file


CATALOG_SCHEMA_ID = "event_evidence_catalog.v3"
POLICY_SCHEMA_ID = "evidence_policy_contract.v3"
BUNDLE_SCHEMA_ID = "communication_input_bundle.v1"
TIME_BASIS = "NS3_SIMULATION_ABSOLUTE_MS"

EVIDENCE_IDS = ("E0", "E1", "E2", "E3", "E4")
READY_STATES = {"READY", "DELIVERED", "STREAM_AVAILABLE_REPLAY_ONLY"}
ROLE_BY_EVIDENCE = {
    "E0": "FIXED_MANDATORY",
    "E1": "FIXED_FALLBACK",
    "E2": "MASKED_PPO",
    "E3": "MASKED_PPO",
    "E4": "BEST_EFFORT_STREAM_OUTSIDE_PPO",
}

# E0 and E1 never appear in this mapping.  A0 means that PPO selects no camera
# evidence; it does not suppress mandatory E0 or an active E1 fallback.
ACTION_COMPONENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("A0_NONE", ()),
    ("A1_E2", ("E2",)),
    ("A2_E3", ("E3",)),
    ("A3_E2_E3", ("E2", "E3")),
)
ACTION_IDS = tuple(action_id for action_id, _ in ACTION_COMPONENTS)

# Frozen order used by LightGBM.  Time-derived features are computed from the
# absolute catalog times; no relative deadline is persisted in the catalog.
DELIVERY_FEATURES = (
    "optional_payload_bytes",
    "e0_bytes_ahead",
    "e1_fallback_bytes_ahead",
    "fragment_count",
    "fragment_pacing_ms",
    "rolling_dl_goodput_mbps",
    "queue_bytes",
    "oldest_queue_age_ms",
    "rsrp_dbm",
    "rsrq_db",
    "sinr_db",
    "handover_active",
    "serving_cell_changed",
    "distance_to_enb_m",
    "event_age_ms",
    "deadline_slack_ms",
    "concurrent_event_count",
    "contains_e2",
    "contains_e3",
)

# Frozen Masked-PPO observation order.  Delivery quantiles are supplied by the
# LightGBM bundle and missing channel values are represented through paired
# missingness flags by the local runtime.
PPO_OBSERVATION_FEATURES = (
    "camera_clean",
    "camera_degraded",
    "camera_unavailable",
    "camera_unknown",
    "deadline_slack_ms",
    "event_age_ms",
    "rolling_dl_goodput_mbps",
    "queue_bytes",
    "oldest_queue_age_ms",
    "sinr_db",
    "handover_active",
    "concurrent_event_count",
    "e2_latest_bytes",
    "e3_latest_bytes",
    "e2_ready",
    "e3_ready",
    "e2_delivery_q90_ms",
    "e3_delivery_q90_ms",
    "e2_e3_delivery_q90_ms",
)


def _finite_number(value: Any, path: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{path} must be a number, not bool")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{path} must be finite")
    return result


def _require(record: Mapping[str, Any], keys: Sequence[str], path: str) -> None:
    missing = [key for key in keys if key not in record]
    if missing:
        raise ValueError(f"missing keys at {path}: {missing}")


def evidence_key(evidence_id: str, version: int) -> str:
    if evidence_id not in EVIDENCE_IDS or int(version) <= 0:
        raise ValueError("invalid evidence identity")
    return f"{evidence_id}@{int(version)}"


def index_versions(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = catalog.get("evidence_versions")
    if not isinstance(rows, list):
        raise ValueError("evidence_versions must be a list")
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("evidence version rows must be objects")
        key = str(row.get("evidence_key", ""))
        if not key or key in result:
            raise ValueError(f"empty or duplicate evidence_key: {key}")
        result[key] = row
    return result


def versions_for(catalog: Mapping[str, Any], evidence_id: str) -> list[Mapping[str, Any]]:
    if evidence_id not in EVIDENCE_IDS:
        raise ValueError(f"unknown evidence_id: {evidence_id}")
    return sorted(
        (row for row in index_versions(catalog).values() if row["evidence_id"] == evidence_id),
        key=lambda row: int(row["version"]),
    )


def latest_ready_version(
    catalog: Mapping[str, Any], evidence_id: str, at_time_ms: float
) -> Mapping[str, Any] | None:
    """Return the newest version available at an absolute simulation time."""

    at_time = _finite_number(at_time_ms, "at_time_ms")
    candidates = [
        row for row in versions_for(catalog, evidence_id)
        if row.get("status") in READY_STATES
        and float(row["ready_time_ms"]) <= at_time
    ]
    return candidates[-1] if candidates else None


def _validate_artifact(
    row: Mapping[str, Any], *, artifact_root: Path | None, check_files: bool
) -> None:
    artifact = row.get("artifact")
    if artifact is None:
        if row["evidence_id"] != "E4" and row.get("status") in READY_STATES:
            raise ValueError(f"{row['evidence_key']} READY requires an artifact")
        return
    if not isinstance(artifact, Mapping):
        raise ValueError(f"{row['evidence_key']}.artifact must be an object")
    _require(artifact, ("path", "byte_size", "sha256"), f"{row['evidence_key']}.artifact")
    byte_size = int(artifact["byte_size"])
    if byte_size <= 0 or byte_size != int(row["actual_bytes"]):
        raise ValueError(f"{row['evidence_key']} artifact size mismatch")
    if not check_files:
        return
    if artifact_root is None:
        raise ValueError("artifact_root is required when check_files=True")
    path = Path(str(artifact["path"]))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("bundle artifact paths must be safe relative paths")
    resolved = artifact_root / path
    if not resolved.is_file():
        raise ValueError(f"missing artifact: {resolved}")
    if resolved.stat().st_size != byte_size or sha256_file(resolved) != artifact["sha256"]:
        raise ValueError(f"artifact integrity mismatch: {resolved}")


def validate_catalog(
    catalog: Mapping[str, Any], *, artifact_root: str | Path | None = None,
    check_files: bool = False,
) -> None:
    """Validate absolute time, version, role, dependency, and file contracts."""

    _require(
        catalog,
        ("schema", "identity", "time", "camera_state", "channel", "evidence_versions"),
        "$",
    )
    if catalog["schema"] != CATALOG_SCHEMA_ID:
        raise ValueError(f"unexpected catalog schema: {catalog['schema']}")
    _require(catalog["identity"], ("run_id", "scene_id", "event_id"), "identity")
    if not all(str(catalog["identity"][key]) for key in ("run_id", "scene_id", "event_id")):
        raise ValueError("identity values must be non-empty")

    time = catalog["time"]
    _require(
        time,
        ("time_basis", "trigger_time_ms", "decision_time_ms", "verification_deadline_time_ms"),
        "time",
    )
    if time["time_basis"] != TIME_BASIS:
        raise ValueError("catalog time_basis must be absolute ns-3 simulation time")
    trigger = _finite_number(time["trigger_time_ms"], "time.trigger_time_ms")
    decision = _finite_number(time["decision_time_ms"], "time.decision_time_ms")
    deadline = _finite_number(
        time["verification_deadline_time_ms"], "time.verification_deadline_time_ms"
    )
    if min(trigger, decision, deadline) < 0 or decision < trigger:
        raise ValueError("invalid absolute simulation time ordering")
    forbidden_time_keys = {
        "verification_remaining_ms", "deadline_remaining_ms", "ready_delay_ms",
    }
    if forbidden_time_keys.intersection(time):
        raise ValueError("catalog must persist absolute times, not remaining/delay fields")

    indexed = index_versions(catalog)
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for key, row in indexed.items():
        _require(
            row,
            (
                "evidence_id", "version", "evidence_key", "ready_time_ms", "status",
                "selection_role", "actual_bytes", "format", "codec_dependencies",
                "supersedes_evidence_key",
            ),
            key,
        )
        evidence_id = str(row["evidence_id"])
        version = int(row["version"])
        if key != evidence_key(evidence_id, version):
            raise ValueError(f"evidence_key mismatch: {key}")
        if row["selection_role"] != ROLE_BY_EVIDENCE[evidence_id]:
            raise ValueError(f"invalid selection role for {key}")
        ready_time = _finite_number(row["ready_time_ms"], f"{key}.ready_time_ms")
        if ready_time < 0:
            raise ValueError("ready_time_ms cannot be negative")
        actual_bytes = row["actual_bytes"]
        if actual_bytes is not None and (isinstance(actual_bytes, bool) or int(actual_bytes) <= 0):
            raise ValueError(f"invalid actual_bytes for {key}")
        dependencies = row["codec_dependencies"]
        if not isinstance(dependencies, list):
            raise ValueError(f"{key}.codec_dependencies must be a list")
        for dependency in dependencies:
            if not isinstance(dependency, Mapping):
                raise ValueError("codec dependency must be an object")
            _require(dependency, ("evidence_key", "reason"), f"{key}.codec_dependencies")
            target = str(dependency["evidence_key"])
            if target == key or target not in indexed or not str(dependency["reason"]):
                raise ValueError(f"invalid codec dependency for {key}")
        grouped[evidence_id].append(row)
        _validate_artifact(
            row,
            artifact_root=None if artifact_root is None else Path(artifact_root),
            check_files=check_files,
        )

    if set(grouped) != set(EVIDENCE_IDS):
        raise ValueError("catalog must include at least one version of E0--E4")
    for evidence_id, rows in grouped.items():
        ordered = sorted(rows, key=lambda row: int(row["version"]))
        if [int(row["version"]) for row in ordered] != list(range(1, len(ordered) + 1)):
            raise ValueError(f"{evidence_id} versions must be contiguous from 1")
        for index, row in enumerate(ordered):
            expected = None if index == 0 else ordered[index - 1]["evidence_key"]
            if row["supersedes_evidence_key"] != expected:
                raise ValueError(f"invalid supersedes chain for {row['evidence_key']}")
            if index and float(row["ready_time_ms"]) <= float(ordered[index - 1]["ready_time_ms"]):
                raise ValueError(f"{evidence_id} refresh times must be strictly increasing")
    if len(grouped["E0"]) != 1:
        raise ValueError("E0 has exactly one mandatory version per event")
    canonical_json_bytes(catalog)


def _resolve_with_codec_dependencies(
    catalog: Mapping[str, Any], keys: Iterable[str]
) -> list[Mapping[str, Any]]:
    indexed = index_versions(catalog)
    result: list[Mapping[str, Any]] = []
    seen: set[str] = set()

    def visit(key: str) -> None:
        if key in seen:
            return
        row = indexed[key]
        for dependency in row["codec_dependencies"]:
            visit(str(dependency["evidence_key"]))
        seen.add(key)
        result.append(row)

    for key in keys:
        visit(key)
    return result


def resolve_ppo_action(
    catalog: Mapping[str, Any], action_id: str, at_time_ms: float
) -> list[Mapping[str, Any]]:
    """Resolve an action to newest ready evidence versions and real codec deps."""

    if action_id not in ACTION_IDS:
        raise ValueError(f"unknown action_id: {action_id}")
    selected: list[str] = []
    for evidence_id in dict(ACTION_COMPONENTS)[action_id]:
        row = latest_ready_version(catalog, evidence_id, at_time_ms)
        if row is None:
            raise ValueError(f"{evidence_id} is not ready at {at_time_ms} ms")
        selected.append(str(row["evidence_key"]))
    return _resolve_with_codec_dependencies(catalog, selected)


def action_payload_bytes(catalog: Mapping[str, Any], action_id: str, at_time_ms: float) -> int:
    return sum(int(row["actual_bytes"]) for row in resolve_ppo_action(catalog, action_id, at_time_ms))


def resolve_fixed_plan(
    catalog: Mapping[str, Any], *, at_time_ms: float, fallback_active: bool
) -> list[Mapping[str, Any]]:
    """Resolve mandatory E0 and, when active, the latest ready E1 fallback."""

    e0 = latest_ready_version(catalog, "E0", at_time_ms)
    if e0 is None:
        raise ValueError("mandatory E0 is not ready")
    result = [e0]
    if fallback_active:
        e1 = latest_ready_version(catalog, "E1", at_time_ms)
        if e1 is not None:
            result.append(e1)
    return result


def feature_schema_document() -> dict[str, Any]:
    return {
        "schema": "evidence_feature_schema.v3",
        "time_basis": TIME_BASIS,
        "derived_time_features": {
            "event_age_ms": "decision_time_ms - trigger_time_ms",
            "deadline_slack_ms": "verification_deadline_time_ms - decision_time_ms",
        },
        "lightgbm_delivery_quantile_features": list(DELIVERY_FEATURES),
        "masked_ppo_observation_features": list(PPO_OBSERVATION_FEATURES),
        "missing_value_policy": (
            "LightGBM uses missing values natively; PPO runtime must use its frozen "
            "normalization/imputation manifest and must not invent channel values."
        ),
    }


def action_mapping_document() -> dict[str, Any]:
    return {
        "schema": "evidence_action_mapping.v3",
        "fixed_rules": {
            "E0": {
                "selection_role": ROLE_BY_EVIDENCE["E0"],
                "rule": "SEND_FIRST_AT_OR_AFTER_READY_TIME",
                "continues_after_deadline": True,
            },
            "E1": {
                "selection_role": ROLE_BY_EVIDENCE["E1"],
                "rule": "LATEST_READY_VERSION_WHEN_FALLBACK_ACTIVE",
                "fallback_conditions": [
                    "CAMERA_DEGRADED_OR_UNAVAILABLE",
                    "NO_VALID_PPO_ACTION",
                    "PPO_SELECTS_A0_NONE",
                ],
                "refresh_rule": (
                    "WHILE_EVENT_ACTIVE_SEND_NEWER_READY_VERSION_IF_CONTENT_CHANGED; "
                    "SUPERSEDE_UNSENT_OLDER_VERSION"
                ),
                "excluded_from_ppo": True,
            },
        },
        "ppo_actions": [
            {"action_index": index, "action_id": action_id, "evidence_ids": list(components)}
            for index, (action_id, components) in enumerate(ACTION_COMPONENTS)
        ],
        "codec_dependency_rule": (
            "Dependencies are resolved only from per-version codec_dependencies. "
            "E3 has no implicit E2 dependency."
        ),
        "E4": {
            "selection_role": ROLE_BY_EVIDENCE["E4"],
            "controller": "SEPARATE_BEST_EFFORT_STREAM_CONTROLLER",
            "ppo_selected": False,
        },
    }


def validate_model_contract(
    model_registry: Mapping[str, Any], feature_schema: Mapping[str, Any],
    action_mapping: Mapping[str, Any],
) -> None:
    """Reject model metadata that is not bound to the frozen v3 contracts."""

    _require(model_registry, ("schema", "lightgbm", "masked_ppo"), "model_registry")
    if model_registry["schema"] != "evidence_model_registry.v1":
        raise ValueError("unexpected model registry schema")
    lightgbm = model_registry["lightgbm"]
    ppo = model_registry["masked_ppo"]
    for name, descriptor in (("lightgbm", lightgbm), ("masked_ppo", ppo)):
        _require(descriptor, ("status",), f"model_registry.{name}")
    if lightgbm["status"] == "ATTACHED":
        if lightgbm.get("features") != feature_schema["lightgbm_delivery_quantile_features"]:
            raise ValueError("LightGBM feature contract mismatch")
    if ppo["status"] == "ATTACHED":
        if ppo.get("observation_features") != feature_schema["masked_ppo_observation_features"]:
            raise ValueError("PPO observation contract mismatch")
        expected_actions = [row["action_id"] for row in action_mapping["ppo_actions"]]
        if ppo.get("action_ids") != expected_actions:
            raise ValueError("PPO action mapping mismatch")

