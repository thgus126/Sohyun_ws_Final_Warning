"""Event-level E0--E4 evidence policy contracts and model primitives.

E0 is mandatory and outside the learned action space. E1--E3 are the only
Masked-PPO candidates. E4 belongs to a separate best-effort streaming
controller and is evaluated by stall metrics, not policy utility.
"""

from __future__ import annotations

from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from final_warning.io_utils import canonical_json_bytes, exclusive_write_json, sha256_file
from final_warning.communication.pillar_evidence import PILLAR_SCHEMA_ID


CATALOG_SCHEMA_ID = "evidence_catalog.v2"
DECISION_SCHEMA_ID = "evidence_decision.v2"
EVIDENCE_IDS = ("E0", "E1", "E2", "E3", "E4")
LEARNED_EVIDENCE_IDS = ("E1", "E2", "E3")

# Immutable action-index contract. E3 contains the E2-prefix dependency.
ACTION_COMPONENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("A0_E0_ONLY", ()),
    ("A1_E1", ("E1",)),
    ("A2_E2", ("E2",)),
    ("A3_E1_E2", ("E1", "E2")),
    ("A4_E3", ("E2", "E3")),
    ("A5_E1_E3", ("E1", "E2", "E3")),
)
ACTION_IDS = tuple(item[0] for item in ACTION_COMPONENTS)

DELIVERY_FEATURES = (
    "optional_payload_bytes",
    "e0_bytes_ahead",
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
    "deadline_remaining_ms",
    "concurrent_event_count",
    "contains_e1",
    "contains_e2",
    "contains_e3",
    "e2_already_delivered",
)

CAMERA_STATES = {"CLEAN", "DEGRADED", "UNAVAILABLE", "UNKNOWN"}
READY_STATES = {"READY", "DELIVERED"}


def _walk_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"non-finite number at {path}")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _walk_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _walk_finite(item, f"{path}[{index}]")


def _require(record: Mapping[str, Any], keys: Sequence[str], path: str) -> None:
    missing = [key for key in keys if key not in record]
    if missing:
        raise ValueError(f"missing keys at {path}: {missing}")


def _index_evidence(catalog: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    items = catalog.get("evidence")
    if not isinstance(items, list):
        raise ValueError("evidence must be a list")
    indexed: dict[str, Mapping[str, Any]] = {}
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("evidence entries must be objects")
        evidence_id = str(item.get("evidence_id", ""))
        if evidence_id not in EVIDENCE_IDS or evidence_id in indexed:
            raise ValueError(f"unknown or duplicate evidence_id: {evidence_id}")
        indexed[evidence_id] = item
    if set(indexed) != set(EVIDENCE_IDS):
        raise ValueError("catalog must contain exactly E0, E1, E2, E3, and E4")
    return indexed

def _validate_e1_representation(item: Mapping[str, Any]) -> None:
    representation = item.get("representation")
    if representation is None:  # Backward-compatible legacy catalog.
        return
    if not isinstance(representation, Mapping):
        raise ValueError("E1 representation must be an object")
    _require(
        representation,
        (
            "schema", "coordinate_frame", "cell_size_m",
            "maximum_axis_quantization_error_m",
            "protected_point_preservation_ratio", "lossless",
            "runtime_eligible", "geometry_status",
        ),
        "E1.representation",
    )
    if representation["schema"] != PILLAR_SCHEMA_ID:
        raise ValueError("E1 representation must use the ROI pillar schema")
    if representation["coordinate_frame"] != "TRACK_XY_METRES_Z_TRACK_METRES":
        raise ValueError("E1 pillar coordinate frame is invalid")
    cell_size = float(representation["cell_size_m"])
    quantization = float(representation["maximum_axis_quantization_error_m"])
    if cell_size <= 0.0 or not math.isclose(quantization, cell_size / 2.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("E1 pillar quantization must equal half the cell size")
    if float(representation["protected_point_preservation_ratio"]) != 1.0:
        raise ValueError("E1 must preserve every protected proposal-support point")
    if bool(representation["lossless"]):
        raise ValueError("pillar aggregation must not claim lossless reconstruction")
    runtime_eligible = bool(representation["runtime_eligible"])
    if runtime_eligible and str(representation["geometry_status"]) != "APPROVED":
        raise ValueError("runtime-eligible E1 requires approved metric geometry")
    if item.get("status") in READY_STATES and not runtime_eligible:
        raise ValueError("E1 cannot be READY when its pillar geometry is diagnostic-only")




def validate_catalog(catalog: Mapping[str, Any], *, check_files: bool = False) -> None:
    """Validate measured descriptors without enforcing approximate nominal sizes."""

    _walk_finite(catalog)
    _require(
        catalog,
        ("schema", "identity", "time", "trigger", "camera_state", "deadline", "channel", "evidence"),
        "$",
    )
    if catalog["schema"] != CATALOG_SCHEMA_ID:
        raise ValueError(f"unexpected catalog schema: {catalog['schema']}")
    identity = catalog["identity"]
    _require(identity, ("run_id", "scene_id", "event_id"), "identity")
    if not all(str(identity[key]) for key in ("run_id", "scene_id", "event_id")):
        raise ValueError("identity fields must be non-empty")
    time = catalog["time"]
    _require(time, ("t_obs_ms", "t_decision_ms", "time_basis"), "time")
    if float(time["t_decision_ms"]) < float(time["t_obs_ms"]):
        raise ValueError("decision time precedes observation time")
    camera = catalog["camera_state"]
    _require(camera, ("status", "source"), "camera_state")
    if camera["status"] not in CAMERA_STATES:
        raise ValueError(f"invalid camera state: {camera['status']}")
    deadline = catalog["deadline"].get("verification_remaining_ms")
    if deadline is not None and float(deadline) < 0:
        raise ValueError("verification_remaining_ms cannot be negative")

    indexed = _index_evidence(catalog)
    if indexed["E0"].get("status") != "READY":
        raise ValueError("E0 must be READY for every policy decision")
    if indexed["E0"].get("selection_role") != "FIXED_MANDATORY":
        raise ValueError("E0 must use FIXED_MANDATORY selection_role")
    if indexed["E4"].get("selection_role") != "BEST_EFFORT_STREAM_OUTSIDE_PPO":
        raise ValueError("E4 must be outside PPO")
    if indexed["E3"].get("extends_evidence_id") != "E2":
        raise ValueError("E3 must declare E2 as its prefix dependency")
    _validate_e1_representation(indexed["E1"])

    for evidence_id, item in indexed.items():
        status = str(item.get("status", ""))
        actual_bytes = item.get("actual_bytes")
        if evidence_id != "E4" and status in READY_STATES:
            if not isinstance(actual_bytes, int) or actual_bytes <= 0:
                raise ValueError(f"{evidence_id} READY requires positive actual_bytes")
        elif actual_bytes is not None and (not isinstance(actual_bytes, int) or actual_bytes < 0):
            raise ValueError(f"invalid actual_bytes for {evidence_id}")
        artifact = item.get("artifact")
        if artifact is not None:
            if not isinstance(artifact, Mapping):
                raise ValueError(f"{evidence_id}.artifact must be an object")
            _require(artifact, ("path", "byte_size", "sha256"), f"{evidence_id}.artifact")
            if actual_bytes is not None and int(artifact["byte_size"]) != int(actual_bytes):
                raise ValueError(f"{evidence_id} artifact byte_size differs from actual_bytes")
            if check_files:
                path = Path(str(artifact["path"]))
                if not path.is_file():
                    raise ValueError(f"missing evidence artifact: {path}")
                if path.stat().st_size != int(artifact["byte_size"]):
                    raise ValueError(f"evidence size mismatch: {path}")
                if sha256_file(path) != str(artifact["sha256"]):
                    raise ValueError(f"evidence digest mismatch: {path}")
    if indexed["E2"].get("status") in READY_STATES and indexed["E3"].get("status") in READY_STATES:
        if int(indexed["E3"]["actual_bytes"]) < int(indexed["E2"]["actual_bytes"]):
            raise ValueError("E3 total bytes cannot be smaller than its E2 prefix")
    canonical_json_bytes(catalog)


def quantile_key(quantile: float) -> str:
    if not math.isfinite(quantile) or not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    return f"q{int(round(quantile * 10_000)):04d}_ms"


def _remaining_bytes(item: Mapping[str, Any]) -> int | None:
    if item.get("status") == "DELIVERED":
        return 0
    value = item.get("actual_bytes")
    return None if value is None else int(value)


def action_payload_bytes(catalog: Mapping[str, Any], action_id: str) -> int | None:
    """Bytes not yet delivered, avoiding a duplicate E2 prefix for E3."""

    indexed = _index_evidence(catalog)
    if action_id not in ACTION_IDS:
        raise ValueError(f"unknown action_id: {action_id}")
    components = dict(ACTION_COMPONENTS)[action_id]
    e1_remaining = _remaining_bytes(indexed["E1"]) if "E1" in components else 0
    if e1_remaining is None:
        return None
    total = e1_remaining
    if "E3" in components:
        if indexed["E3"].get("status") != "DELIVERED":
            if indexed["E2"].get("actual_bytes") is None or indexed["E3"].get("actual_bytes") is None:
                return None
            e2_total = int(indexed["E2"]["actual_bytes"])
            continuation = int(indexed["E3"]["actual_bytes"]) - e2_total
            if continuation < 0:
                raise ValueError("negative E3 continuation")
            total += continuation
            if indexed["E2"].get("status") != "DELIVERED":
                total += e2_total
    elif "E2" in components:
        e2_remaining = _remaining_bytes(indexed["E2"])
        if e2_remaining is None:
            return None
        total += e2_remaining
    return total


def _number_or_none(value: Any) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("feature values must be finite or null")
    return result


def build_delivery_features(catalog: Mapping[str, Any], action_id: str) -> dict[str, float | None]:
    """Build the fixed LightGBM feature row for one optional action."""

    validate_catalog(catalog)
    indexed = _index_evidence(catalog)
    channel = catalog["channel"]
    transport = catalog.get("transport", {})
    components = set(dict(ACTION_COMPONENTS)[action_id])
    payload_bytes = action_payload_bytes(catalog, action_id)
    if payload_bytes is None:
        raise ValueError("delivery features require measured bytes for every action component")
    fragment_bytes = transport.get("fragment_payload_bytes")
    fragment_count = None
    if fragment_bytes is not None:
        fragment_bytes = int(fragment_bytes)
        if fragment_bytes <= 0:
            raise ValueError("fragment_payload_bytes must be positive")
        fragment_count = 0 if payload_bytes == 0 else math.ceil(payload_bytes / fragment_bytes)
    row: dict[str, float | None] = {
        "optional_payload_bytes": float(payload_bytes),
        "e0_bytes_ahead": float(indexed["E0"]["actual_bytes"]),
        "fragment_count": None if fragment_count is None else float(fragment_count),
        "fragment_pacing_ms": _number_or_none(transport.get("fragment_pacing_ms")),
        "rolling_dl_goodput_mbps": _number_or_none(channel.get("rolling_dl_goodput_mbps")),
        "queue_bytes": _number_or_none(channel.get("queue_bytes")),
        "oldest_queue_age_ms": _number_or_none(channel.get("oldest_queue_age_ms")),
        "rsrp_dbm": _number_or_none(channel.get("rsrp_dbm")),
        "rsrq_db": _number_or_none(channel.get("rsrq_db")),
        "sinr_db": _number_or_none(channel.get("sinr_db")),
        "handover_active": float(bool(channel.get("handover_active", False))),
        "serving_cell_changed": float(bool(channel.get("serving_cell_changed", False))),
        "distance_to_enb_m": _number_or_none(channel.get("distance_to_enb_m")),
        "event_age_ms": float(catalog["time"]["t_decision_ms"]) - float(catalog["time"]["t_obs_ms"]),
        "deadline_remaining_ms": _number_or_none(catalog["deadline"].get("verification_remaining_ms")),
        "concurrent_event_count": _number_or_none(channel.get("concurrent_event_count")),
        "contains_e1": float("E1" in components),
        "contains_e2": float("E2" in components),
        "contains_e3": float("E3" in components),
        "e2_already_delivered": float(indexed["E2"].get("status") == "DELIVERED"),
    }
    if tuple(row) != DELIVERY_FEATURES:
        raise RuntimeError("delivery feature order drift")
    return row


class LightGBMQuantileBundle:
    """Lazy optional LightGBM bundle for delivery-latency quantiles."""

    def __init__(self, *, quantiles: Sequence[float], models: Mapping[float, Any], manifest: Mapping[str, Any]):
        self.quantiles = tuple(float(value) for value in quantiles)
        self.models = dict(models)
        self.manifest = dict(manifest)

    @staticmethod
    def _lightgbm() -> Any:
        try:
            return importlib.import_module("lightgbm")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "LightGBM is not installed. Install the communication-ml optional dependency before training/loading quantile models."
            ) from exc

    @classmethod
    def fit(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        target_key: str,
        quantiles: Sequence[float],
        params: Mapping[str, Any] | None = None,
    ) -> "LightGBMQuantileBundle":
        if not rows:
            raise ValueError("quantile training rows are empty")
        lgb = cls._lightgbm()
        qs = tuple(float(value) for value in quantiles)
        if sorted(set(qs)) != list(qs) or any(not 0.0 < value < 1.0 for value in qs):
            raise ValueError("quantiles must be unique, sorted, and inside (0,1)")
        x = np.asarray([
            [np.nan if row.get(name) is None else float(row[name]) for name in DELIVERY_FEATURES]
            for row in rows
        ], dtype=np.float64)
        y = np.asarray([float(row[target_key]) for row in rows], dtype=np.float64)
        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("delivery target must be finite and non-negative")
        base = {
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "min_child_samples": 20,
            "random_state": 20261109,
            "verbosity": -1,
        }
        base.update(dict(params or {}))
        models: dict[float, Any] = {}
        for quantile in qs:
            model = lgb.LGBMRegressor(objective="quantile", alpha=quantile, **base)
            model.fit(x, y, feature_name=list(DELIVERY_FEATURES))
            models[quantile] = model
        return cls(
            quantiles=qs,
            models=models,
            manifest={
                "schema": "delivery_quantile_model.v1",
                "library": "lightgbm",
                "objective": "quantile",
                "target": target_key,
                "quantiles": list(qs),
                "features": list(DELIVERY_FEATURES),
                "training_rows": len(rows),
                "parameters": base,
            },
        )

    def predict(self, features: Mapping[str, Any]) -> dict[str, float]:
        if tuple(features) != DELIVERY_FEATURES:
            raise ValueError("delivery feature names/order differ from model contract")
        x = np.asarray([[
            np.nan if features[name] is None else float(features[name])
            for name in DELIVERY_FEATURES
        ]])
        values: list[float] = []
        for quantile in self.quantiles:
            value = float(self.models[quantile].predict(x)[0])
            if not math.isfinite(value):
                raise ValueError("LightGBM produced a non-finite quantile")
            values.append(max(0.0, value))
        repaired = sorted(values)
        return {
            **{f"raw_{quantile_key(q)}": value for q, value in zip(self.quantiles, values, strict=True)},
            **{quantile_key(q): value for q, value in zip(self.quantiles, repaired, strict=True)},
        }

    def save(self, output_dir: str | Path) -> dict[str, Any]:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        model_files: dict[str, dict[str, Any]] = {}
        for quantile in self.quantiles:
            filename = f"delivery_{quantile_key(quantile).removesuffix('_ms')}.txt"
            path = output / filename
            booster = getattr(self.models[quantile], "booster_", self.models[quantile])
            booster.save_model(str(path))
            model_files[quantile_key(quantile)] = {
                "path": filename,
                "sha256": sha256_file(path),
                "byte_size": path.stat().st_size,
            }
        manifest = {**self.manifest, "model_files": model_files}
        exclusive_write_json(output / "manifest.json", manifest)
        return manifest

    @classmethod
    def load(cls, model_dir: str | Path) -> "LightGBMQuantileBundle":
        root = Path(model_dir).resolve(strict=True)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("features") != list(DELIVERY_FEATURES):
            raise ValueError("quantile model feature contract mismatch")
        lgb = cls._lightgbm()
        models: dict[float, Any] = {}
        for quantile in manifest["quantiles"]:
            descriptor = manifest["model_files"][quantile_key(float(quantile))]
            path = root / descriptor["path"]
            if sha256_file(path) != descriptor["sha256"]:
                raise ValueError(f"quantile model digest mismatch: {path}")
            models[float(quantile)] = lgb.Booster(model_file=str(path))
        return cls(quantiles=manifest["quantiles"], models=models, manifest=manifest)


class MaskedActorCritic(nn.Module):
    """Small actor-critic used by the future closed-loop ns-3 integration."""

    def __init__(self, observation_dim: int, action_dim: int = len(ACTION_IDS), hidden_dim: int = 128):
        super().__init__()
        if observation_dim <= 0 or action_dim != len(ACTION_IDS) or hidden_dim <= 0:
            raise ValueError("invalid actor-critic dimensions")
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.backbone = nn.Sequential(
            nn.Linear(observation_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, observation: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.backbone(observation)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


def masked_categorical(logits: Tensor, action_mask: Tensor) -> Categorical:
    if logits.shape != action_mask.shape:
        raise ValueError("logits and action_mask shapes differ")
    mask = action_mask.to(dtype=torch.bool)
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("each batch item must have at least one valid action")
    return Categorical(logits=logits.masked_fill(~mask, torch.finfo(logits.dtype).min))


def ppo_clipped_objective(
    *,
    new_log_prob: Tensor,
    old_log_prob: Tensor,
    advantage: Tensor,
    new_value: Tensor,
    value_target: Tensor,
    entropy: Tensor,
    clip_ratio: float,
    value_coefficient: float,
    entropy_coefficient: float,
) -> dict[str, Tensor]:
    """Pure PPO objective; masks are applied before new_log_prob is produced."""

    if not 0.0 < clip_ratio < 1.0:
        raise ValueError("clip_ratio must be in (0,1)")
    ratio = torch.exp(new_log_prob - old_log_prob)
    policy_loss = -torch.minimum(
        ratio * advantage,
        torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantage,
    ).mean()
    value_loss = torch.nn.functional.mse_loss(new_value, value_target)
    entropy_mean = entropy.mean()
    total = policy_loss + value_coefficient * value_loss - entropy_coefficient * entropy_mean
    return {
        "loss": total,
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy_mean,
    }


def _transmission_plan(catalog: Mapping[str, Any], action_id: str) -> list[dict[str, Any]]:
    indexed = _index_evidence(catalog)
    components = set(dict(ACTION_COMPONENTS)[action_id])
    plan = [{
        "evidence_id": "E0",
        "component": "FULL",
        "actual_bytes": int(indexed["E0"]["actual_bytes"]),
        "priority": 0,
        "rule": "FIXED_MANDATORY_PRIORITY_BEARER",
    }]
    priority = 1
    if "E1" in components and indexed["E1"].get("status") != "DELIVERED":
        plan.append({
            "evidence_id": "E1",
            "component": "FULL",
            "actual_bytes": int(indexed["E1"]["actual_bytes"]),
            "priority": priority,
            "rule": "MASKED_PPO_SELECTED",
        })
        priority += 1
    if "E3" in components:
        if indexed["E2"].get("status") != "DELIVERED":
            plan.append({
                "evidence_id": "E2",
                "component": "E3_PREFIX_FRAME",
                "actual_bytes": int(indexed["E2"]["actual_bytes"]),
                "priority": priority,
                "rule": "E3_PREFIX_DEPENDENCY",
            })
            priority += 1
        if indexed["E3"].get("status") != "DELIVERED":
            continuation = int(indexed["E3"]["actual_bytes"]) - int(indexed["E2"]["actual_bytes"])
            plan.append({
                "evidence_id": "E3",
                "component": "CONTINUATION_AFTER_E2",
                "actual_bytes": continuation,
                "priority": priority,
                "rule": "MASKED_PPO_SELECTED",
            })
    elif "E2" in components and indexed["E2"].get("status") != "DELIVERED":
        plan.append({
            "evidence_id": "E2",
            "component": "FULL",
            "actual_bytes": int(indexed["E2"]["actual_bytes"]),
            "priority": priority,
            "rule": "MASKED_PPO_SELECTED",
        })
    return plan


def build_action_candidates(
    catalog: Mapping[str, Any],
    forecasts: Mapping[str, Mapping[str, Any]],
    *,
    mask_quantile: float,
) -> list[dict[str, Any]]:
    """Create auditable masks from availability, semantics, and latency."""

    validate_catalog(catalog)
    indexed = _index_evidence(catalog)
    deadline = catalog["deadline"].get("verification_remaining_ms")
    qkey = quantile_key(mask_quantile)
    camera_status = str(catalog["camera_state"]["status"])
    candidates: list[dict[str, Any]] = []
    for action_id, components in ACTION_COMPONENTS:
        reasons: list[str] = []
        if action_id != "A0_E0_ONLY":
            for evidence_id in set(components):
                if indexed[evidence_id].get("status") not in READY_STATES:
                    reasons.append(f"{evidence_id}_NOT_READY")
            # E2 has zero value under camera degradation. E3 remains eligible
            # because temporal motion is a separate value, with E2 as prefix.
            if camera_status in {"DEGRADED", "UNAVAILABLE"} and "E2" in components and "E3" not in components:
                reasons.append("E2_ZERO_VALUE_WHEN_CAMERA_DEGRADED")
            prediction = forecasts.get(action_id)
            if deadline is None:
                reasons.append("VERIFICATION_DEADLINE_UNAVAILABLE")
            if prediction is None or prediction.get(qkey) is None:
                reasons.append(f"DELIVERY_{qkey.upper()}_UNAVAILABLE")
            elif deadline is not None and float(prediction[qkey]) > float(deadline):
                reasons.append(f"DELIVERY_{qkey.upper()}_EXCEEDS_DEADLINE")
        candidates.append({
            "action_id": action_id,
            "components": list(components),
            "optional_payload_bytes": action_payload_bytes(catalog, action_id),
            "delivery_forecast": deepcopy(forecasts.get(action_id)),
            "valid": not reasons,
            "mask_reasons": reasons,
            "e2_value_multiplier": (
                0.0
                if camera_status in {"DEGRADED", "UNAVAILABLE"} and "E2" in components
                else 1.0
            ),
        })
    if not candidates[0]["valid"] or not any(item["valid"] for item in candidates):
        raise RuntimeError("A0 E0-only fallback must always remain valid")
    return candidates


def build_decision(
    catalog: Mapping[str, Any],
    *,
    forecasts: Mapping[str, Mapping[str, Any]],
    mask_quantile: float,
    action_logits: Sequence[float] | None,
    model_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one decision without allowing learned policy to suppress E0."""

    validate_catalog(catalog)
    candidates = build_action_candidates(catalog, forecasts, mask_quantile=mask_quantile)
    mask = [bool(item["valid"]) for item in candidates]
    if action_logits is None:
        selected_index = 0
        selection_reason = "PPO_MODEL_UNAVAILABLE_E0_ONLY"
        serialized_logits = None
    else:
        if len(action_logits) != len(ACTION_IDS):
            raise ValueError("action_logits length differs from action contract")
        logits = np.asarray(action_logits, dtype=np.float64)
        if not np.isfinite(logits).all():
            raise ValueError("action_logits must be finite")
        logits[~np.asarray(mask, dtype=bool)] = -np.inf
        selected_index = int(np.argmax(logits))
        selection_reason = "MASKED_PPO_ARGMAX"
        serialized_logits = [float(value) for value in action_logits]
    selected = ACTION_IDS[selected_index]
    decision = {
        "schema": DECISION_SCHEMA_ID,
        "identity": deepcopy(catalog["identity"]),
        "time": deepcopy(catalog["time"]),
        "trigger": deepcopy(catalog["trigger"]),
        "fixed_rule": {
            "evidence_id": "E0",
            "action": "SEND_FIRST",
            "bearer": "PRIORITY",
            "excluded_from_ppo": True,
        },
        "learned_policy": {
            "quantile_model": deepcopy(model_identity),
            "mask_quantile": mask_quantile,
            "action_ids": list(ACTION_IDS),
            "action_mask": mask,
            "action_logits": serialized_logits,
            "selected_action_id": selected,
            "selection_reason": selection_reason,
            "candidates": candidates,
        },
        "transmission_plan": _transmission_plan(catalog, selected),
        "e4_stream": {
            "selection_scope": "OUTSIDE_MASKED_PPO",
            "value_scope": "EXCLUDED_FROM_EVIDENCE_UTILITY",
            "controller": "EXTERNAL_BEST_EFFORT_SPARE_BANDWIDTH",
            "evaluation_metric": "STALL",
            "catalog_status": _index_evidence(catalog)["E4"].get("status"),
        },
        "claim_boundary": (
            "Research policy decision; not an operational railway-safety or LTE-R SLA claim."
        ),
    }
    validate_decision(decision)
    return decision


def validate_decision(decision: Mapping[str, Any]) -> None:
    _walk_finite(decision)
    _require(
        decision,
        ("schema", "identity", "fixed_rule", "learned_policy", "transmission_plan", "e4_stream"),
        "$",
    )
    if decision["schema"] != DECISION_SCHEMA_ID:
        raise ValueError("unexpected decision schema")
    fixed = decision["fixed_rule"]
    if (
        fixed.get("evidence_id") != "E0"
        or fixed.get("action") != "SEND_FIRST"
        or not fixed.get("excluded_from_ppo")
    ):
        raise ValueError("E0 fixed-rule contract was violated")
    learned = decision["learned_policy"]
    if learned.get("action_ids") != list(ACTION_IDS):
        raise ValueError("action index contract drift")
    mask = learned.get("action_mask")
    if (
        not isinstance(mask, list)
        or len(mask) != len(ACTION_IDS)
        or not all(isinstance(value, bool) for value in mask)
    ):
        raise ValueError("invalid action mask")
    selected = str(learned.get("selected_action_id"))
    if selected not in ACTION_IDS or not mask[ACTION_IDS.index(selected)]:
        raise ValueError("selected action is masked")
    for candidate in learned.get("candidates", []):
        if set(candidate.get("components", [])) & {"E0", "E4"}:
            raise ValueError("E0/E4 leaked into learned action components")
    plan = decision["transmission_plan"]
    if not plan or plan[0].get("evidence_id") != "E0" or plan[0].get("priority") != 0:
        raise ValueError("E0 must be the first transmission")
    if any(item.get("evidence_id") == "E4" for item in plan):
        raise ValueError("E4 may not appear in PPO transmission plan")
    priorities = [int(item["priority"]) for item in plan]
    if priorities != sorted(priorities) or len(priorities) != len(set(priorities)):
        raise ValueError("transmission priorities must be unique and ordered")
    canonical_json_bytes(decision)
