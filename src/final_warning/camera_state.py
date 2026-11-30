"""Reference-bound camera condition grading for perception.v1 records.

This module is an append-only research sidecar.  It never changes perception
objects, warnings, geometry, tracking, or evidence references.  A camera label
is only produced when a readable current image and an explicitly supplied
reference image are both available.
"""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .availability import CAMERA_FEATURE_NAMES, camera_health_features
from .io_utils import content_sha256, sha256_file
from .perception_adapter import validate_perception_record


CAMERA_STATE_SCHEMA_ID = "camera_state.v1"
CAMERA_STATE_LABELS = frozenset({
    "CLEAN", "PARTIAL", "DEGRADED", "UNAVAILABLE", "UNKNOWN",
})


def validate_camera_state_config(config: Mapping[str, Any]) -> None:
    required = {
        "comparison_width_px", "canny_low", "canny_high",
        "edge_tolerance_radius_px", "minimum_reference_edge_pixels",
        "luma_difference_scale", "weights", "clean_score_min",
        "partial_score_min", "eligible_physical_states",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(f"camera-state config missing keys: {missing}")
    if int(config["comparison_width_px"]) < 64:
        raise ValueError("comparison_width_px must be at least 64")
    if not 0 <= int(config["canny_low"]) < int(config["canny_high"]) <= 255:
        raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255")
    if int(config["edge_tolerance_radius_px"]) < 0:
        raise ValueError("edge_tolerance_radius_px must be non-negative")
    if int(config["minimum_reference_edge_pixels"]) < 1:
        raise ValueError("minimum_reference_edge_pixels must be positive")
    if float(config["luma_difference_scale"]) <= 0:
        raise ValueError("luma_difference_scale must be positive")
    weights = dict(config["weights"])
    expected = {
        "reference_edge_retention", "pixel_similarity", "contrast_preservation",
        "blur_preservation", "luma_similarity",
    }
    if set(weights) != expected:
        raise ValueError(f"weights must contain exactly: {sorted(expected)}")
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in weights.values()):
        raise ValueError("camera-state weights must be finite and non-negative")
    if not math.isclose(sum(map(float, weights.values())), 1.0, abs_tol=1e-9):
        raise ValueError("camera-state weights must sum to one")
    partial = float(config["partial_score_min"])
    clean = float(config["clean_score_min"])
    if not 0.0 <= partial < clean <= 1.0:
        raise ValueError("thresholds must satisfy 0 <= partial < clean <= 1")
    states = list(config["eligible_physical_states"])
    if not states or len(states) != len(set(map(str, states))):
        raise ValueError("eligible_physical_states must be a unique non-empty list")


def _read_rgb(path: str | Path, comparison_width_px: int) -> np.ndarray:
    target = Path(path).resolve(strict=True)
    bgr = cv2.imread(str(target), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"could not decode image: {target}")
    height, width = bgr.shape[:2]
    scale = min(1.0, comparison_width_px / float(width))
    if scale < 1.0:
        bgr = cv2.resize(
            bgr,
            (comparison_width_px, max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _symmetric_preservation(current: float, reference: float) -> float:
    floor = 1e-6
    ratio = min(current / max(reference, floor), reference / max(current, floor))
    return float(np.clip(ratio, 0.0, 1.0))


def compare_camera_images(
    current_path: str | Path,
    reference_path: str | Path,
    *,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Return bounded visual-condition signals without modifying either file."""

    validate_camera_state_config(config)
    width = int(config["comparison_width_px"])
    current = _read_rgb(current_path, width)
    reference = _read_rgb(reference_path, width)
    if current.shape != reference.shape:
        raise ValueError(
            f"current/reference image shape mismatch: {current.shape} != {reference.shape}"
        )
    current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    current_edges = cv2.Canny(
        current_gray, int(config["canny_low"]), int(config["canny_high"]),
    ) > 0
    reference_edges = cv2.Canny(
        reference_gray, int(config["canny_low"]), int(config["canny_high"]),
    ) > 0
    reference_edge_count = int(reference_edges.sum())
    if reference_edge_count < int(config["minimum_reference_edge_pixels"]):
        raise ValueError(
            f"reference has insufficient edges: {reference_edge_count}"
        )
    radius = int(config["edge_tolerance_radius_px"])
    if radius:
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
        current_dilated = cv2.dilate(current_edges.astype(np.uint8), kernel) > 0
        reference_dilated = cv2.dilate(reference_edges.astype(np.uint8), kernel) > 0
    else:
        current_dilated = current_edges
        reference_dilated = reference_edges
    reference_edge_retention = float(
        np.logical_and(reference_edges, current_dilated).sum() / reference_edge_count
    )
    current_edge_count = int(current_edges.sum())
    current_edge_explained = float(
        np.logical_and(current_edges, reference_dilated).sum() / max(current_edge_count, 1)
    )
    current_health = camera_health_features(current)
    reference_health = camera_health_features(reference)
    feature_current = {
        name: float(value) for name, value in zip(CAMERA_FEATURE_NAMES, current_health, strict=True)
    }
    feature_reference = {
        name: float(value) for name, value in zip(CAMERA_FEATURE_NAMES, reference_health, strict=True)
    }
    pixel_similarity = float(np.clip(
        1.0 - np.mean(np.abs(current.astype(np.float32) - reference.astype(np.float32))) / 255.0,
        0.0,
        1.0,
    ))
    contrast_preservation = _symmetric_preservation(
        feature_current["luma_std"], feature_reference["luma_std"],
    )
    blur_preservation = _symmetric_preservation(
        feature_current["blur_log"], feature_reference["blur_log"],
    )
    luma_similarity = float(np.clip(
        1.0 - abs(feature_current["mean_luma"] - feature_reference["mean_luma"])
        / float(config["luma_difference_scale"]),
        0.0,
        1.0,
    ))
    score_components = {
        "reference_edge_retention": reference_edge_retention,
        "pixel_similarity": pixel_similarity,
        "contrast_preservation": contrast_preservation,
        "blur_preservation": blur_preservation,
        "luma_similarity": luma_similarity,
    }
    weights = {key: float(value) for key, value in config["weights"].items()}
    score = float(sum(score_components[key] * weights[key] for key in weights))
    return {
        "visual_condition_score": float(np.clip(score, 0.0, 1.0)),
        "score_components": score_components,
        "reference_edge_count": reference_edge_count,
        "current_edge_count": current_edge_count,
        "current_edge_explained": current_edge_explained,
        "current_health_features": feature_current,
        "reference_health_features": feature_reference,
        "comparison_shape_hwc": list(current.shape),
    }


def label_from_visual_score(score: float, config: Mapping[str, Any]) -> str:
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("visual condition score must be finite in [0,1]")
    if score >= float(config["clean_score_min"]):
        return "CLEAN"
    if score >= float(config["partial_score_min"]):
        return "PARTIAL"
    return "DEGRADED"


def fusion_consistency(
    record: Mapping[str, Any], *, eligible_physical_states: Sequence[str],
) -> dict[str, Any]:
    eligible_states = set(map(str, eligible_physical_states))
    eligible = [
        obj for obj in record.get("objects", [])
        if str(obj.get("zone", {}).get("physical_state")) in eligible_states
    ]
    used = [
        obj for obj in eligible
        if obj.get("camera_association", {}).get("status") == "MATCHED_AND_USED"
    ]
    evaluated = [
        obj for obj in eligible
        if obj.get("camera_association", {}).get("status") not in {
            "NOT_EVALUATED", "UNKNOWN", None,
        }
    ]
    ratio = None if not eligible else len(used) / len(eligible)
    return {
        "eligible_object_count": len(eligible),
        "evaluated_object_count": len(evaluated),
        "matched_and_used_count": len(used),
        "matched_and_used_ratio": ratio,
        "policy": "DIAGNOSTIC_ONLY_NOT_USED_FOR_GRADE_PENDING_CALIBRATION",
        "status": (
            "NO_ELIGIBLE_OBJECTS" if not eligible
            else ("AT_LEAST_ONE_MATCH_USED" if used else "NO_MATCH_USED")
        ),
    }


def _source_image_path(record: Mapping[str, Any]) -> str | None:
    rows = [
        item for item in record.get("evidence", [])
        if item.get("kind") == "SOURCE_IMAGE_REFERENCE"
        and item.get("generation_status") in {"REFERENCED_EXISTING", "GENERATED"}
    ]
    if len(rows) != 1:
        return None
    path = rows[0].get("path")
    return path if isinstance(path, str) else None


def grade_camera_state(
    record: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    reference: Mapping[str, Any] | None,
    current_image_override: str | Path | None = None,
) -> dict[str, Any]:
    """Grade one frame. Missing evidence yields UNKNOWN/UNAVAILABLE, never a guess."""

    validate_camera_state_config(config)
    front = record.get("sensors", {}).get("front_l", {})
    fusion = fusion_consistency(
        record, eligible_physical_states=config["eligible_physical_states"],
    )
    base = {
        "schema": CAMERA_STATE_SCHEMA_ID,
        "label": None,
        "visual_condition_score": None,
        "score_type": "REFERENCE_BOUND_RULE_V1",
        "runtime_availability_score": front.get("availability_score"),
        "runtime_availability_score_type": front.get("availability_score_type"),
        "fusion_consistency": fusion,
        "visual_signals": None,
        "reference": None,
        "validation_status": "DRAFT_SYNTHETIC_ONLY_NOT_SAFETY_VALIDATED",
    }
    if front.get("input_status") != "PRESENT":
        base.update({
            "label": "UNAVAILABLE",
            "status": "CAMERA_INPUT_NOT_PRESENT",
        })
        return base
    current_path = str(current_image_override) if current_image_override is not None else _source_image_path(record)
    if current_path is None or not Path(current_path).is_file():
        base.update({
            "label": "UNAVAILABLE",
            "status": "CURRENT_IMAGE_MISSING_OR_UNBOUND",
        })
        return base
    if reference is None or not isinstance(reference.get("path"), str):
        base.update({
            "label": "UNKNOWN",
            "status": "REFERENCE_NOT_PROVIDED",
        })
        return base
    reference_path = Path(str(reference["path"]))
    if not reference_path.is_file():
        base.update({
            "label": "UNKNOWN",
            "status": "REFERENCE_FILE_MISSING",
            "reference": {
                "path": str(reference_path),
                "kind": reference.get("kind", "UNKNOWN"),
                "sha256": None,
                "byte_size": None,
            },
        })
        return base
    try:
        signals = compare_camera_images(current_path, reference_path, config=config)
    except (OSError, ValueError, cv2.error) as exc:
        base.update({
            "label": "UNKNOWN",
            "status": "REFERENCE_COMPARISON_FAILED",
            "error_type": type(exc).__name__,
        })
        return base
    score = float(signals["visual_condition_score"])
    current_resolved = Path(current_path).resolve(strict=True)
    reference_resolved = reference_path.resolve(strict=True)
    identity_reference = current_resolved == reference_resolved
    base.update({
        "label": label_from_visual_score(score, config),
        "visual_condition_score": score,
        "status": "GRADED",
        "visual_signals": signals,
        "reference": {
            "path": str(reference_resolved),
            "kind": reference.get("kind", "UNKNOWN"),
            "sha256": sha256_file(reference_resolved),
            "byte_size": reference_resolved.stat().st_size,
            "same_file_as_current": identity_reference,
        },
        "current_image": {
            "path": str(current_resolved),
            "sha256": sha256_file(current_resolved),
            "byte_size": current_resolved.stat().st_size,
            "override_used": current_image_override is not None,
        },
        "validation_status": (
            "DRAFT_IDENTITY_REFERENCE_DIAGNOSTIC_NOT_INDEPENDENT"
            if identity_reference
            else "DRAFT_SYNTHETIC_OR_BASELINE_REFERENCE_NOT_SAFETY_VALIDATED"
        ),
    })
    return base


def _assert_source_invariants(source: Mapping[str, Any], output: Mapping[str, Any]) -> None:
    protected = ("objects", "warnings", "evidence", "status", "observation_time", "processing", "units")
    for key in protected:
        if source.get(key) != output.get(key):
            raise RuntimeError(f"camera-state sidecar changed protected field: {key}")
    source_front = dict(source.get("sensors", {}).get("front_l", {}))
    output_front = dict(output.get("sensors", {}).get("front_l", {}))
    output_front.pop("camera_state", None)
    if source_front != output_front:
        raise RuntimeError("camera-state sidecar changed existing front_l sensor fields")
    if source.get("sensors", {}).get("os2") != output.get("sensors", {}).get("os2"):
        raise RuntimeError("camera-state sidecar changed OS2 sensor fields")


def apply_camera_state(
    records: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    references: Mapping[tuple[str, str], Mapping[str, Any]],
    output_run_id: str,
    current_image_overrides: Mapping[tuple[str, str], str | Path] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Append frame-level camera-state data and preserve every source result."""

    validate_camera_state_config(config)
    source_digests = [content_sha256(row) for row in records]
    outputs: list[dict[str, Any]] = []
    labels: dict[str, int] = {label: 0 for label in sorted(CAMERA_STATE_LABELS)}
    identity_references = 0
    for index, source_value in enumerate(records):
        validate_perception_record(source_value)
        source = deepcopy(dict(source_value))
        scene = str(source["identity"]["scene_id"])
        frame = str(source["identity"]["frame_id"])
        key = (scene, frame)
        state = grade_camera_state(
            source_value,
            config=config,
            reference=references.get(key),
            current_image_override=(current_image_overrides or {}).get(key),
        )
        labels[state["label"]] += 1
        if (state.get("reference") or {}).get("same_file_as_current"):
            identity_references += 1
        source["sensors"]["front_l"]["camera_state"] = state
        source["identity"]["source_run_id"] = source["identity"]["run_id"]
        source["identity"]["run_id"] = output_run_id
        previous_revision = str(source.get("schema_revision", "perception.v1"))
        source["schema_revision"] = previous_revision + "+camera_state.v1"
        source.setdefault("source_binding", {})["camera_state_sidecar"] = {
            "schema": CAMERA_STATE_SCHEMA_ID,
            "source_record_sha256": source_digests[index],
            "reference_key": {"scene_id": scene, "frame_id": frame},
            "config": deepcopy(dict(config)),
        }
        _assert_source_invariants(source_value, source)
        validate_camera_state_record(source)
        outputs.append(source)
    if [content_sha256(row) for row in records] != source_digests:
        raise RuntimeError("camera-state sidecar mutated source records")
    summary = {
        "schema": CAMERA_STATE_SCHEMA_ID,
        "source_record_count": len(records),
        "output_record_count": len(outputs),
        "source_object_count": sum(len(row.get("objects", [])) for row in records),
        "output_object_count": sum(len(row.get("objects", [])) for row in outputs),
        "deleted_object_count": 0,
        "label_counts": labels,
        "identity_reference_count": identity_references,
        "fusion_policy": "DIAGNOSTIC_ONLY_NOT_USED_FOR_GRADE_PENDING_CALIBRATION",
        "claim_boundary": (
            "Draft reference-bound camera condition labels validated only with synthetic "
            "dirt/frost; not operational sensor-health or railway-safety performance."
        ),
    }
    return outputs, summary


def validate_camera_state_record(record: Mapping[str, Any]) -> None:
    validate_perception_record(record)
    revision = str(record.get("schema_revision", ""))
    if not revision.endswith("+camera_state.v1"):
        raise ValueError("missing camera-state schema revision")
    state = record.get("sensors", {}).get("front_l", {}).get("camera_state")
    if not isinstance(state, Mapping) or state.get("schema") != CAMERA_STATE_SCHEMA_ID:
        raise ValueError("missing camera-state payload")
    if state.get("label") not in CAMERA_STATE_LABELS:
        raise ValueError("invalid camera-state label")
    score = state.get("visual_condition_score")
    if score is not None and (
        not isinstance(score, (int, float)) or not math.isfinite(float(score)) or not 0 <= float(score) <= 1
    ):
        raise ValueError("invalid camera-state score")
    if state.get("label") in {"CLEAN", "PARTIAL", "DEGRADED"} and score is None:
        raise ValueError("graded camera state requires a score")
    if state.get("label") in {"UNAVAILABLE", "UNKNOWN"} and score is not None:
        raise ValueError("unavailable/unknown camera state must not manufacture a score")
