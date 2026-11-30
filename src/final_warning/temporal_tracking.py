"""Deterministic one-second temporal tracking sidecar for perception.v1.

The tracker is append-only: it may add track/event/motion fields but cannot
delete objects or change classification, geometry, zone, warning, or evidence
content. Association is restricted to configured physical states.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .io_utils import content_sha256, sha256_bytes
from .perception_adapter import validate_perception_record


TRACKING_SCHEMA_ID = "temporal_tracking.v1"


def _track_id(scene_id: str, frame_id: str, detection_id: str) -> str:
    token = f"{TRACKING_SCHEMA_ID}:{scene_id}:{frame_id}:{detection_id}".encode("utf-8")
    return "trk-" + sha256_bytes(token)[:24]


def _event_id(track_id: str) -> str:
    return "evt-" + track_id.removeprefix("trk-")


def _vector(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite xyz vector")
    return result


def _xy_iou(center_a: np.ndarray, extent_a: np.ndarray, center_b: np.ndarray, extent_b: np.ndarray) -> float:
    minimum_a = center_a[:2] - extent_a[:2] / 2.0
    maximum_a = center_a[:2] + extent_a[:2] / 2.0
    minimum_b = center_b[:2] - extent_b[:2] / 2.0
    maximum_b = center_b[:2] + extent_b[:2] / 2.0
    overlap = np.maximum(0.0, np.minimum(maximum_a, maximum_b) - np.maximum(minimum_a, minimum_b))
    intersection = float(np.prod(overlap))
    area_a = float(np.prod(np.maximum(extent_a[:2], 1e-6)))
    area_b = float(np.prod(np.maximum(extent_b[:2], 1e-6)))
    union = area_a + area_b - intersection
    return 0.0 if union <= 0.0 else intersection / union


@dataclass
class _Observation:
    timestamp_ns: int
    frame_id: str
    detection_id: str
    center: np.ndarray
    extent: np.ndarray
    classification: str


@dataclass
class _Track:
    track_id: str
    event_id: str
    scene_id: str
    observations: list[_Observation] = field(default_factory=list)
    total_observations: int = 0
    class_counts: Counter[str] = field(default_factory=Counter)
    state_counts: Counter[str] = field(default_factory=Counter)
    speed_samples: list[float] = field(default_factory=list)

    @property
    def last(self) -> _Observation:
        return self.observations[-1]


def validate_tracker_config(config: Mapping[str, Any]) -> None:
    required = (
        "history_window_ms", "max_interframe_gap_ms", "base_gate_m",
        "maximum_association_speed_mps", "extent_gate_scale",
        "maximum_extent_area_ratio", "iou_cost_weight",
        "extent_cost_weight", "class_mismatch_cost",
        "minimum_velocity_observations", "minimum_direction_speed_mps",
        "eligible_physical_states",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"tracking config missing keys: {missing}")
    positive = required[:10]
    for key in positive:
        value = float(config[key])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{key} must be finite and positive")
    direction_floor = float(config["minimum_direction_speed_mps"])
    if not math.isfinite(direction_floor) or direction_floor < 0.0:
        raise ValueError("minimum_direction_speed_mps must be finite and non-negative")
    if int(config["minimum_velocity_observations"]) < 2:
        raise ValueError("minimum_velocity_observations must be at least two")
    states = config["eligible_physical_states"]
    if not isinstance(states, list) or not states or len(states) != len(set(states)):
        raise ValueError("eligible_physical_states must be a unique non-empty list")


def _velocity(track: _Track, config: Mapping[str, Any]) -> dict[str, Any]:
    observations = track.observations
    minimum = int(config["minimum_velocity_observations"])
    if len(observations) < minimum:
        return {
            "velocity_mps": None,
            "velocity_os2_mps": None,
            "speed_mps": None,
            "direction_os2_unit": None,
            "sample_count": len(observations),
            "span_ms": None if len(observations) < 2 else (
                observations[-1].timestamp_ns - observations[0].timestamp_ns
            ) / 1e6,
            "fit_rmse_m": None,
            "status": "INSUFFICIENT_TRACK_HISTORY",
            "estimator": "LINEAR_LEAST_SQUARES_OVER_TRAILING_WINDOW",
        }
    times = np.asarray([
        (item.timestamp_ns - observations[-1].timestamp_ns) / 1e9
        for item in observations
    ], dtype=np.float64)
    centers = np.asarray([item.center for item in observations], dtype=np.float64)
    design = np.column_stack((times, np.ones_like(times)))
    coefficients, _, _, _ = np.linalg.lstsq(design, centers, rcond=None)
    velocity = coefficients[0]
    fitted = design @ coefficients
    rmse = float(np.sqrt(np.mean(np.sum((fitted - centers) ** 2, axis=1))))
    speed = float(np.linalg.norm(velocity))
    direction = (
        None
        if speed < float(config["minimum_direction_speed_mps"])
        else [float(value) for value in velocity / speed]
    )
    track.speed_samples.append(speed)
    return {
        # Backward-compatible scalar field plus explicit vector.
        "velocity_mps": speed,
        "velocity_os2_mps": [float(value) for value in velocity],
        "speed_mps": speed,
        "direction_os2_unit": direction,
        "sample_count": len(observations),
        "span_ms": (observations[-1].timestamp_ns - observations[0].timestamp_ns) / 1e6,
        "fit_rmse_m": rmse,
        "status": "ESTIMATED_LINEAR_REGRESSION_1S",
        "estimator": "LINEAR_LEAST_SQUARES_OVER_TRAILING_WINDOW",
    }


def _predicted_center(track: _Track, timestamp_ns: int, config: Mapping[str, Any]) -> np.ndarray:
    if len(track.observations) < int(config["minimum_velocity_observations"]):
        return track.last.center
    motion = _velocity_without_side_effect(track, config)
    if motion is None:
        return track.last.center
    dt = (timestamp_ns - track.last.timestamp_ns) / 1e9
    return track.last.center + motion * dt


def _velocity_without_side_effect(track: _Track, config: Mapping[str, Any]) -> np.ndarray | None:
    observations = track.observations
    if len(observations) < int(config["minimum_velocity_observations"]):
        return None
    times = np.asarray([
        (item.timestamp_ns - observations[-1].timestamp_ns) / 1e9
        for item in observations
    ], dtype=np.float64)
    centers = np.asarray([item.center for item in observations], dtype=np.float64)
    design = np.column_stack((times, np.ones_like(times)))
    coefficients, _, _, _ = np.linalg.lstsq(design, centers, rcond=None)
    return coefficients[0]


def _association(
    track: _Track,
    observation: _Observation,
    config: Mapping[str, Any],
) -> tuple[float, dict[str, float]] | None:
    dt = (observation.timestamp_ns - track.last.timestamp_ns) / 1e9
    if dt <= 0.0 or dt * 1000.0 > float(config["max_interframe_gap_ms"]):
        return None
    prediction = _predicted_center(track, observation.timestamp_ns, config)
    distance = float(np.linalg.norm(prediction[:2] - observation.center[:2]))
    diagonal = 0.5 * (
        float(np.linalg.norm(track.last.extent[:2]))
        + float(np.linalg.norm(observation.extent[:2]))
    )
    gate = (
        float(config["base_gate_m"])
        + float(config["maximum_association_speed_mps"]) * dt
        + float(config["extent_gate_scale"]) * diagonal
    )
    if distance > gate:
        return None
    area_a = float(np.prod(np.maximum(track.last.extent[:2], 1e-6)))
    area_b = float(np.prod(np.maximum(observation.extent[:2], 1e-6)))
    extent_ratio = max(area_a, area_b) / min(area_a, area_b)
    if extent_ratio > float(config["maximum_extent_area_ratio"]):
        return None
    iou = _xy_iou(track.last.center, track.last.extent, observation.center, observation.extent)
    class_penalty = (
        0.0
        if track.last.classification == observation.classification
        else float(config["class_mismatch_cost"])
    )
    cost = (
        distance / gate
        + float(config["iou_cost_weight"]) * (1.0 - iou)
        + float(config["extent_cost_weight"]) * abs(math.log(extent_ratio))
        + class_penalty
    )
    return cost, {
        "center_distance_m": distance,
        "association_gate_m": gate,
        "xy_iou": iou,
        "extent_area_ratio": extent_ratio,
        "delta_time_ms": dt * 1000.0,
    }


def _eligible_observation(
    obj: Mapping[str, Any],
    *,
    timestamp_ns: int,
    frame_id: str,
    eligible_states: set[str],
) -> _Observation | None:
    if str(obj.get("zone", {}).get("physical_state")) not in eligible_states:
        return None
    geometry = obj.get("geometry", {})
    center = geometry.get("observed_center_m")
    extent = geometry.get("estimated_extent_m")
    if center is None or extent is None or geometry.get("coordinate_frame") != "os2":
        return None
    return _Observation(
        timestamp_ns=timestamp_ns,
        frame_id=frame_id,
        detection_id=str(obj["detection_id"]),
        center=_vector(center, "observed_center_m"),
        extent=np.maximum(_vector(extent, "estimated_extent_m"), 1e-6),
        classification=str(obj.get("classification", {}).get("label", "UNKNOWN")),
    )


def _prune_history(track: _Track, timestamp_ns: int, window_ns: int) -> None:
    cutoff = timestamp_ns - window_ns
    track.observations = [
        item for item in track.observations if item.timestamp_ns >= cutoff
    ]


def _source_invariants(source: Mapping[str, Any], tracked: Mapping[str, Any]) -> None:
    if source["warnings"] != tracked["warnings"]:
        raise RuntimeError("tracking sidecar changed warning output")
    if source["evidence"] != tracked["evidence"]:
        raise RuntimeError("tracking sidecar changed evidence references")
    if len(source["objects"]) != len(tracked["objects"]):
        raise RuntimeError("tracking sidecar changed object count")
    protected = (
        "detection_id", "classification", "geometry", "camera_association",
        "zone", "evidence_ids",
    )
    for before, after in zip(source["objects"], tracked["objects"], strict=True):
        for key in protected:
            if before.get(key) != after.get(key):
                raise RuntimeError(f"tracking sidecar changed protected object field: {key}")


def apply_temporal_tracking(
    records: Sequence[Mapping[str, Any]],
    *,
    config: Mapping[str, Any],
    output_run_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Track eligible proposal objects while preserving every source object."""

    validate_tracker_config(config)
    source_digests = [content_sha256(record) for record in records]
    for record in records:
        validate_perception_record(record)
    indexed = list(enumerate(records))
    # JSONL order is the source observation order. Keep it within each scene
    # so an explicit input-failure row with a null timestamp stays in place.
    indexed.sort(key=lambda pair: (
        str(pair[1]["identity"]["scene_id"]),
        pair[0],
    ))
    active: dict[str, _Track] = {}
    all_tracks: dict[str, _Track] = {}
    output_by_index: dict[int, dict[str, Any]] = {}
    eligible_states = set(map(str, config["eligible_physical_states"]))
    window_ns = int(round(float(config["history_window_ms"]) * 1e6))
    gap_ns = int(round(float(config["max_interframe_gap_ms"]) * 1e6))
    matched_count = new_count = untracked_count = 0

    for original_index, source_value in indexed:
        source = deepcopy(dict(source_value))
        scene = str(source["identity"]["scene_id"])
        frame = str(source["identity"]["frame_id"])
        if any(track.scene_id != scene for track in active.values()):
            active.clear()
        raw_timestamp = source["observation_time"].get("sync_timestamp_ns")
        if raw_timestamp is None:
            active.clear()
            for obj in source["objects"]:
                obj["track_id"] = None
                obj["event_id"] = None
                obj["motion"] = {
                    "velocity_mps": None,
                    "velocity_os2_mps": None,
                    "speed_mps": None,
                    "direction_os2_unit": None,
                    "sample_count": 0,
                    "span_ms": None,
                    "fit_rmse_m": None,
                    "status": "NOT_TRACKED_TIMESTAMP_UNAVAILABLE",
                    "estimator": None,
                }
                obj["tracking"] = {
                    "schema": TRACKING_SCHEMA_ID,
                    "association_status": "NOT_EVALUATED_TIMESTAMP_UNAVAILABLE",
                    "eligible_physical_states": sorted(eligible_states),
                }
                untracked_count += 1
            source["identity"]["source_run_id"] = source["identity"]["run_id"]
            source["identity"]["run_id"] = output_run_id
            source["schema_revision"] = "perception.v1+temporal_tracking.v1"
            source["source_binding"]["tracking_sidecar"] = {
                "schema": TRACKING_SCHEMA_ID,
                "source_record_sha256": source_digests[original_index],
                "status": "SKIPPED_TIMESTAMP_UNAVAILABLE",
                "config": deepcopy(dict(config)),
            }
            _source_invariants(source_value, source)
            validate_tracked_record(source)
            output_by_index[original_index] = source
            continue
        timestamp = int(raw_timestamp)
        active = {
            key: track for key, track in active.items()
            if timestamp - track.last.timestamp_ns <= gap_ns
        }
        observations: list[tuple[int, _Observation]] = []
        for object_index, obj in enumerate(source["objects"]):
            observation = _eligible_observation(
                obj, timestamp_ns=timestamp, frame_id=frame,
                eligible_states=eligible_states,
            )
            if observation is None:
                obj["track_id"] = None
                obj["event_id"] = None
                obj["motion"] = {
                    "velocity_mps": None,
                    "velocity_os2_mps": None,
                    "speed_mps": None,
                    "direction_os2_unit": None,
                    "sample_count": 0,
                    "span_ms": None,
                    "fit_rmse_m": None,
                    "status": "NOT_TRACKED_OUTSIDE_CONFIGURED_SCOPE",
                    "estimator": None,
                }
                obj["tracking"] = {
                    "schema": TRACKING_SCHEMA_ID,
                    "association_status": "NOT_ELIGIBLE",
                    "eligible_physical_states": sorted(eligible_states),
                }
                untracked_count += 1
            else:
                observations.append((object_index, observation))

        track_ids = sorted(active)
        cost = np.full((len(track_ids), len(observations)), np.inf, dtype=np.float64)
        diagnostics: dict[tuple[int, int], dict[str, float]] = {}
        for row_index, track_id in enumerate(track_ids):
            for column_index, (_, observation) in enumerate(observations):
                candidate = _association(active[track_id], observation, config)
                if candidate is not None:
                    cost[row_index, column_index] = candidate[0]
                    diagnostics[(row_index, column_index)] = candidate[1]
        assignments: dict[int, tuple[_Track, dict[str, float]]] = {}
        if cost.size and np.isfinite(cost).any():
            safe = np.where(np.isfinite(cost), cost, 1e9)
            rows, columns = linear_sum_assignment(safe)
            for row_index, column_index in zip(rows.tolist(), columns.tolist(), strict=True):
                if math.isfinite(float(cost[row_index, column_index])):
                    assignments[column_index] = (
                        active[track_ids[row_index]],
                        diagnostics[(row_index, column_index)],
                    )

        for column_index, (object_index, observation) in enumerate(observations):
            obj = source["objects"][object_index]
            if column_index in assignments:
                track, association_diagnostic = assignments[column_index]
                association_status = "MATCHED_HUNGARIAN"
                matched_count += 1
            else:
                identifier = _track_id(scene, frame, observation.detection_id)
                track = _Track(
                    track_id=identifier,
                    event_id=_event_id(identifier),
                    scene_id=scene,
                )
                active[identifier] = track
                all_tracks[identifier] = track
                association_diagnostic = {
                    "center_distance_m": 0.0,
                    "association_gate_m": None,
                    "xy_iou": None,
                    "extent_area_ratio": None,
                    "delta_time_ms": None,
                }
                association_status = "NEW_TRACK"
                new_count += 1
            track.observations.append(observation)
            track.total_observations += 1
            track.class_counts[observation.classification] += 1
            track.state_counts[str(obj["zone"]["physical_state"])] += 1
            _prune_history(track, timestamp, window_ns)
            motion = _velocity(track, config)
            obj["track_id"] = track.track_id
            obj["event_id"] = track.event_id
            obj["motion"] = motion
            obj["tracking"] = {
                "schema": TRACKING_SCHEMA_ID,
                "association_status": association_status,
                "association": association_diagnostic,
                "history_window_ms": float(config["history_window_ms"]),
                "validation_status": "DRAFT_UNVALIDATED_NO_TRACK_GROUND_TRUTH",
            }
            obj.setdefault("validation", {})["track_validation_status"] = (
                "DRAFT_UNVALIDATED_NO_TRACK_GROUND_TRUTH"
            )

        source["identity"]["source_run_id"] = source["identity"]["run_id"]
        source["identity"]["run_id"] = output_run_id
        source["schema_revision"] = "perception.v1+temporal_tracking.v1"
        source["source_binding"]["tracking_sidecar"] = {
            "schema": TRACKING_SCHEMA_ID,
            "source_record_sha256": source_digests[original_index],
            "config": deepcopy(dict(config)),
        }
        _source_invariants(source_value, source)
        validate_tracked_record(source)
        output_by_index[original_index] = source

    if [content_sha256(record) for record in records] != source_digests:
        raise RuntimeError("tracking mutated source records")
    outputs = [output_by_index[index] for index in range(len(records))]
    summaries = []
    for track_id, track in sorted(all_tracks.items()):
        first = min(track.observations, key=lambda item: item.timestamp_ns)
        last = max(track.observations, key=lambda item: item.timestamp_ns)
        summaries.append({
            "track_id": track_id,
            "event_id": track.event_id,
            "scene_id": track.scene_id,
            "first_frame_id_in_retained_window": first.frame_id,
            "last_frame_id": last.frame_id,
            "total_observations": track.total_observations,
            "retained_history_observations": len(track.observations),
            "retained_history_span_ms": (last.timestamp_ns - first.timestamp_ns) / 1e6,
            "classification_counts": dict(sorted(track.class_counts.items())),
            "physical_state_counts": dict(sorted(track.state_counts.items())),
            "maximum_estimated_speed_mps": (
                None if not track.speed_samples else max(track.speed_samples)
            ),
            "validation_status": "DRAFT_UNVALIDATED_NO_TRACK_GROUND_TRUTH",
        })
    summary = {
        "schema": TRACKING_SCHEMA_ID,
        "source_record_count": len(records),
        "output_record_count": len(outputs),
        "source_object_count": sum(len(row["objects"]) for row in records),
        "output_object_count": sum(len(row["objects"]) for row in outputs),
        "deleted_object_count": 0,
        "track_count": len(summaries),
        "matched_association_count": matched_count,
        "new_track_count": new_count,
        "outside_scope_object_count": untracked_count,
        "config": deepcopy(dict(config)),
        "claim_boundary": (
            "Draft deterministic association without human track ground truth; "
            "motion values are estimates, not authoritative train-control inputs."
        ),
    }
    return outputs, summaries, summary


def validate_tracked_record(record: Mapping[str, Any]) -> None:
    validate_perception_record(record)
    if record.get("schema_revision") != "perception.v1+temporal_tracking.v1":
        raise ValueError("missing temporal tracking schema revision")
    tracked = [
        obj for obj in record["objects"]
        if obj.get("tracking", {}).get("association_status") != "NOT_ELIGIBLE"
    ]
    track_ids = [str(obj.get("track_id")) for obj in tracked]
    if any(value in {"", "None"} for value in track_ids) or len(track_ids) != len(set(track_ids)):
        raise ValueError("tracked objects require unique non-empty track IDs per frame")
    for obj in tracked:
        if obj.get("event_id") != _event_id(str(obj["track_id"])):
            raise ValueError("event_id does not match track_id")
        motion = obj["motion"]
        speed = motion.get("speed_mps")
        vector = motion.get("velocity_os2_mps")
        if (speed is None) != (vector is None):
            raise ValueError("speed and velocity vector availability differ")
        if speed is not None:
            velocity = _vector(vector, "velocity_os2_mps")
            if not math.isclose(float(np.linalg.norm(velocity)), float(speed), rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("velocity magnitude differs from speed")
            direction = motion.get("direction_os2_unit")
            if direction is not None and not math.isclose(
                float(np.linalg.norm(_vector(direction, "direction_os2_unit"))),
                1.0,
                rel_tol=1e-6,
                abs_tol=1e-6,
            ):
                raise ValueError("direction vector is not unit length")
