"""The two and only final-facing metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class MetricObject:
    category: str
    center_os2_m: tuple[float, float, float]


def alarm_f1(targets: Iterable[bool], predictions: Iterable[bool]) -> float:
    truth = np.asarray(list(targets), dtype=np.bool_)
    pred = np.asarray(list(predictions), dtype=np.bool_)
    if truth.shape != pred.shape or truth.ndim != 1:
        raise ValueError("alarm targets and predictions must be same-length 1D inputs")
    tp = int(np.sum(truth & pred))
    fp = int(np.sum(~truth & pred))
    fn = int(np.sum(truth & ~pred))
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator else 1.0


def joint_object_location_success_at_1m(
    target_frames: Iterable[Iterable[MetricObject]],
    prediction_frames: Iterable[Iterable[MetricObject]],
    maximum_distance_m: float = 1.0,
) -> float:
    targets = [tuple(frame) for frame in target_frames]
    predictions = [tuple(frame) for frame in prediction_frames]
    if len(targets) != len(predictions):
        raise ValueError("target and prediction frame counts differ")
    successful = 0
    denominator = 0
    for target, prediction in zip(targets, predictions, strict=True):
        denominator += max(len(target), len(prediction))
        if not target or not prediction:
            continue
        target_xyz = np.asarray([item.center_os2_m for item in target], dtype=np.float64)
        pred_xyz = np.asarray([item.center_os2_m for item in prediction], dtype=np.float64)
        distance = np.linalg.norm(target_xyz[:, None, :] - pred_xyz[None, :, :], axis=2)
        class_mismatch = np.asarray([[a.category != b.category for b in prediction] for a in target], dtype=np.bool_)
        cost = distance + class_mismatch * 1e6
        rows, cols = linear_sum_assignment(cost)
        successful += sum(
            target[row].category == prediction[col].category and distance[row, col] <= maximum_distance_m
            for row, col in zip(rows, cols, strict=True)
        )
    return float(successful / denominator) if denominator else 1.0


def final_metric_report(*, alarm_value: float | None, joint_value: float | None, human_ground_truth: bool) -> dict[str, object]:
    if not human_ground_truth:
        return {
            "evaluation_status": "NOT_EVALUABLE_PENDING_HUMAN_REVIEW",
            "alarm_f1": None,
            "joint_object_location_success_at_1m": None,
            "diagnostic_values_must_be_published_separately": True,
        }
    if alarm_value is None or joint_value is None:
        raise ValueError("human-ground-truth report requires both metrics")
    return {
        "evaluation_status": "FORMAL_HUMAN_GT",
        "alarm_f1": float(alarm_value),
        "joint_object_location_success_at_1m": float(joint_value),
    }

