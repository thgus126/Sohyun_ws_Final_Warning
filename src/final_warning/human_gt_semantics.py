"""Strict joins and metrics for human-reviewed semantic validation pilots."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import sqrt
from typing import Iterable, Mapping


SEMANTIC_CLASSES = ("PERSON", "CAR", "UNKNOWN_OBSTACLE")


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0.0:
        return 0.0 if precision is not None and recall is not None else None
    return 2.0 * precision * recall / (precision + recall)


def _mean(values: Iterable[float | None]) -> float | None:
    finite = [value for value in values if value is not None]
    return sum(finite) / len(finite) if finite else None


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    if total == 0:
        return None
    probability = successes / total
    denominator = 1.0 + z * z / total
    centre = (probability + z * z / (2.0 * total)) / denominator
    half = z * sqrt(probability * (1.0 - probability) / total + z * z / (4.0 * total * total)) / denominator
    return [max(0.0, centre - half), min(1.0, centre + half)]


def join_human_reference_to_predictions(
    references: list[Mapping[str, object]],
    inference_rows: list[Mapping[str, object]],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Join human object GT to frozen predictions using frame/proposal IDs only.

    Only one-to-one human associations marked ``MATCHED`` are classification
    evaluable.  Uncertain and missing proposals remain explicit coverage
    failures and never receive an invented class.
    """
    predictions: dict[tuple[str, str], dict[str, Mapping[str, object]]] = {}
    for frame in inference_rows:
        key = (str(frame.get("sequence")), str(frame.get("sync_frame")))
        if key in predictions:
            raise ValueError(f"duplicate inference frame: {key}")
        objects_raw = frame.get("objects")
        if not isinstance(objects_raw, list):
            raise ValueError(f"inference objects must be a list: {key}")
        by_proposal: dict[str, Mapping[str, object]] = {}
        for item in objects_raw:
            if not isinstance(item, Mapping):
                raise ValueError(f"invalid inference object: {key}")
            proposal_id = str(item.get("proposal_id", ""))
            if not proposal_id or proposal_id in by_proposal:
                raise ValueError(f"missing or duplicate proposal ID in inference: {key}/{proposal_id}")
            predicted = str(item.get("semantic_class"))
            if predicted not in SEMANTIC_CLASSES:
                raise ValueError(f"unsupported predicted class: {key}/{proposal_id}/{predicted}")
            by_proposal[proposal_id] = item
        predictions[key] = by_proposal

    rows: list[dict[str, object]] = []
    association_counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()
    human_category_counts: Counter[str] = Counter()
    frame_keys: set[tuple[str, str]] = set()
    object_ids: set[tuple[str, str, str]] = set()
    for frame in references:
        key = (str(frame.get("sequence")), str(frame.get("sync_frame")))
        if key in frame_keys:
            raise ValueError(f"duplicate human reference frame: {key}")
        frame_keys.add(key)
        if key not in predictions:
            raise ValueError(f"human reference frame absent from inference: {key}")
        objects_raw = frame.get("objects")
        if not isinstance(objects_raw, list):
            raise ValueError(f"reference objects must be a list: {key}")
        for item in objects_raw:
            if not isinstance(item, Mapping):
                raise ValueError(f"invalid human object: {key}")
            object_id = str(item.get("object_id", ""))
            identity = (key[0], key[1], object_id)
            if not object_id or identity in object_ids:
                raise ValueError(f"missing or duplicate human object ID: {identity}")
            object_ids.add(identity)
            ground_truth = str(item.get("category"))
            if ground_truth not in SEMANTIC_CLASSES:
                raise ValueError(f"unsupported human class: {identity}/{ground_truth}")
            association = str(item.get("association"))
            relation = str(item.get("rail_relation"))
            association_counts[association] += 1
            relation_counts[relation] += 1
            human_category_counts[ground_truth] += 1
            if association != "MATCHED":
                continue
            proposal_id = str(item.get("proposal_id", ""))
            prediction = predictions[key].get(proposal_id)
            if prediction is None:
                raise ValueError(f"matched human proposal absent from inference: {identity}/{proposal_id}")
            rows.append({
                "sequence": key[0],
                "sync_frame": key[1],
                "object_id": object_id,
                "proposal_id": proposal_id,
                "ground_truth_class": ground_truth,
                "predicted_class": str(prediction["semantic_class"]),
                "correct": ground_truth == str(prediction["semantic_class"]),
                "semantic_mode": str(prediction.get("semantic_mode", "UNKNOWN")),
                "physical_state": str(prediction.get("physical_state", "UNKNOWN")),
                "rail_relation": relation,
                "range_m": prediction.get("range_m"),
                "camera_availability": prediction.get("camera_availability"),
                "lidar_availability": prediction.get("lidar_availability"),
                "score": None,
                "score_status": "NOT_AVAILABLE_IN_FROZEN_INFERENCE_JSONL",
            })

    total_objects = sum(association_counts.values())
    coverage = {
        "reviewed_frames": len(frame_keys),
        "human_reviewed_objects": total_objects,
        "classification_evaluable_matched_objects": len(rows),
        "classification_evaluable_fraction": _ratio(len(rows), total_objects),
        "association_counts": dict(sorted(association_counts.items())),
        "rail_relation_counts": dict(sorted(relation_counts.items())),
        "human_category_counts_all_reviewed_objects": dict(sorted(human_category_counts.items())),
        "excluded_from_classification": {
            "UNCERTAIN": association_counts["UNCERTAIN"],
            "MISSED_NO_PROPOSAL": association_counts["MISSED_NO_PROPOSAL"],
            "reason": "No one-to-one raw proposal exists or association was not human-decidable; no class was imputed.",
        },
    }
    return rows, coverage


def classification_metrics(rows: Iterable[Mapping[str, object]]) -> dict[str, object]:
    materialized = list(rows)
    confusion = {
        truth: {predicted: 0 for predicted in SEMANTIC_CLASSES}
        for truth in SEMANTIC_CLASSES
    }
    for row in materialized:
        truth = str(row.get("ground_truth_class"))
        predicted = str(row.get("predicted_class"))
        if truth not in confusion or predicted not in SEMANTIC_CLASSES:
            raise ValueError(f"unsupported class pair: {truth}/{predicted}")
        confusion[truth][predicted] += 1

    total = len(materialized)
    correct = sum(confusion[label][label] for label in SEMANTIC_CLASSES)
    per_class: dict[str, object] = {}
    for label in SEMANTIC_CLASSES:
        true_positive = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_count = sum(confusion[truth][label] for truth in SEMANTIC_CLASSES)
        precision = _ratio(true_positive, predicted_count)
        recall = _ratio(true_positive, support)
        per_class[label] = {
            "support": support,
            "predicted_count": predicted_count,
            "true_positive": true_positive,
            "false_positive": predicted_count - true_positive,
            "false_negative": support - true_positive,
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
        }

    supported = [label for label in SEMANTIC_CLASSES if per_class[label]["support"] > 0]  # type: ignore[index]
    return {
        "sample_count": total,
        "correct_count": correct,
        "accuracy": _ratio(correct, total),
        "accuracy_wilson_95_interval": _wilson(correct, total),
        "balanced_accuracy": _mean(per_class[label]["recall"] for label in supported),  # type: ignore[index]
        "macro_precision": _mean(per_class[label]["precision"] for label in supported),  # type: ignore[index]
        "macro_recall": _mean(per_class[label]["recall"] for label in supported),  # type: ignore[index]
        "macro_f1": _mean(per_class[label]["f1"] for label in supported),  # type: ignore[index]
        "classes_in_macro_average": supported,
        "per_class": per_class,
        "confusion_matrix": confusion,
    }


def grouped_classification_metrics(
    rows: Iterable[Mapping[str, object]], field: str
) -> dict[str, dict[str, object]]:
    groups: defaultdict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(field, "UNKNOWN"))].append(row)
    return {name: classification_metrics(groups[name]) for name in sorted(groups)}
