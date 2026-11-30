"""Evidence-value v1 contracts, exact LiDAR support codec, and reader metrics."""

from __future__ import annotations

from collections import Counter
import gzip
import json
import math
import random
import struct
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from final_warning.io_utils import canonical_json_bytes, sha256_bytes


SCHEMA_ID = "evidence_value.v1"
REPRESENTATIONS = (
    "P1_CORE",
    "P1_CORE_RGB_LOW",
    "P1_CORE_LIDAR_SUPPORT",
    "P1_CORE_RGB_LOW_LIDAR_SUPPORT",
)
MAGIC = b"EVLS1\n"
POINT_DTYPE = np.dtype([
    ("raw_index", "<u4"),
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"),
], align=False)


def deterministic_gzip(payload: bytes, level: int = 9) -> bytes:
    encoded = gzip.compress(payload, compresslevel=int(level), mtime=0)
    if gzip.decompress(encoded) != payload:
        raise RuntimeError("gzip round-trip failed")
    return encoded


def encode_exact_support(
    *, sequence: str, sync_frame: str, source_lidar_sha256: str,
    points_xyzi: np.ndarray, proposals: Sequence[Any],
) -> tuple[bytes, dict[str, Any]]:
    """Encode exact source rows for each proposal without changing float bits."""
    points = np.asarray(points_xyzi)
    if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("points must be float32 [N,4]")
    chunks: list[np.ndarray] = []
    objects: list[dict[str, Any]] = []
    cursor = 0
    seen: set[str] = set()
    for proposal in proposals:
        object_id = str(proposal.proposal_id)
        if object_id in seen:
            raise ValueError(f"duplicate proposal_id: {object_id}")
        seen.add(object_id)
        indices = np.asarray(proposal.raw_indices, dtype=np.int64)
        if indices.size and (indices.min() < 0 or indices.max() >= points.shape[0]):
            raise ValueError(f"raw index outside source array: {object_id}")
        record = np.empty(indices.size, dtype=POINT_DTYPE)
        record["raw_index"] = indices.astype(np.uint32)
        support = points[indices]
        for column, name in enumerate(("x", "y", "z", "intensity")):
            record[name] = support[:, column]
        chunks.append(record)
        objects.append({
            "object_id": object_id,
            "record_offset": cursor,
            "record_count": int(indices.size),
        })
        cursor += int(indices.size)
    records = np.concatenate(chunks) if chunks else np.empty(0, dtype=POINT_DTYPE)
    header = {
        "schema": "evidence_value.lidar_support.v1",
        "sequence": sequence,
        "sync_frame": sync_frame,
        "source_lidar_sha256": source_lidar_sha256,
        "record_dtype": "uint32 raw_index + float32 x,y,z,intensity little-endian",
        "record_size_bytes": int(POINT_DTYPE.itemsize),
        "record_count": int(records.size),
        "objects": objects,
    }
    header_bytes = canonical_json_bytes(header)
    payload = MAGIC + struct.pack("<Q", len(header_bytes)) + header_bytes + records.tobytes(order="C")
    parsed_header, parsed_records = decode_exact_support(payload)
    if parsed_header != header or parsed_records.tobytes() != records.tobytes():
        raise RuntimeError("support codec self-check failed")
    return payload, header


def decode_exact_support(payload: bytes) -> tuple[dict[str, Any], np.ndarray]:
    if not payload.startswith(MAGIC) or len(payload) < len(MAGIC) + 8:
        raise ValueError("invalid exact-support magic")
    header_size = struct.unpack("<Q", payload[len(MAGIC):len(MAGIC) + 8])[0]
    start = len(MAGIC) + 8
    end = start + header_size
    if end > len(payload):
        raise ValueError("truncated exact-support header")
    header = json.loads(payload[start:end])
    body = payload[end:]
    if len(body) % POINT_DTYPE.itemsize:
        raise ValueError("misaligned exact-support records")
    records = np.frombuffer(body, dtype=POINT_DTYPE)
    if int(header.get("record_count", -1)) != records.size:
        raise ValueError("exact-support record count mismatch")
    occupied: list[tuple[int, int]] = []
    ids: set[str] = set()
    for obj in header.get("objects", []):
        object_id = str(obj.get("object_id", ""))
        offset, count = int(obj["record_offset"]), int(obj["record_count"])
        if not object_id or object_id in ids or offset < 0 or count < 0 or offset + count > records.size:
            raise ValueError("invalid exact-support object table")
        ids.add(object_id)
        occupied.append((offset, offset + count))
    if sorted(occupied) != [(sum(b - a for a, b in sorted(occupied)[:i]), b) for i, (a, b) in enumerate(sorted(occupied))]:
        # The clearer sequential check below also catches gaps and overlap.
        cursor = 0
        for begin, finish in sorted(occupied):
            if begin != cursor:
                raise ValueError("support object table is not contiguous")
            cursor = finish
        if cursor != records.size:
            raise ValueError("support object table does not cover records")
    return header, records


def verify_exact_support(payload: bytes, points_xyzi: np.ndarray) -> dict[str, int]:
    header, records = decode_exact_support(payload)
    source = np.asarray(points_xyzi)
    indices = records["raw_index"].astype(np.int64)
    if indices.size and indices.max() >= source.shape[0]:
        raise ValueError("support index is outside source")
    expected = source[indices].astype("<f4", copy=False)
    actual = np.column_stack([records[name] for name in ("x", "y", "z", "intensity")]).astype("<f4", copy=False)
    if expected.tobytes() != actual.tobytes():
        raise ValueError("support values differ from exact source float32 rows")
    return {"objects": len(header["objects"]), "records": int(records.size)}


def representation_components(name: str) -> tuple[str, ...]:
    if name not in REPRESENTATIONS:
        raise ValueError(f"unknown representation: {name}")
    components = ["p1_core_gzip"]
    if "RGB_LOW" in name:
        components.append("rgb_low_jpeg")
    if "LIDAR_SUPPORT" in name:
        components.append("lidar_support_gzip")
    return tuple(components)


def latin_square_trials(
    frame_keys: Sequence[tuple[str, str]], *, seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Four forms: each frame/representation occurs once across forms."""
    if len(frame_keys) % len(REPRESENTATIONS):
        raise ValueError("frame count must be divisible by four")
    forms: dict[str, list[dict[str, Any]]] = {}
    for form_index, form_name in enumerate(("A", "B", "C", "D")):
        order = list(range(len(frame_keys)))
        random.Random(seed + form_index * 1009).shuffle(order)
        rows = []
        for display_index, frame_index in enumerate(order):
            sequence, sync_frame = frame_keys[frame_index]
            representation = REPRESENTATIONS[(frame_index + form_index) % len(REPRESENTATIONS)]
            rows.append({
                "trial_id": f"pilot-{form_name}-{display_index:03d}",
                "form_id": form_name,
                "display_index": display_index,
                "sequence": sequence,
                "sync_frame": sync_frame,
                "representation": representation,
            })
        forms[form_name] = rows
    for key in frame_keys:
        assigned = [
            row["representation"] for rows in forms.values() for row in rows
            if (row["sequence"], row["sync_frame"]) == key
        ]
        if sorted(assigned) != sorted(REPRESENTATIONS):
            raise RuntimeError(f"Latin-square coverage failed: {key}")
    return forms


def _safe_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _f1(tp: int, fp: int, fn: int) -> float | None:
    return _safe_div(2.0 * tp, 2.0 * tp + fp + fn)


def metrics_by_representation(
    references: Sequence[Mapping[str, Any]], responses: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    reference = {(str(r["sequence"]), str(r["sync_frame"])): r for r in references}
    result = []
    for representation in REPRESENTATIONS:
        rows = [r for r in responses if r.get("representation") == representation and r.get("decision_status") == "COMPLETED"]
        if not rows:
            result.append({"representation": representation, "status": "NOT_EVALUABLE_PENDING_READER_RESPONSES", "completed_trials": 0})
            continue
        counts: Counter[str] = Counter()
        decision_times: list[float] = []
        for row in rows:
            key = (str(row["sequence"]), str(row["sync_frame"]))
            if key not in reference:
                raise ValueError(f"response frame absent from reference: {key}")
            gt = reference[key]
            gt_occ = str(gt["rail_occupancy_visual"])
            predicted = str(row.get("rail_occupancy", "UNCERTAIN"))
            sufficient = row.get("observation_quality") == "SUFFICIENT"
            decidable = sufficient and predicted in {"OCCUPIED", "CLEAR"}
            counts["trials"] += 1
            counts["decidable"] += int(decidable)
            if decidable:
                counts["occ_tp"] += int(gt_occ == "OCCUPIED" and predicted == "OCCUPIED")
                counts["occ_fn"] += int(gt_occ == "OCCUPIED" and predicted == "CLEAR")
                counts["clear_tp"] += int(gt_occ == "CLEAR" and predicted == "CLEAR")
                counts["clear_fn"] += int(gt_occ == "CLEAR" and predicted == "OCCUPIED")
            selected = {str(item["proposal_id"]): str(item.get("category", "UNRESOLVED")) for item in row.get("selected_objects", [])}
            gt_on = {
                str(item["proposal_id"]): str(item["category"])
                for item in gt.get("objects", [])
                if item.get("rail_relation") == "ON_RAIL" and item.get("association") == "MATCHED" and item.get("proposal_id")
            }
            counts["gt_matched_on_rail"] += len(gt_on)
            counts["selected"] += len(selected)
            common = set(selected) & set(gt_on)
            counts["selected_correct"] += len(common)
            counts["category_correct"] += sum(selected[k] == gt_on[k] for k in common)
            decision_time = row.get("decision_time_ms")
            if isinstance(decision_time, (int, float)) and math.isfinite(float(decision_time)) and float(decision_time) >= 0:
                decision_times.append(float(decision_time))
        occ_f1 = _f1(counts["occ_tp"], counts["clear_fn"], counts["occ_fn"])
        clear_f1 = _f1(counts["clear_tp"], counts["occ_fn"], counts["clear_fn"])
        result.append({
            "representation": representation,
            "status": "EVALUATED_SINGLE_REVIEW_REFERENCE",
            "completed_trials": counts["trials"],
            "decidable_coverage": _safe_div(counts["decidable"], counts["trials"]),
            "occupancy_recall": _safe_div(counts["occ_tp"], counts["occ_tp"] + counts["occ_fn"]),
            "clear_specificity": _safe_div(counts["clear_tp"], counts["clear_tp"] + counts["clear_fn"]),
            "occupancy_macro_f1": None if occ_f1 is None or clear_f1 is None else (occ_f1 + clear_f1) / 2.0,
            "matched_on_rail_proposal_recall": _safe_div(counts["selected_correct"], counts["gt_matched_on_rail"]),
            "selected_proposal_precision": _safe_div(counts["selected_correct"], counts["selected"]),
            "category_accuracy_on_correctly_selected": _safe_div(counts["category_correct"], counts["selected_correct"]),
            "median_decision_time_ms": float(np.median(decision_times)) if decision_times else None,
            "claim_boundary": "Pilot reader performance against a single-reviewer visual/raw-LiDAR reference; not independent safety GT.",
        })
    return result


def validate_responses(protocol: Mapping[str, Any], responses: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    trials = {row["trial_id"]: row for rows in protocol["forms"].values() for row in rows}
    completed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in responses:
        row = dict(raw)
        trial_id = str(row.get("trial_id", ""))
        if trial_id not in trials or trial_id in seen:
            raise ValueError(f"unknown or duplicate trial_id: {trial_id}")
        seen.add(trial_id)
        expected = trials[trial_id]
        for field in ("form_id", "sequence", "sync_frame", "representation"):
            if str(row.get(field)) != str(expected[field]):
                raise ValueError(f"trial binding mismatch: {trial_id}/{field}")
        if row.get("decision_status") != "COMPLETED":
            continue
        observation = str(row.get("observation_quality"))
        occupancy = str(row.get("rail_occupancy"))
        if observation not in {"SUFFICIENT", "INSUFFICIENT"} or occupancy not in {"OCCUPIED", "CLEAR", "UNCERTAIN"}:
            raise ValueError(f"invalid reader state: {trial_id}")
        if observation == "INSUFFICIENT" and occupancy != "UNCERTAIN":
            raise ValueError(f"insufficient trial must be uncertain: {trial_id}")
        if observation == "SUFFICIENT" and occupancy == "UNCERTAIN":
            raise ValueError(f"sufficient trial must be occupied/clear: {trial_id}")
        selected = row.get("selected_objects", [])
        if not isinstance(selected, list):
            raise ValueError(f"selected_objects must be a list: {trial_id}")
        object_ids: set[str] = set()
        for item in selected:
            object_id = str(item.get("proposal_id", ""))
            category = str(item.get("category", ""))
            if not object_id or object_id in object_ids or category not in {"PERSON", "CAR", "UNKNOWN_OBSTACLE", "UNRESOLVED"}:
                raise ValueError(f"invalid selected object: {trial_id}")
            object_ids.add(object_id)
        completed.append(row)
    return completed
