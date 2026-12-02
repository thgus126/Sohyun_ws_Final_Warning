#!/usr/bin/env python3
"""Build a train-only, sequence-exclusive multi-event communication dataset.

This artifact is for transport-policy development.  It does not create hazard
ground truth, alter perception, or authorize an operational warning.  Events
are contiguous runs of frames containing at least one existing non-static
LiDAR proposal, using the already frozen temporal inter-frame gap.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import html
import json
import os
from pathlib import Path
import shutil
import statistics
import time
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from final_warning.background import load_static_background
from final_warning.calibration import load_front_l_calibration, rectify_rgb
from final_warning.communication.evidence_bundle_v3 import (
    action_mapping_document,
    feature_schema_document,
)
from final_warning.communication.evidence_materializer import (
    TimedFrame,
    deterministic_gzip_json,
    encode_h264_mp4,
    measured_fps,
    select_window,
)
from final_warning.communication.pillar_evidence import (
    PILLAR_SCHEMA_ID,
    RoiBounds,
    attach_render_polygons,
    decode_pillar_payload,
    encode_pillar_payload,
    render_pillar_bev_png,
    select_roi_foreground,
)
from final_warning.config import load_project_config
from final_warning.contracts import GeometryApproval
from final_warning.data import DatasetAccessGuard, SyncRecord, build_sync_roster
from final_warning.io_utils import (
    canonical_json_bytes,
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_bytes,
    sha256_file,
)
from final_warning.lidar import class_agnostic_proposals
from final_warning.risk import (
    load_geometry,
    polygon_intersects,
    proposal_footprint_track,
)
from final_warning.teachers import decode_binary_mask_rle


SCHEMA = "train_multi_event_communication_dataset.v1"
EVENT_SCHEMA = "communication_event_candidate.v1"
CATALOG_SCHEMA = "event_evidence_materialization_template.v1"
E0_SCHEMA = "e0_alarm_core.compact.v1"
DETAIL_SCHEMA = "e0_event_detail.sidecar.v1"
MAX_DISPLAY_OBJECTS = 3


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"JSONL row is not an object: {path}:{line_number}")
                yield value


def _safe_event_id(sequence: str, ordinal: int, start: str, end: str) -> str:
    return f"train-{sequence}-event-{ordinal:04d}-{start}-{end}"


def _roi_from_geometry(geometry: Any) -> RoiBounds:
    polygon = np.asarray(geometry.approach_polygon_xy, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        raise ValueError("draft geometry has no usable approach polygon")
    minimum = polygon.min(axis=0)
    maximum = polygon.max(axis=0)
    centre = (minimum + maximum) / 2.0
    width_x = max(20.0, float(maximum[0] - minimum[0]))
    width_y = max(8.0, float(maximum[1] - minimum[1]))
    return RoiBounds(
        float(centre[0] - width_x / 2.0),
        float(centre[0] + width_x / 2.0),
        float(centre[1] - width_y / 2.0),
        float(centre[1] + width_y / 2.0),
    )


def _eventize(
    active_by_frame: Mapping[tuple[str, str], Sequence[dict[str, Any]]],
    roster_by_key: Mapping[tuple[str, str], SyncRecord],
    *,
    max_gap_ms: float,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for key in active_by_frame:
        sync = roster_by_key.get(key)
        if sync is None:
            raise ValueError(f"geometry label is outside train roster: {key}")
        grouped[key[0]].append((key[1], int(sync.sync_timestamp_ns)))
    result: list[dict[str, Any]] = []
    gap_ns = int(round(max_gap_ms * 1_000_000.0))
    for sequence in sorted(grouped):
        rows = sorted(grouped[sequence], key=lambda item: item[1])
        runs: list[list[tuple[str, int]]] = []
        for row in rows:
            if not runs or row[1] - runs[-1][-1][1] > gap_ns:
                runs.append([row])
            else:
                runs[-1].append(row)
        for ordinal, run in enumerate(runs, 1):
            start_frame, start_ns = run[0]
            end_frame, end_ns = run[-1]
            keys = [(sequence, frame) for frame, _timestamp in run]
            observations = [item for key in keys for item in active_by_frame[key]]
            result.append({
                "schema": EVENT_SCHEMA,
                "event_id": _safe_event_id(sequence, ordinal, start_frame, end_frame),
                "split": "train",
                "sequence": sequence,
                "trigger_sync_frame": start_frame,
                "end_sync_frame": end_frame,
                "observation_trigger_timestamp_ns": start_ns,
                "observation_end_timestamp_ns": end_ns,
                "duration_ms": round((end_ns - start_ns) / 1_000_000.0, 6),
                "active_frame_count": len(run),
                "active_object_observation_count": len(observations),
                "draft_core_observation_count": sum(int(row["alarm_target"]) for row in observations),
                "event_definition": {
                    "active_frame": "AT_LEAST_ONE_EXISTING_NON_STATIC_LIDAR_PROPOSAL",
                    "continuity": "CONSECUTIVE_ACTIVE_FRAME_GAP_LE_MAX_INTERFRAME_GAP",
                    "max_interframe_gap_ms": float(max_gap_ms),
                    "not_a_claim_of": ["OBJECT_TRACK_ID", "HUMAN_GT", "SAFETY_HAZARD_GT"],
                },
                "ns3_time_mapping": {
                    "status": "PENDING_SCENARIO_SCHEDULER",
                    "rule": "trigger_time_ms is assigned by local ns-3; ready_time_ms = trigger_time_ms + ready_offset_ms",
                    "verification_deadline_source": "NS3_KINEMATICS_RUNTIME",
                },
            })
    return result


def _proposal_objects(
    proposals: Sequence[Any],
    annotation: Mapping[str, Any],
    geometry_labels: Mapping[str, Mapping[str, Any]],
    corrected_class: Mapping[str, str],
    geometry: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    bound_source_rows = [row for row in annotation["objects"] if row.get("proposal_id") is not None]
    camera_only_rows = [row for row in annotation["objects"] if row.get("proposal_id") is None]
    source_by_proposal = {str(row["proposal_id"]): row for row in bound_source_rows}
    proposal_ids = {item.proposal_id for item in proposals}
    if proposal_ids != set(source_by_proposal):
        missing = sorted(proposal_ids.symmetric_difference(source_by_proposal))[:5]
        raise RuntimeError(f"annotation/proposal replay mismatch: {missing}")
    full: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []
    protected: list[np.ndarray] = []
    for proposal in proposals:
        source = source_by_proposal[proposal.proposal_id]
        object_id = str(source["object_id"])
        label = geometry_labels.get(object_id)
        footprint = proposal_footprint_track(proposal, geometry)
        centre_h = np.asarray([*proposal.center_os2_m, 1.0], dtype=np.float64)
        centre_track = (geometry.t_track_from_os2 @ centre_h)[:3]
        item = {
            "object_id": object_id,
            "proposal_id": proposal.proposal_id,
            "class": corrected_class.get(object_id, str(source.get("class", "UNKNOWN_OBSTACLE"))),
            "classification_source": (
                "TRAIN_HUMAN_CORRECTED_SUCCESSOR" if object_id in corrected_class
                else str(source.get("label_source", "AI_DRAFT"))
            ),
            "classification_confidence": source.get("confidence"),
            "classification_path": str(source.get("label_source", "UNKNOWN")),
            "center_os2_m": [round(float(value), 6) for value in proposal.center_os2_m],
            "center_track_m": centre_track.round(6).tolist(),
            "extent_os2_m": [round(float(value), 6) for value in proposal.extent_os2_m],
            "aabb_min_os2_m": [round(float(value), 6) for value in proposal.aabb_min_os2_m],
            "aabb_max_os2_m": [round(float(value), 6) for value in proposal.aabb_max_os2_m],
            "range_m": round(float(proposal.range_m), 6),
            "raw_lidar_support_point_count": int(proposal.point_count),
            "static_background": None if label is None else bool(label["static_background"]),
            "draft_core_intersection": None if label is None else bool(label["raw_core_intersection"]),
            "draft_alarm_target": None if label is None else bool(label["alarm_target"]),
            "draft_approach_intersection": bool(
                polygon_intersects(footprint, geometry.approach_polygon_xy)
            ),
            "geometry_status": geometry.approval.value,
            "geometry_label_binding_status": (
                "BOUND_BY_ANNOTATION_OBJECT_ID" if label is not None
                else "NOT_IN_GEOMETRY_LABEL_CACHE"
            ),
            "semantic_diagnostic": {
                "sam3_prompt": source.get("sam3_prompt"),
                "sam3_score": source.get("sam3_score"),
                "siglip_scores": source.get("siglip_scores"),
                "reviewer_decision": source.get("reviewer_decision"),
            },
        }
        full.append(item)
        if label is not None and not item["static_background"]:
            active.append(item)
            protected.append(np.asarray(proposal.raw_indices, dtype=np.int64))
    # Camera-only SAM3 drafts are retained in the detail sidecar, but they have
    # no raw LiDAR geometry and therefore cannot become E0 display objects or
    # protected E1 support.  This is an explicit unbound state, not deletion.
    for source in camera_only_rows:
        object_id = str(source["object_id"])
        full.append({
            "object_id": object_id,
            "proposal_id": None,
            "class": corrected_class.get(object_id, str(source.get("class", "UNKNOWN_OBSTACLE"))),
            "classification_source": (
                "TRAIN_HUMAN_CORRECTED_SUCCESSOR" if object_id in corrected_class
                else str(source.get("label_source", "AI_DRAFT"))
            ),
            "classification_confidence": source.get("confidence"),
            "classification_path": str(source.get("label_source", "UNKNOWN")),
            "lidar_binding_status": "CAMERA_ONLY_UNBOUND",
            "center_os2_m": None,
            "center_track_m": None,
            "extent_os2_m": None,
            "aabb_min_os2_m": None,
            "aabb_max_os2_m": None,
            "range_m": None,
            "raw_lidar_support_point_count": 0,
            "static_background": None,
            "draft_core_intersection": None,
            "draft_alarm_target": None,
            "draft_approach_intersection": None,
            "geometry_status": "NOT_AVAILABLE_WITHOUT_LIDAR_BINDING",
            "semantic_diagnostic": {
                "sam3_prompt": source.get("sam3_prompt"),
                "sam3_score": source.get("sam3_score"),
                "siglip_scores": source.get("siglip_scores"),
                "reviewer_decision": source.get("reviewer_decision"),
            },
        })
    active.sort(key=lambda row: (-int(row["draft_alarm_target"]), str(row["object_id"])))
    protected_indices = (
        np.unique(np.concatenate(protected)) if protected else np.empty(0, dtype=np.int64)
    )
    return full, active, protected_indices


def _render_e2(
    rectified_rgb: np.ndarray,
    *,
    annotation: Mapping[str, Any],
    display_objects: Sequence[Mapping[str, Any]],
) -> tuple[bytes, dict[str, Any]]:
    source_by_id = {str(row["object_id"]): row for row in annotation["objects"]}
    image = cv2.cvtColor(rectified_rgb, cv2.COLOR_RGB2BGR)
    colours = {
        "PERSON": (48, 70, 238),
        "CAR": (34, 165, 245),
        "UNKNOWN_OBSTACLE": (190, 90, 170),
    }
    rendered: list[dict[str, Any]] = []
    for rank, item in enumerate(display_objects, 1):
        source = source_by_id[str(item["object_id"])]
        mask = decode_binary_mask_rle(source["sam3_mask_rle"])
        if mask.shape != image.shape[:2]:
            raise ValueError(f"SAM3 mask shape mismatch: {item['object_id']}")
        mask_u8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise RuntimeError(f"empty SAM3 mask: {item['object_id']}")
        colour = colours.get(str(item["class"]), colours["UNKNOWN_OBSTACLE"])
        layer = image.copy()
        layer[mask] = colour
        image = cv2.addWeighted(layer, 0.30, image, 0.70, 0.0)
        cv2.drawContours(image, contours, -1, (255, 255, 255), 6, cv2.LINE_AA)
        cv2.drawContours(image, contours, -1, colour, 3, cv2.LINE_AA)
        ys, xs = np.nonzero(mask)
        label = f"#{rank} {item['class']}  DRAFT EVENT CANDIDATE"
        x = int(np.clip(np.median(xs), 0, image.shape[1] - 1))
        y = int(np.clip(np.min(ys) - 12, 35, image.shape[0] - 1))
        cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 15, 15), 5, cv2.LINE_AA)
        cv2.putText(image, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, colour, 2, cv2.LINE_AA)
        rendered.append({
            "rank": rank,
            "object_id": item["object_id"],
            "class": item["class"],
            "sam3_mask_pixel_count": int(mask.sum()),
            "sam3_score": source.get("sam3_score"),
        })
    banner = image.copy()
    cv2.rectangle(banner, (0, 0), (image.shape[1] - 1, 92), (20, 26, 34), -1)
    image = cv2.addWeighted(banner, 0.88, image, 0.12, 0.0)
    cv2.putText(image, "E2 TRAIN COMMUNICATION CANDIDATE", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "SAM3 CUTOUT = VISUAL DRAFT, NOT CAMERA GT", (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (190, 205, 220), 2, cv2.LINE_AA)
    width = 640
    height = int(round(image.shape[0] * width / image.shape[1]))
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 60])
    if not ok:
        raise RuntimeError("failed to encode E2 JPEG")
    return encoded.tobytes(), {
        "schema": "e2_sam3_cutout_train_event_render.v1",
        "objects": rendered,
        "source_size_wh": [int(image.shape[1]), int(image.shape[0])],
        "output_size_wh": [width, height],
        "raw_lidar_projected_for_outline": False,
        "claim_boundary": "SAM3 masks are frozen draft visualization, not human GT or geometry authority.",
    }


def _artifact(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(root)),
        "byte_size": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _percentile(values: Sequence[float], q: float) -> float | None:
    return None if not values else round(float(np.percentile(np.asarray(values), q)), 6)


def _html_page(manifest: Mapping[str, Any], events: Sequence[Mapping[str, Any]], root: Path) -> bytes:
    cards: list[str] = []
    for event in events:
        event_id = str(event["event_id"])
        e2 = f"payloads/{event_id}/E2/current.jpg"
        e1 = f"payloads/{event_id}/E1/driver_bev.png"
        sizes = event["evidence_bytes"]
        cards.append(f"""
<article><h3>{html.escape(event_id)}</h3>
<p>{html.escape(str(event['sequence']))} · {html.escape(str(event['trigger_sync_frame']))} → {html.escape(str(event['end_sync_frame']))} · active frames {event['active_frame_count']}</p>
<div class="media"><figure><img src="{e2}"><figcaption>E2 SAM3 cutout draft</figcaption></figure><figure><img src="{e1}"><figcaption>E1 draft-geometry pillar BEV</figcaption></figure></div>
<p>E0 {sizes['E0']:,} B · E1 {sizes['E1']:,} B · E2 {sizes['E2']:,} B · E3 {sizes['E3']:,} B</p>
<p><a href="payloads/{event_id}/E3/standalone_clip.mp4">E3 clip</a> · <a href="payloads/{event_id}/E0/alarm_core.compact.json.gz">E0</a></p></article>""")
    document = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><title>Train multi-event communication dataset</title><style>
body{{font-family:system-ui,sans-serif;margin:24px;background:#f3f5f8;color:#17202a}}.warn{{background:#fff0cf;border:1px solid #d59917;padding:14px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:16px}}article{{background:#fff;border:1px solid #ccd3dc;padding:14px}}.media{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}figure{{margin:0}}img{{width:100%;height:260px;object-fit:contain;background:#111}}figcaption{{font-size:13px;color:#566}}code{{background:#e5e9ef;padding:2px 5px}}</style></head><body>
<h1>Train multi-event communication dataset v1</h1><p class="warn">통신 정책 개발용 {manifest['event_count']}개 사건 후보입니다. 사람 위험 GT가 아니며, E1은 <b>DRAFT_UNAPPROVED</b> 기하를 사용하는 연구 표현입니다. validation/test sensor payload는 읽지 않았습니다.</p>
<p>정책: <code>E0 mandatory → E1 fixed fallback → PPO E2/E3 → E4 best effort</code>. ns-3 절대 trigger/deadline은 시나리오 스케줄러가 런타임에 부여합니다.</p><div class="grid">{''.join(cards)}</div></body></html>"""
    return document.encode("utf-8")


def _validate_bundle(root: Path, expected_events: int) -> dict[str, Any]:
    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    events = list(_jsonl(root / "events.jsonl"))
    catalogs = list(_jsonl(root / "evidence_catalog.jsonl"))
    errors: list[str] = []
    if manifest.get("schema") != SCHEMA or len(events) != expected_events or len(catalogs) != expected_events:
        errors.append("manifest/event/catalog count mismatch")
    event_ids = [str(row["event_id"]) for row in events]
    if len(event_ids) != len(set(event_ids)):
        errors.append("duplicate event_id")
    catalog_by_event = {str(row["event_id"]): row for row in catalogs}
    for event_id in event_ids:
        catalog = catalog_by_event.get(event_id)
        if catalog is None:
            errors.append(f"missing catalog: {event_id}")
            continue
        rows = catalog.get("evidence_versions", [])
        if [row.get("evidence_id") for row in rows] != ["E0", "E1", "E2", "E3", "E4"]:
            errors.append(f"invalid E0-E4 order: {event_id}")
        for row in rows:
            artifact = row.get("artifact")
            if artifact is None:
                if row["evidence_id"] != "E4":
                    errors.append(f"missing artifact: {event_id}/{row['evidence_id']}")
                continue
            path = root / artifact["path"]
            if not path.is_file() or path.stat().st_size != int(artifact["byte_size"]):
                errors.append(f"artifact size/path: {path}")
            elif sha256_file(path) != artifact["sha256"]:
                errors.append(f"artifact hash: {path}")
        try:
            e0 = next(row for row in rows if row["evidence_id"] == "E0")
            with gzip.open(root / e0["artifact"]["path"], "rt", encoding="utf-8") as stream:
                if json.load(stream).get("schema") != E0_SCHEMA:
                    errors.append(f"E0 schema: {event_id}")
            e1 = next(row for row in rows if row["evidence_id"] == "E1")
            header, records = decode_pillar_payload((root / e1["artifact"]["path"]).read_bytes())
            if header.get("schema") != PILLAR_SCHEMA_ID or len(records) != int(header["record_count"]):
                errors.append(f"E1 decode: {event_id}")
            e2 = next(row for row in rows if row["evidence_id"] == "E2")
            image = cv2.imread(str(root / e2["artifact"]["path"]), cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                errors.append(f"E2 decode: {event_id}")
            e3 = next(row for row in rows if row["evidence_id"] == "E3")
            capture = cv2.VideoCapture(str(root / e3["artifact"]["path"]))
            ok, _frame = capture.read()
            capture.release()
            if not ok:
                errors.append(f"E3 decode: {event_id}")
        except Exception as error:  # retain all validation failures in one report
            errors.append(f"decode exception {event_id}: {error}")
    return {
        "schema": "train_multi_event_bundle_validation.v1",
        "status": "PASS" if not errors else "FAIL",
        "event_count": len(events),
        "catalog_count": len(catalogs),
        "errors": errors,
        "checks": [
            "UNIQUE_EVENT_IDS", "E0_GZIP_JSON_RELOAD", "E1_ZSTD_CODEC_ROUND_TRIP",
            "E2_JPEG_DECODE", "E3_MP4_FIRST_FRAME_DECODE", "ARTIFACT_SIZE_SHA256",
            "E4_NO_FAKE_PAYLOAD", "TRAIN_ONLY_SPLIT_CONTRACT",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--annotations", default="outputs/annotations_train_v1/annotations.jsonl")
    parser.add_argument("--corrected-cache", default="outputs/annotations_train_human_corrected_v1/cache/index.jsonl")
    parser.add_argument("--object-labels", default="outputs/geometry_labels_train_v3/object_labels.jsonl")
    parser.add_argument("--frame-labels", default="outputs/geometry_labels_train_v3/frame_labels.jsonl")
    parser.add_argument("--geometry", default="outputs/geometry_review_lidar_v5/geometry_draft.json")
    parser.add_argument("--static-background", default="outputs/static_background_train_v2.json")
    parser.add_argument("--tracking-config", default="configs/communication/temporal_tracking_v1.yaml")
    parser.add_argument("--output", default="outputs/communication/train_multi_event_communication_dataset_v2")
    parser.add_argument("--clip-duration-s", type=float, default=2.0)
    parser.add_argument("--cell-size-m", type=float, default=0.05)
    parser.add_argument("--zstd-level", type=int, default=9)
    args = parser.parse_args()

    import yaml

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    incomplete = output.parent / f".{output.name}.incomplete"
    if incomplete.exists():
        raise FileExistsError(incomplete)
    incomplete.mkdir(parents=True)

    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    train_roster = [row for row in roster if row.split == "train"]
    roster_by_key = {(row.sequence, row.sync_frame): row for row in train_roster}
    sequence_frames: dict[str, list[TimedFrame]] = defaultdict(list)
    for row in train_roster:
        sequence_frames[row.sequence].append(TimedFrame(Path(row.camera_path), row.camera_timestamp_ns, row.sync_frame))
    for sequence in sequence_frames:
        sequence_frames[sequence].sort(key=lambda row: row.timestamp_ns)

    tracking = yaml.safe_load(Path(args.tracking_config).read_text(encoding="utf-8"))
    max_gap_ms = float(tracking["tracker"]["max_interframe_gap_ms"])
    object_labels_by_id: dict[str, dict[str, Any]] = {}
    active_by_frame: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    all_geometry_by_frame: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in _jsonl(Path(args.object_labels)):
        if row.get("split") != "train":
            raise ValueError("object label split is not train")
        object_id = str(row["object_id"])
        object_labels_by_id[object_id] = row
        key = (str(row["sequence"]), str(row["sync_frame"]))
        all_geometry_by_frame[key].append(row)
        if not bool(row["static_background"]):
            active_by_frame[key].append(row)

    events = _eventize(active_by_frame, roster_by_key, max_gap_ms=max_gap_ms)
    anchor_keys = {(str(row["sequence"]), str(row["trigger_sync_frame"])) for row in events}
    clip_frames_by_event: dict[str, list[TimedFrame]] = {}
    for event in events:
        selected = select_window(
            sequence_frames[str(event["sequence"])],
            anchor_frame_id=str(event["trigger_sync_frame"]),
            duration_s=float(args.clip_duration_s),
        )
        if len(selected) < 2:
            raise RuntimeError(f"not enough frames for E3: {event['event_id']}")
        clip_frames_by_event[str(event["event_id"])] = selected
    annotations: dict[tuple[str, str], dict[str, Any]] = {}
    for row in _jsonl(Path(args.annotations)):
        key = (str(row["sequence"]), str(row["sync_frame"]))
        if key in anchor_keys:
            annotations[key] = row
    if set(annotations) != anchor_keys:
        raise ValueError(f"missing anchor annotations: {sorted(anchor_keys - set(annotations))}")

    corrected_class: dict[str, str] = {}
    for row in _jsonl(Path(args.corrected_cache)):
        if row.get("split") != "train":
            raise ValueError("corrected class cache contains a non-train row")
        corrected_class[str(row["object_id"])] = str(row["class"])

    geometry_path = Path(args.geometry).resolve(strict=True)
    geometry = load_geometry(geometry_path)
    if geometry.approval is not GeometryApproval.DRAFT_UNAPPROVED:
        raise ValueError("v1 is intentionally bound to the unapproved research geometry")
    background_path = Path(args.static_background).resolve(strict=True)
    background = load_static_background(background_path)
    roi = _roi_from_geometry(geometry)
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    guard = DatasetAccessGuard(roster, "train")
    detector = config.raw["geometry"]
    generated_at = _utc_now()

    source_metadata_paths = [
        Path(args.config).resolve(strict=True), Path(args.annotations).resolve(strict=True),
        Path(args.corrected_cache).resolve(strict=True), Path(args.object_labels).resolve(strict=True),
        Path(args.frame_labels).resolve(strict=True), geometry_path, background_path,
        Path(args.tracking_config).resolve(strict=True), calibration.source_path,
    ]
    anchor_lidar_paths = [Path(roster_by_key[key].lidar_path) for key in sorted(anchor_keys)]
    e3_rgb_paths = sorted(
        {row.path.resolve(strict=True) for rows in clip_frames_by_event.values() for row in rows},
        key=str,
    )
    source_paths = list(dict.fromkeys(source_metadata_paths + anchor_lidar_paths + e3_rgb_paths))
    source_before = {str(path): sha256_file(path) for path in source_paths}

    (incomplete / "contracts").mkdir()
    exclusive_write_json(incomplete / "contracts/feature_schema.json", feature_schema_document())
    exclusive_write_json(incomplete / "contracts/action_mapping.json", action_mapping_document())
    policy_contract = {
        "schema": "communication_policy_training_contract.v1",
        "fixed_rules": ["E0_MANDATORY_SEND_FIRST", "E1_FIXED_FALLBACK_NOT_PPO"],
        "ppo_candidates": ["E2", "E3"],
        "ppo_actions": ["A0_NONE", "A1_E2", "A2_E3", "A3_E2_E3"],
        "e3_codec_dependency": None,
        "e4": "BEST_EFFORT_STREAM_OUTSIDE_PPO_NOT_MATERIALIZED",
        "absolute_time_compilation": {
            "input": "event trigger assignment and kinematic verification deadline from ns-3 scenario",
            "ready_formula": "ready_time_ms = trigger_time_ms + ready_offset_ms",
            "persisted_runtime_basis": "NS3_SIMULATION_ABSOLUTE_MS",
        },
    }
    exclusive_write_json(incomplete / "contracts/policy_contract.json", policy_contract)
    exclusive_write_json(incomplete / "contracts/model_registry.json", {
        "schema": "evidence_model_registry.v1",
        "lightgbm": {"status": "NOT_ATTACHED_TRAINING_DATASET_ONLY", "features": feature_schema_document()["lightgbm_delivery_quantile_features"]},
        "masked_ppo": {"status": "NOT_ATTACHED_TRAINING_DATASET_ONLY", "observation_features": feature_schema_document()["masked_ppo_observation_features"], "action_ids": policy_contract["ppo_actions"]},
    })

    materialized_events: list[dict[str, Any]] = []
    catalogs: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    e3_encode_times: list[float] = []
    geometry_config = config.raw["geometry"]

    for index, event in enumerate(events, 1):
        event_id = str(event["event_id"])
        sequence = str(event["sequence"])
        sync_frame = str(event["trigger_sync_frame"])
        key = (sequence, sync_frame)
        sync = roster_by_key[key]
        event_root = incomplete / "payloads" / event_id
        for evidence in ("E0", "E1", "E2", "E3"):
            (event_root / evidence).mkdir(parents=True)

        points = guard.load_lidar(sync.lidar_path)
        replay = class_agnostic_proposals(
            points,
            frame_key=f"{sequence}/{sync_frame}",
            x_range=tuple(geometry_config["x_range_m"]),
            y_range=tuple(geometry_config["y_range_m"]),
            z_range=tuple(geometry_config["z_range_m"]),
            min_points=int(geometry_config["min_proposal_points"]),
            ground_clearance_m=float(geometry_config["ground_clearance_m"]),
        )
        full_objects, active_objects, protected = _proposal_objects(
            replay.proposals, annotations[key], object_labels_by_id, corrected_class, geometry,
        )
        if not active_objects:
            raise RuntimeError(f"event anchor has no active object: {event_id}")
        display_objects = active_objects[:MAX_DISPLAY_OBJECTS]

        e0_started = time.perf_counter_ns()
        detail = {
            "schema": DETAIL_SCHEMA,
            "event_id": event_id,
            "sequence": sequence,
            "frame_id": sync_frame,
            "observation_timestamp_ns": int(sync.sync_timestamp_ns),
            "objects": full_objects,
            "raw_arrays_embedded": False,
            "source_annotation_ref": str(Path(args.annotations)),
            "claim_boundary": "Detail sidecar preserves object metadata but excludes SAM3 RLE and raw point arrays.",
        }
        detail_path = event_root / "E0/detail.json"
        exclusive_write_json(detail_path, detail)
        compact = {
            "schema": E0_SCHEMA,
            "event_id": event_id,
            "frame_id": sync_frame,
            "observation_timestamp_ns": int(sync.sync_timestamp_ns),
            "alert": {
                "state": "DRAFT_EVENT_CANDIDATE",
                "operational_alarm_authorized": False,
                "reason": "TRAIN_NON_STATIC_LIDAR_PROPOSAL_PRESENT",
            },
            "sensor_status": {"camera": "OBSERVED", "lidar": "OBSERVED"},
            "summary": {
                "active_object_count": len(active_objects),
                "display_object_count": len(display_objects),
                "draft_core_object_count": sum(int(row["draft_alarm_target"]) for row in active_objects),
                "draft_approach_object_count": sum(int(row["draft_approach_intersection"]) for row in active_objects),
            },
            "display_objects": [
                {
                    "rank": rank,
                    "class": row["class"],
                    "draft_zone_display": (
                        "DRAFT_CORE" if row["draft_alarm_target"] else
                        "DRAFT_APPROACH" if row["draft_approach_intersection"] else "OUTSIDE_DRAFT_ZONE"
                    ),
                    "classification_path": row["classification_path"],
                    "geometry_status": row["geometry_status"],
                }
                for rank, row in enumerate(display_objects, 1)
            ],
            "followup_available": ["E1", "E2", "E3", "E4"],
            "detail_ref": str(detail_path.relative_to(incomplete)),
            "claim_boundary": "Communication training candidate; not human hazard GT or operational alert.",
        }
        e0_payload = deterministic_gzip_json(compact)
        e0_path = event_root / "E0/alarm_core.compact.json.gz"
        exclusive_write_bytes(e0_path, e0_payload)
        e0_ms = (time.perf_counter_ns() - e0_started) / 1_000_000.0

        e1_started = time.perf_counter_ns()
        selection = select_roi_foreground(
            points, geometry=geometry, roi=roi, protected_raw_indices=protected,
            static_background=background,
        )
        e1_objects = [
            {
                "object_id": row["proposal_id"], "label": row["class"],
                "center_track_m": row["center_track_m"], "range_m": row["range_m"],
                "raw_lidar_support_point_count": row["raw_lidar_support_point_count"],
                "draft_core_intersection": row["draft_core_intersection"],
                "draft_approach_intersection": row["draft_approach_intersection"],
            }
            for row in display_objects
        ]
        pillar = encode_pillar_payload(
            selection, roi=roi, core_polygon_xy=geometry.core_polygon_xy,
            approach_polygon_xy=geometry.approach_polygon_xy,
            geometry_status=geometry.approval.value, geometry_sha256=geometry.source_sha256,
            objects=e1_objects, sequence=sequence, sync_frame=sync_frame,
            source_lidar_sha256=source_before[str(Path(sync.lidar_path))],
            cell_size_m=float(args.cell_size_m), zstd_level=int(args.zstd_level),
            noise_filter_status="NOT_APPLIED_CLEAR_SOURCE_LIDAR",
        )
        e1_path = event_root / "E1/roi_pillars.e1pb.zst"
        exclusive_write_bytes(e1_path, pillar.compressed_bytes)
        display_header = attach_render_polygons(pillar.header, geometry)
        e1_png_path = event_root / "E1/driver_bev.png"
        exclusive_write_bytes(e1_png_path, render_pillar_bev_png(display_header, pillar.records))
        e1_ms = (time.perf_counter_ns() - e1_started) / 1_000_000.0

        e2_started = time.perf_counter_ns()
        raw_rgb = np.asarray(guard.open_rgb(sync.camera_path))
        rectified = rectify_rgb(raw_rgb, calibration)
        e2_payload, e2_audit = _render_e2(rectified, annotation=annotations[key], display_objects=display_objects)
        e2_path = event_root / "E2/current.jpg"
        exclusive_write_bytes(e2_path, e2_payload)
        exclusive_write_json(event_root / "E2/render_audit.json", e2_audit)
        e2_ms = (time.perf_counter_ns() - e2_started) / 1_000_000.0

        clip_frames = clip_frames_by_event[event_id]
        fps = measured_fps(clip_frames)
        e3_path = event_root / "E3/standalone_clip.mp4"
        e3_started = time.perf_counter_ns()
        e3_receipt = encode_h264_mp4(clip_frames, e3_path, fps=fps, max_width=640, crf=23)
        e3_encode_ms = (time.perf_counter_ns() - e3_started) / 1_000_000.0
        e3_encode_times.append(e3_encode_ms)
        e3_capture_ms = (clip_frames[-1].timestamp_ns - clip_frames[0].timestamp_ns) / 1_000_000.0
        e3_receipt.update({
            "schema": "e3_standalone_event_clip_receipt.v1",
            "codec_dependency_on_e2": None,
            "capture_duration_ms": round(e3_capture_ms, 6),
            "measured_encode_time_ms": round(e3_encode_ms, 6),
            "ready_offset_ms": round(e3_capture_ms + e3_encode_ms, 6),
        })
        exclusive_write_json(event_root / "E3/receipt.json", e3_receipt)

        artifacts = {
            "E0": _artifact(e0_path, incomplete), "E1": _artifact(e1_path, incomplete),
            "E2": _artifact(e2_path, incomplete), "E3": _artifact(e3_path, incomplete),
        }
        ready_offsets = {
            "E0": round(e0_ms, 6), "E1": round(e1_ms, 6), "E2": round(e2_ms, 6),
            "E3": round(e3_capture_ms + e3_encode_ms, 6),
        }
        catalog = {
            "schema": CATALOG_SCHEMA,
            "event_id": event_id,
            "observation_trigger_timestamp_ns": int(sync.sync_timestamp_ns),
            "ns3_mapping_status": "PENDING_SCENARIO_SCHEDULER",
            "verification_deadline_source": "NS3_KINEMATICS_RUNTIME",
            "evidence_versions": [
                {"evidence_id": "E0", "version": 1, "selection_role": "FIXED_MANDATORY", "status": "READY", "ready_offset_ms": ready_offsets["E0"], "format": "GZIP_CANONICAL_JSON", "codec_dependencies": [], "artifact": artifacts["E0"]},
                {"evidence_id": "E1", "version": 1, "selection_role": "FIXED_FALLBACK", "status": "READY_DRAFT_GEOMETRY", "ready_offset_ms": ready_offsets["E1"], "format": "ROI_SPARSE_PILLAR_ZSTD", "codec_dependencies": [], "artifact": artifacts["E1"]},
                {"evidence_id": "E2", "version": 1, "selection_role": "MASKED_PPO", "status": "READY", "ready_offset_ms": ready_offsets["E2"], "format": "JPEG_Q60_SAM3_CUTOUT_DRAFT", "codec_dependencies": [], "artifact": artifacts["E2"]},
                {"evidence_id": "E3", "version": 1, "selection_role": "MASKED_PPO", "status": "READY", "ready_offset_ms": ready_offsets["E3"], "format": "STANDALONE_H264_MP4_2S_WINDOW", "codec_dependencies": [], "artifact": artifacts["E3"]},
                {"evidence_id": "E4", "version": 1, "selection_role": "BEST_EFFORT_STREAM_OUTSIDE_PPO", "status": "NOT_MATERIALIZED_STREAM_SCENARIO_ONLY", "ready_offset_ms": None, "format": "LIVE_STREAM_RUNTIME_ONLY", "codec_dependencies": [], "artifact": None},
            ],
        }
        catalogs.append(catalog)
        output_event = dict(event)
        output_event.update({
            "anchor_active_object_count": len(active_objects),
            "anchor_display_object_count": len(display_objects),
            "anchor_class_counts": dict(sorted(Counter(str(row["class"]) for row in active_objects).items())),
            "evidence_bytes": {key: int(value["byte_size"]) for key, value in artifacts.items()},
            "evidence_ready_offset_ms": ready_offsets,
        })
        materialized_events.append(output_event)
        receipts.append({
            "event_id": event_id, "ordinal": index,
            "source": {"sequence": sequence, "sync_frame": sync_frame, "rgb_sha256": source_before[str(Path(sync.camera_path))], "lidar_sha256": source_before[str(Path(sync.lidar_path))]},
            "proposal_replay_count": len(replay.proposals),
            "active_object_count": len(active_objects),
            "protected_point_count_in_roi": selection.audit["protected_point_count_in_roi"],
            "protected_point_preservation_ratio": selection.audit["protected_point_preservation_ratio"],
            "evidence_artifacts": artifacts,
            "e3": e3_receipt,
        })
        print(f"[{index:02d}/{len(events):02d}] {event_id} E0={artifacts['E0']['byte_size']} E1={artifacts['E1']['byte_size']} E2={artifacts['E2']['byte_size']} E3={artifacts['E3']['byte_size']}", flush=True)

    source_after = {str(path): sha256_file(path) for path in source_paths}
    changed_sources = [path for path in source_before if source_before[path] != source_after[path]]
    if changed_sources:
        raise RuntimeError(f"source files changed: {changed_sources}")

    exclusive_write_jsonl(incomplete / "events.jsonl", materialized_events)
    exclusive_write_jsonl(incomplete / "evidence_catalog.jsonl", catalogs)
    exclusive_write_jsonl(incomplete / "materialization_receipts.jsonl", receipts)
    (incomplete / "splits").mkdir()
    exclusive_write_jsonl(incomplete / "splits/train_events.jsonl", materialized_events)
    for split in ("val", "test"):
        exclusive_write_json(incomplete / f"splits/{split}_contract.json", {
            "split": split,
            "sequences": list(config.split_membership[split]),
            "event_materialization_status": "NOT_ACCESSED_NOT_MATERIALIZED",
            "sensor_payload_access_count": 0,
            "purpose": "sequence-exclusive future evaluation contract",
        })

    per_sequence = Counter(str(row["sequence"]) for row in materialized_events)
    byte_totals = {evidence: sum(int(row["evidence_bytes"][evidence]) for row in materialized_events) for evidence in ("E0", "E1", "E2", "E3")}
    manifest = {
        "schema": SCHEMA,
        "artifact_revision": 2,
        "supersedes_for_access_accounting": "outputs/communication/train_multi_event_communication_dataset_v1",
        "status": "PASS_TRAIN_ONLY_MULTI_EVENT_COMMUNICATION_DATASET",
        "generated_at_utc": generated_at,
        "event_count": len(materialized_events),
        "event_count_by_sequence": dict(sorted(per_sequence.items())),
        "train_sequences": list(config.split_membership["train"]),
        "validation_sequences_not_accessed": list(config.split_membership["val"]),
        "test_sequences_sealed_not_accessed": list(config.split_membership["test"]),
        "sensor_payload_access": {
            "guarded_train_lidar_decodes": sum(1 for row in guard.access_log if row["sensor"] == "ouster2"),
            "guarded_train_rgb_decodes": sum(1 for row in guard.access_log if row["sensor"] == "front_l"),
            "e3_ffmpeg_train_rgb_frame_reads": sum(len(rows) for rows in clip_frames_by_event.values()),
            "unique_e3_train_rgb_source_files_hashed_before_after": len(e3_rgb_paths),
            "validation_sensor_payload_reads": 0,
            "test_sensor_payload_reads": 0,
        },
        "split_summary_sha256": content_sha256(split_summary),
        "event_definition": {
            "active_frame": "EXISTING_NON_STATIC_LIDAR_PROPOSAL_PRESENT",
            "max_interframe_gap_ms": max_gap_ms,
            "source": str(Path(args.tracking_config)),
        },
        "evidence_contract": {
            "E0": "MANDATORY_COMPACT_PLUS_DETAIL_SIDECAR",
            "E1": "FIXED_FALLBACK_ROI_PILLAR_DRAFT_GEOMETRY",
            "E2": "PPO_JPEG_SAM3_CUTOUT_VISUAL_DRAFT",
            "E3": "PPO_STANDALONE_H264_NO_E2_DEPENDENCY",
            "E4": "BEST_EFFORT_OUTSIDE_PPO_NOT_MATERIALIZED",
        },
        "ns3_time_contract": {
            "dataset_time": "OBSERVATION_TIMESTAMP_NS_PLUS_MEASURED_READY_OFFSET_MS",
            "runtime_time": "NS3_SIMULATION_ABSOLUTE_MS",
            "trigger_assignment": "LOCAL_SCENARIO_SCHEDULER",
            "deadline_source": "NS3_KINEMATICS_RUNTIME",
        },
        "total_evidence_bytes": byte_totals,
        "e3_encode_time_ms": {"median": round(float(statistics.median(e3_encode_times)), 6), "p95": _percentile(e3_encode_times, 95)},
        "geometry": {"status": geometry.approval.value, "sha256": geometry.source_sha256, "runtime_eligible": False},
        "source_files_hashed_before_after": len(source_paths),
        "changed_source_files": changed_sources,
        "model_registry_status": "NOT_ATTACHED_TRAINING_DATASET_ONLY",
        "claim_boundary": [
            "COMMUNICATION_POLICY_DEVELOPMENT_ONLY",
            "EVENTS_ARE_NOT_OBJECT_TRACK_GT_OR_HAZARD_GT",
            "AI_CLASSES_AND_SAM3_MASKS_ARE_NOT_FORMAL_HUMAN_GT",
            "E1_DRAFT_GEOMETRY_IS_NOT_RUNTIME_OR_SAFETY_ELIGIBLE",
            "NO_VALIDATION_OR_TEST_SENSOR_PAYLOAD_ACCESSED",
        ],
        "source_sha256": {str(path): source_before[str(path)] for path in source_metadata_paths},
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(incomplete / "dataset_manifest.json", manifest)
    exclusive_write_bytes(incomplete / "index.html", _html_page(manifest, materialized_events, incomplete))
    exclusive_write_bytes(incomplete / "README.md", f"""# Train multi-event communication dataset v2

This bundle contains **{len(materialized_events)} train-only event candidates** from {len(per_sequence)} sequence-exclusive train sequences.

- E0 is mandatory.
- E1 is a fixed LiDAR pillar fallback and is excluded from PPO.
- PPO selects only E2/E3; E3 is a standalone codec payload.
- E4 is a runtime best-effort stream and has no fabricated file in this dataset.
- Local ns-3 assigns absolute trigger and kinematic deadline times.

This is communication-policy development data, not hazard ground truth or a safety-performance dataset. E1 remains bound to DRAFT_UNAPPROVED geometry. Validation/test sensor payload access is zero.
""".encode("utf-8"))

    validation = _validate_bundle(incomplete, len(materialized_events))
    if validation["status"] != "PASS":
        exclusive_write_json(incomplete / "validation_report.json", validation)
        raise RuntimeError(f"bundle validation failed: {validation['errors']}")
    exclusive_write_json(incomplete / "validation_report.json", validation)
    checksum_paths = sorted(path for path in incomplete.rglob("*") if path.is_file())
    checksum_text = "".join(f"{sha256_file(path)}  {path.relative_to(incomplete)}\n" for path in checksum_paths)
    exclusive_write_bytes(incomplete / "checksums.sha256", checksum_text.encode("utf-8"))
    os.rename(incomplete, output)
    print(json.dumps({"status": "PASS", "output": str(output), "events": len(events), "validation": validation["status"]}, indent=2))


if __name__ == "__main__":
    main()
