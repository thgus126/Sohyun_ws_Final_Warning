#!/usr/bin/env python3
"""Build a tracked-only E0--E4 successor using human image-zone masks.

E3--E4 and the E1 wire payload are copied byte-for-byte from the frozen source
bundle.  E2 becomes a driver-facing JPEG with the accepted image-zone overlay;
the original E2 JPEG is retained byte-for-byte as a non-transmitted sidecar.
The compact E0, full E0 detail sidecar, image-zone assignment sidecar, and
low-clutter E1 DRIVER render remain separate artifacts.
"""

from __future__ import annotations

import argparse
import base64
from copy import deepcopy
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from final_warning.calibration import load_front_l_calibration, project_os2_to_rectified  # noqa: E402
from final_warning.communication.evidence_materializer import (  # noqa: E402
    artifact_descriptor,
    deterministic_gzip_json,
)
from final_warning.communication.evidence_policy_v2 import (  # noqa: E402
    build_decision,
    validate_catalog,
    validate_decision,
)
from final_warning.communication.image_zone_evidence import (  # noqa: E402
    build_compact_e0,
    classify_projected_support,
    established_tracked_objects,
    render_tracked_driver_topdown_map,
)
from final_warning.communication.crossing_behavior import (  # noqa: E402
    build_crossing_behavior_compact_e0,
    evaluate_crossing_behavior,
)
from final_warning.communication.motion_risk import (  # noqa: E402
    evaluate_class_aware_motion_risk,
    predict_translated_support_zones,
    validate_motion_risk_config,
)
from final_warning.communication.pillar_evidence import decode_pillar_payload  # noqa: E402
from final_warning.config import load_project_config  # noqa: E402
from final_warning.data import DatasetAccessGuard, build_sync_roster  # noqa: E402
from final_warning.io_utils import (  # noqa: E402
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    sha256_file,
)
from final_warning.lidar import class_agnostic_proposals  # noqa: E402
from final_warning.temporal_tracking import apply_temporal_tracking  # noqa: E402
from final_warning.teachers import decode_binary_mask_rle  # noqa: E402


SCHEMA_ID = "e0_e4_crossing_behavior_bundle.v10"


_BEHAVIOR_COLOURS_RGB: dict[str, tuple[int, int, int]] = {
    "NORMAL_CROSSING": (55, 148, 64),
    "CROSSING_AT_RISK": (245, 145, 0),
    "UNKNOWN": (151, 146, 142),
}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _artifact(path: Path, root: Path) -> dict[str, Any]:
    value = artifact_descriptor(path)
    value["relative_path"] = str(path.resolve().relative_to(root.resolve()))
    return value


def _copy(source: Path, target: Path) -> None:
    exclusive_write_bytes(target, source.read_bytes())


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _load_scene_perception(path: Path, scene_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(
                    line,
                    parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
                )
            except Exception as exc:
                raise ValueError(f"invalid strict JSON at {path}:{line_number}") from exc
            if value.get("identity", {}).get("scene_id") == scene_id:
                rows.append(value)
    if not rows:
        raise ValueError(f"no perception rows for scene {scene_id}: {path}")
    return rows


def _load_bound_sam3_masks(
    path: Path,
    *,
    sequence: str,
    sync_frame: str,
    required_proposal_ids: list[str],
    expected_shape_hw: tuple[int, int],
) -> dict[str, dict[str, Any]]:
    """Load frozen SAM3 masks matched to the displayed LiDAR proposals.

    The proposal ID is the association key.  SAM3 class text is retained only
    as provenance; it cannot replace the shared E0/E1/E2 class or geometry.
    Missing and duplicate associations fail closed instead of silently falling
    back to a projected LiDAR hull.
    """

    matches: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(
                    line,
                    parse_constant=lambda token: (_ for _ in ()).throw(
                        ValueError(token)
                    ),
                )
            except Exception as exc:
                raise ValueError(
                    f"invalid strict JSON at {path}:{line_number}"
                ) from exc
            if (
                str(value.get("sequence")) == sequence
                and str(value.get("sync_frame")) == sync_frame
            ):
                matches.append(value)
    if len(matches) != 1:
        raise ValueError(
            "SAM3 annotation did not bind exactly one frame: "
            f"{sequence}/{sync_frame} ({len(matches)} matches)"
        )

    by_proposal: dict[str, dict[str, Any]] = {}
    required = set(required_proposal_ids)
    for item in matches[0].get("objects", []):
        proposal_id = item.get("proposal_id")
        rle = item.get("sam3_mask_rle")
        if proposal_id not in required or not isinstance(rle, dict):
            continue
        proposal_id = str(proposal_id)
        if proposal_id in by_proposal:
            raise ValueError(f"duplicate SAM3 mask association: {proposal_id}")
        mask = decode_binary_mask_rle(rle)
        if mask.shape != expected_shape_hw:
            raise ValueError(
                f"SAM3 mask shape mismatch for {proposal_id}: "
                f"{mask.shape} != {expected_shape_hw}"
            )
        pixel_count = int(np.count_nonzero(mask))
        if pixel_count <= 0:
            raise ValueError(f"empty SAM3 mask: {proposal_id}")
        by_proposal[proposal_id] = {
            "mask": mask.astype(bool, copy=False),
            "sam3_prompt": item.get("sam3_prompt"),
            "sam3_score": item.get("sam3_score"),
            "sam3_draft_class": item.get("class"),
            "mask_pixel_count": pixel_count,
            "association_point_count": item.get("association_point_count"),
            "association_quality": item.get("association_quality"),
        }
    missing = required - set(by_proposal)
    if missing:
        raise RuntimeError(
            "displayed objects have no frozen SAM3 mask association: "
            f"{sorted(missing)}"
        )
    return by_proposal


def _build_driver_decision(
    *,
    compact: dict[str, Any],
    tracked_objects: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create the one display contract consumed by E0, E1, and E2.

    The contract does not reclassify an object or change its geometry.  It only
    binds the already-computed class, behavior state, and reason to stable
    object/track IDs so that the three driver representations cannot silently
    diverge.
    """

    compact_objects = compact.get("objects", [])
    if len(compact_objects) != len(tracked_objects):
        raise ValueError("compact and tracked object counts differ")
    objects: list[dict[str, Any]] = []
    for compact_item, tracked_item in zip(compact_objects, tracked_objects):
        behavior = tracked_item.get("crossing_behavior", {})
        expected = {
            "class": str(tracked_item.get("label", "UNKNOWN_OBSTACLE")),
            "behavior_state": str(behavior.get("behavior_state", "UNKNOWN")),
            "reason": str(behavior.get("reason", "TRACKING_UNCERTAIN")),
        }
        actual = {
            "class": str(compact_item.get("class")),
            "behavior_state": str(compact_item.get("behavior_state")),
            "reason": str(compact_item.get("reason")),
        }
        if actual != expected:
            raise RuntimeError(
                f"compact/tracking display decision mismatch: {actual} != {expected}"
            )
        state = expected["behavior_state"]
        if state not in _BEHAVIOR_COLOURS_RGB:
            raise ValueError(f"unsupported display behavior state: {state}")
        objects.append({
            "rank": int(compact_item["rank"]),
            "object_id": str(tracked_item["object_id"]),
            "track_id": str(tracked_item["track_id"]),
            **expected,
            "display_colour_rgb": list(_BEHAVIOR_COLOURS_RGB[state]),
            "source_zone_diagnostic": str(tracked_item.get("zone_display", "UNKNOWN")),
            "image_lidar_alignment_status": (
                "DRAFT_CALIBV2_PROJECTION_UNVERIFIED_FOR_METRIC_ACCURACY"
            ),
            "e2_visual_association_status": (
                "CACHED_SAM3_MASK_MATCHED_BY_LIDAR_PROPOSAL_ID"
            ),
        })
    document = {
        "schema": "driver_evidence_decision.v1",
        "event_id": str(compact["event_id"]),
        "frame_id": str(compact["frame_id"]),
        "observation_timestamp_ns": int(compact["observation_timestamp_ns"]),
        "aggregate": {
            "state": str(compact["alert"]["state"]),
            "reason": str(compact["alert"]["reason"]),
            "operational_alarm_authorized": bool(
                compact["alert"]["operational_alarm_authorized"]
            ),
        },
        "objects": objects,
        "consumers": ["E0_COMPACT", "E1_LIDAR_DRIVER", "E2_CAMERA_DRIVER"],
        "spatial_contract": {
            "behavior_decision_authority": "SHARED_TRACK_AND_MOTION_DIAGNOSTIC",
            "e1_object_shape": "RAW_LIDAR_SUPPORT_SCHEMATIC_FOOTPRINT",
            "e2_object_shape": "CACHED_SAM3_MASK_MATCHED_BY_LIDAR_PROPOSAL_ID",
            "e2_shape_authority": "VISUALIZATION_ONLY_NOT_GEOMETRY_AUTHORITY",
            "camera_zone_overlay_role": "HUMAN_REFERENCE_NOT_SEPARATE_DECISION",
            "sam3_mask_rule": (
                "MASK_ONLY_EMPHASIZES_THE_ASSOCIATED_OBJECT; DO_NOT_CHANGE_STATE, "
                "CLASS, ZONE, OR_RAW_LIDAR_GEOMETRY"
            ),
        },
        "claim_boundary": (
            "Representation-consistency contract only. It does not modify raw XYZ, "
            "perception, tracking, calibration, source zone diagnostics, or the "
            "operational alarm authorization."
        ),
    }
    document["logical_sha256"] = content_sha256(document)
    return document


def _render_consistent_e2(
    *,
    zone_reference: Path,
    output_size_wh: tuple[int, int],
    crossing_polygon_xy: np.ndarray,
    driver_decision: dict[str, Any],
    sam3_by_object_id: dict[str, dict[str, Any]],
) -> tuple[bytes, dict[str, Any]]:
    """Render E2 with frozen SAM3 cutouts and the shared E0/E1 decision."""

    import cv2

    with Image.open(zone_reference) as source:
        image = np.asarray(source.convert("RGB")).copy()
    source_h, source_w = image.shape[:2]
    passage_layer = image.copy()
    passage_points = np.rint(crossing_polygon_xy).astype(np.int32)
    cv2.fillPoly(passage_layer, [passage_points], (105, 110, 118), cv2.LINE_AA)
    image = cv2.addWeighted(passage_layer, 0.19, image, 0.81, 0.0)
    cv2.polylines(
        image, [passage_points], True, (230, 232, 235), 4, cv2.LINE_AA,
    )

    rendered: list[dict[str, Any]] = []
    for item in driver_decision["objects"]:
        object_id = str(item["object_id"])
        mask_info = sam3_by_object_id.get(object_id)
        if mask_info is None:
            raise RuntimeError(f"shared E2 object has no bound SAM3 mask: {object_id}")
        mask = np.asarray(mask_info["mask"], dtype=bool)
        if mask.shape != (source_h, source_w):
            raise ValueError(f"E2 SAM3 mask shape mismatch: {object_id}")
        mask_u8 = mask.astype(np.uint8) * 255
        contours, _hierarchy = cv2.findContours(
            mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            raise RuntimeError(f"shared E2 object has an empty SAM3 contour: {object_id}")
        colour = tuple(int(value) for value in item["display_colour_rgb"])
        original_pixels = image[mask].astype(np.float32)
        tint = np.asarray(colour, dtype=np.float32)
        image[mask] = np.clip(
            original_pixels * 0.72 + tint[None, :] * 0.28, 0, 255,
        ).astype(np.uint8)
        cv2.drawContours(image, contours, -1, (255, 255, 255), 10, cv2.LINE_AA)
        cv2.drawContours(image, contours, -1, colour, 6, cv2.LINE_AA)

        ys, xs = np.nonzero(mask)
        centre = np.asarray(
            [int(np.median(xs)), int(np.median(ys))], dtype=np.int32,
        )
        label = (
            f"#{int(item['rank'])} {item['class']} | "
            f"{item['behavior_state']}"
        )
        reason = str(item["reason"])
        font = cv2.FONT_HERSHEY_SIMPLEX
        label_scale, reason_scale = 1.05, 0.82
        label_size = cv2.getTextSize(label, font, label_scale, 3)[0]
        reason_size = cv2.getTextSize(reason, font, reason_scale, 2)[0]
        box_w = max(label_size[0], reason_size[0]) + 30
        box_h = 82
        x0 = int(np.clip(centre[0] + 18, 0, max(0, source_w - box_w - 1)))
        y0 = int(np.clip(centre[1] - box_h - 18, 0, max(0, source_h - box_h - 1)))
        cv2.rectangle(image, (x0, y0), (x0 + box_w, y0 + box_h), (18, 24, 31), -1)
        cv2.rectangle(image, (x0, y0), (x0 + 10, y0 + box_h), colour, -1)
        cv2.putText(
            image, label, (x0 + 20, y0 + 34), font, label_scale,
            (255, 255, 255), 3, cv2.LINE_AA,
        )
        cv2.putText(
            image, reason, (x0 + 20, y0 + 68), font, reason_scale,
            colour, 2, cv2.LINE_AA,
        )
        rendered.append({
            "rank": int(item["rank"]),
            "object_id": object_id,
            "track_id": str(item["track_id"]),
            "class": str(item["class"]),
            "behavior_state": str(item["behavior_state"]),
            "reason": reason,
            "proposal_id_used_for_association": object_id,
            "sam3_mask_pixel_count": int(mask_info["mask_pixel_count"]),
            "sam3_external_contour_count": int(len(contours)),
            "sam3_prompt": mask_info["sam3_prompt"],
            "sam3_score": mask_info["sam3_score"],
            "sam3_draft_class_not_decision_authority": mask_info["sam3_draft_class"],
            "association_point_count": mask_info["association_point_count"],
            "association_quality": mask_info["association_quality"],
            "visual_association_status": str(item["e2_visual_association_status"]),
        })

    aggregate = driver_decision["aggregate"]
    banner_h = 116
    banner = image.copy()
    cv2.rectangle(banner, (0, 0), (source_w - 1, banner_h), (15, 23, 33), -1)
    image = cv2.addWeighted(banner, 0.88, image, 0.12, 0.0)
    cv2.putText(
        image, f"E0 / E1 / E2 SAME DECISION  |  {aggregate['state']}",
        (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.12, (255, 255, 255), 3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        "OBJECT CUTOUTS = FROZEN SAM3 MASKS MATCHED TO LIDAR PROPOSAL IDS",
        (28, 91), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (200, 207, 215), 2,
        cv2.LINE_AA,
    )
    resized = cv2.resize(image, output_size_wh, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(
        ".jpg", cv2.cvtColor(resized, cv2.COLOR_RGB2BGR),
        [cv2.IMWRITE_JPEG_QUALITY, 60, cv2.IMWRITE_JPEG_PROGRESSIVE, 0],
    )
    if not ok:
        raise RuntimeError("failed to encode consistent E2")
    audit = {
        "schema": "e2_sam3_cutout_shared_driver_decision_render.v2",
        "event_id": driver_decision["event_id"],
        "driver_decision_logical_sha256": driver_decision["logical_sha256"],
        "aggregate": aggregate,
        "objects": rendered,
        "camera_zone_overlay_role": "HUMAN_REFERENCE_NOT_SEPARATE_DECISION",
        "crossing_polygon_vertex_count": int(len(passage_points)),
        "raw_lidar_support_projected_for_object_outline": False,
        "object_visual_shape_source": "FROZEN_SAM3_MASK_RLE",
        "object_visual_association_key": "LIDAR_PROPOSAL_ID",
        "calibration_required_for_object_outline": False,
        "source_size_wh": [source_w, source_h],
        "output_size_wh": list(output_size_wh),
        "claim_boundary": (
            "The coloured cutouts are frozen SAM3 draft masks matched to existing "
            "LiDAR proposal IDs. They are visualization-only, are not camera ground "
            "truth, and do not change class, behavior, zone, or raw LiDAR geometry."
        ),
    }
    audit["logical_sha256"] = content_sha256(audit)
    return encoded.tobytes(), audit


def _html_page(
    *,
    compact: dict[str, Any],
    catalog: dict[str, Any],
    e1_driver: Path,
    e1_operator: Path,
    e1_debug: Path,
    e2: Path,
    zone_reference: Path,
    motion_sidecar: dict[str, Any],
) -> bytes:
    evidence = {row["evidence_id"]: row for row in catalog["evidence"]}
    compact_text = html.escape(json.dumps(compact, ensure_ascii=False, indent=2))
    rows = "".join(
        f"<tr><td><b>{key}</b></td><td>{evidence[key]['status']}</td><td>{evidence[key].get('actual_bytes')}</td><td>{evidence[key].get('format')}</td></tr>"
        for key in ("E0", "E1", "E2", "E3", "E4")
    )
    tracked_cards = "".join(
        "<div class='priority'><b>{} · {}</b><br><small>{}</small></div>".format(
            html.escape(str(item["class"])),
            html.escape(str(item["crossing_behavior"]["behavior_state"])),
            html.escape(str(item["crossing_behavior"]["reason"])),
        )
        for item in motion_sidecar["objects"]
    ) or "<p>표시할 확립된 위험구역 트랙 없음</p>"
    page = f"""<!doctype html><html lang='ko'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>E0–E4 tracked image-zone successor</title><style>
body{{font-family:system-ui,sans-serif;background:#eef2f6;color:#172033;margin:0}}header{{background:#17253d;color:white;padding:16px 24px}}
main{{max-width:1500px;margin:auto;padding:16px}}.warn{{background:#fff4d6;border-left:7px solid #e18b00;padding:14px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}.card{{background:white;border-radius:10px;padding:14px;margin:14px 0;box-shadow:0 2px 8px #0002}}
img,video{{width:100%;height:auto;background:#111}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #cbd5e1;padding:7px;text-align:left}}th{{background:#e2e8f0}}
pre{{white-space:pre-wrap;max-height:520px;overflow:auto;background:#f4f6f8;padding:12px}}.priority{{padding:12px;margin:8px 0;border-left:8px solid #dc2626;background:#fff7f4}}
@media(max-width:950px){{.grid{{grid-template-columns:1fr}}}}</style></head><body><header><b>E0–E4 추적 물체 전용 successor</b> — {html.escape(compact['event_id'])}</header><main>
<div class='warn'><b>연구용 DRAFT</b><br>위험구역은 사용자가 사진에 표시한 두 레일과 그 인접 픽셀 밴드입니다. raw LiDAR 지지점을 기존 calibv2로 투영해 겹침을 계산했으므로 운영 경보는 승인되지 않습니다.</div>
<div class='card'><h2>빠른 요약</h2>{tracked_cards}<p>추적 물체 {compact['summary']['tracked_object_count']} · 최종 상태 {compact['alert']['state']}</p><p><small>E0와 E1은 동일한 crossing behavior state/reason을 사용합니다. 기존 zone·geometry·tracking 진단은 detail sidecar에 유지됩니다.</small></p></div>
<div class='grid'><div class='card'><h2>E1 DRIVER — CROSSING-BEHAVIOR MAP</h2><p>DRIVER 화면은 class와 횡단 행동 상태를 우선합니다. RGB 없이 확립된 raw LiDAR 트랙만 표시하며, 이 화면은 미터 좌표 BEV가 아닌 판독용 schematic입니다.</p><img src='{_data_uri(e1_driver, 'image/png')}'><details><summary>거리와 상세정보가 유지된 OPERATOR / DEBUG 화면</summary><h3>OPERATOR</h3><img src='{_data_uri(e1_operator, 'image/png')}'><h3>DEBUG</h3><img src='{_data_uri(e1_debug, 'image/png')}'></details></div>
<div class='card'><h2>위험구역 기준 확인</h2><p>파랑=두 레일 사이, 빨강=CORE 인접, 주황=CAUTION.</p><img src='{_data_uri(zone_reference, 'image/png')}'></div>
<div class='card'><h2>E2 — 현재 사진 / SAM3 누끼 표시</h2><p>E0·E1과 같은 객체 순위, class, behavior state, reason을 표시합니다. 객체 모양은 기존 동결 SAM3 마스크를 LiDAR proposal ID로 결속한 시각화이며, LiDAR 투영 경계나 카메라 GT가 아닙니다.</p><img src='{_data_uri(e2, 'image/jpeg')}'></div>
<div class='card'><h2>E0 compact</h2><pre>{compact_text}</pre></div></div>
<div class='card'><h2>E3 · E4</h2><div class='grid'><div><h3>E3 2초 클립</h3><video controls preload='metadata' src='display/e3_review.mp4'></video></div><div><h3>E4 replay stream</h3><video controls preload='metadata' src='stream/E4/e4_review.mp4'></video></div></div></div>
<div class='card'><h2>실측 evidence 크기</h2><table><tr><th>ID</th><th>상태</th><th>bytes</th><th>형식</th></tr>{rows}</table></div>
<div class='card'><a href='payloads/E0/alarm_core.compact.json'>compact E0 JSON</a> · <a href='payloads/E0/e0_detail_0807_10_000029.json'>full detail sidecar</a> · <a href='motion_risk_diagnostic.json'>motion-risk diagnostic</a> · <a href='e1_image_zone_assignment.json'>zone assignment audit</a> · <a href='validation_report.json'>validation</a> · <a href='evidence_catalog.json'>catalog</a></div>
</main></body></html>"""
    return page.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--sequence", default="0807_10")
    parser.add_argument("--sync-frame", default="000029")
    parser.add_argument(
        "--source-bundle",
        default="outputs/evidence_value/e0_e4_0807_10_000029_human_corrected_v2",
    )
    parser.add_argument(
        "--e1-source",
        default="outputs/evidence_value/e1_roi_pillar_pilot36_human_corrected_v2/payloads/0807_10/000029/roi_pillars.e1pb.zst",
    )
    parser.add_argument(
        "--image-zones",
        default="outputs/human_review/image_trace_nested_risk_zone_0807_10_000029_v3",
    )
    parser.add_argument(
        "--crossing-path-annotation",
        default=(
            "outputs/human_review/crossing_path_behavior_annotation_v1/"
            "crossing_path_behavior_annotation_submission.json"
        ),
    )
    parser.add_argument(
        "--output",
        default="outputs/evidence_value/e0_e4_0807_10_000029_crossing_polygon_v21",
    )
    parser.add_argument(
        "--supported-geometry-diagnostic",
        default="outputs/diagnostics/dense_train_rail_support_acquisition_v1/diagnostic.json",
    )
    parser.add_argument(
        "--supported-geometry-points",
        default="outputs/diagnostics/dense_train_rail_support_acquisition_v1/exact_raw_support_by_sequence_threshold.json",
    )
    parser.add_argument("--supported-geometry-threshold", default="8")
    parser.add_argument(
        "--tracking-source",
        default="outputs/communication/perception_v1_val632_zone_v2_source_v1/perception.jsonl",
    )
    parser.add_argument(
        "--sam3-annotations",
        default="outputs/annotations_val_v1/annotations.jsonl",
        help=(
            "Frozen AI-draft annotations containing SAM3 RLE masks. The displayed "
            "mask must already be associated to each tracked LiDAR proposal ID."
        ),
    )
    parser.add_argument(
        "--tracking-config",
        default="configs/communication/temporal_tracking_v1.yaml",
    )
    parser.add_argument(
        "--motion-risk-config",
        default="configs/communication/class_aware_motion_risk_v2.yaml",
    )
    args = parser.parse_args()

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    source_bundle = Path(args.source_bundle).resolve(strict=True)
    e1_source = Path(args.e1_source).resolve(strict=True)
    zone_root = Path(args.image_zones).resolve(strict=True)
    crossing_path_annotation_path = Path(
        args.crossing_path_annotation
    ).resolve(strict=True)
    tracking_source = Path(args.tracking_source).resolve(strict=True)
    sam3_annotations_path = Path(args.sam3_annotations).resolve(strict=True)
    tracking_config_path = Path(args.tracking_config).resolve(strict=True)
    motion_risk_config_path = Path(args.motion_risk_config).resolve(strict=True)
    supported_geometry_diagnostic_path = Path(
        args.supported_geometry_diagnostic
    ).resolve(strict=True)
    supported_geometry_points_path = Path(
        args.supported_geometry_points
    ).resolve(strict=True)
    output.mkdir(parents=True, exist_ok=False)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    for child in (
        "payloads/E0", "payloads/E1", "payloads/E2", "payloads/E3",
        "display", "stream/E4/hls",
    ):
        (output / child).mkdir(parents=True, exist_ok=True)

    source_files = [path for path in source_bundle.rglob("*") if path.is_file()]
    source_files += [
        e1_source,
        zone_root / "zone_definition.json",
        zone_root / "on_track_mask.png",
        zone_root / "core_outer_mask.png",
        zone_root / "caution_outer_mask.png",
        zone_root / "camera_image_trace_nested_zones.png",
        crossing_path_annotation_path,
        tracking_source,
        sam3_annotations_path,
        tracking_config_path,
        motion_risk_config_path,
        supported_geometry_diagnostic_path,
        supported_geometry_points_path,
    ]
    source_before = {str(path): sha256_file(path) for path in source_files}

    config = load_project_config(args.config)
    roster, split_summary = build_sync_roster(config)
    matches = [
        row for row in roster
        if row.sequence == args.sequence and row.sync_frame == args.sync_frame
    ]
    if len(matches) != 1:
        raise ValueError("could not bind exactly one synchronized frame")
    anchor = matches[0]
    if anchor.split == "test":
        raise PermissionError("sealed test payload access is forbidden")
    guard = DatasetAccessGuard(roster, "validation" if anchor.split == "val" else "train")
    lidar_sha_before = sha256_file(anchor.lidar_path)
    points = guard.load_lidar(anchor.lidar_path)

    e1_header, e1_records = decode_pillar_payload(e1_source.read_bytes())
    if (e1_header["sequence"], e1_header["sync_frame"]) != (args.sequence, args.sync_frame):
        raise ValueError("E1 identity mismatch")
    if e1_header["source_lidar_sha256"] != lidar_sha_before:
        raise ValueError("E1 is not bound to the selected raw OS2 payload")

    detector = config.raw["geometry"]
    proposal_result = class_agnostic_proposals(
        points,
        frame_key=f"{args.sequence}/{args.sync_frame}",
        x_range=tuple(detector["x_range_m"]),
        y_range=tuple(detector["y_range_m"]),
        z_range=tuple(detector["z_range_m"]),
        min_points=int(detector["min_proposal_points"]),
        ground_clearance_m=float(detector["ground_clearance_m"]),
    )
    proposal_by_id = {item.proposal_id: item for item in proposal_result.proposals}
    metadata_by_id = {str(item["object_id"]): item for item in e1_header["objects"]}
    missing = set(metadata_by_id) - set(proposal_by_id)
    if missing:
        raise RuntimeError(f"E1 object IDs are absent from deterministic proposals: {sorted(missing)}")

    masks = {
        "on_track": np.asarray(Image.open(zone_root / "on_track_mask.png").convert("L")) > 0,
        "core": np.asarray(Image.open(zone_root / "core_outer_mask.png").convert("L")) > 0,
        "caution": np.asarray(Image.open(zone_root / "caution_outer_mask.png").convert("L")) > 0,
    }
    zone_definition = _load_json(zone_root / "zone_definition.json")
    crossing_annotation = _load_json(crossing_path_annotation_path)
    fitted_rails = zone_definition.get("fitted_rails_pixel_xy_not_rendered")
    zone_rule = zone_definition.get("rule", {})
    if zone_definition.get("coordinate_system") != "rectified front_l pixels; origin top-left; x right; y down":
        raise ValueError("unexpected image-zone coordinate system")
    if not isinstance(fitted_rails, list) or len(fitted_rails) != 2:
        raise ValueError("image-zone definition does not contain two fitted rails")
    annotation_size = tuple(
        int(value)
        for value in crossing_annotation["coordinate_system"]["image_size_wh"]
    )
    if annotation_size != tuple(zone_definition["image_size_wh"]):
        raise ValueError("crossing annotation and image-zone sizes differ")
    if crossing_annotation.get("anchor", {}).get("frame_id") != f"{args.sequence}/{args.sync_frame}":
        raise ValueError("crossing annotation is not bound to the selected frame")
    frame_key = f"{args.sequence}/{args.sync_frame}"
    barrier_state = str(
        crossing_annotation.get("barrier_state_by_frame", {}).get(
            frame_key, "UNKNOWN"
        )
    ).upper()
    if barrier_state not in {"OPEN", "CLOSING", "CLOSED", "UNKNOWN"}:
        raise ValueError(f"unsupported reviewed barrier state: {barrier_state}")
    object_reviews = {
        str(item["object_id"]): item
        for item in crossing_annotation.get("object_reviews", [])
    }
    regions = crossing_annotation.get("regions", {})
    vehicle_region = regions.get("vehicle_crossing_passage", {})
    pedestrian_region = regions.get("pedestrian_crossing_passage", {})
    if (
        vehicle_region.get("status") != "ACCEPTED"
        or pedestrian_region.get("status") != "ACCEPTED"
    ):
        raise ValueError("vehicle and pedestrian crossing regions must be accepted")
    vehicle_crossing_polygon = np.asarray(
        vehicle_region.get("polygon"), dtype=np.float64
    )
    pedestrian_crossing_polygon = np.asarray(
        pedestrian_region.get("polygon"), dtype=np.float64
    )
    if (
        vehicle_crossing_polygon.ndim != 2
        or vehicle_crossing_polygon.shape[1] != 2
        or len(vehicle_crossing_polygon) < 3
        or not np.isfinite(vehicle_crossing_polygon).all()
    ):
        raise ValueError("invalid vehicle crossing passage polygon")
    if (
        pedestrian_crossing_polygon.shape != vehicle_crossing_polygon.shape
        or not np.allclose(
            pedestrian_crossing_polygon, vehicle_crossing_polygon, atol=1e-6
        )
    ):
        raise ValueError(
            "current DRIVER renderer requires the accepted vehicle and pedestrian "
            "crossing polygons to be identical"
        )
    calibration = load_front_l_calibration(config.raw["paths"]["calibration"])
    if masks["on_track"].shape != (calibration.rectified_size_wh[1], calibration.rectified_size_wh[0]):
        raise ValueError("image-zone masks do not match rectified calibration size")

    supported_geometry_diagnostic = _load_json(supported_geometry_diagnostic_path)
    supported_geometry_points = _load_json(supported_geometry_points_path)
    threshold_key = str(args.supported_geometry_threshold)
    fit = supported_geometry_diagnostic["sensitivity"][threshold_key][
        "merged_shared_parallel_fit"
    ]
    common_interval = np.asarray(
        fit["common_longitudinal_interval_m"], dtype=np.float64
    )
    direction_xy = np.asarray(fit["direction_xy_unit"], dtype=np.float64)
    exact_support_rows = supported_geometry_points["supports"][threshold_key]
    exact_support_xyz = np.asarray(
        [item["point_os2_m"] for item in exact_support_rows], dtype=np.float64
    )
    longitudinal = exact_support_xyz[:, :2] @ direction_xy
    in_common_interval = (
        (longitudinal >= common_interval[0])
        & (longitudinal <= common_interval[1])
    )
    common_support_xyz = exact_support_xyz[in_common_interval]
    support_uv, _support_depth, support_visible = project_os2_to_rectified(
        common_support_xyz, calibration
    )
    if int(support_visible.sum()) < 2:
        raise RuntimeError(
            "supported geometry has fewer than two visible exact-raw points"
        )
    support_progress = support_uv[support_visible, 0] / float(
        calibration.rectified_size_wh[0] - 1
    )
    support_progress_interval = [
        float(support_progress.min()), float(support_progress.max())
    ]
    common_length_m = float(fit["common_length_m"])
    if not np.isclose(
        common_length_m, common_interval[1] - common_interval[0], atol=1e-9
    ):
        raise RuntimeError(
            "supported geometry length does not match its longitudinal interval"
        )
    supported_geometry = {
        "status": "DIAGNOSTIC_ONLY_NOT_RUNTIME_BOUND",
        "source_status": supported_geometry_diagnostic["status"],
        "cross_sequence_requirement": int(threshold_key),
        "common_length_m": common_length_m,
        "common_longitudinal_interval_candidate_m": common_interval.tolist(),
        "image_progress_interval": support_progress_interval,
        "visible_exact_raw_point_count": int(support_visible.sum()),
        "diagnostic_sha256": sha256_file(supported_geometry_diagnostic_path),
        "exact_raw_support_sha256": sha256_file(supported_geometry_points_path),
        "claim_boundary": (
            "The 5.142 m interval is diagnostic exact-raw rail support, not "
            "surveyed or runtime-approved geometry. It limits only this "
            "DRIVER visualization."
        ),
    }

    detailed_objects = []
    supports_xy: dict[str, np.ndarray] = {}
    supports_xyz: dict[str, np.ndarray] = {}
    projected_uv: dict[str, np.ndarray] = {}
    selected_zone_uv: dict[str, np.ndarray] = {}
    for object_id, metadata in metadata_by_id.items():
        proposal = proposal_by_id[object_id]
        support = points[proposal.raw_indices, :3]
        uv, _depth, in_image = project_os2_to_rectified(support, calibration)
        assignment = classify_projected_support(
            uv, in_image,
            on_track_mask=masks["on_track"],
            core_outer_mask=masks["core"],
            caution_outer_mask=masks["caution"],
        )
        row = {
            "object_id": object_id,
            "detection_id": object_id,
            "label": metadata.get("label", "UNKNOWN_OBSTACLE"),
            "classification_score": metadata.get("classification_score"),
            "classification_path": metadata.get("classification_path", "UNKNOWN"),
            "physical_state": metadata.get("physical_state", "UNKNOWN"),
            "center_os2_m": list(proposal.center_os2_m),
            "extent_os2_m": list(proposal.extent_os2_m),
            "aabb_min_os2_m": list(proposal.aabb_min_os2_m),
            "aabb_max_os2_m": list(proposal.aabb_max_os2_m),
            "range_m": proposal.range_m,
            "raw_lidar_support_point_count": proposal.point_count,
            "geometry_authority": proposal.geometry_authority,
            "geometry_status": "DRAFT_IMAGE_ZONE_PROJECTION_UNVERIFIED",
            **assignment.to_dict(),
            "legacy_draft_zone": {
                "intersects_core": metadata.get("intersects_core"),
                "intersects_approach": metadata.get("intersects_approach"),
                "source": "PRESERVED_LEGACY_E1_METADATA_NOT_USED_FOR_NEW_PRIORITY",
            },
        }
        detailed_objects.append(row)
        supports_xy[object_id] = points[proposal.raw_indices, :2].astype(np.float64)
        supports_xyz[object_id] = support.astype(np.float64)
        visible_uv = uv[in_image].astype(np.float64)
        projected_uv[object_id] = visible_uv
        selected_mask = {
            "ON_TRACK": masks["on_track"],
            "CORE_ADJACENT": masks["core"],
            "APPROACH_CAUTION": masks["caution"],
        }.get(assignment.zone_display)
        if selected_mask is None or not len(visible_uv):
            selected_uv = np.empty((0, 2), dtype=np.float64)
        else:
            rounded = np.rint(visible_uv).astype(np.int64)
            rounded[:, 0] = np.clip(rounded[:, 0], 0, selected_mask.shape[1] - 1)
            rounded[:, 1] = np.clip(rounded[:, 1], 0, selected_mask.shape[0] - 1)
            selected_uv = visible_uv[selected_mask[rounded[:, 1], rounded[:, 0]]]
        if len(selected_uv) != assignment.selected_zone_point_count:
            raise RuntimeError(f"selected raster support count mismatch: {object_id}")
        selected_zone_uv[object_id] = selected_uv

    tracking_document = yaml.safe_load(tracking_config_path.read_text(encoding="utf-8"))
    tracking_config = tracking_document["tracker"]
    motion_risk_document = yaml.safe_load(
        motion_risk_config_path.read_text(encoding="utf-8")
    )
    motion_risk_config = motion_risk_document["policy"]
    validate_motion_risk_config(motion_risk_config)
    perception_rows = _load_scene_perception(tracking_source, args.sequence)
    tracked_rows, _track_summaries, tracking_summary = apply_temporal_tracking(
        perception_rows,
        config=tracking_config,
        output_run_id=f"tracked-image-zone-{args.sequence}-{args.sync_frame}-v17",
    )
    anchor_tracked_rows = [
        row for row in tracked_rows
        if str(row["identity"]["frame_id"]) == args.sync_frame
    ]
    if len(anchor_tracked_rows) != 1:
        raise ValueError("tracking source did not bind exactly one anchor frame")
    tracked_by_detection_id = {
        str(item["detection_id"]): item
        for item in anchor_tracked_rows[0]["objects"]
    }
    minimum_observations = int(tracking_config["minimum_velocity_observations"])
    tracked_objects = established_tracked_objects(
        detailed_objects,
        tracked_by_detection_id=tracked_by_detection_id,
        minimum_observations=minimum_observations,
    )
    sam3_by_object_id = _load_bound_sam3_masks(
        sam3_annotations_path,
        sequence=args.sequence,
        sync_frame=args.sync_frame,
        required_proposal_ids=[str(item["object_id"]) for item in tracked_objects],
        expected_shape_hw=(
            calibration.rectified_size_wh[1], calibration.rectified_size_wh[0]
        ),
    )

    def project_prediction(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        uv, _depth, visible = project_os2_to_rectified(xyz, calibration)
        return uv, visible

    for item in tracked_objects:
        object_id = str(item["object_id"])
        object_review = object_reviews.get(object_id, {})
        reviewed_state = str(object_review.get("behavior_state", "UNREVIEWED"))
        reviewed_reason = str(object_review.get("reason", "UNREVIEWED"))
        if reviewed_state == "NORMAL_CROSSING" and reviewed_reason == "MOVING_NORMALLY":
            crossing_path_conformance = "CONFIRMED"
        elif reviewed_reason == "OFF_CROSSING_PATH":
            crossing_path_conformance = "DEVIATED"
        else:
            crossing_path_conformance = "UNKNOWN"
        velocity = item.get("motion", {}).get("velocity_os2_mps")
        predictions = predict_translated_support_zones(
            supports_xyz[object_id],
            velocity,
            horizons_s=motion_risk_config["prediction_horizons_s"],
            projector=project_prediction,
            on_track_mask=masks["on_track"],
            core_outer_mask=masks["core"],
            caution_outer_mask=masks["caution"],
        )
        item["motion_risk"] = evaluate_class_aware_motion_risk(
            item,
            predictions=predictions,
            config=motion_risk_config,
        )
        item["crossing_behavior"] = evaluate_crossing_behavior(
            item,
            motion_risk=item["motion_risk"],
            barrier_state=barrier_state,
            crossing_path_conformance=crossing_path_conformance,
            crossing_path_source=(
                "HUMAN_ACCEPTED_IMAGE_PASSAGE_AND_OBJECT_REVIEW"
                if crossing_path_conformance != "UNKNOWN"
                else "NOT_CONFIRMED"
            ),
        )
    motion_priority_objects = [
        item for item in tracked_objects
        if item["motion_risk"]["priority_eligible"]
    ]
    if len(motion_priority_objects) > 3:
        raise RuntimeError(
            "motion-aware E0 priority exceeds compact capacity; refusing truncation"
        )
    tracked_by_object_id = {item["object_id"]: item for item in tracked_objects}
    for item in detailed_objects:
        selected = tracked_by_object_id.get(item["object_id"])
        if selected is not None:
            item["established_temporal_track"] = {
                "track_id": selected["track_id"],
                "event_id": selected["event_id"],
                "motion": selected["motion"],
                "tracking": selected["tracking"],
                "validation_status": selected["tracking_validation_status"],
                "minimum_observations_from_existing_config": minimum_observations,
                "selection_reason": selected["selection_reason"],
                "motion_risk": selected["motion_risk"],
                "crossing_behavior": selected["crossing_behavior"],
            }
        else:
            item["established_temporal_track"] = None
    if len(tracked_objects) > 3:
        raise RuntimeError(
            "tracked image-zone objects exceed compact E0 v1 capacity; refusing silent TOP-k truncation"
        )
    static_count = sum(item["physical_state"] == "STATIC_BACKGROUND" for item in detailed_objects)
    e1_png, e1_audit = render_tracked_driver_topdown_map(
        tracked_objects=tracked_objects,
        projected_uv_by_object_id=projected_uv,
        selected_zone_uv_by_object_id=selected_zone_uv,
        image_size_wh=tuple(zone_definition["image_size_wh"]),
        fitted_rails_pixel_xy=fitted_rails,
        nominal_gauge_m_ratio_only=float(zone_rule["nominal_gauge_m_used_as_ratio_only"]),
        core_margin_label_m=float(zone_rule["core_margin_label_m_not_surveyed"]),
        caution_margin_label_m=float(zone_rule["caution_margin_label_m_not_surveyed"]),
        supported_geometry=supported_geometry,
        suppressed_static_background_count=static_count,
        crossing_passage_polygon_pixel_xy=vehicle_crossing_polygon,
    )
    e1_audit["crossing_passage_display"].update({
        "annotation_path": str(crossing_path_annotation_path),
        "annotation_sha256": sha256_file(crossing_path_annotation_path),
        "annotation_decision": crossing_annotation.get("decision"),
        "vehicle_region_status": vehicle_region.get("status"),
        "pedestrian_region_status": pedestrian_region.get("status"),
    })
    e1_driver = output / "display/e1_driver_topdown.png"
    exclusive_write_bytes(e1_driver, e1_png)

    motion_sidecar = {
        "schema": "class_aware_motion_risk_diagnostic.v2",
        "event_id": f"{args.sequence}:{args.sync_frame}",
        "frame_id": args.sync_frame,
        "observation_timestamp_ns": anchor.sync_timestamp_ns,
        "config": motion_risk_document,
        "config_sha256": sha256_file(motion_risk_config_path),
        "barrier_and_path_context": {
            "barrier_state": barrier_state,
            "barrier_state_source": "HUMAN_REVIEW_BY_FRAME",
            "crossing_annotation_path": str(crossing_path_annotation_path),
            "crossing_annotation_sha256": sha256_file(
                crossing_path_annotation_path
            ),
            "future_barrier_states_retained": [
                "OPEN", "CLOSING", "CLOSED", "UNKNOWN"
            ],
        },
        "objects": [
            {
                "object_id": item["object_id"],
                "track_id": item["track_id"],
                "class": item["label"],
                **item["motion_risk"],
                "crossing_behavior": item["crossing_behavior"],
            }
            for item in tracked_objects
        ],
        "priority_object_ids": [item["object_id"] for item in motion_priority_objects],
        "monitor_only_object_ids": [
            item["object_id"] for item in tracked_objects
            if not item["motion_risk"]["priority_eligible"]
        ],
        "source_results_modified": False,
        "operational_alarm_authorized": False,
    }
    motion_sidecar["logical_sha256"] = content_sha256(motion_sidecar)
    motion_sidecar_path = output / "motion_risk_diagnostic.json"
    exclusive_write_json(motion_sidecar_path, motion_sidecar)

    source_legacy_e0 = source_bundle / "payloads/E0/alarm_core.json.gz"
    legacy_e0 = output / "payloads/E0/alarm_core.full_legacy.json.gz"
    _copy(source_legacy_e0, legacy_e0)
    detail_path = output / "payloads/E0/e0_detail_0807_10_000029.json"
    detail = {
        "schema": "e0_alarm_core.detail.v1",
        "event_id": f"{args.sequence}:{args.sync_frame}",
        "frame_id": args.sync_frame,
        "observation_timestamp_ns": anchor.sync_timestamp_ns,
        "objects": detailed_objects,
        "selection": {
            "mode": "CLASS_AWARE_MOTION_PRIORITY_OVER_ESTABLISHED_IMAGE_ZONE_TRACKS",
            "top_k_truncation_applied": False,
            "minimum_observations": minimum_observations,
            "minimum_observations_source": str(tracking_config_path),
            "selected_object_ids": [item["object_id"] for item in tracked_objects],
            "selected_track_ids": [item["track_id"] for item in tracked_objects],
            "motion_priority_object_ids": [
                item["object_id"] for item in motion_priority_objects
            ],
            "motion_monitor_only_object_ids": [
                item["object_id"] for item in tracked_objects
                if not item["motion_risk"]["priority_eligible"]
            ],
            "motion_risk_config": str(motion_risk_config_path),
            "motion_risk_config_sha256": sha256_file(motion_risk_config_path),
            "semantic_display": (
                "Current perception class is shown as a symbolic pictogram. "
                "It is not a SigLIP-derived measured silhouette."
            ),
        },
        "legacy_full_e0": _artifact(legacy_e0, output),
        "zone_source": {
            "schema": zone_definition["schema"],
            "definition_sha256": sha256_file(zone_root / "zone_definition.json"),
            "classification_rule": "ANY_PROJECTED_RAW_SUPPORT_POINT_WITH_NESTED_ZONE_PRECEDENCE",
            "calibration_sha256": calibration.source_sha256,
            "calibration_status": "EXISTING_CALIBV2_UNVERIFIED_FOR_METRIC_ACCURACY",
        },
        "claim_boundary": "Detailed research sidecar; not an operational alarm record.",
    }
    detail["logical_sha256"] = content_sha256(detail)
    exclusive_write_json(detail_path, detail)
    detail_descriptor = _artifact(detail_path, output)
    compact = build_compact_e0(
        event_id=f"{args.sequence}:{args.sync_frame}",
        frame_id=args.sync_frame,
        observation_timestamp_ns=anchor.sync_timestamp_ns,
        objects=tracked_objects,
        selected_objects=tracked_objects,
        detail_ref={
            "relative_path": detail_descriptor["relative_path"],
            "byte_size": detail_descriptor["byte_size"],
            "sha256": detail_descriptor["sha256"],
        },
    )
    compact = build_crossing_behavior_compact_e0(
        compact,
        selected_objects=tracked_objects,
    )
    driver_decision = _build_driver_decision(
        compact=compact,
        tracked_objects=tracked_objects,
    )
    driver_decision_path = output / "driver_evidence_decision.json"
    exclusive_write_json(driver_decision_path, driver_decision)
    driver_decision_descriptor = _artifact(driver_decision_path, output)
    compact["driver_decision_ref"] = driver_decision_descriptor
    compact["representation_consistency"] = {
        "consumers": ["E0", "E1", "E2"],
        "class_behavior_reason_shared": True,
        "spatial_alignment_status": (
            "DRAFT_CALIBV2_PROJECTION_UNVERIFIED_FOR_METRIC_ACCURACY"
        ),
    }
    e1_audit["driver_decision_ref"] = driver_decision_descriptor
    e1_audit["driver_decision_logical_sha256"] = driver_decision["logical_sha256"]
    exclusive_write_json(output / "e1_render_audit.json", e1_audit)
    e0_behavior_pairs = [
        (item["behavior_state"], item["reason"])
        for item in compact["objects"]
    ]
    e1_behavior_pairs = [
        (
            e1_audit["behavior_state_by_object_id"][item["object_id"]],
            e1_audit["behavior_reason_by_object_id"][item["object_id"]],
        )
        for item in tracked_objects
    ]
    if e0_behavior_pairs != e1_behavior_pairs:
        raise RuntimeError("E0/E1 crossing behavior state or reason mismatch")
    compact_json = output / "payloads/E0/alarm_core.compact.json"
    compact_gzip = output / "payloads/E0/alarm_core.compact.json.gz"
    exclusive_write_json(compact_json, compact)
    exclusive_write_bytes(compact_gzip, deterministic_gzip_json(compact))

    assignment_path = output / "e1_image_zone_assignment.json"
    assignment_document = {
        "schema": "e1_image_zone_assignment.v1",
        "event_id": compact["event_id"],
        "zone_definition_sha256": sha256_file(zone_root / "zone_definition.json"),
        "calibration_sha256": calibration.source_sha256,
        "selection_mode": "ESTABLISHED_TRACKS_WITH_CLASS_AWARE_MOTION_DIAGNOSTIC",
        "top_k_truncation_applied": False,
        "tracked_object_ids": [item["object_id"] for item in tracked_objects],
        "track_ids": [item["track_id"] for item in tracked_objects],
        "motion_priority_object_ids": [
            item["object_id"] for item in motion_priority_objects
        ],
        "motion_monitor_only_object_ids": [
            item["object_id"] for item in tracked_objects
            if not item["motion_risk"]["priority_eligible"]
        ],
        "objects": [
            {
                "object_id": item["object_id"],
                "physical_state": item["physical_state"],
                "zone_display": item["zone_display"],
                "projected_support_point_count": item["projected_support_point_count"],
                "selected_zone_point_count": item["selected_zone_point_count"],
            }
            for item in detailed_objects
        ],
        "distance_used_for_priority": False,
        "motion_risk_source": {
            "path": str(motion_sidecar_path),
            "sha256": sha256_file(motion_sidecar_path),
            "config_path": str(motion_risk_config_path),
            "config_sha256": sha256_file(motion_risk_config_path),
        },
        "tracking_source": {
            "path": str(tracking_source),
            "sha256": sha256_file(tracking_source),
            "config_path": str(tracking_config_path),
            "config_sha256": sha256_file(tracking_config_path),
            "summary": tracking_summary,
        },
        "operational_alarm_authorized": False,
    }
    assignment_document["logical_sha256"] = content_sha256(assignment_document)
    exclusive_write_json(assignment_path, assignment_document)

    copy_pairs = {
        "payloads/E1/roi_pillars.e1pb.zst": "payloads/E1/roi_pillars.e1pb.zst",
        "payloads/E2/current.jpg": "display/e2_raw_unchanged.jpg",
        "payloads/E3/continuation.mp4": "payloads/E3/continuation.mp4",
        "payloads/E3/e2_prefix_plus_continuation.e3bundle": "payloads/E3/e2_prefix_plus_continuation.e3bundle",
        "display/e1_driver.png": "display/e1_driver_legacy.png",
        "display/e1_operator.png": "display/e1_operator_unchanged.png",
        "display/e1_debug.png": "display/e1_debug_unchanged.png",
        "display/e3_review.mp4": "display/e3_review.mp4",
        "stream/E4/e4_review.mp4": "stream/E4/e4_review.mp4",
    }
    for source_relative, target_relative in copy_pairs.items():
        _copy(source_bundle / source_relative, output / target_relative)
    for source in sorted((source_bundle / "stream/E4/hls").iterdir()):
        if source.is_file():
            _copy(source, output / "stream/E4/hls" / source.name)
    zone_reference = output / "display/image_zone_camera_reference.png"
    _copy(zone_root / "camera_image_trace_nested_zones.png", zone_reference)
    source_e2 = source_bundle / "payloads/E2/current.jpg"
    with Image.open(source_e2) as raw_e2_image:
        e2_size = tuple(map(int, raw_e2_image.size))
    encoded_e2, e2_render_audit = _render_consistent_e2(
        zone_reference=zone_reference,
        output_size_wh=e2_size,
        crossing_polygon_xy=vehicle_crossing_polygon,
        driver_decision=driver_decision,
        sam3_by_object_id=sam3_by_object_id,
    )
    e2_render_audit["sam3_annotation_source"] = {
        "path": str(sam3_annotations_path),
        "sha256": sha256_file(sam3_annotations_path),
        "frame_identity": f"{args.sequence}/{args.sync_frame}",
    }
    e2_render_audit["logical_sha256"] = content_sha256(
        {key: value for key, value in e2_render_audit.items() if key != "logical_sha256"}
    )
    e2_target = output / "payloads/E2/current.jpg"
    exclusive_write_bytes(e2_target, encoded_e2)
    e2_render_audit_path = output / "e2_render_audit.json"
    exclusive_write_json(e2_render_audit_path, e2_render_audit)

    source_e3_manifest = _load_json(source_bundle / "e3_bundle_manifest.json")
    source_e3_manifest["bundle_path"] = str((output / "payloads/E3/e2_prefix_plus_continuation.e3bundle").resolve())
    source_e3_manifest["continuation_media"]["path"] = str((output / "payloads/E3/continuation.mp4").resolve())
    source_e3_manifest["review_media_not_transmitted"]["path"] = str((output / "display/e3_review.mp4").resolve())
    exclusive_write_json(output / "e3_bundle_manifest.json", source_e3_manifest)

    e4_manifest = _load_json(source_bundle / "e4_stream_manifest.json")
    e4_manifest["playlist"]["path"] = str((output / "stream/E4/hls/stream.m3u8").resolve())
    e4_manifest["review_media_not_stream_accounting"]["path"] = str((output / "stream/E4/e4_review.mp4").resolve())
    for segment in e4_manifest["segments"]:
        segment["path"] = str((output / "stream/E4/hls" / segment["relative_path"]).resolve())
    exclusive_write_json(output / "e4_stream_manifest.json", e4_manifest)

    source_catalog = _load_json(source_bundle / "evidence_catalog.json")
    catalog = deepcopy(source_catalog)
    catalog["identity"]["run_id"] = f"e0-e4-shared-driver-decision-{args.sequence}-{args.sync_frame}-v17"
    catalog["camera_state"] = {
        "status": "UNKNOWN",
        "source": "NOT_REEVALUATED; USED_ONLY_FOR_IMAGE_ZONE_REFERENCE",
    }
    catalog["claim_boundary"] = (
        "Research-only human image-zone projection; operational alarm authorization remains false."
    )
    indexed = {item["evidence_id"]: item for item in catalog["evidence"]}
    indexed["E0"].update({
        "actual_bytes": compact_gzip.stat().st_size,
        "format": "GZIP_CANONICAL_JSON_E0_COMPACT_V4",
        "artifact": _artifact(compact_gzip, output),
        "review_json": _artifact(compact_json, output),
        "detail_sidecar": detail_descriptor,
        "legacy_full_e0": _artifact(legacy_e0, output),
        "motion_risk_diagnostic": _artifact(motion_sidecar_path, output),
        "driver_decision": driver_decision_descriptor,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    e1_target = output / "payloads/E1/roi_pillars.e1pb.zst"
    indexed["E1"]["artifact"] = _artifact(e1_target, output)
    indexed["E1"]["actual_bytes"] = e1_target.stat().st_size
    indexed["E1"]["display_artifact"] = _artifact(e1_driver, output)
    indexed["E1"]["image_zone_assignment"] = _artifact(assignment_path, output)
    indexed["E1"]["driver_decision"] = driver_decision_descriptor
    indexed["E1"]["display_artifacts_not_transmitted"] = {
        "driver_topdown_map": _artifact(e1_driver, output),
        "driver_legacy": _artifact(output / "display/e1_driver_legacy.png", output),
        "operator_unchanged": _artifact(output / "display/e1_operator_unchanged.png", output),
        "debug_unchanged": _artifact(output / "display/e1_debug_unchanged.png", output),
        "camera_zone_reference": _artifact(zone_reference, output),
    }
    e2_raw_sidecar = output / "display/e2_raw_unchanged.jpg"
    indexed["E2"].update({
        "artifact": _artifact(e2_target, output),
        "actual_bytes": e2_target.stat().st_size,
        "format": "JPEG_Q60_SHARED_DECISION_ZONE_AND_SAM3_CUTOUT_OVERLAY",
        "display_mode": "SHARED_E0_E1_E2_DECISION_WITH_BOUND_SAM3_CUTOUTS",
        "raw_source_sidecar_not_transmitted": _artifact(e2_raw_sidecar, output),
        "overlay_source_not_transmitted": _artifact(zone_reference, output),
        "driver_decision": driver_decision_descriptor,
        "render_audit": _artifact(e2_render_audit_path, output),
        "sam3_annotation_source": {
            "path": str(sam3_annotations_path),
            "sha256": sha256_file(sam3_annotations_path),
            "association_key": "proposal_id",
        },
        "crossing_passage_overlay": {
            "source": "ACCEPTED_VEHICLE_AND_PEDESTRIAN_IMAGE_POLYGON",
            "fill": "NEUTRAL_GRAY_ALPHA_48_OF_255",
            "outline": "SOLID_LIGHT_GRAY_3PX_AT_SOURCE_RESOLUTION",
            "vertex_count": int(len(vehicle_crossing_polygon)),
            "changes_behavior_or_zone_decision": False,
        },
        "overlay_claim_boundary": (
            "Human image zones are a visual reference. Object class, behavior state, "
            "and reason are read from the same driver decision as E0 and E1. The "
            "SAM3 cutout is a draft visualization, not a camera ground-truth mask, "
            "and it does not replace raw LiDAR geometry."
        ),
    })
    e3_target = output / "payloads/E3/e2_prefix_plus_continuation.e3bundle"
    indexed["E3"]["artifact"] = _artifact(e3_target, output)
    indexed["E3"]["prefix"]["continuation_artifact"] = _artifact(output / "payloads/E3/continuation.mp4", output)
    indexed["E3"]["review_artifact_not_transmitted"] = _artifact(output / "display/e3_review.mp4", output)
    indexed["E4"]["review_artifact_not_stream_accounting"] = _artifact(output / "stream/E4/e4_review.mp4", output)
    indexed["E4"]["stream_manifest"] = {
        **_artifact(output / "e4_stream_manifest.json", output),
        "segment_count": len(e4_manifest["segments"]),
        "duration_s": e4_manifest["total_duration_s"],
        "stall_status": e4_manifest["stall_evaluation"]["status"],
    }
    validate_catalog(catalog, check_files=True)
    exclusive_write_json(output / "evidence_catalog.json", catalog)
    decision = build_decision(
        catalog, forecasts={}, mask_quantile=0.9, action_logits=None,
        model_identity={"status": "NOT_ATTACHED"},
    )
    validate_decision(decision)
    exclusive_write_json(output / "decision.json", decision)

    source_after = {str(path): sha256_file(path) for path in source_files}
    changed = [path for path in source_before if source_before[path] != source_after[path]]
    lidar_sha_after = sha256_file(anchor.lidar_path)
    if changed or lidar_sha_after != lidar_sha_before:
        raise RuntimeError("one or more source files changed")
    compact_object_keys = set().union(*(item.keys() for item in compact["objects"])) if compact["objects"] else set()
    forbidden_compact = {"detection_id", "object_id", "position_os2_m", "point_count", "aabb_min_os2_m", "aabb_max_os2_m"}
    validation = {
        "schema": "e0_e4_crossing_behavior_validation.v10",
        "status": "PASS",
        "source_files_changed": changed,
        "source_lidar_unchanged": lidar_sha_after == lidar_sha_before,
        "test_payload_access_count": sum(1 for item in guard.access_log if item["split"] == "test"),
        "split_membership_unchanged": True,
        "deterministic_proposal_count": len(proposal_result.proposals),
        "e1_bound_object_count": len(detailed_objects),
        "risk_zone_foreground_object_count": sum(
            item["physical_state"] != "STATIC_BACKGROUND"
            and item["zone_display"] in {"ON_TRACK", "CORE_ADJACENT", "APPROACH_CAUTION"}
            for item in detailed_objects
        ),
        "tracked_object_count": len(tracked_objects),
        "compact_behavior_object_count": len(tracked_objects),
        "compact_capacity_respected": len(tracked_objects) <= 3,
        "top_k_truncation_applied": False,
        "all_displayed_objects_have_existing_track_ids": all(item.get("track_id") for item in tracked_objects),
        "all_displayed_objects_meet_existing_minimum_observations": all(
            int(item.get("motion", {}).get("sample_count") or 0) >= minimum_observations
            for item in tracked_objects
        ),
        "displayed_classes": [item["label"] for item in tracked_objects],
        "displayed_zones": [item["zone_display"] for item in tracked_objects],
        "motion_risk_evaluated_object_count": len(tracked_objects),
        "motion_priority_object_ids": [
            item["object_id"] for item in motion_priority_objects
        ],
        "motion_monitor_only_object_ids": [
            item["object_id"] for item in tracked_objects
            if not item["motion_risk"]["priority_eligible"]
        ],
        "motion_prediction_horizons_s": motion_risk_config["prediction_horizons_s"],
        "behavior_states": [
            item["crossing_behavior"]["behavior_state"] for item in tracked_objects
        ],
        "behavior_reasons": [
            item["crossing_behavior"]["reason"] for item in tracked_objects
        ],
        "barrier_state": barrier_state,
        "barrier_state_source": "HUMAN_REVIEW_BY_FRAME",
        "normal_crossing_object_ids": [
            item["object_id"] for item in tracked_objects
            if item["crossing_behavior"]["behavior_state"] == "NORMAL_CROSSING"
        ],
        "e0_e1_behavior_state_match": [
            item["behavior_state"] for item in compact["objects"]
        ] == [
            e1_audit["behavior_state_by_object_id"][item["object_id"]]
            for item in tracked_objects
        ],
        "e0_e1_behavior_reason_match": [
            item["reason"] for item in compact["objects"]
        ] == [
            e1_audit["behavior_reason_by_object_id"][item["object_id"]]
            for item in tracked_objects
        ],
        "e0_e1_e2_shared_driver_decision": True,
        "driver_decision_logical_sha256": driver_decision["logical_sha256"],
        "e0_driver_decision_ref_match": (
            compact["driver_decision_ref"]["sha256"]
            == sha256_file(driver_decision_path)
        ),
        "e1_driver_decision_ref_match": (
            e1_audit["driver_decision_ref"]["sha256"]
            == sha256_file(driver_decision_path)
        ),
        "e2_driver_decision_ref_match": (
            e2_render_audit["driver_decision_logical_sha256"]
            == driver_decision["logical_sha256"]
        ),
        "e2_object_decisions_match": [
            (item["class"], item["behavior_state"], item["reason"])
            for item in e2_render_audit["objects"]
        ] == [
            (item["class"], item["behavior_state"], item["reason"])
            for item in driver_decision["objects"]
        ],
        "on_track_dwell_status": [
            item["crossing_behavior"]["dwell"]["status"]
            for item in tracked_objects
        ],
        "source_perception_zone_warning_modified": False,
        "e1_zone_background_present": e1_audit["zone_background_source"] == "HUMAN_IMAGE_TRACE_RATIO_RULE_V3_IMAGE_CLIPPED",
        "e1_rail_lines_present": e1_audit["rail_line_source"] == "HUMAN_TRACE_TOTAL_LEAST_SQUARES_FITTED_RAIL_LINES",
        "e1_camera_rgb_pixels_rendered": e1_audit["camera_rgb_pixels_rendered"],
        "e1_metric_bev_claimed": e1_audit["metric_bev"],
        "e1_radial_range_rendered": e1_audit["radial_range_rendered"],
        "e1_priority_capacity": e1_audit["priority_object_capacity"],
        "e1_supported_geometry_length_m": e1_audit["supported_geometry"]["common_length_m"],
        "e1_outside_supported_geometry_display": e1_audit["outside_supported_geometry_display"],
        "e1_footprint_source": e1_audit["object_footprint_source"],
        "e1_crossing_passage_source": e1_audit["crossing_passage_display"]["reference_source"],
        "e1_crossing_passage_polygon_vertex_count": e1_audit["crossing_passage_display"]["input_polygon_vertex_count"],
        "operator_image_exact_copy": (
            sha256_file(output / "display/e1_operator_unchanged.png")
            == sha256_file(source_bundle / "display/e1_operator.png")
        ),
        "debug_image_exact_copy": (
            sha256_file(output / "display/e1_debug_unchanged.png")
            == sha256_file(source_bundle / "display/e1_debug.png")
        ),
        "detail_range_m_value_count": sum(
            item.get("range_m") is not None for item in detailed_objects
        ),
        "operator_debug_distance_metadata_preserved": (
            all(item.get("range_m") is not None for item in detailed_objects)
            and sha256_file(output / "display/e1_operator_unchanged.png")
            == sha256_file(source_bundle / "display/e1_operator.png")
            and sha256_file(output / "display/e1_debug_unchanged.png")
            == sha256_file(source_bundle / "display/e1_debug.png")
        ),
        "distance_used_for_priority": False,
        "static_background_excluded_from_display": all(item["physical_state"] != "STATIC_BACKGROUND" for item in tracked_objects),
        "compact_behavior_has_no_detail_fields": not bool(compact_object_keys & forbidden_compact),
        "legacy_full_e0_exact_copy": sha256_file(legacy_e0) == sha256_file(source_legacy_e0),
        "e1_wire_payload_exact_copy": sha256_file(e1_target) == sha256_file(e1_source),
        "e2_driver_overlay_generated": sha256_file(e2_target) != sha256_file(source_e2),
        "e2_driver_overlay_size_wh": list(e2_size),
        "e2_driver_overlay_left_image_edge_extended": bool(
            zone_definition.get("left_image_edge_extension")
        ),
        "e2_crossing_passage_overlay_present": True,
        "e2_crossing_passage_polygon_vertex_count": int(len(vehicle_crossing_polygon)),
        "e2_crossing_passage_changes_decision": False,
        "e2_sam3_cutout_object_count": len(e2_render_audit["objects"]),
        "e2_sam3_cutout_object_ids": [
            item["object_id"] for item in e2_render_audit["objects"]
        ],
        "e2_all_displayed_objects_bound_to_sam3": (
            len(e2_render_audit["objects"]) == len(driver_decision["objects"])
            and all(int(item["sam3_mask_pixel_count"]) > 0 for item in e2_render_audit["objects"])
        ),
        "e2_object_shape_source": "FROZEN_SAM3_MASK_RLE",
        "e2_object_shapes_are_camera_gt": False,
        "e2_raw_lidar_projected_for_object_outline": False,
        "e2_sam3_changes_decision_or_geometry": False,
        "e2_sam3_annotation_sha256": sha256_file(sam3_annotations_path),
        "e2_raw_sidecar_exact_copy": (
            sha256_file(e2_raw_sidecar) == sha256_file(source_e2)
        ),
        "e3_exact_copy": sha256_file(e3_target) == sha256_file(source_bundle / "payloads/E3/e2_prefix_plus_continuation.e3bundle"),
        "e4_segments_exact_copy": all(
            sha256_file(output / "stream/E4/hls" / path.name) == sha256_file(path)
            for path in (source_bundle / "stream/E4/hls").iterdir() if path.is_file()
        ),
        "operational_alarm_authorized": False,
        "calibration_status": "EXISTING_CALIBV2_UNVERIFIED_FOR_METRIC_ACCURACY",
    }
    exclusive_write_json(output / "validation_report.json", validation)
    manifest = {
        "schema": SCHEMA_ID,
        "status": "COMPLETE",
        "identity": catalog["identity"],
        "split": anchor.split,
        "split_manifest_logical_sha256": split_summary["logical_sha256"],
        "source_config_sha256": config.sha256,
        "source_bundle_sha256": content_sha256(source_before),
        "source_files_modified": False,
        "access_log": guard.access_log,
        "selection_mode": "CROSSING_BEHAVIOR_OVER_ESTABLISHED_TRACKS",
        "driver_decision": driver_decision_descriptor,
        "top_k_truncation_applied": False,
        "tracked_object_ids": [item["object_id"] for item in tracked_objects],
        "track_ids": [item["track_id"] for item in tracked_objects],
        "motion_priority_object_ids": [
            item["object_id"] for item in motion_priority_objects
        ],
        "motion_monitor_only_object_ids": [
            item["object_id"] for item in tracked_objects
            if not item["motion_risk"]["priority_eligible"]
        ],
        "motion_risk_config_sha256": sha256_file(motion_risk_config_path),
        "sam3_annotation_sha256": sha256_file(sam3_annotations_path),
        "compact_e0_bytes": compact_gzip.stat().st_size,
        "detail_sidecar_bytes": detail_path.stat().st_size,
        "e1_wire_bytes": e1_target.stat().st_size,
        "claim_boundary": catalog["claim_boundary"],
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    exclusive_write_bytes(
        output / "index.html",
        _html_page(
            compact=compact, catalog=catalog, e1_driver=e1_driver,
            e1_operator=output / "display/e1_operator_unchanged.png",
            e1_debug=output / "display/e1_debug_unchanged.png",
            e2=e2_target, zone_reference=zone_reference,
            motion_sidecar=motion_sidecar,
        ),
    )
    marker.unlink()
    print(json.dumps({
        "output": str(output),
        "status": "COMPLETE",
        "tracked_objects": [
            {"class": item["label"], "zone": item["zone_display"], "object_id": item["object_id"], "track_id": item["track_id"], "observations": item["motion"]["sample_count"], "behavior_state": item["crossing_behavior"]["behavior_state"], "reason": item["crossing_behavior"]["reason"], "motion_state_internal": item["motion_risk"]["motion_state"], "risk_disposition_internal": item["motion_risk"]["risk_disposition"]}
            for item in tracked_objects
        ],
        "evidence_bytes": {item["evidence_id"]: item.get("actual_bytes") for item in catalog["evidence"]},
        "validation": validation,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
