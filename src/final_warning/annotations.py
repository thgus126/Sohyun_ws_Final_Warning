"""AI-draft annotation and raw-support cache generation."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from .availability import camera_health_features, heuristic_camera_availability, heuristic_lidar_availability, lidar_health_features
from .calibration import FrontLCalibration, project_os2_to_rectified, rectify_rgb
from .contracts import ObjectClass
from .data import DatasetAccessGuard, SyncRecord
from .io_utils import content_sha256, exclusive_write_bytes, exclusive_write_json, sha256_file
from .lidar import Proposal, class_agnostic_proposals, proposal_geometry_features, raw_geometry_digest, voxelize_local_support
from .teachers import FrozenSam3, FrozenSiglip, SamDetection, encode_binary_mask_rle, masked_crop


CLASS_INDEX = {"PERSON": 0, "CAR": 1, "UNKNOWN_OBSTACLE": 2}


def associate_detections_to_proposals(
    detections: list[SamDetection],
    proposals: tuple[Proposal, ...],
    points: np.ndarray,
    calibration: FrontLCalibration,
    *,
    min_points: int,
    min_score: float,
) -> list[tuple[int, int, float, int]]:
    if not detections or not proposals:
        return []
    uv, _, in_image = project_os2_to_rectified(points[:, :3], calibration)
    score = np.zeros((len(detections), len(proposals)), dtype=np.float64)
    counts = np.zeros_like(score, dtype=np.int32)
    for j, proposal in enumerate(proposals):
        indices = proposal.raw_indices
        visible = indices[in_image[indices]]
        if not len(visible):
            continue
        pixels = np.rint(uv[visible]).astype(np.int64)
        width_height_valid = (
            (pixels[:, 0] >= 0) & (pixels[:, 0] < detections[0].mask.shape[1])
            & (pixels[:, 1] >= 0) & (pixels[:, 1] < detections[0].mask.shape[0])
        )
        pixels = pixels[width_height_valid]
        for i, detection in enumerate(detections):
            if not len(pixels):
                continue
            inside = detection.mask[pixels[:, 1], pixels[:, 0]]
            count = int(inside.sum())
            counts[i, j] = count
            support_ratio = count / max(1, len(pixels))
            mask_ratio = count / max(1.0, float(detection.mask.sum()) ** 0.5)
            center = np.asarray(proposal.center_os2_m)
            range_weight = np.clip(1.0 - np.linalg.norm(center[:2]) / 80.0, 0.2, 1.0)
            score[i, j] = (0.65 * support_ratio + 0.25 * min(mask_ratio, 1.0) + 0.10 * proposal.quality) * range_weight
    rows, cols = linear_sum_assignment(-score)
    result: list[tuple[int, int, float, int]] = []
    for row, col in zip(rows, cols, strict=True):
        if counts[row, col] >= min_points and score[row, col] >= min_score:
            result.append((int(row), int(col), float(score[row, col]), int(counts[row, col])))
    return result


def _fused_class(detection: SamDetection, siglip_scores: dict[str, float]) -> tuple[str, float]:
    combined = {name: 0.65 * float(value) + 0.35 * float(name == detection.category_hint) for name, value in siglip_scores.items()}
    category = max(combined, key=combined.get)
    confidence = combined[category]
    if confidence < 0.45:
        return "UNKNOWN_OBSTACLE", confidence
    return category, confidence


def annotate_record(
    row: SyncRecord,
    guard: DatasetAccessGuard,
    calibration: FrontLCalibration,
    sam3: FrozenSam3,
    siglip: FrozenSiglip,
    prompts: dict[str, list[str]],
    cache_dir: Path,
    geometry_config: dict[str, Any],
    annotation_config: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    image = guard.open_rgb(row.camera_path)
    points = guard.load_lidar(row.lidar_path)
    rectified_array = rectify_rgb(np.asarray(image, dtype=np.uint8), calibration)
    rectified = Image.fromarray(rectified_array, mode="RGB")
    camera_health = camera_health_features(rectified_array)
    lidar_health = lidar_health_features(points)
    camera_available = heuristic_camera_availability(camera_health)
    lidar_available = heuristic_lidar_availability(lidar_health)
    detections = sam3.predict(rectified, prompts)
    crops = [masked_crop(rectified, item.mask, item.box_xyxy) for item in detections]
    embeddings, semantic_scores = siglip.encode_crops(crops)
    proposal_result = class_agnostic_proposals(
        points,
        frame_key=f"{row.sequence}/{row.sync_frame}",
        x_range=tuple(geometry_config["x_range_m"]),
        y_range=tuple(geometry_config["y_range_m"]),
        z_range=tuple(geometry_config["z_range_m"]),
        min_points=int(geometry_config["min_proposal_points"]),
        ground_clearance_m=float(geometry_config["ground_clearance_m"]),
    )
    matches = associate_detections_to_proposals(
        detections,
        proposal_result.proposals,
        points,
        calibration,
        min_points=int(annotation_config["min_association_points"]),
        min_score=float(annotation_config["min_association_score"]),
    )
    by_detection = {detection: (proposal, quality, count) for detection, proposal, quality, count in matches}
    used_proposals = {proposal for _, proposal, _, _ in matches}
    objects: list[dict[str, Any]] = []
    cache_rows: list[dict[str, Any]] = []
    for index, detection in enumerate(detections):
        proposal_match = by_detection.get(index)
        category, semantic_confidence = _fused_class(detection, semantic_scores[index])
        proposal = proposal_result.proposals[proposal_match[0]] if proposal_match is not None else None
        association_quality = proposal_match[1] if proposal_match is not None else 0.0
        association_points = proposal_match[2] if proposal_match is not None else 0
        object_id = f"ai-draft:{row.sequence}:{row.sync_frame}:{index:04d}:{content_sha256([detection.category_hint, detection.box_xyxy])[:12]}"
        confidence = float(detection.score * semantic_confidence * (association_quality if proposal is not None else 0.25))
        annotation = {
            "object_id": object_id,
            "class": category,
            "sam3_mask_rle": encode_binary_mask_rle(detection.mask),
            "bbox_xyxy": list(detection.box_xyxy),
            "center_os2_m": list(proposal.center_os2_m) if proposal else None,
            "range_m": proposal.range_m if proposal else None,
            "extent_os2_m": list(proposal.extent_os2_m) if proposal else None,
            "proposal_id": proposal.proposal_id if proposal else None,
            "inside_core_risk_zone": None,
            "zone_evaluation_status": "BLOCKED_PENDING_GEOMETRY_APPROVAL",
            "label_source": "AI_SAM3_SIGLIP_LIDAR_DRAFT",
            "sam3_prompt": detection.source_prompt,
            "sam3_score": detection.score,
            "siglip_scores": semantic_scores[index],
            "association_quality": association_quality,
            "association_point_count": association_points,
            "confidence": confidence,
            # Geometric association decides eligibility. Confidence remains a
            # loss weight and must not silently erase a traceable matched pair.
            "training_eligible": proposal is not None,
            "reviewer_decision": "UNREVIEWED",
        }
        objects.append(annotation)
        if proposal is not None and annotation["training_eligible"]:
            cache_name = f"{object_id.replace(':', '_')}.npz"
            cache_path = cache_dir / cache_name
            if cache_path.exists():
                raise FileExistsError(cache_path)
            cache_dir.mkdir(parents=True, exist_ok=True)
            temporary = cache_path.with_name(cache_path.name + ".incomplete.npz")
            if temporary.exists():
                raise FileExistsError(temporary)
            np.savez_compressed(
                temporary,
                lidar_pillars=voxelize_local_support(points, proposal),
                geometry=proposal_geometry_features(proposal),
                camera_embedding=embeddings[index],
                camera_health=camera_health,
                lidar_health=lidar_health,
                class_index=np.asarray(CLASS_INDEX[category], dtype=np.int64),
                alarm_target=np.asarray(-1, dtype=np.int64),
                availability_target=np.asarray([camera_available, lidar_available], dtype=np.float32),
                geometry_target=np.asarray([*proposal.center_os2_m, *proposal.extent_os2_m], dtype=np.float32),
                sample_weight=np.asarray(
                    max(confidence, float(annotation_config["minimum_loss_weight"])),
                    dtype=np.float32,
                ),
            )
            os.replace(temporary, cache_path)
            cache_rows.append({
                "object_id": object_id,
                "cache_path": str(cache_path),
                "cache_sha256": sha256_file(cache_path),
                "sequence": row.sequence,
                "sync_frame": row.sync_frame,
                "split": row.split,
                "class": category,
                "proposal_id": proposal.proposal_id,
                "record_sha256": row.record_sha256,
            })

    for proposal_index, proposal in enumerate(proposal_result.proposals):
        if proposal_index in used_proposals:
            continue
        objects.append({
            "object_id": f"physical-unmatched:{proposal.proposal_id}",
            "class": ObjectClass.UNKNOWN_OBSTACLE.value,
            "sam3_mask_rle": None,
            "bbox_xyxy": None,
            "center_os2_m": list(proposal.center_os2_m),
            "range_m": proposal.range_m,
            "extent_os2_m": list(proposal.extent_os2_m),
            "proposal_id": proposal.proposal_id,
            "inside_core_risk_zone": None,
            "zone_evaluation_status": "BLOCKED_PENDING_GEOMETRY_APPROVAL",
            "label_source": "UNMATCHED_CLASS_AGNOSTIC_LIDAR_PROPOSAL",
            "confidence": proposal.quality,
            "training_eligible": False,
            "reviewer_decision": "UNREVIEWED",
            "unknown_reason": "NO_CAMERA_ASSOCIATION",
        })
    frame = {
        "schema_version": 1,
        "artifact_type": "ai_draft_frame_annotation",
        "sequence": row.sequence,
        "sync_frame": row.sync_frame,
        "camera_path": row.camera_path,
        "lidar_path": row.lidar_path,
        "split": row.split,
        "review_status": "AI_DRAFT_UNREVIEWED",
        "objects": objects,
        "alarm_label": None,
        "alarm_label_status": "BLOCKED_PENDING_GEOMETRY_APPROVAL",
        "camera_availability_heuristic": camera_available,
        "lidar_availability_heuristic": lidar_available,
        "proposal_counts": {
            "raw_class_agnostic": len(proposal_result.proposals),
            "matched_camera_lidar": len(matches),
            "unmatched_preserved": len(proposal_result.proposals) - len(used_proposals),
        },
        "raw_geometry_digest": raw_geometry_digest(points, proposal_result.proposals),
        "source_record_sha256": row.record_sha256,
    }
    frame["annotation_sha256"] = content_sha256(frame)
    return frame, cache_rows
