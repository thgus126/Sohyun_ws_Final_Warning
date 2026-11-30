"""Independent fixed-reference branch for near-ground LiDAR change proposals.

The branch uses only organized raw OS2 XYZI, a train-only per-beam range
baseline, and deterministic geometry. Camera, SAM3, VLM and semantic values are
intentionally absent from its API.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import ndimage

from .io_utils import sha256_file
from .lidar import Proposal, fit_ground_plane


@dataclass(frozen=True)
class LowProfileBaseline:
    median_range_m: np.ndarray
    range_mad_m: np.ndarray
    valid_count: np.ndarray
    training_frame_count: int
    training_sequences: tuple[str, ...]
    source_sha256: str
    manifest_sha256: str

    def validate_for(self, points_xyzi: np.ndarray) -> None:
        count = int(np.asarray(points_xyzi).shape[0])
        for name, value in (
            ("median_range_m", self.median_range_m),
            ("range_mad_m", self.range_mad_m),
            ("valid_count", self.valid_count),
        ):
            if value.ndim != 1 or value.shape[0] != count:
                raise ValueError(f"low-profile baseline {name} does not match OS2 point count")


@dataclass(frozen=True)
class LowProfileAuditRecord:
    component_id: int
    status: str
    reason: str
    raw_indices: np.ndarray
    point_count: int
    center_os2_m: tuple[float, float, float]
    extent_os2_m: tuple[float, float, float]
    median_range_delta_m: float

    def to_dict(self, include_indices: bool = True) -> dict[str, object]:
        result = asdict(self)
        result["raw_indices"] = self.raw_indices.tolist() if include_indices else None
        return result


@dataclass(frozen=True)
class LowProfileResult:
    proposals: tuple[Proposal, ...]
    audit_records: tuple[LowProfileAuditRecord, ...]
    roi_point_count: int
    stable_baseline_point_count: int
    closer_change_point_count: int
    near_ground_change_point_count: int
    excluded_general_point_count: int
    ground_plane: tuple[float, float, float]
    background_authority: str = "train_only_fixed_sensor_per_beam_range"
    geometry_authority: str = "raw_os2_xyz"


def load_low_profile_baseline(path: str | Path) -> LowProfileBaseline:
    manifest_path = Path(path).resolve(strict=True)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("artifact_type") != "train_only_os2_per_beam_range_background":
        raise ValueError("invalid low-profile baseline artifact")
    if payload.get("status") != "PASS_TRAIN_ONLY_LOW_PROFILE_BACKGROUND":
        raise ValueError("low-profile baseline is not complete")
    array_path = (manifest_path.parent / str(payload["array_file"])).resolve(strict=True)
    expected = str(payload["array_sha256"])
    actual = sha256_file(array_path)
    if actual != expected:
        raise ValueError("low-profile baseline array SHA-256 mismatch")
    with np.load(array_path, allow_pickle=False) as arrays:
        median = np.asarray(arrays["median_range_m"], dtype=np.float32)
        mad = np.asarray(arrays["range_mad_m"], dtype=np.float32)
        valid_count = np.asarray(arrays["valid_count"], dtype=np.uint16)
    return LowProfileBaseline(
        median_range_m=median,
        range_mad_m=mad,
        valid_count=valid_count,
        training_frame_count=int(payload["training_frame_count"]),
        training_sequences=tuple(str(value) for value in payload["training_sequences"]),
        source_sha256=actual,
        manifest_sha256=sha256_file(manifest_path),
    )


def _empty_result(
    roi_count: int,
    stable_count: int,
    closer_count: int,
    near_ground_count: int,
    excluded_count: int,
    coeff: np.ndarray,
) -> LowProfileResult:
    return LowProfileResult(
        (), (), roi_count, stable_count, closer_count, near_ground_count,
        excluded_count, tuple(float(value) for value in coeff),
    )


def low_profile_proposals(
    points_xyzi: np.ndarray,
    *,
    frame_key: str,
    baseline: LowProfileBaseline,
    excluded_raw_indices: Iterable[int] = (),
    x_range: tuple[float, float] = (0.5, 50.0),
    y_range: tuple[float, float] = (-12.0, 12.0),
    z_range: tuple[float, float] = (-3.0, 4.0),
    minimum_baseline_valid_fraction: float = 0.70,
    maximum_baseline_mad_m: float = 0.10,
    minimum_closer_range_delta_m: float = 0.15,
    robust_mad_multiplier: float = 6.0,
    minimum_height_above_ground_m: float = -0.08,
    maximum_height_above_ground_m: float = 0.24,
    cluster_voxel_size_m: float = 0.35,
    minimum_points: int = 3,
    maximum_extent_xy_m: float = 2.50,
    maximum_extent_z_m: float = 0.60,
) -> LowProfileResult:
    """Create low-profile change proposals without camera or semantic inputs."""
    points = np.asarray(points_xyzi)
    if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("OS2 payload must be float32 [N,4]")
    if baseline.training_frame_count <= 0:
        raise ValueError("low-profile baseline has no training frames")
    if not 0.0 < minimum_baseline_valid_fraction <= 1.0:
        raise ValueError("minimum_baseline_valid_fraction must be in (0,1]")
    if minimum_points <= 0 or cluster_voxel_size_m <= 0.0:
        raise ValueError("minimum_points and cluster_voxel_size_m must be positive")
    if minimum_height_above_ground_m > maximum_height_above_ground_m:
        raise ValueError("invalid low-profile height interval")
    baseline.validate_for(points)

    xyz = points[:, :3].astype(np.float64)
    valid = np.isfinite(points).all(axis=1) & (np.linalg.norm(np.nan_to_num(xyz), axis=1) > 1e-6)
    roi = (
        valid
        & (xyz[:, 0] >= x_range[0]) & (xyz[:, 0] <= x_range[1])
        & (xyz[:, 1] >= y_range[0]) & (xyz[:, 1] <= y_range[1])
        & (xyz[:, 2] >= z_range[0]) & (xyz[:, 2] <= z_range[1])
    )
    roi_indices = np.flatnonzero(roi)
    coeff, ground_z = fit_ground_plane(xyz[roi_indices])
    ground_height = xyz[roi_indices, 2] - ground_z

    minimum_observations = int(np.ceil(baseline.training_frame_count * minimum_baseline_valid_fraction))
    current_range = np.linalg.norm(xyz, axis=1)
    stable = (
        (baseline.valid_count.astype(np.int64) >= minimum_observations)
        & np.isfinite(baseline.median_range_m)
        & np.isfinite(baseline.range_mad_m)
        & (baseline.range_mad_m <= maximum_baseline_mad_m)
    )
    range_delta = baseline.median_range_m.astype(np.float64) - current_range
    required_delta = np.maximum(
        minimum_closer_range_delta_m,
        robust_mad_multiplier * 1.4826 * baseline.range_mad_m.astype(np.float64),
    )
    closer = stable & valid & (range_delta >= required_delta)
    near_ground_local = (
        (ground_height >= minimum_height_above_ground_m)
        & (ground_height <= maximum_height_above_ground_m)
    )
    near_ground = np.zeros(points.shape[0], dtype=bool)
    near_ground[roi_indices] = near_ground_local

    excluded = np.zeros(points.shape[0], dtype=bool)
    excluded_values = np.asarray(list(excluded_raw_indices), dtype=np.int64)
    if excluded_values.size:
        if excluded_values.min() < 0 or excluded_values.max() >= points.shape[0]:
            raise ValueError("excluded raw index is outside OS2 payload")
        excluded[excluded_values] = True
    candidate_mask = roi & closer & near_ground & ~excluded
    candidate_indices = np.flatnonzero(candidate_mask)
    if candidate_indices.size == 0:
        return _empty_result(
            int(roi.sum()), int((roi & stable).sum()), int((roi & closer).sum()),
            int((roi & closer & near_ground).sum()), int((roi & closer & near_ground & excluded).sum()), coeff,
        )

    candidate_xyz = xyz[candidate_indices]
    origin = np.asarray([x_range[0], y_range[0], z_range[0]], dtype=np.float64)
    shape = np.ceil((np.asarray([x_range[1], y_range[1], z_range[1]]) - origin) / cluster_voxel_size_m).astype(np.int32) + 1
    coords = np.floor((candidate_xyz - origin) / cluster_voxel_size_m).astype(np.int32)
    inside = np.all((coords >= 0) & (coords < shape), axis=1)
    coords = coords[inside]
    candidate_indices = candidate_indices[inside]
    occupied = np.zeros(tuple(int(value) for value in shape), dtype=np.bool_)
    occupied[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    labels, _ = ndimage.label(occupied, structure=np.ones((3, 3, 3), dtype=np.uint8))
    point_labels = labels[coords[:, 0], coords[:, 1], coords[:, 2]]

    proposals: list[Proposal] = []
    audit: list[LowProfileAuditRecord] = []
    for component_id in sorted(int(value) for value in np.unique(point_labels) if value != 0):
        raw_indices = np.sort(candidate_indices[point_labels == component_id]).astype(np.int64)
        support = xyz[raw_indices]
        minimum = support.min(axis=0)
        maximum = support.max(axis=0)
        extent = maximum - minimum
        center = np.median(support, axis=0)
        status = "LOW_PROFILE_CHANGE_CANDIDATE"
        reason = "PASS_DETERMINISTIC_PHYSICAL_GATES"
        if raw_indices.size < minimum_points:
            status, reason = "SUPPRESSED", "LOW_SUPPORT"
        elif max(float(extent[0]), float(extent[1])) > maximum_extent_xy_m:
            status, reason = "SUPPRESSED", "EXCESSIVE_XY_EXTENT"
        elif float(extent[2]) > maximum_extent_z_m:
            status, reason = "SUPPRESSED", "EXCESSIVE_Z_EXTENT"
        audit.append(LowProfileAuditRecord(
            component_id=component_id,
            status=status,
            reason=reason,
            raw_indices=raw_indices,
            point_count=int(raw_indices.size),
            center_os2_m=tuple(float(value) for value in center),
            extent_os2_m=tuple(float(value) for value in extent),
            median_range_delta_m=float(np.median(range_delta[raw_indices])),
        ))
        if status != "LOW_PROFILE_CHANGE_CANDIDATE":
            continue
        digest = hashlib.sha256()
        digest.update(frame_key.encode("utf-8"))
        digest.update(b"low_profile_range_change_v1")
        digest.update(raw_indices.astype("<i8", copy=False).tobytes())
        compact = np.clip(raw_indices.size / 20.0, 0.0, 1.0)
        change_strength = np.clip(float(np.median(range_delta[raw_indices])) / 1.0, 0.0, 1.0)
        quality = float(np.clip(0.25 + 0.45 * compact + 0.30 * change_strength, 0.0, 1.0))
        proposals.append(Proposal(
            proposal_id=f"os2-low-{digest.hexdigest()[:20]}",
            raw_indices=raw_indices,
            center_os2_m=tuple(float(value) for value in center),
            range_m=float(np.linalg.norm(center[:2])),
            extent_os2_m=tuple(float(value) for value in extent),
            aabb_min_os2_m=tuple(float(value) for value in minimum),
            aabb_max_os2_m=tuple(float(value) for value in maximum),
            point_count=int(raw_indices.size),
            quality=quality,
        ))
    proposals.sort(key=lambda proposal: (proposal.range_m, proposal.proposal_id))
    audit.sort(key=lambda record: record.component_id)
    return LowProfileResult(
        proposals=tuple(proposals),
        audit_records=tuple(audit),
        roi_point_count=int(roi.sum()),
        stable_baseline_point_count=int((roi & stable).sum()),
        closer_change_point_count=int((roi & closer).sum()),
        near_ground_change_point_count=int((roi & closer & near_ground).sum()),
        excluded_general_point_count=int((roi & closer & near_ground & excluded).sum()),
        ground_plane=tuple(float(value) for value in coeff),
    )
