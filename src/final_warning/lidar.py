"""Raw-XYZ-authoritative OS2 preprocessing and class-agnostic proposals."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from typing import Iterable

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    raw_indices: np.ndarray
    center_os2_m: tuple[float, float, float]
    range_m: float
    extent_os2_m: tuple[float, float, float]
    aabb_min_os2_m: tuple[float, float, float]
    aabb_max_os2_m: tuple[float, float, float]
    point_count: int
    quality: float
    geometry_authority: str = "raw_os2_xyz"

    def to_dict(self, include_indices: bool = True) -> dict[str, object]:
        result = asdict(self)
        result["raw_indices"] = self.raw_indices.tolist() if include_indices else None
        return result


@dataclass(frozen=True)
class ProposalResult:
    proposals: tuple[Proposal, ...]
    valid_point_count: int
    roi_point_count: int
    non_ground_point_count: int
    ground_plane: tuple[float, float, float]
    ground_method: str = "deterministic_low_cell_irls_plane"


def _valid_roi(points: np.ndarray, x_range: tuple[float, float], y_range: tuple[float, float], z_range: tuple[float, float]) -> np.ndarray:
    xyz = points[:, :3]
    return (
        np.isfinite(points).all(axis=1)
        & (np.linalg.norm(np.nan_to_num(xyz), axis=1) > 1e-6)
        & (xyz[:, 0] >= x_range[0]) & (xyz[:, 0] <= x_range[1])
        & (xyz[:, 1] >= y_range[0]) & (xyz[:, 1] <= y_range[1])
        & (xyz[:, 2] >= z_range[0]) & (xyz[:, 2] <= z_range[1])
    )


def fit_ground_plane(points_xyz: np.ndarray, cell_size_m: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Fit z=ax+by+c to low points per XY cell with deterministic IRLS."""
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.shape[0] < 16:
        return np.asarray([0.0, 0.0, float(np.median(points[:, 2])) if points.size else 0.0]), np.zeros(points.shape[0], dtype=bool)
    keys = np.floor(points[:, :2] / cell_size_m).astype(np.int32)
    order = np.lexsort((points[:, 2], keys[:, 1], keys[:, 0]))
    sorted_keys = keys[order]
    starts = np.concatenate([[0], np.flatnonzero(np.any(np.diff(sorted_keys, axis=0), axis=1)) + 1])
    low_indices = order[starts]
    low = points[low_indices]
    design = np.column_stack([low[:, 0], low[:, 1], np.ones(low.shape[0])])
    keep = np.ones(low.shape[0], dtype=bool)
    coeff = np.asarray([0.0, 0.0, np.median(low[:, 2])])
    for _ in range(6):
        if keep.sum() < 3:
            break
        coeff, *_ = np.linalg.lstsq(design[keep], low[keep, 2], rcond=None)
        residual = low[:, 2] - design @ coeff
        median = np.median(residual[keep])
        mad = np.median(np.abs(residual[keep] - median)) + 1e-6
        keep = np.abs(residual - median) <= max(0.12, 2.5 * 1.4826 * mad)
    predicted = np.column_stack([points[:, 0], points[:, 1], np.ones(points.shape[0])]) @ coeff
    return coeff.astype(np.float64), predicted.astype(np.float64)


def class_agnostic_proposals(
    points_xyzi: np.ndarray,
    *,
    frame_key: str,
    x_range: tuple[float, float] = (0.5, 50.0),
    y_range: tuple[float, float] = (-12.0, 12.0),
    z_range: tuple[float, float] = (-3.0, 4.0),
    voxel_size_m: float = 0.35,
    min_points: int = 4,
    ground_clearance_m: float = 0.22,
) -> ProposalResult:
    points = np.asarray(points_xyzi)
    if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("OS2 payload must be float32 [N,4]")
    finite_nonzero = np.isfinite(points).all(axis=1) & (np.linalg.norm(np.nan_to_num(points[:, :3]), axis=1) > 1e-6)
    roi_mask = _valid_roi(points, x_range, y_range, z_range)
    raw_roi_indices = np.flatnonzero(roi_mask)
    roi_xyz = points[raw_roi_indices, :3].astype(np.float64)
    coeff, ground_z = fit_ground_plane(roi_xyz)
    height = roi_xyz[:, 2] - ground_z
    non_ground_local = (height > ground_clearance_m) | (height < -0.35)
    non_ground_indices = raw_roi_indices[non_ground_local]
    xyz = points[non_ground_indices, :3].astype(np.float64)
    if xyz.size == 0:
        return ProposalResult((), int(finite_nonzero.sum()), int(roi_mask.sum()), 0, tuple(float(v) for v in coeff))

    origin = np.asarray([x_range[0], y_range[0], z_range[0]], dtype=np.float64)
    shape = np.ceil((np.asarray([x_range[1], y_range[1], z_range[1]]) - origin) / voxel_size_m).astype(np.int32) + 1
    coords = np.floor((xyz - origin) / voxel_size_m).astype(np.int32)
    inside = np.all((coords >= 0) & (coords < shape), axis=1)
    coords = coords[inside]
    kept_raw_indices = non_ground_indices[inside]
    occupied = np.zeros(tuple(int(v) for v in shape), dtype=np.bool_)
    occupied[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    labels, _ = ndimage.label(occupied, structure=np.ones((3, 3, 3), dtype=np.uint8))
    point_labels = labels[coords[:, 0], coords[:, 1], coords[:, 2]]

    proposals: list[Proposal] = []
    for label in np.unique(point_labels):
        if label == 0:
            continue
        raw_indices = np.sort(kept_raw_indices[point_labels == label])
        if raw_indices.size < min_points:
            continue
        support = points[raw_indices, :3].astype(np.float64)
        minimum = support.min(axis=0)
        maximum = support.max(axis=0)
        extent = maximum - minimum
        # Median is robust, while every published geometric value is recomputed
        # directly from the proposal's immutable raw point indices.
        center = np.median(support, axis=0)
        range_m = float(np.linalg.norm(center[:2]))
        digest = hashlib.sha256()
        digest.update(frame_key.encode("utf-8"))
        digest.update(raw_indices.astype("<i8", copy=False).tobytes())
        compact = np.clip(raw_indices.size / 40.0, 0.0, 1.0)
        physical = np.clip(float(np.linalg.norm(extent)) / 1.5, 0.0, 1.0)
        quality = float(np.clip(0.25 + 0.45 * compact + 0.30 * physical, 0.0, 1.0))
        proposals.append(Proposal(
            proposal_id=f"os2-{digest.hexdigest()[:24]}",
            raw_indices=raw_indices.astype(np.int64),
            center_os2_m=tuple(float(v) for v in center),
            range_m=range_m,
            extent_os2_m=tuple(float(v) for v in extent),
            aabb_min_os2_m=tuple(float(v) for v in minimum),
            aabb_max_os2_m=tuple(float(v) for v in maximum),
            point_count=int(raw_indices.size),
            quality=quality,
        ))
    proposals.sort(key=lambda p: (p.range_m, p.proposal_id))
    return ProposalResult(
        proposals=tuple(proposals),
        valid_point_count=int(finite_nonzero.sum()),
        roi_point_count=int(roi_mask.sum()),
        non_ground_point_count=int(non_ground_indices.size),
        ground_plane=tuple(float(v) for v in coeff),
    )


def proposal_geometry_features(proposal: Proposal) -> np.ndarray:
    center = np.asarray(proposal.center_os2_m, dtype=np.float32)
    extent = np.asarray(proposal.extent_os2_m, dtype=np.float32)
    return np.asarray([
        center[0] / 50.0, center[1] / 12.0, center[2] / 4.0,
        extent[0] / 10.0, extent[1] / 10.0, extent[2] / 5.0,
        proposal.range_m / 50.0,
        np.log1p(proposal.point_count) / 12.0,
        proposal.quality,
        1.0,
    ], dtype=np.float32)


def voxelize_support_points(points_xyzi: np.ndarray, center_os2_m: tuple[float, float, float], grid_size: int = 32, span_m: float = 8.0) -> np.ndarray:
    points = np.asarray(points_xyzi, dtype=np.float32)
    center = np.asarray(center_os2_m, dtype=np.float32)
    local = points[:, :3].astype(np.float32) - center[None, :]
    half = span_m / 2.0
    xy = np.floor((local[:, :2] + half) / span_m * grid_size).astype(np.int32)
    valid = np.all((xy >= 0) & (xy < grid_size), axis=1)
    xy = xy[valid]
    local = local[valid]
    intensity = points[valid, 3].astype(np.float32)
    features = np.zeros((6, grid_size, grid_size), dtype=np.float32)
    counts = np.zeros((grid_size, grid_size), dtype=np.float32)
    for index, (ix, iy) in enumerate(xy):
        counts[ix, iy] += 1.0
        features[1, ix, iy] = max(features[1, ix, iy], local[index, 2])
        features[2, ix, iy] += local[index, 2]
        features[3, ix, iy] += intensity[index]
        features[4, ix, iy] += local[index, 0]
        features[5, ix, iy] += local[index, 1]
    occupied = counts > 0
    features[0] = np.log1p(counts) / 6.0
    for channel in (2, 3, 4, 5):
        features[channel, occupied] /= counts[occupied]
    features[1:3] /= 4.0
    if intensity.size and np.nanmax(np.abs(intensity)) > 1.0:
        features[3] /= 255.0
    features[4:6] /= half
    return features


def voxelize_local_support(points_xyzi: np.ndarray, proposal: Proposal, grid_size: int = 32, span_m: float = 8.0) -> np.ndarray:
    return voxelize_support_points(np.asarray(points_xyzi)[proposal.raw_indices], proposal.center_os2_m, grid_size, span_m)


def raw_geometry_digest(points_xyzi: np.ndarray, proposals: Iterable[Proposal]) -> str:
    digest = hashlib.sha256()
    for proposal in proposals:
        digest.update(proposal.proposal_id.encode("utf-8"))
        digest.update(points_xyzi[proposal.raw_indices, :3].astype("<f4", copy=False).tobytes())
    return digest.hexdigest()
