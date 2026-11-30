"""Camera-independent ROI pillar evidence for event-level E1 transmission.

The default E1 payload is a sparse 2-D pillar map plus an object-information
header.  It is intentionally separate from the optional exact-raw verification
layer: pillar aggregation preserves assignment/counts for every retained point,
but it is not a lossless reconstruction of each original XYZ return.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import struct
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from final_warning.background import StaticBackgroundMap
from final_warning.evidence import points_in_polygon
from final_warning.io_utils import canonical_json_bytes, sha256_bytes
from final_warning.risk import RiskGeometry


PILLAR_SCHEMA_ID = "e1_roi_pillar_bev.v1"
EXACT_SCHEMA_ID = "e1_exact_roi_foreground.v1"
VOXEL_SCHEMA_ID = "e1_sparse_voxel_benchmark.v1"
MAGIC_PILLAR = b"E1PBV1\x00\x00"
MAGIC_EXACT = b"E1RAW1\x00\x00"
MAGIC_VOXEL = b"E1VOX1\x00\x00"

PILLAR_RECORD_DTYPE = np.dtype([
    ("ix", "<u2"),
    ("iy", "<u2"),
    ("z_min_mm", "<i2"),
    ("z_max_mm", "<i2"),
    ("point_count", "<u2"),
    ("protected_point_count", "<u2"),
    ("intensity_mean", "<f2"),
    ("intensity_max", "<f2"),
    ("flags", "u1"),
])

VOXEL_RECORD_DTYPE = np.dtype([
    ("ix", "<u2"),
    ("iy", "<u2"),
    ("iz", "<u2"),
    ("point_count", "<u2"),
    ("protected_point_count", "<u2"),
    ("intensity_mean", "<f2"),
    ("intensity_max", "<f2"),
])

FLAG_PROTECTED = 1 << 0
FLAG_CORE = 1 << 1
FLAG_APPROACH = 1 << 2


@dataclass(frozen=True)
class RoiBounds:
    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float

    def validate(self) -> None:
        values = (self.x_min_m, self.x_max_m, self.y_min_m, self.y_max_m)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("ROI bounds must be finite")
        if self.x_max_m <= self.x_min_m or self.y_max_m <= self.y_min_m:
            raise ValueError("ROI bounds must have positive area")

    def to_dict(self) -> dict[str, float]:
        self.validate()
        return {
            "x_min_m": float(self.x_min_m),
            "x_max_m": float(self.x_max_m),
            "y_min_m": float(self.y_min_m),
            "y_max_m": float(self.y_max_m),
        }


@dataclass(frozen=True)
class ForegroundSelection:
    raw_indices: np.ndarray
    track_xyzi: np.ndarray
    protected_mask: np.ndarray
    audit: dict[str, Any]


@dataclass(frozen=True)
class PillarPayload:
    header: dict[str, Any]
    records: np.ndarray
    logical_bytes: bytes
    compressed_bytes: bytes


@dataclass(frozen=True)
class WeatherFilterAudit:
    """Audit output for an explicitly configured DROR/LIOR/persistence pass."""

    keep_mask: np.ndarray
    audit: dict[str, Any]


def build_weather_noise_keep_mask(
    points_xyzi: np.ndarray,
    *,
    protected_raw_indices: Iterable[int],
    dror_base_radius_m: float,
    dror_range_slope: float,
    dror_min_neighbors: int,
    lior_min_intensity: float,
    persistence_counts: np.ndarray,
    persistence_min_observations: int,
) -> WeatherFilterAudit:
    """Build a context-only DROR/LIOR/persistence mask.

    Thresholds are deliberately required arguments: the evidence codec does not
    invent new sensor thresholds. A point is retained when it has sufficient
    range-adaptive neighbours, is not both weak and isolated, and persists for
    the configured number of observations. Proposal-support indices always
    bypass all three tests and are asserted present in the returned mask.

    ``persistence_counts`` must be produced by the caller's temporal cell
    accumulator. Keeping that accumulator outside this single-frame function
    makes the time window and registration assumptions explicit and auditable.
    """

    from scipy.spatial import cKDTree

    points = np.asarray(points_xyzi)
    if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("OS2 payload must be float32 [N,4]")
    if not math.isfinite(dror_base_radius_m) or dror_base_radius_m <= 0.0:
        raise ValueError("dror_base_radius_m must be positive and finite")
    if not math.isfinite(dror_range_slope) or dror_range_slope < 0.0:
        raise ValueError("dror_range_slope must be non-negative and finite")
    if int(dror_min_neighbors) < 1:
        raise ValueError("dror_min_neighbors must be at least one")
    if not math.isfinite(lior_min_intensity):
        raise ValueError("lior_min_intensity must be finite")
    if int(persistence_min_observations) < 1:
        raise ValueError("persistence_min_observations must be at least one")
    persistence = np.asarray(persistence_counts)
    if persistence.shape != (len(points),) or not np.issubdtype(persistence.dtype, np.integer):
        raise ValueError("persistence_counts must be an integer array with shape [N]")
    if np.any(persistence < 0):
        raise ValueError("persistence_counts cannot be negative")

    protected = np.zeros(len(points), dtype=bool)
    protected_indices = np.asarray(
        sorted(set(int(value) for value in protected_raw_indices)), dtype=np.int64
    )
    if len(protected_indices):
        if protected_indices[0] < 0 or protected_indices[-1] >= len(points):
            raise ValueError("protected raw index is outside the LiDAR payload")
        protected[protected_indices] = True

    finite = np.isfinite(points).all(axis=1)
    keep = np.zeros(len(points), dtype=bool)
    finite_indices = np.flatnonzero(finite)
    neighbour_counts = np.zeros(len(points), dtype=np.int32)
    if len(finite_indices):
        xyz = points[finite_indices, :3].astype(np.float64)
        ranges = np.linalg.norm(xyz[:, :2], axis=1)
        radii = dror_base_radius_m + dror_range_slope * ranges
        tree = cKDTree(xyz)
        # query_ball_point includes the query point; remove it from the count.
        counts = np.fromiter(
            (max(0, len(tree.query_ball_point(point, float(radius))) - 1)
             for point, radius in zip(xyz, radii, strict=True)),
            dtype=np.int32,
            count=len(xyz),
        )
        neighbour_counts[finite_indices] = counts
        dror_keep = counts >= int(dror_min_neighbors)
        weak = points[finite_indices, 3] < float(lior_min_intensity)
        # LIOR rejects only weak returns that also lack one additional neighbour.
        lior_keep = (~weak) | (counts >= int(dror_min_neighbors) + 1)
        temporal_keep = persistence[finite_indices] >= int(persistence_min_observations)
        keep[finite_indices] = dror_keep & lior_keep & temporal_keep
    keep |= protected & finite
    if np.any(protected & finite & ~keep):
        raise RuntimeError("weather filter deleted protected proposal support")
    return WeatherFilterAudit(
        keep_mask=keep,
        audit={
            "method": "DROR_LIOR_TEMPORAL_PERSISTENCE_CONTEXT_ONLY",
            "configured_thresholds": {
                "dror_base_radius_m": float(dror_base_radius_m),
                "dror_range_slope": float(dror_range_slope),
                "dror_min_neighbors": int(dror_min_neighbors),
                "lior_min_intensity": float(lior_min_intensity),
                "persistence_min_observations": int(persistence_min_observations),
            },
            "source_point_count": int(len(points)),
            "finite_point_count": int(finite.sum()),
            "protected_point_count": int((protected & finite).sum()),
            "protected_point_count_preserved": int((protected & finite & keep).sum()),
            "protected_point_preservation_ratio": 1.0,
            "unprotected_point_count_removed": int((finite & ~protected & ~keep).sum()),
            "neighbour_count_min": int(neighbour_counts[finite].min()) if finite.any() else None,
            "neighbour_count_max": int(neighbour_counts[finite].max()) if finite.any() else None,
        },
    )


def _zstandard():
    try:
        import zstandard
    except ImportError as error:  # pragma: no cover - environment contract
        raise RuntimeError("zstandard is required for E1 pillar encoding") from error
    return zstandard


def _compress(payload: bytes, *, level: int = 9) -> bytes:
    if not -7 <= int(level) <= 22:
        raise ValueError("zstd level must be in [-7,22]")
    compressor = _zstandard().ZstdCompressor(
        level=int(level), threads=0, write_checksum=True, write_content_size=True
    )
    return compressor.compress(payload)


def _decompress(payload: bytes) -> bytes:
    return _zstandard().ZstdDecompressor().decompress(payload)


def _pack(magic: bytes, header: Mapping[str, Any], records: np.ndarray) -> bytes:
    header_bytes = canonical_json_bytes(dict(header))
    return magic + struct.pack("<I", len(header_bytes)) + header_bytes + records.tobytes(order="C")


def _unpack(payload: bytes, magic: bytes, dtype: np.dtype) -> tuple[dict[str, Any], np.ndarray]:
    if len(payload) < len(magic) + 4 or payload[: len(magic)] != magic:
        raise ValueError("invalid E1 payload magic")
    header_size = struct.unpack("<I", payload[len(magic): len(magic) + 4])[0]
    start = len(magic) + 4
    end = start + header_size
    if end > len(payload):
        raise ValueError("truncated E1 header")
    header = json.loads(payload[start:end].decode("utf-8"))
    body = payload[end:]
    if len(body) % dtype.itemsize:
        raise ValueError("E1 record body is not aligned to its dtype")
    records = np.frombuffer(body, dtype=dtype).copy()
    if int(header.get("record_count", -1)) != len(records):
        raise ValueError("E1 record count differs from header")
    return header, records


def transform_xyzi_to_track(points_xyzi: np.ndarray, geometry: RiskGeometry) -> np.ndarray:
    points = np.asarray(points_xyzi)
    if points.dtype != np.float32 or points.ndim != 2 or points.shape[1] != 4:
        raise ValueError("OS2 payload must be float32 [N,4]")
    xyz1 = np.column_stack([
        points[:, :3].astype(np.float64), np.ones(len(points), dtype=np.float64)
    ])
    xyz_track = (np.asarray(geometry.t_track_from_os2, dtype=np.float64) @ xyz1.T).T[:, :3]
    return np.column_stack([xyz_track.astype(np.float32), points[:, 3]])


def _background_membership(points_xyzi: np.ndarray, background: StaticBackgroundMap) -> np.ndarray:
    if not background.point_cells:
        return np.zeros(len(points_xyzi), dtype=bool)
    cells = np.rint(
        points_xyzi[:, :3].astype(np.float64) / float(background.voxel_size_m)
    ).astype(np.int64)
    return np.fromiter(
        (tuple(int(value) for value in row) in background.point_cells for row in cells),
        dtype=bool,
        count=len(cells),
    )


def select_roi_foreground(
    points_xyzi: np.ndarray,
    *,
    geometry: RiskGeometry,
    roi: RoiBounds,
    protected_raw_indices: Iterable[int],
    static_background: StaticBackgroundMap | None = None,
    unprotected_keep_mask: np.ndarray | None = None,
) -> ForegroundSelection:
    """Select ROI context while making proposal-support deletion impossible.

    ``unprotected_keep_mask`` is the integration point for DROR/LIOR and
    multi-frame persistence.  It may reject only non-protected points.  The
    current clear-LiDAR pilot intentionally leaves it unset rather than
    pretending to validate a weather-return filter without weather LiDAR.
    """

    points = np.asarray(points_xyzi)
    roi.validate()
    track = transform_xyzi_to_track(points, geometry)
    finite = np.isfinite(points).all(axis=1) & np.isfinite(track).all(axis=1)
    in_roi = (
        finite
        & (track[:, 0] >= roi.x_min_m)
        & (track[:, 0] < roi.x_max_m)
        & (track[:, 1] >= roi.y_min_m)
        & (track[:, 1] < roi.y_max_m)
    )
    protected = np.zeros(len(points), dtype=bool)
    protected_indices = np.asarray(sorted(set(int(value) for value in protected_raw_indices)), dtype=np.int64)
    if len(protected_indices):
        if protected_indices[0] < 0 or protected_indices[-1] >= len(points):
            raise ValueError("protected raw index is outside the LiDAR payload")
        protected[protected_indices] = True
    protected_in_roi = protected & in_roi

    static = np.zeros(len(points), dtype=bool)
    if static_background is not None:
        static = _background_membership(points, static_background)
    keep = in_roi & (protected | ~static)

    if unprotected_keep_mask is not None:
        noise_keep = np.asarray(unprotected_keep_mask, dtype=bool)
        if noise_keep.shape != (len(points),):
            raise ValueError("unprotected_keep_mask must have shape [N]")
        keep &= protected | noise_keep

    selected = np.flatnonzero(keep)
    selected_protected = protected[selected]
    protected_total = int(protected_in_roi.sum())
    preserved = int(selected_protected.sum())
    if preserved != protected_total:
        raise RuntimeError("a protected proposal-support point was deleted")
    audit = {
        "source_point_count": int(len(points)),
        "finite_roi_point_count": int(in_roi.sum()),
        "protected_point_count_in_roi": protected_total,
        "protected_point_count_preserved": preserved,
        "protected_point_preservation_ratio": 1.0 if protected_total == 0 else float(preserved / protected_total),
        "static_unprotected_point_count_removed": int((in_roi & static & ~protected).sum()),
        "weather_noise_unprotected_point_count_removed": int(
            0 if unprotected_keep_mask is None else (in_roi & ~protected & ~np.asarray(unprotected_keep_mask, dtype=bool)).sum()
        ),
        "retained_point_count": int(len(selected)),
        "filter_scope": "UNPROTECTED_CONTEXT_ONLY_PROPOSAL_SUPPORT_BYPASS",
    }
    return ForegroundSelection(
        raw_indices=selected.astype(np.int64),
        track_xyzi=track[selected].astype(np.float32),
        protected_mask=selected_protected,
        audit=audit,
    )


def _grid_shape(roi: RoiBounds, cell_size_m: float) -> tuple[int, int]:
    if not math.isfinite(cell_size_m) or cell_size_m <= 0.0:
        raise ValueError("cell_size_m must be positive and finite")
    nx = int(math.ceil((roi.x_max_m - roi.x_min_m) / cell_size_m))
    ny = int(math.ceil((roi.y_max_m - roi.y_min_m) / cell_size_m))
    if nx > np.iinfo(np.uint16).max or ny > np.iinfo(np.uint16).max:
        raise ValueError("ROI grid does not fit uint16 indices")
    return nx, ny


def _quantize_mm(values: np.ndarray) -> np.ndarray:
    scaled = np.rint(np.asarray(values, dtype=np.float64) * 1000.0)
    info = np.iinfo(np.int16)
    if np.any((scaled < info.min) | (scaled > info.max)):
        raise ValueError("height does not fit signed int16 millimetres")
    return scaled.astype("<i2")


def build_sparse_pillars(
    selection: ForegroundSelection,
    *,
    roi: RoiBounds,
    core_polygon_xy: np.ndarray,
    approach_polygon_xy: np.ndarray,
    cell_size_m: float = 0.05,
) -> np.ndarray:
    nx, ny = _grid_shape(roi, cell_size_m)
    points = selection.track_xyzi
    if not len(points):
        return np.empty(0, dtype=PILLAR_RECORD_DTYPE)
    ix = np.floor((points[:, 0] - roi.x_min_m) / cell_size_m).astype(np.int64)
    iy = np.floor((points[:, 1] - roi.y_min_m) / cell_size_m).astype(np.int64)
    if np.any((ix < 0) | (ix >= nx) | (iy < 0) | (iy >= ny)):
        raise RuntimeError("selected point escaped the declared ROI grid")
    key = ix * ny + iy
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    starts = np.concatenate([[0], np.flatnonzero(np.diff(sorted_key)) + 1])
    ends = np.concatenate([starts[1:], [len(order)]])
    counts = ends - starts
    if np.any(counts > np.iinfo(np.uint16).max):
        raise ValueError("pillar point count exceeds uint16")
    records = np.zeros(len(starts), dtype=PILLAR_RECORD_DTYPE)
    first = order[starts]
    records["ix"] = ix[first]
    records["iy"] = iy[first]
    z = points[order, 2]
    intensity = points[order, 3]
    protected = selection.protected_mask[order].astype(np.uint16)
    records["z_min_mm"] = _quantize_mm(np.minimum.reduceat(z, starts))
    records["z_max_mm"] = _quantize_mm(np.maximum.reduceat(z, starts))
    records["point_count"] = counts.astype(np.uint16)
    records["protected_point_count"] = np.add.reduceat(protected, starts).astype(np.uint16)
    records["intensity_mean"] = (
        np.add.reduceat(intensity.astype(np.float64), starts) / counts
    ).astype("<f2")
    records["intensity_max"] = np.maximum.reduceat(intensity, starts).astype("<f2")
    centres = np.column_stack([
        roi.x_min_m + (records["ix"].astype(np.float64) + 0.5) * cell_size_m,
        roi.y_min_m + (records["iy"].astype(np.float64) + 0.5) * cell_size_m,
    ])
    flags = (records["protected_point_count"] > 0).astype(np.uint8) * FLAG_PROTECTED
    flags |= points_in_polygon(centres, np.asarray(core_polygon_xy, dtype=np.float64)).astype(np.uint8) * FLAG_CORE
    flags |= points_in_polygon(centres, np.asarray(approach_polygon_xy, dtype=np.float64)).astype(np.uint8) * FLAG_APPROACH
    records["flags"] = flags
    if int(records["point_count"].astype(np.uint64).sum()) != len(points):
        raise RuntimeError("not every retained point was assigned to one pillar")
    if int(records["protected_point_count"].astype(np.uint64).sum()) != int(selection.protected_mask.sum()):
        raise RuntimeError("protected proposal-support pillar count mismatch")
    return records


def encode_pillar_payload(
    selection: ForegroundSelection,
    *,
    roi: RoiBounds,
    core_polygon_xy: np.ndarray,
    approach_polygon_xy: np.ndarray,
    geometry_status: str,
    geometry_sha256: str | None,
    objects: Sequence[Mapping[str, Any]],
    sequence: str,
    sync_frame: str,
    source_lidar_sha256: str,
    cell_size_m: float = 0.05,
    zstd_level: int = 9,
    noise_filter_status: str = "NOT_APPLIED",
) -> PillarPayload:
    records = build_sparse_pillars(
        selection,
        roi=roi,
        core_polygon_xy=core_polygon_xy,
        approach_polygon_xy=approach_polygon_xy,
        cell_size_m=cell_size_m,
    )
    nx, ny = _grid_shape(roi, cell_size_m)
    header: dict[str, Any] = {
        "schema": PILLAR_SCHEMA_ID,
        "sequence": str(sequence),
        "sync_frame": str(sync_frame),
        "coordinate_frame": "TRACK_XY_METRES_Z_TRACK_METRES",
        "source_lidar_sha256": str(source_lidar_sha256),
        "geometry_status": str(geometry_status),
        "geometry_sha256": geometry_sha256,
        "roi_track_m": roi.to_dict(),
        "cell_size_m": float(cell_size_m),
        "maximum_axis_quantization_error_m": float(cell_size_m / 2.0),
        "grid_shape_xy": [nx, ny],
        "record_count": int(len(records)),
        "record_size_bytes": int(PILLAR_RECORD_DTYPE.itemsize),
        "record_fields": [name for name in PILLAR_RECORD_DTYPE.names or ()],
        "point_assignment_count": int(records["point_count"].astype(np.uint64).sum()),
        "protected_point_assignment_count": int(records["protected_point_count"].astype(np.uint64).sum()),
        "objects": [dict(item) for item in objects],
        "selection_audit": dict(selection.audit),
        "background_policy": "TRAIN_ONLY_STATIC_POINT_CELLS_UNPROTECTED_CONTEXT_ONLY",
        "noise_filter_status": str(noise_filter_status),
        "lossless_claim": "NO_PILLAR_AGGREGATION_IS_SPATIALLY_QUANTIZED",
        "foreground_preservation_claim": "ALL_PROTECTED_PROPOSAL_SUPPORT_POINTS_INSIDE_ROI_ASSIGNED_TO_PILLARS",
        "raw_verification_layer": "OPTIONAL_SEPARATE_E1_EXACT_ROI_FOREGROUND_V1",
    }
    logical = _pack(MAGIC_PILLAR, header, records)
    compressed = _compress(logical, level=zstd_level)
    decoded_header, decoded_records = decode_pillar_payload(compressed)
    if decoded_header != header or not np.array_equal(decoded_records, records):
        raise RuntimeError("pillar codec round trip mismatch")
    return PillarPayload(header=header, records=records, logical_bytes=logical, compressed_bytes=compressed)


def decode_pillar_payload(payload: bytes) -> tuple[dict[str, Any], np.ndarray]:
    header, records = _unpack(_decompress(payload), MAGIC_PILLAR, PILLAR_RECORD_DTYPE)
    if header.get("schema") != PILLAR_SCHEMA_ID:
        raise ValueError("unexpected pillar schema")
    if int(records["point_count"].astype(np.uint64).sum()) != int(header["point_assignment_count"]):
        raise ValueError("pillar point-assignment count mismatch")
    if int(records["protected_point_count"].astype(np.uint64).sum()) != int(header["protected_point_assignment_count"]):
        raise ValueError("pillar protected-point count mismatch")
    return header, records


def encode_exact_roi_foreground(
    points_xyzi: np.ndarray,
    selection: ForegroundSelection,
    *,
    sequence: str,
    sync_frame: str,
    source_lidar_sha256: str,
    zstd_level: int = 9,
) -> bytes:
    points = np.asarray(points_xyzi)
    indices = selection.raw_indices.astype("<u4", copy=False)
    selected = points[selection.raw_indices].astype("<f4", copy=False)
    records = np.empty(len(indices), dtype=np.dtype([("source_index", "<u4"), ("xyzi", "<f4", (4,))]))
    records["source_index"] = indices
    records["xyzi"] = selected
    header = {
        "schema": EXACT_SCHEMA_ID,
        "sequence": str(sequence),
        "sync_frame": str(sync_frame),
        "source_lidar_sha256": str(source_lidar_sha256),
        "record_count": int(len(records)),
        "record_size_bytes": int(records.dtype.itemsize),
        "authority": "EXACT_SOURCE_ROW_INDEX_AND_FLOAT32_XYZI_BITS",
    }
    logical = _pack(MAGIC_EXACT, header, records)
    return _compress(logical, level=zstd_level)


def decode_exact_roi_foreground(payload: bytes) -> tuple[dict[str, Any], np.ndarray]:
    dtype = np.dtype([("source_index", "<u4"), ("xyzi", "<f4", (4,))])
    header, records = _unpack(_decompress(payload), MAGIC_EXACT, dtype)
    if header.get("schema") != EXACT_SCHEMA_ID:
        raise ValueError("unexpected exact foreground schema")
    return header, records


def encode_sparse_voxel_benchmark(
    selection: ForegroundSelection,
    *,
    roi: RoiBounds,
    voxel_size_m: float = 0.05,
    z_min_m: float = -3.0,
    z_max_m: float = 4.0,
    zstd_level: int = 9,
) -> bytes:
    nx, ny = _grid_shape(roi, voxel_size_m)
    nz = int(math.ceil((z_max_m - z_min_m) / voxel_size_m))
    if nz <= 0 or nz > np.iinfo(np.uint16).max:
        raise ValueError("invalid voxel z range")
    points = selection.track_xyzi
    if len(points):
        ix = np.floor((points[:, 0] - roi.x_min_m) / voxel_size_m).astype(np.int64)
        iy = np.floor((points[:, 1] - roi.y_min_m) / voxel_size_m).astype(np.int64)
        iz = np.floor((points[:, 2] - z_min_m) / voxel_size_m).astype(np.int64)
        valid = (iz >= 0) & (iz < nz)
        if not np.all(valid):
            raise ValueError("selected point escaped benchmark voxel z range")
        key = (ix * ny + iy) * nz + iz
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        starts = np.concatenate([[0], np.flatnonzero(np.diff(sorted_key)) + 1])
        ends = np.concatenate([starts[1:], [len(order)]])
        counts = ends - starts
        first = order[starts]
        records = np.zeros(len(starts), dtype=VOXEL_RECORD_DTYPE)
        records["ix"], records["iy"], records["iz"] = ix[first], iy[first], iz[first]
        records["point_count"] = counts.astype(np.uint16)
        records["protected_point_count"] = np.add.reduceat(selection.protected_mask[order].astype(np.uint16), starts)
        intensity = points[order, 3]
        records["intensity_mean"] = (np.add.reduceat(intensity.astype(np.float64), starts) / counts).astype("<f2")
        records["intensity_max"] = np.maximum.reduceat(intensity, starts).astype("<f2")
    else:
        records = np.empty(0, dtype=VOXEL_RECORD_DTYPE)
    header = {
        "schema": VOXEL_SCHEMA_ID,
        "record_count": int(len(records)),
        "record_size_bytes": int(VOXEL_RECORD_DTYPE.itemsize),
        "voxel_size_m": float(voxel_size_m),
        "roi_track_m": roi.to_dict(),
        "z_range_m": [float(z_min_m), float(z_max_m)],
        "grid_shape_xyz": [nx, ny, nz],
        "point_assignment_count": int(records["point_count"].astype(np.uint64).sum()),
        "protected_point_assignment_count": int(records["protected_point_count"].astype(np.uint64).sum()),
        "lossless_claim": "NO_VOXEL_AGGREGATION_IS_SPATIALLY_QUANTIZED",
    }
    return _compress(_pack(MAGIC_VOXEL, header, records), level=zstd_level)


def render_pillar_bev_png(
    header: Mapping[str, Any],
    records: np.ndarray,
    *,
    width_px: int = 640,
    height_px: int = 900,
) -> bytes:
    """Render a camera-independent human-readable top-down pillar map."""

    import cv2

    if width_px < 200 or height_px < 200:
        raise ValueError("render size is too small")
    roi = header["roi_track_m"]
    x_min, x_max = float(roi["x_min_m"]), float(roi["x_max_m"])
    y_min, y_max = float(roi["y_min_m"]), float(roi["y_max_m"])
    cell = float(header["cell_size_m"])
    canvas = np.full((height_px, width_px, 3), 245, dtype=np.uint8)

    def pixel(x: float, y: float) -> tuple[int, int]:
        px = int(np.clip(round((y - y_min) / (y_max - y_min) * (width_px - 1)), 0, width_px - 1))
        py = int(np.clip(round((x_max - x) / (x_max - x_min) * (height_px - 1)), 0, height_px - 1))
        return px, py

    # Filled zones, not two visually authoritative rail lines.
    for polygon_key, color in (("approach_polygon_track_xy", (210, 235, 255)), ("core_polygon_track_xy", (205, 225, 255))):
        polygon = header.get(polygon_key)
        if polygon:
            pts = np.asarray([pixel(float(x), float(y)) for x, y in polygon], dtype=np.int32)
            cv2.fillPoly(canvas, [pts], color)

    if len(records):
        ix = records["ix"].astype(np.float64)
        iy = records["iy"].astype(np.float64)
        x = x_min + (ix + 0.5) * cell
        y = y_min + (iy + 0.5) * cell
        z_max = records["z_max_mm"].astype(np.float32) / 1000.0
        normalized = np.clip((z_max + 0.5) / 3.0, 0.0, 1.0)
        colours = cv2.applyColorMap(np.rint(normalized * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)[:, 0, :]
        for index in range(len(records)):
            px, py = pixel(float(x[index]), float(y[index]))
            radius = 2 if int(records["flags"][index]) & FLAG_PROTECTED else 1
            cv2.circle(canvas, (px, py), radius, tuple(int(value) for value in colours[index]), -1, cv2.LINE_AA)

    for obj in header.get("objects", []):
        centre = obj.get("center_track_m")
        if not isinstance(centre, list) or len(centre) < 2:
            continue
        px, py = pixel(float(centre[0]), float(centre[1]))
        cv2.circle(canvas, (px, py), 6, (20, 20, 20), 2, cv2.LINE_AA)
        label = f"{obj.get('label', 'UNKNOWN')} {obj.get('range_m', '?')}m"
        cv2.putText(canvas, label, (px + 7, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (px + 7, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.rectangle(canvas, (0, 0), (width_px - 1, height_px - 1), (40, 40, 40), 2)
    lines = [
        "E1 ROI PILLAR BEV (camera-independent)",
        "filled amber/red = approach/core draft; colour = max height",
        f"cell={cell:.2f}m pillars={len(records)} points={header.get('point_assignment_count')}",
        f"geometry={header.get('geometry_status')}",
    ]
    for index, line in enumerate(lines):
        y_text = 24 + index * 20
        cv2.putText(canvas, line, (10, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, (10, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError("failed to encode pillar BEV PNG")
    return encoded.tobytes()


def attach_render_polygons(header: Mapping[str, Any], geometry: RiskGeometry) -> dict[str, Any]:
    result = dict(header)
    result["core_polygon_track_xy"] = np.asarray(geometry.core_polygon_xy, dtype=np.float64).round(6).tolist()
    result["approach_polygon_track_xy"] = np.asarray(geometry.approach_polygon_xy, dtype=np.float64).round(6).tolist()
    return result


def payload_descriptor(payload: bytes, *, schema: str, path: str) -> dict[str, Any]:
    return {
        "representation_schema": schema,
        "path": str(path),
        "byte_size": int(len(payload)),
        "sha256": sha256_bytes(payload),
    }
