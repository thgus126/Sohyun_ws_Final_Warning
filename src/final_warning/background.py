"""Train-only fixed-reference static background over raw proposal geometry."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .io_utils import sha256_file


Cell = tuple[int, int, int]


def quantize_center(center_os2_m: tuple[float, float, float] | list[float], voxel_size_m: float) -> Cell:
    if voxel_size_m <= 0.0:
        raise ValueError("background voxel size must be positive")
    center = np.asarray(center_os2_m, dtype=np.float64)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("background center must contain three finite values")
    return tuple(int(value) for value in np.rint(center / voxel_size_m))  # type: ignore[return-value]


@dataclass(frozen=True)
class StaticBackgroundMap:
    voxel_size_m: float
    cells: frozenset[Cell]
    training_frame_count: int
    minimum_frame_fraction: float
    minimum_sequence_count: int
    point_cells: frozenset[Cell] = frozenset()
    minimum_static_support_ratio: float = 1.0
    source_sha256: str | None = None

    def is_static(self, center_os2_m: tuple[float, float, float] | list[float]) -> bool:
        return quantize_center(center_os2_m, self.voxel_size_m) in self.cells

    def static_support_ratio(self, support_xyzi: np.ndarray) -> float:
        points = np.asarray(support_xyzi)
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError("proposal support must be [N,4]")
        if not len(points) or not self.point_cells:
            return 0.0
        cells = np.rint(points[:, :3].astype(np.float64) / self.voxel_size_m).astype(np.int64)
        hits = sum(tuple(int(value) for value in row) in self.point_cells for row in cells)
        return float(hits / len(cells))

    def is_static_proposal(
        self,
        center_os2_m: tuple[float, float, float] | list[float],
        support_xyzi: np.ndarray,
    ) -> bool:
        return self.is_static(center_os2_m) or self.static_support_ratio(support_xyzi) >= self.minimum_static_support_ratio


def load_static_background(path: str | Path) -> StaticBackgroundMap:
    target = Path(path).resolve(strict=True)
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("artifact_type") != "train_only_raw_proposal_static_background":
        raise ValueError("invalid static-background artifact")
    if payload.get("status") != "PASS_TRAIN_ONLY_STATIC_BACKGROUND_DIAGNOSTIC":
        raise ValueError("static-background artifact is not complete")
    cells = frozenset(tuple(int(value) for value in row["cell_ijk"]) for row in payload.get("static_cells", []))
    point_cells = frozenset(tuple(int(value) for value in row) for row in payload.get("static_point_cells", []))
    return StaticBackgroundMap(
        voxel_size_m=float(payload["voxel_size_m"]),
        cells=cells,
        training_frame_count=int(payload["training_frame_count"]),
        minimum_frame_fraction=float(payload["minimum_frame_fraction"]),
        minimum_sequence_count=int(payload["minimum_sequence_count"]),
        point_cells=point_cells,
        minimum_static_support_ratio=float(payload.get("minimum_static_support_ratio", 1.0)),
        source_sha256=sha256_file(target),
    )
