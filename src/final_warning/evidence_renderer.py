"""Non-generative rendering of observed LiDAR and Evidence U-Net estimates."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch

from .calibration import FrontLCalibration, project_os2_to_rectified
from .evidence_runtime import EvidenceSidecarResult
from .lidar import Proposal


def _draw_dashed_line(
    image: np.ndarray,
    first: tuple[int, int],
    second: tuple[int, int],
    colour: tuple[int, int, int],
    *,
    dash_px: int = 8,
    thickness: int = 2,
) -> None:
    start = np.asarray(first, dtype=np.float64)
    stop = np.asarray(second, dtype=np.float64)
    distance = float(np.linalg.norm(stop - start))
    if distance <= 0.0:
        return
    count = max(1, int(np.ceil(distance / dash_px)))
    for index in range(0, count, 2):
        left = start + (stop - start) * (index / count)
        right = start + (stop - start) * (min(index + 1, count) / count)
        cv2.line(image, tuple(np.rint(left).astype(int)), tuple(np.rint(right).astype(int)), colour, thickness, cv2.LINE_AA)


def _aabb_corners(proposal: Proposal) -> np.ndarray:
    lower = np.asarray(proposal.aabb_min_os2_m, dtype=np.float64)
    upper = np.asarray(proposal.aabb_max_os2_m, dtype=np.float64)
    return np.asarray(
        [[x, y, z] for x in (lower[0], upper[0]) for y in (lower[1], upper[1]) for z in (lower[2], upper[2])],
        dtype=np.float64,
    )


def render_evidence_overlay(
    rectified_rgb: np.ndarray,
    sidecar: EvidenceSidecarResult,
    proposals: Sequence[Proposal],
    calibration: FrontLCalibration,
    *,
    checkpoint_status: str,
) -> np.ndarray:
    """Render evidence without reconstructing or synthesizing object pixels."""

    image = np.asarray(rectified_rgb)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("rectified_rgb must be uint8 HWC RGB")
    if (image.shape[1], image.shape[0]) != calibration.rectified_size_wh:
        raise ValueError("rectified image dimensions do not match calibration")
    canvas = image.copy()
    output = sidecar.output
    evidence = output.evidence_probability.detach().float().cpu().numpy()[0, 0]
    camera_validity = torch.sigmoid(output.camera_validity_logits).detach().float().cpu().numpy()[0, 0]
    uncertainty = output.aleatoric_variance.detach().float().cpu().numpy()[0, 0]
    size = calibration.rectified_size_wh
    evidence = cv2.resize(evidence, size, interpolation=cv2.INTER_LINEAR)
    camera_invalid = 1.0 - cv2.resize(camera_validity, size, interpolation=cv2.INTER_LINEAR)
    uncertainty = cv2.resize(uncertainty, size, interpolation=cv2.INTER_LINEAR)
    uncertainty = uncertainty / max(float(np.percentile(uncertainty, 99.0)), 1e-6)
    uncertainty = np.clip(uncertainty, 0.0, 1.0)

    # Magenta: model-estimated saliency. Amber: camera invalidity estimate.
    estimate_colour = np.asarray([255.0, 0.0, 210.0], dtype=np.float32)
    invalid_colour = np.asarray([255.0, 170.0, 0.0], dtype=np.float32)
    value = canvas.astype(np.float32)
    estimate_alpha = (0.30 * evidence * (1.0 - 0.35 * uncertainty))[..., None]
    value = value * (1.0 - estimate_alpha) + estimate_colour * estimate_alpha
    invalid_alpha = (0.16 * camera_invalid)[..., None]
    value = value * (1.0 - invalid_alpha) + invalid_colour * invalid_alpha
    canvas = np.clip(np.rint(value), 0.0, 255.0).astype(np.uint8)

    # Cyan pixels are the only dense layer labelled as directly observed.
    observed = cv2.resize(
        sidecar.lidar_raster.observed_validity.astype(np.uint8),
        size,
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    canvas[observed] = np.asarray([0, 255, 255], dtype=np.uint8)

    edge_pairs = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7))
    for proposal in proposals:
        uv, _, valid = project_os2_to_rectified(_aabb_corners(proposal), calibration)
        for first, second in edge_pairs:
            if valid[first] and valid[second]:
                _draw_dashed_line(
                    canvas,
                    tuple(np.rint(uv[first]).astype(int)),
                    tuple(np.rint(uv[second]).astype(int)),
                    (190, 80, 255),
                )

    labels = (
        "CYAN=OBSERVED RAW LIDAR",
        "DASHED PURPLE=ESTIMATED RAW-POINT AABB",
        "MAGENTA=MODEL ESTIMATE; AMBER=CAMERA INVALIDITY",
        f"CHECKPOINT={checkpoint_status}",
    )
    for index, label in enumerate(labels):
        y = 28 + index * 26
        cv2.putText(canvas, label, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, label, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas
