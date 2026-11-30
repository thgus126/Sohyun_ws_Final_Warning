"""Hash-bound loading for a user-accepted research-only calibration.

This module intentionally does not redefine the physical LiDAR geometry used
by the warning policy.  It only authorizes a particular front_l <- OS2
projection for the post-perception Evidence U-Net branch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .calibration import FrontLCalibration, load_front_l_calibration
from .io_utils import content_sha256, sha256_file


RESEARCH_APPROVAL_STATUS = "USER_ACCEPTED_ROTATION_ONLY_RESEARCH_PROXY"


def transform_digest(transform: np.ndarray) -> str:
    """Return a stable digest for a 4x4 transform independent of YAML text."""

    value = np.asarray(transform, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("transform must be a finite 4x4 matrix")
    return content_sha256([[float(cell) for cell in row] for row in value])


def validate_rigid_transform(transform: np.ndarray, *, tolerance: float = 1e-8) -> dict[str, float]:
    value = np.asarray(transform, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError("transform must be a finite 4x4 matrix")
    if not np.allclose(value[3], np.asarray([0.0, 0.0, 0.0, 1.0]), atol=tolerance, rtol=0.0):
        raise ValueError("invalid homogeneous row")
    rotation = value[:3, :3]
    determinant = float(np.linalg.det(rotation))
    orthogonality = float(np.max(np.abs(rotation.T @ rotation - np.eye(3))))
    if abs(determinant - 1.0) > tolerance or orthogonality > tolerance:
        raise ValueError("transform rotation is not rigid")
    return {
        "rotation_determinant": determinant,
        "orthogonality_max_abs_error": orthogonality,
        "homogeneous_row_max_abs_error": float(
            np.max(np.abs(value[3] - np.asarray([0.0, 0.0, 0.0, 1.0])))
        ),
    }


def load_research_approved_front_l_calibration(
    calibration_path: str | Path,
    approval_receipt_path: str | Path,
) -> tuple[FrontLCalibration, dict[str, Any]]:
    """Fail closed unless the calibration and receipt are mutually bound."""

    calibration_target = Path(calibration_path).resolve(strict=True)
    receipt_target = Path(approval_receipt_path).resolve(strict=True)
    receipt = json.loads(receipt_target.read_text(encoding="utf-8"))
    if receipt.get("artifact_type") != "front_l_os2_research_calibration_approval":
        raise ValueError("unexpected calibration approval artifact type")
    if receipt.get("approval_status") != RESEARCH_APPROVAL_STATUS:
        raise PermissionError("front_l-OS2 calibration is not research-approved")
    if receipt.get("runtime_scope") != "EVIDENCE_UNET_PROJECTION_ONLY":
        raise PermissionError("calibration approval has the wrong runtime scope")
    actual_sha = sha256_file(calibration_target)
    if receipt.get("calibration_file_sha256") != actual_sha:
        raise ValueError("calibration file hash does not match approval receipt")
    calibration = load_front_l_calibration(calibration_target)
    validate_rigid_transform(calibration.t_camera_from_os2)
    if receipt.get("t_camera_from_os2_logical_sha256") != transform_digest(
        calibration.t_camera_from_os2
    ):
        raise ValueError("approved front_l transform digest mismatch")
    limitations = receipt.get("limitations")
    if not isinstance(limitations, list) or not limitations:
        raise ValueError("research calibration receipt must preserve limitations")
    return calibration, receipt
