#!/usr/bin/env python3
"""Compile the v12 rotation-only proxy into a project-local calibration.

The external source calibration is read-only.  Promotion is deliberately
limited to Evidence U-Net projection and cannot be interpreted as surveyed
6-DoF or railway-safety calibration approval.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from final_warning.calibration_approval import (
    RESEARCH_APPROVAL_STATUS,
    transform_digest,
    validate_rigid_transform,
)
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def _matrix(value: object, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    return result


def _rows(value: np.ndarray) -> list[list[float]]:
    return [[float(cell) for cell in row] for row in np.asarray(value, dtype=np.float64)]


def _inverse(value: np.ndarray) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = value[:3, :3].T
    result[:3, 3] = -(value[:3, :3].T @ value[:3, 3])
    return result


def _source_entry(t_camera_from_radar: np.ndarray, base_flu_to_camera: np.ndarray) -> dict[str, object]:
    body_rotation = t_camera_from_radar[:3, :3] @ base_flu_to_camera.T
    roll, pitch, yaw = Rotation.from_matrix(body_rotation).as_euler("xyz", degrees=True)
    return {
        "tx": float(t_camera_from_radar[0, 3]),
        "ty": float(t_camera_from_radar[1, 3]),
        "tz": float(t_camera_from_radar[2, 3]),
        "roll": float(roll),
        "pitch": float(pitch),
        "yaw": float(yaw),
        "units": {"t": "m", "rpy": "deg"},
        "authority": "v12_rotation_only_research_proxy_derived",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-calibration", required=True)
    parser.add_argument("--v12-diagnostic", required=True)
    parser.add_argument("--v12-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--approved-by", default="workspace_user")
    parser.add_argument("--approved-at")
    args = parser.parse_args()

    base_path = Path(args.base_calibration).resolve(strict=True)
    diagnostic_path = Path(args.v12_diagnostic).resolve(strict=True)
    manifest_path = Path(args.v12_manifest).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)

    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    review_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if diagnostic.get("status") != "PASS_RAIL_HEAD_TRACE_PROXY_PENDING_FORMAL_REVIEW":
        raise ValueError("v12 diagnostic did not pass its numeric proxy gate")
    if review_manifest.get("status") != diagnostic.get("status"):
        raise ValueError("v12 manifest/diagnostic status mismatch")
    if review_manifest.get("files", {}).get("diagnostic.json") != sha256_file(diagnostic_path):
        raise ValueError("v12 manifest does not bind the supplied diagnostic")
    if diagnostic.get("base_calibration_file_sha256") != sha256_file(base_path):
        raise ValueError("v12 diagnostic was not computed from this base calibration")
    if diagnostic.get("gate_reasons") or not diagnostic.get("support_sufficiency_gate_passed"):
        raise ValueError("v12 support/numeric gate is not clean")
    optimizer = diagnostic["optimizer"]
    if not optimizer.get("success") or float(optimizer["maximum_rotation_bound_fraction"]) >= 1.0:
        raise ValueError("v12 optimizer failed or touched a rotation bound")
    if optimizer.get("observable_parameter_policy") != (
        "ROTATION_ONLY_RX_RY_RZ; all translations fixed to canonical because "
        "parallel-line traces do not identify full 6-DoF translation"
    ):
        raise ValueError("unexpected v12 observable-parameter policy")

    base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    front_l = base["transforms"]["cameras"]["front_l"]
    t_radar_from_os2 = _matrix(base["transforms"]["T_radar_from_os2"], "T_radar_from_os2")
    old_camera_from_os2 = _matrix(front_l["T_camera_from_os2"], "base T_camera_from_os2")
    candidate = _matrix(optimizer["candidate_T_camera_from_os2"], "candidate T_camera_from_os2")
    physical_delta = np.asarray(optimizer["physical_delta_tx_ty_tz_m_rx_ry_rz_deg"], dtype=np.float64)
    if physical_delta.shape != (6,) or not np.allclose(physical_delta[:3], 0.0, atol=1e-12, rtol=0.0):
        raise ValueError("promotion requires the v12 zero-translation rotation-only delta")
    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3] = Rotation.from_rotvec(np.deg2rad(physical_delta[3:])).as_matrix()
    reproduced = delta @ old_camera_from_os2
    if not np.allclose(reproduced, candidate, atol=2e-9, rtol=0.0):
        raise ValueError("v12 candidate is not the declared left-composed camera-frame delta")

    validate_rigid_transform(candidate)
    t_camera_from_radar = candidate @ _inverse(t_radar_from_os2)
    t_radar_from_camera = _inverse(t_camera_from_radar)
    t_os2_from_camera = _inverse(candidate)
    if not np.allclose(t_camera_from_radar @ t_radar_from_os2, candidate, atol=2e-9, rtol=0.0):
        raise ValueError("camera/radar/OS2 chain validation failed")
    if not np.allclose(candidate @ t_os2_from_camera, np.eye(4), atol=2e-9, rtol=0.0):
        raise ValueError("front_l/OS2 inverse validation failed")

    front_l["source_entry"] = _source_entry(
        t_camera_from_radar,
        np.asarray(base["coordinate_frames"]["BASE_FLU_TO_CAMERA"], dtype=np.float64),
    )
    front_l["T_camera_from_radar"] = _rows(t_camera_from_radar)
    front_l["T_radar_from_camera"] = _rows(t_radar_from_camera)
    front_l["T_camera_from_os2"] = _rows(candidate)
    front_l["T_os2_from_camera"] = _rows(t_os2_from_camera)
    front_l["diagnostics"] = validate_rigid_transform(candidate)

    approved_at = args.approved_at or datetime.now(timezone.utc).isoformat()
    base["generated_at"] = approved_at
    base["generated_by"] = "tools/promote_front_l_os2_research_calibration.py"
    base["research_refinement"] = {
        "approval_status": RESEARCH_APPROVAL_STATUS,
        "runtime_scope": "EVIDENCE_UNET_PROJECTION_ONLY",
        "approved_by": args.approved_by,
        "approved_at": approved_at,
        "base_calibration_file_sha256": sha256_file(base_path),
        "v12_diagnostic_file_sha256": sha256_file(diagnostic_path),
        "v12_manifest_file_sha256": sha256_file(manifest_path),
        "left_composed_camera_frame_rotation_delta_deg": [float(v) for v in physical_delta[3:]],
        "translation_identifiability": "NOT_IDENTIFIABLE_FROM_PARALLEL_RAIL_TRACES",
        "physical_reprojection_residual": "NOT_AVAILABLE",
        "fit_metrics_px": diagnostic["metrics"]["fit_candidate"]["overall"],
        "reused_diagnostic_metrics_px": diagnostic["metrics"]["holdout_candidate"]["overall"],
        "claim_boundary": "RESEARCH_PROJECTION_PROXY_NOT_SURVEYED_OR_SAFETY_CALIBRATION",
    }

    output.mkdir(parents=True, exist_ok=False)
    incomplete = output / ".incomplete"
    incomplete.touch(exist_ok=False)
    calibration_output = output / "front_l_os2_calibration_research_v1.yaml"
    calibration_output.write_text(
        yaml.safe_dump(base, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    receipt = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_research_calibration_approval",
        "approval_status": RESEARCH_APPROVAL_STATUS,
        "runtime_scope": "EVIDENCE_UNET_PROJECTION_ONLY",
        "approved_by": args.approved_by,
        "approved_at": approved_at,
        "calibration_file": calibration_output.name,
        "calibration_file_sha256": sha256_file(calibration_output),
        "t_camera_from_os2_logical_sha256": transform_digest(candidate),
        "base_calibration_file_sha256": sha256_file(base_path),
        "v12_diagnostic_file_sha256": sha256_file(diagnostic_path),
        "v12_manifest_file_sha256": sha256_file(manifest_path),
        "v12_status_before_user_acceptance": diagnostic["status"],
        "rotation_only_delta_deg": [float(v) for v in physical_delta[3:]],
        "translation_policy": "CANONICAL_CAMERA_CENTER_PRESERVED; NO_TRANSLATION_ESTIMATE",
        "test_payload_access_count": 0,
        "limitations": [
            "parallel rail traces do not identify full 6-DoF translation",
            "one trace row was formally incomplete in the source v2 receipt",
            "development rows were reused and are not an independent holdout",
            "physical/surveyed reprojection residual is unavailable",
            "approval is restricted to research Evidence U-Net projection",
        ],
        "claim_boundary": "NOT_SURVEYED; NOT_OPERATIONAL; NOT_SAFETY_APPROVED",
    }
    receipt["logical_sha256"] = content_sha256(receipt)
    exclusive_write_json(output / "approval.json", receipt)
    manifest = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_research_calibration_package",
        "status": "PASS_HASH_BOUND_RESEARCH_CALIBRATION",
        "runtime_scope": "EVIDENCE_UNET_PROJECTION_ONLY",
        "files": {
            calibration_output.name: sha256_file(calibration_output),
            "approval.json": sha256_file(output / "approval.json"),
        },
        "source_files_unchanged": {
            str(base_path): sha256_file(base_path),
            str(diagnostic_path): sha256_file(diagnostic_path),
            str(manifest_path): sha256_file(manifest_path),
        },
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    incomplete.unlink()
    print(json.dumps({"output": str(output), **manifest}, indent=2))


if __name__ == "__main__":
    main()
