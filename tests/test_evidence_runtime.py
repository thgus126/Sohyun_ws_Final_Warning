from pathlib import Path

import numpy as np
import pytest
import torch

from final_warning.calibration import FrontLCalibration
from final_warning.evidence_runtime import run_evidence_sidecar
from final_warning.evidence_unet import EvidenceUNet
from final_warning.lidar import Proposal
from final_warning.model import ModelOutput
from final_warning.projected_lidar import LidarRasterConfig


def _calibration() -> FrontLCalibration:
    matrix = np.asarray([[10.0, 0.0, 16.0], [0.0, 10.0, 16.0], [0.0, 0.0, 1.0]])
    return FrontLCalibration(
        source_path=Path("synthetic.yaml"),
        source_sha256="synthetic",
        raw_k=matrix,
        raw_d=np.zeros(5),
        rectified_k=matrix,
        raw_size_wh=(32, 32),
        rectified_size_wh=(32, 32),
        t_camera_from_os2=np.eye(4),
    )


def _output(fused_value: float, count: int = 1) -> ModelOutput:
    return ModelOutput(
        class_logits=torch.full((count, 3), fused_value),
        lidar_only_class_logits=torch.tensor([[0.0, 2.0, 0.0]]).repeat(count, 1),
        alarm_logit=torch.zeros(count),
        camera_availability=torch.ones(count),
        lidar_availability=torch.ones(count),
        sensor_attention=torch.zeros(count, 2),
        semantic_embedding=torch.zeros(count, 768),
        geometry_aux=torch.zeros(count, 6),
        fused_token=torch.full((count, 256), fused_value),
        camera_canonical=torch.full((count, 256), fused_value),
        lidar_canonical=torch.full((count, 256), 0.25),
    )


def _proposal() -> Proposal:
    return Proposal(
        proposal_id="p0",
        raw_indices=np.asarray([0], dtype=np.int64),
        center_os2_m=(0.0, 0.0, 2.0),
        range_m=2.0,
        extent_os2_m=(0.1, 0.1, 0.1),
        aabb_min_os2_m=(-0.05, -0.05, 1.95),
        aabb_max_os2_m=(0.05, 0.05, 2.05),
        point_count=1,
        quality=1.0,
    )


def _arguments(branch: EvidenceUNet, perception: ModelOutput) -> dict[str, object]:
    return {
        "branch": branch,
        "rectified_rgb": np.zeros((32, 32, 3), dtype=np.uint8),
        "points_xyzi": np.asarray([[0.0, 0.0, 2.0, 1.0]], dtype=np.float32),
        "calibration": _calibration(),
        "calibration_approval_status": "RESEARCH_ONLY",
        "perception_output": perception,
        "geometry_features": torch.zeros(1, 10),
        "proposals": [_proposal()],
        "zone_statuses": ["UNKNOWN"],
        "camera_availability_threshold": 0.15,
        "frame_camera_availability": 0.0,
        "frame_lidar_availability": 1.0,
        "raster_config": LidarRasterConfig(output_size_wh=(32, 32)),
        "camera_present": False,
        "lidar_present": True,
    }


def test_camera_missing_runtime_cannot_leak_fused_camera_token() -> None:
    torch.manual_seed(7)
    branch = EvidenceUNet(base_channels=8, attention_heads=4, dropout=0.0).eval()
    first = run_evidence_sidecar(**_arguments(branch, _output(1.0))).output.evidence_logits
    second = run_evidence_sidecar(**_arguments(branch, _output(99.0))).output.evidence_logits
    assert torch.equal(first, second)
    assert not first.requires_grad


def test_runtime_requires_eval_and_zero_proposal_frame_availability() -> None:
    branch = EvidenceUNet(base_channels=8, attention_heads=4, dropout=0.0)
    with pytest.raises(RuntimeError, match="eval mode"):
        run_evidence_sidecar(**_arguments(branch, _output(1.0)))

    branch.eval()
    arguments = _arguments(branch, _output(1.0, count=0))
    arguments.update({
        "points_xyzi": np.empty((0, 4), dtype=np.float32),
        "geometry_features": torch.empty((0, 10)),
        "proposals": [],
        "zone_statuses": [],
        "frame_camera_availability": None,
        "frame_lidar_availability": None,
    })
    with pytest.raises(ValueError, match="explicit frame-level"):
        run_evidence_sidecar(**arguments)


def test_runtime_rejects_nonfinite_camera_validity_hint() -> None:
    branch = EvidenceUNet(base_channels=8, attention_heads=4, dropout=0.0).eval()
    arguments = _arguments(branch, _output(1.0))
    arguments["camera_validity_hint"] = np.full((32, 32), np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="finite and in"):
        run_evidence_sidecar(**arguments)
