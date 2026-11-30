import torch

from final_warning.calibration import load_front_l_calibration
from final_warning.inference import infer_frame
from final_warning.model import AvailabilityAwareWarningModel
from final_warning.risk import draft_geometry


def test_missing_lidar_fails_closed_without_teacher_forward() -> None:
    calibration = load_front_l_calibration("/media/ave/T7/sohyun_ws/sohyun_rail_warning/configs/sohyun_calib.yaml")
    result = infer_frame(
        rgb=None,
        points_xyzi=None,
        frame_key="missing",
        calibration=calibration,
        geometry_config={},
        prompts={},
        risk_geometry=draft_geometry(),
        model=AvailabilityAwareWarningModel(),
        sam3=None,  # type: ignore[arg-type]
        siglip=None,  # type: ignore[arg-type]
        device=torch.device("cpu"),
        availability_threshold=0.15,
    )
    assert result.warnings[0].alarm.value == "ON"
    assert result.warnings[0].reason == "INSUFFICIENT_SENSOR_AVAILABILITY"
    assert result.deleted_proposal_count == 0
