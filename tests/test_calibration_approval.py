import json
from pathlib import Path

import numpy as np

from final_warning.calibration_approval import (
    RESEARCH_APPROVAL_STATUS,
    load_research_approved_front_l_calibration,
    validate_rigid_transform,
)


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "outputs/calibration/front_l_os2_research_v1"


def test_research_calibration_is_hash_bound_and_rigid() -> None:
    calibration, receipt = load_research_approved_front_l_calibration(
        PACKAGE / "front_l_os2_calibration_research_v1.yaml",
        PACKAGE / "approval.json",
    )
    assert receipt["approval_status"] == RESEARCH_APPROVAL_STATUS
    expected = np.asarray(
        [
            [-0.007250986399909908, -0.9991596364098584, 0.04034159349222253, -0.057646535769492246],
            [0.037299713415876706, -0.04058482570983335, -0.9984796459123643, -0.4297853611488342],
            [0.9992778165128189, -0.00573523245646503, 0.03756264811378429, -1.00557180295606],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert np.allclose(calibration.t_camera_from_os2, expected, atol=1e-12, rtol=0.0)
    diagnostics = validate_rigid_transform(calibration.t_camera_from_os2)
    assert abs(diagnostics["rotation_determinant"] - 1.0) < 1e-10


def test_receipt_preserves_research_only_limitations() -> None:
    receipt = json.loads((PACKAGE / "approval.json").read_text(encoding="utf-8"))
    assert receipt["runtime_scope"] == "EVIDENCE_UNET_PROJECTION_ONLY"
    assert receipt["test_payload_access_count"] == 0
    assert "NOT_SURVEYED" in receipt["claim_boundary"]
    assert len(receipt["limitations"]) >= 4
