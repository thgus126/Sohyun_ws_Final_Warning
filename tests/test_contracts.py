import pytest

from final_warning.contracts import AlarmDecision, GeometryApproval, ObjectClass, WarningOutput, fail_closed_output


def test_fail_closed_both_missing() -> None:
    value = fail_closed_output(0.0, 0.0)
    assert value.alarm is AlarmDecision.ON
    assert value.object_class is ObjectClass.UNKNOWN_OBSTACLE
    assert value.reason == "INSUFFICIENT_SENSOR_AVAILABILITY"


def test_unapproved_cannot_assert_safe() -> None:
    with pytest.raises(ValueError, match="unapproved geometry"):
        WarningOutput(AlarmDecision.OFF, ObjectClass.NONE, None, None, 1.0, 1.0, "NO_CORE_INTRUSION")


def test_approved_safe_format() -> None:
    value = WarningOutput(AlarmDecision.OFF, ObjectClass.NONE, None, None, 0.96, 0.98, "NO_CORE_INTRUSION", geometry_approval=GeometryApproval.APPROVED)
    assert value.render() == "ALARM=OFF; OBJECT=NONE; POSITION_OS2_M=NA; RANGE_M=NA; CAMERA_AVAIL=0.96; LIDAR_AVAIL=0.98; REASON=NO_CORE_INTRUSION"

