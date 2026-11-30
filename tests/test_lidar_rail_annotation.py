from __future__ import annotations

import pytest

from final_warning.lidar_rail_annotation import SCHEMA_ID, validate_submission


def _protocol():
    return {"protocol_id": "p", "logical_sha256": "h", "required_confirmations": ["actual_pair", "straight", "span", "research"]}


def _submission():
    rail0 = [[float(x), 3.0 - .3 * x] for x in (2, 4, 6, 8, 10, 12)]
    rail1 = [[float(x), 4.4 - .3 * x] for x in (2, 4, 6, 8, 10, 12)]
    return {
        "schema": SCHEMA_ID, "protocol_id": "p", "protocol_sha256": "h",
        "reviewer_id": "reviewer", "decision": "ACCEPTED_RAIL_ANNOTATION",
        "annotations": {"rail0_os2_xy_m": rail0, "rail1_os2_xy_m": rail1},
        "confirmations": {"actual_pair": True, "straight": True, "span": True, "research": True},
    }


def test_accepts_two_long_parallel_annotations() -> None:
    result = validate_submission(_protocol(), _submission())
    assert result["status"] == "VALID_ACCEPTED_ANNOTATION_NOT_GEOMETRY_APPROVAL"
    assert 1.3 < result["diagnostics"]["approximate_normal_separation_m"] < 1.4


def test_rejects_short_annotation() -> None:
    value = _submission()
    value["annotations"]["rail0_os2_xy_m"] = value["annotations"]["rail0_os2_xy_m"][:3]
    with pytest.raises(ValueError, match="at least"):
        validate_submission(_protocol(), value)


def test_explicit_rejection_requires_reason() -> None:
    value = _submission()
    value["decision"] = "REJECTED_CANNOT_IDENTIFY"
    value["reason"] = ""
    with pytest.raises(ValueError, match="reason"):
        validate_submission(_protocol(), value)
