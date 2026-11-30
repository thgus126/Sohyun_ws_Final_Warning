"""Versioned output contracts and fixed-format rendering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
from typing import Any


class ObjectClass(str, Enum):
    PERSON = "PERSON"
    CAR = "CAR"
    UNKNOWN_OBSTACLE = "UNKNOWN_OBSTACLE"
    NONE = "NONE"


class AlarmDecision(str, Enum):
    ON = "ON"
    OFF = "OFF"


class GeometryApproval(str, Enum):
    APPROVED = "APPROVED"
    DRAFT_UNAPPROVED = "DRAFT_UNAPPROVED"


@dataclass(frozen=True)
class WarningOutput:
    alarm: AlarmDecision
    object_class: ObjectClass
    position_os2_m: tuple[float, float, float] | None
    range_m: float | None
    camera_availability: float
    lidar_availability: float
    reason: str
    object_id: str | None = None
    geometry_approval: GeometryApproval = GeometryApproval.DRAFT_UNAPPROVED
    schema_version: int = 1

    def __post_init__(self) -> None:
        for name, value in (("camera_availability", self.camera_availability), ("lidar_availability", self.lidar_availability)):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0,1]")
        if self.alarm is AlarmDecision.OFF and self.object_class is not ObjectClass.NONE:
            raise ValueError("ALARM=OFF requires OBJECT=NONE")
        if self.alarm is AlarmDecision.OFF and (self.camera_availability == 0.0 or self.lidar_availability == 0.0):
            raise ValueError("sensor loss is fail-closed and cannot produce ALARM=OFF")
        if self.position_os2_m is not None:
            if len(self.position_os2_m) != 3 or not all(math.isfinite(v) for v in self.position_os2_m):
                raise ValueError("position_os2_m must contain three finite values")
        if self.range_m is not None and (not math.isfinite(self.range_m) or self.range_m < 0.0):
            raise ValueError("range_m must be finite and nonnegative")
        if self.geometry_approval is GeometryApproval.DRAFT_UNAPPROVED and self.alarm is AlarmDecision.OFF:
            raise ValueError("unapproved geometry cannot assert a safe ALARM=OFF")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["alarm"] = self.alarm.value
        value["object_class"] = self.object_class.value
        value["geometry_approval"] = self.geometry_approval.value
        value["position_os2_m"] = list(self.position_os2_m) if self.position_os2_m is not None else None
        return value

    def render(self) -> str:
        if self.position_os2_m is None:
            position = "UNAVAILABLE" if self.alarm is AlarmDecision.ON else "NA"
        else:
            position = "(" + ",".join(f"{value:.2f}" for value in self.position_os2_m) + ")"
        if self.range_m is None:
            range_text = "UNAVAILABLE" if self.alarm is AlarmDecision.ON else "NA"
        else:
            range_text = f"{self.range_m:.2f}"
        return (
            f"ALARM={self.alarm.value}; OBJECT={self.object_class.value}; "
            f"POSITION_OS2_M={position}; RANGE_M={range_text}; "
            f"CAMERA_AVAIL={self.camera_availability:.2f}; "
            f"LIDAR_AVAIL={self.lidar_availability:.2f}; REASON={self.reason}"
        )


def fail_closed_output(camera_available: float, lidar_available: float) -> WarningOutput:
    if lidar_available <= 0.0 and camera_available <= 0.0:
        reason = "INSUFFICIENT_SENSOR_AVAILABILITY"
    elif lidar_available <= 0.0:
        reason = "LIDAR_UNAVAILABLE"
    else:
        raise ValueError("fail_closed_output is only for unavailable LiDAR")
    return WarningOutput(
        alarm=AlarmDecision.ON,
        object_class=ObjectClass.UNKNOWN_OBSTACLE,
        position_os2_m=None,
        range_m=None,
        camera_availability=camera_available,
        lidar_availability=lidar_available,
        reason=reason,
    )
