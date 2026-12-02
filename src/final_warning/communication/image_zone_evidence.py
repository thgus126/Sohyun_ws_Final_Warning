"""Compact E0 and low-clutter E1 display helpers for human image zones.

The image masks are a display/research authority only.  Raw LiDAR support is
projected with the existing calibration, and any support-point overlap is
reported without inventing a score threshold.  No result from this module is
eligible to authorize an operational alarm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


ZONE_ORDER = {
    "ON_TRACK": 0,
    "CORE_ADJACENT": 1,
    "APPROACH_CAUTION": 2,
    "OUTSIDE": 3,
    "NOT_VISIBLE": 4,
}
RISK_ZONES = frozenset(("ON_TRACK", "CORE_ADJACENT", "APPROACH_CAUTION"))


@dataclass(frozen=True)
class ProjectedZoneAssignment:
    zone_display: str
    projected_support_point_count: int
    on_track_point_count: int
    core_outer_point_count: int
    caution_outer_point_count: int

    @property
    def selected_zone_point_count(self) -> int:
        if self.zone_display == "ON_TRACK":
            return self.on_track_point_count
        if self.zone_display == "CORE_ADJACENT":
            return self.core_outer_point_count
        if self.zone_display == "APPROACH_CAUTION":
            return self.caution_outer_point_count
        return 0

    def to_dict(self) -> dict[str, Any]:
        visible = self.projected_support_point_count
        return {
            "zone_display": self.zone_display,
            "projected_support_point_count": visible,
            "on_track_point_count": self.on_track_point_count,
            "core_outer_point_count": self.core_outer_point_count,
            "caution_outer_point_count": self.caution_outer_point_count,
            "selected_zone_point_count": self.selected_zone_point_count,
            "selected_zone_fraction_of_visible_support": (
                None if visible == 0 else self.selected_zone_point_count / visible
            ),
            "decision_rule": "ANY_PROJECTED_RAW_SUPPORT_POINT_WITH_NESTED_ZONE_PRECEDENCE",
        }


def classify_projected_support(
    uv_rectified_px: np.ndarray,
    in_image: np.ndarray,
    *,
    on_track_mask: np.ndarray,
    core_outer_mask: np.ndarray,
    caution_outer_mask: np.ndarray,
) -> ProjectedZoneAssignment:
    """Classify one proposal using exact raster-mask membership counts."""

    uv = np.asarray(uv_rectified_px, dtype=np.float64)
    visible = np.asarray(in_image, dtype=bool)
    masks = tuple(np.asarray(mask, dtype=bool) for mask in (
        on_track_mask, core_outer_mask, caution_outer_mask,
    ))
    if uv.ndim != 2 or uv.shape[1] != 2 or visible.shape != (len(uv),):
        raise ValueError("uv must be [N,2] and in_image must be [N]")
    if any(mask.shape != masks[0].shape for mask in masks[1:]):
        raise ValueError("nested image-zone masks have different shapes")
    if not np.all(~masks[0] | masks[1]) or not np.all(~masks[1] | masks[2]):
        raise ValueError("image-zone masks are not nested")
    height, width = masks[0].shape
    finite_visible = visible & np.isfinite(uv).all(axis=1)
    points = np.rint(uv[finite_visible]).astype(np.int64)
    if len(points):
        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    counts = [
        int(mask[points[:, 1], points[:, 0]].sum()) if len(points) else 0
        for mask in masks
    ]
    if counts[0] > 0:
        zone = "ON_TRACK"
    elif counts[1] > 0:
        zone = "CORE_ADJACENT"
    elif counts[2] > 0:
        zone = "APPROACH_CAUTION"
    else:
        zone = "OUTSIDE" if len(points) else "NOT_VISIBLE"
    return ProjectedZoneAssignment(
        zone_display=zone,
        projected_support_point_count=int(len(points)),
        on_track_point_count=counts[0],
        core_outer_point_count=counts[1],
        caution_outer_point_count=counts[2],
    )


def _is_foreground(item: Mapping[str, Any]) -> bool:
    return str(item.get("physical_state")) != "STATIC_BACKGROUND"


def priority_objects(
    objects: Sequence[Mapping[str, Any]],
    *,
    maximum: int = 3,
) -> list[dict[str, Any]]:
    """Select foreground risk objects without using range as a ranking key."""

    if maximum < 0:
        raise ValueError("maximum must be non-negative")
    candidates = [
        dict(item) for item in objects
        if _is_foreground(item) and str(item.get("zone_display")) in RISK_ZONES
    ]
    candidates.sort(key=lambda item: (
        ZONE_ORDER[str(item["zone_display"])],
        -int(item.get("selected_zone_point_count", 0)),
        -int(item.get("raw_lidar_support_point_count", 0)),
        str(item.get("object_id", "")),
    ))
    return candidates[:maximum]


def established_tracked_objects(
    objects: Sequence[Mapping[str, Any]],
    *,
    tracked_by_detection_id: Mapping[str, Mapping[str, Any]],
    minimum_observations: int,
) -> list[dict[str, Any]]:
    """Select only image-zone risk objects with an established existing track.

    ``minimum_observations`` is supplied by the frozen temporal-tracker config;
    this helper does not introduce a new detection or confidence threshold.
    Classification remains the current-frame perception label.  Tracking is
    used only as a persistence/identity filter and never to delete the source
    object from the detail sidecar.
    """

    if minimum_observations < 2:
        raise ValueError("minimum_observations must be at least two")
    selected: list[dict[str, Any]] = []
    seen_tracks: set[str] = set()
    for value in objects:
        item = dict(value)
        if not _is_foreground(item) or str(item.get("zone_display")) not in RISK_ZONES:
            continue
        detection_id = str(item.get("detection_id", item.get("object_id", "")))
        tracked = tracked_by_detection_id.get(detection_id)
        if tracked is None:
            continue
        track_id = tracked.get("track_id")
        event_id = tracked.get("event_id")
        motion = tracked.get("motion", {})
        sample_count = int(motion.get("sample_count") or 0)
        if not track_id or not event_id or sample_count < minimum_observations:
            continue
        track_id = str(track_id)
        if track_id in seen_tracks:
            raise ValueError(f"duplicate established track in one frame: {track_id}")
        seen_tracks.add(track_id)
        item.update({
            "track_id": track_id,
            "event_id": str(event_id),
            "motion": dict(motion),
            "tracking": dict(tracked.get("tracking", {})),
            "tracking_validation_status": tracked.get("validation", {}).get(
                "track_validation_status", "DRAFT_UNVALIDATED_NO_TRACK_GROUND_TRUTH"
            ),
            "selection_reason": "ESTABLISHED_EXISTING_TEMPORAL_TRACK_IN_IMAGE_RISK_ZONE",
        })
        selected.append(item)
    selected.sort(key=lambda item: (
        ZONE_ORDER[str(item["zone_display"])],
        str(item.get("label", "UNKNOWN_OBSTACLE")),
        str(item["track_id"]),
    ))
    return selected


def build_compact_e0(
    *,
    event_id: str,
    frame_id: str,
    observation_timestamp_ns: int,
    objects: Sequence[Mapping[str, Any]],
    detail_ref: Mapping[str, Any],
    camera_status: str = "AVAILABLE_CALIBRATION_UNVERIFIED",
    lidar_status: str = "AVAILABLE",
    selected_objects: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the fixed minimal transmission record and keep detail external."""

    priority = (
        priority_objects(objects, maximum=3)
        if selected_objects is None
        else [dict(item) for item in selected_objects]
    )
    if len(priority) > 3:
        raise ValueError("e0_alarm_core.compact.v1 permits at most three objects")
    foreground = [dict(item) for item in objects if _is_foreground(item)]
    core_count = sum(
        str(item.get("zone_display")) in {"ON_TRACK", "CORE_ADJACENT"}
        for item in foreground
    )
    approach_count = sum(
        str(item.get("zone_display")) == "APPROACH_CAUTION"
        for item in foreground
    )
    compact_priority = []
    for rank, item in enumerate(priority, start=1):
        compact_priority.append({
            "rank": rank,
            "class": item.get("label", "UNKNOWN_OBSTACLE"),
            "range_m": (
                None if item.get("range_m") is None
                else round(float(item["range_m"]), 1)
            ),
            "zone_display": item["zone_display"],
            "classification_path": item.get("classification_path", "UNKNOWN"),
            "geometry_status": item.get(
                "geometry_status", "DRAFT_IMAGE_ZONE_PROJECTION_UNVERIFIED"
            ),
        })
    risk_present = bool(core_count or approach_count)
    return {
        "schema": "e0_alarm_core.compact.v1",
        "event_id": event_id,
        "frame_id": frame_id,
        "observation_timestamp_ns": int(observation_timestamp_ns),
        "alert": {
            "state": "DRAFT_RISK_PRESENT" if risk_present else "NO_DRAFT_RISK_VISIBLE",
            "operational_alarm_authorized": False,
            "reason": "HUMAN_IMAGE_ZONE_RAW_LIDAR_PROJECTION_DIAGNOSTIC",
        },
        "sensor_status": {
            "camera": camera_status,
            "lidar": lidar_status,
        },
        "summary": {
            "priority_object_count": len(compact_priority),
            "draft_core_object_count": int(core_count),
            "draft_approach_object_count": int(approach_count),
        },
        "priority_objects": compact_priority,
        "followup_available": ["E1", "E2", "E3", "E4"],
        "detail_ref": dict(detail_ref),
        "claim_boundary": (
            "Research-only image-zone projection. Existing calibv2 and human pixel traces "
            "are unapproved for metric or operational railway-safety decisions."
        ),
    }


def render_compact_driver_bev(
    *,
    priority: Sequence[Mapping[str, Any]],
    supports_xy_by_object_id: Mapping[str, np.ndarray],
    suppressed_static_background_count: int,
    selection_mode: str = "PRIORITY_TOP3",
) -> tuple[bytes, dict[str, Any]]:
    """Render a low-clutter raw-LiDAR top view.

    In ``ESTABLISHED_TRACKS_ONLY`` mode every supplied object is rendered and
    no TOP-k selection is performed here.  Semantic pictograms are symbolic
    views of perception labels; the coloured hull remains the measured raw
    LiDAR XY support.
    """

    import cv2

    if selection_mode not in {"PRIORITY_TOP3", "ESTABLISHED_TRACKS_ONLY"}:
        raise ValueError(f"unsupported selection mode: {selection_mode}")
    selected = list(priority[:3] if selection_mode == "PRIORITY_TOP3" else priority)
    supports = []
    for item in selected:
        value = np.asarray(supports_xy_by_object_id[str(item["object_id"])], dtype=np.float64)
        if value.ndim != 2 or value.shape[1] != 2 or not np.isfinite(value).all():
            raise ValueError("priority raw LiDAR support must be finite [N,2]")
        supports.append(value)
    canvas_h, canvas_w = max(800, 165 + len(selected) * 170 + 100), 1280
    map_left, map_top, map_right, map_bottom = 55, 90, 850, canvas_h - 55
    canvas = np.full((canvas_h, canvas_w, 3), 247, dtype=np.uint8)
    cv2.rectangle(canvas, (map_left, map_top), (map_right, map_bottom), (215, 220, 225), -1)

    if supports:
        all_xy = np.concatenate(supports, axis=0)
        minimum = all_xy.min(axis=0)
        maximum = all_xy.max(axis=0)
        span = np.maximum(maximum - minimum, 1e-6)
        padding = np.maximum(span * 0.12, 0.25)
        minimum -= padding
        maximum += padding
    else:
        minimum = np.asarray([0.0, -1.0])
        maximum = np.asarray([1.0, 1.0])

    def pixel(xy: np.ndarray) -> np.ndarray:
        x_span = max(float(maximum[0] - minimum[0]), 1e-6)
        y_span = max(float(maximum[1] - minimum[1]), 1e-6)
        px = map_left + (xy[:, 1] - minimum[1]) / y_span * (map_right - map_left)
        py = map_bottom - (xy[:, 0] - minimum[0]) / x_span * (map_bottom - map_top)
        return np.rint(np.column_stack((px, py))).astype(np.int32)

    # OpenCV uses BGR.  These match the human image-zone convention:
    # blue=between rails, red=core side band, orange=caution band.
    zone_colours = {
        "ON_TRACK": (235, 99, 37),
        "CORE_ADJACENT": (38, 38, 220),
        "APPROACH_CAUTION": (0, 145, 245),
    }
    cv2.putText(canvas, "E1  LiDAR-only DRIVER BEV", (36, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (25, 25, 25), 2, cv2.LINE_AA)
    subtitle = (
        "ESTABLISHED TRACKS IN IMAGE RISK ZONES ONLY"
        if selection_mode == "ESTABLISHED_TRACKS_ONLY"
        else "NEW FOREGROUND / TOP 3 ONLY"
    )
    cv2.putText(canvas, subtitle, (36, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 80, 80), 1, cv2.LINE_AA)
    ribbon = (("TRACK", "ON_TRACK"), ("CORE", "CORE_ADJACENT"), ("CAUTION", "APPROACH_CAUTION"))
    for index, (name, zone) in enumerate(ribbon):
        x0 = 510 + index * 112
        cv2.rectangle(canvas, (x0, 28), (x0 + 102, 61), zone_colours[zone], -1)
        cv2.putText(canvas, name, (x0 + 10, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.arrowedLine(canvas, (map_left + 40, map_bottom - 35), (map_left + 40, map_top + 35), (65, 65, 65), 3, cv2.LINE_AA, tipLength=0.04)
    cv2.putText(canvas, "FORWARD", (map_left + 52, map_top + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (65, 65, 65), 1, cv2.LINE_AA)
    cv2.putText(canvas, "LEFT", (map_left + 8, map_bottom - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (85, 85, 85), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RIGHT", (map_right - 55, map_bottom - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (85, 85, 85), 1, cv2.LINE_AA)

    def draw_semantic_glyph(centre: tuple[int, int], label: str) -> str:
        """Draw a pictogram, never a claimed measured silhouette."""
        x, y = centre
        ink = (255, 255, 255)
        outline = (35, 35, 35)
        normalized = label.replace("_OBSTACLE", "")
        if normalized == "PERSON":
            cv2.circle(canvas, (x, y - 11), 6, ink, -1, cv2.LINE_AA)
            cv2.line(canvas, (x, y - 4), (x, y + 11), ink, 3, cv2.LINE_AA)
            cv2.line(canvas, (x - 9, y + 1), (x + 9, y + 1), ink, 3, cv2.LINE_AA)
            cv2.line(canvas, (x, y + 10), (x - 8, y + 21), ink, 3, cv2.LINE_AA)
            cv2.line(canvas, (x, y + 10), (x + 8, y + 21), ink, 3, cv2.LINE_AA)
            return "PERSON_PICTOGRAM"
        if normalized == "CAR":
            cv2.rectangle(canvas, (x - 19, y - 8), (x + 19, y + 10), ink, -1, cv2.LINE_AA)
            cv2.polylines(canvas, [np.asarray([[x - 12, y - 8], [x - 5, y - 16], [x + 10, y - 16], [x + 16, y - 8]], dtype=np.int32)], False, ink, 3, cv2.LINE_AA)
            cv2.circle(canvas, (x - 12, y + 12), 4, outline, -1, cv2.LINE_AA)
            cv2.circle(canvas, (x + 12, y + 12), 4, outline, -1, cv2.LINE_AA)
            return "CAR_PICTOGRAM"
        diamond = np.asarray([[x, y - 17], [x + 17, y], [x, y + 17], [x - 17, y]], dtype=np.int32)
        cv2.fillConvexPoly(canvas, diamond, ink, cv2.LINE_AA)
        cv2.putText(canvas, "?", (x - 5, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.62, outline, 2, cv2.LINE_AA)
        return "UNKNOWN_PICTOGRAM"

    rendered = []
    glyphs: dict[str, str] = {}
    for _display_index, (item, support) in enumerate(zip(selected, supports), start=1):
        points = pixel(support)
        colour = zone_colours[str(item["zone_display"])]
        layer = canvas.copy()
        if len(points) >= 3:
            hull = cv2.convexHull(points)
            cv2.fillConvexPoly(layer, hull, colour, cv2.LINE_AA)
            cv2.addWeighted(layer, 0.58, canvas, 0.42, 0.0, canvas)
            cv2.polylines(canvas, [hull], True, colour, 4, cv2.LINE_AA)
        else:
            for point in points:
                cv2.circle(canvas, tuple(point), 8, colour, -1, cv2.LINE_AA)
        centre = np.rint(points.mean(axis=0)).astype(int)
        label = str(item.get("label", "UNKNOWN_OBSTACLE"))
        glyphs[str(item["object_id"])] = draw_semantic_glyph(tuple(centre), label)
        cv2.putText(canvas, label.replace("_OBSTACLE", ""), (centre[0] + 24, centre[1] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, colour, 2, cv2.LINE_AA)
        rendered.append(str(item["object_id"]))

    panel_x = 890
    panel_title = "TRACKED OBJECTS" if selection_mode == "ESTABLISHED_TRACKS_ONLY" else "PRIORITY"
    cv2.putText(canvas, panel_title, (panel_x, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2, cv2.LINE_AA)
    zone_names = {
        "ON_TRACK": "ON TRACK",
        "CORE_ADJACENT": "CORE SIDE",
        "APPROACH_CAUTION": "CAUTION",
    }
    for display_index, item in enumerate(selected, start=1):
        y = 165 + (display_index - 1) * 170
        colour = zone_colours[str(item["zone_display"])]
        cv2.rectangle(canvas, (panel_x, y), (1245, y + 138), (255, 255, 255), -1)
        cv2.rectangle(canvas, (panel_x, y), (panel_x + 10, y + 138), colour, -1)
        label = str(item.get("label", "UNKNOWN_OBSTACLE")).replace("_OBSTACLE", "")
        cv2.putText(canvas, label, (panel_x + 25, y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.64, colour, 2, cv2.LINE_AA)
        cv2.putText(canvas, zone_names[str(item["zone_display"])], (panel_x + 25, y + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.72, colour, 2, cv2.LINE_AA)
        path = str(item.get("classification_path", "UNKNOWN")).replace("CAMERA_LIDAR_FUSION", "RGB+LiDAR").replace("LIDAR_ONLY", "LiDAR-only")
        cv2.putText(canvas, path, (panel_x + 25, y + 116), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 80, 80), 1, cv2.LINE_AA)
        if selection_mode == "ESTABLISHED_TRACKS_ONLY":
            cv2.putText(canvas, "glyph=semantic / hull=measured LiDAR", (panel_x + 25, y + 134), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (95, 95, 95), 1, cv2.LINE_AA)

    footer_y = canvas_h - 90
    footer = f"static background hidden: {int(suppressed_static_background_count)} | range not ranked"
    cv2.putText(canvas, footer, (890, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (75, 75, 75), 1, cv2.LINE_AA)
    cv2.putText(canvas, "DRAFT image-zone projection / alarm not authorized", (890, footer_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (35, 35, 180), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError("failed to encode compact E1 driver BEV")
    return encoded.tobytes(), {
        "schema": "e1_driver_compact_render.v2",
        "selection_mode": selection_mode,
        "rendered_object_ids": rendered,
        "rendered_object_count": len(rendered),
        "maximum_object_count": 3 if selection_mode == "PRIORITY_TOP3" else None,
        "top_k_truncation_applied": selection_mode == "PRIORITY_TOP3",
        "semantic_glyphs": glyphs,
        "semantic_glyphs_are_measured_shapes": False,
        "measured_shape_source": "RAW_LIDAR_XY_SUPPORT_CONVEX_HULL",
        "static_background_suppressed_count": int(suppressed_static_background_count),
        "distance_used_for_ranking": False,
        "camera_pixels_rendered": False,
        "raw_lidar_xy_support_rendered": True,
        "zone_source": "HUMAN_IMAGE_TRACE_MASK_V2_PROJECTED_WITH_EXISTING_CALIBV2",
        "operational_alarm_authorized": False,
    }


def render_tracked_driver_zone_map(
    *,
    tracked_objects: Sequence[Mapping[str, Any]],
    projected_uv_by_object_id: Mapping[str, np.ndarray],
    on_track_mask: np.ndarray,
    core_outer_mask: np.ndarray,
    caution_outer_mask: np.ndarray,
    fitted_rails_pixel_xy: Sequence[Sequence[Sequence[float]]],
    suppressed_static_background_count: int,
) -> tuple[bytes, dict[str, Any]]:
    """Render a clean camera-plane LiDAR map over the human rail zones.

    No RGB pixels are rendered.  The background bands and rail lines come from
    the fixed-camera human trace artifact, while object hulls come from raw
    LiDAR support projected through the existing calibration.  Consequently
    this is a display projection, not a metric BEV or an approved ground zone.
    """

    import cv2

    track = np.asarray(on_track_mask, dtype=bool)
    core = np.asarray(core_outer_mask, dtype=bool)
    caution = np.asarray(caution_outer_mask, dtype=bool)
    if track.shape != core.shape or core.shape != caution.shape:
        raise ValueError("image-zone masks must have identical shapes")
    if not np.all(~track | core) or not np.all(~core | caution):
        raise ValueError("image-zone masks are not nested")
    height, width = track.shape
    if len(fitted_rails_pixel_xy) != 2:
        raise ValueError("exactly two fitted image rails are required")

    map_left, map_top = 36, 90
    map_width = 850
    map_height = int(round(map_width * height / width))
    map_bottom = map_top + map_height
    canvas_h = max(800, map_bottom + 34, 165 + len(tracked_objects) * 170 + 100)
    canvas_w = 1280
    canvas = np.full((canvas_h, canvas_w, 3), 246, dtype=np.uint8)
    map_image = np.full((map_height, map_width, 3), (47, 52, 59), dtype=np.uint8)

    zone_colours = {
        "ON_TRACK": (235, 99, 37),
        "CORE_ADJACENT": (38, 38, 220),
        "APPROACH_CAUTION": (0, 145, 245),
    }
    resized = {
        "ON_TRACK": cv2.resize(track.astype(np.uint8), (map_width, map_height), interpolation=cv2.INTER_NEAREST) > 0,
        "CORE_ADJACENT": cv2.resize(core.astype(np.uint8), (map_width, map_height), interpolation=cv2.INTER_NEAREST) > 0,
        "APPROACH_CAUTION": cv2.resize(caution.astype(np.uint8), (map_width, map_height), interpolation=cv2.INTER_NEAREST) > 0,
    }
    exclusive_masks = {
        "APPROACH_CAUTION": resized["APPROACH_CAUTION"] & ~resized["CORE_ADJACENT"],
        "CORE_ADJACENT": resized["CORE_ADJACENT"] & ~resized["ON_TRACK"],
        "ON_TRACK": resized["ON_TRACK"],
    }
    alpha_by_zone = {"APPROACH_CAUTION": 0.34, "CORE_ADJACENT": 0.42, "ON_TRACK": 0.52}
    for zone in ("APPROACH_CAUTION", "CORE_ADJACENT", "ON_TRACK"):
        mask = exclusive_masks[zone]
        colour = np.asarray(zone_colours[zone], dtype=np.float64)
        base = map_image[mask].astype(np.float64)
        alpha = alpha_by_zone[zone]
        map_image[mask] = np.rint(base * (1.0 - alpha) + colour * alpha).astype(np.uint8)
        contours, _ = cv2.findContours(
            resized[zone].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(map_image, contours, -1, zone_colours[zone], 2, cv2.LINE_AA)

    def map_point(point: Sequence[float]) -> tuple[int, int]:
        return (
            int(round(float(point[0]) / max(width - 1, 1) * (map_width - 1))),
            int(round(float(point[1]) / max(height - 1, 1) * (map_height - 1))),
        )

    for rail in fitted_rails_pixel_xy:
        if len(rail) != 2:
            raise ValueError("each fitted rail must contain two endpoints")
        p0, p1 = map_point(rail[0]), map_point(rail[1])
        cv2.line(map_image, p0, p1, (15, 18, 22), 8, cv2.LINE_AA)
        cv2.line(map_image, p0, p1, (245, 245, 245), 3, cv2.LINE_AA)

    def draw_glyph(target: np.ndarray, centre: tuple[int, int], label: str) -> str:
        x, y = centre
        ink = (255, 255, 255)
        dark = (20, 24, 28)
        normalized = label.replace("_OBSTACLE", "")
        if normalized == "PERSON":
            cv2.circle(target, (x, y - 11), 6, ink, -1, cv2.LINE_AA)
            cv2.line(target, (x, y - 4), (x, y + 11), ink, 3, cv2.LINE_AA)
            cv2.line(target, (x - 9, y + 1), (x + 9, y + 1), ink, 3, cv2.LINE_AA)
            cv2.line(target, (x, y + 10), (x - 8, y + 21), ink, 3, cv2.LINE_AA)
            cv2.line(target, (x, y + 10), (x + 8, y + 21), ink, 3, cv2.LINE_AA)
            return "PERSON_PICTOGRAM"
        if normalized == "CAR":
            cv2.rectangle(target, (x - 19, y - 8), (x + 19, y + 10), ink, -1, cv2.LINE_AA)
            cv2.polylines(target, [np.asarray([[x - 12, y - 8], [x - 5, y - 16], [x + 10, y - 16], [x + 16, y - 8]], dtype=np.int32)], False, ink, 3, cv2.LINE_AA)
            cv2.circle(target, (x - 12, y + 12), 4, dark, -1, cv2.LINE_AA)
            cv2.circle(target, (x + 12, y + 12), 4, dark, -1, cv2.LINE_AA)
            return "CAR_PICTOGRAM"
        diamond = np.asarray([[x, y - 17], [x + 17, y], [x, y + 17], [x - 17, y]], dtype=np.int32)
        cv2.fillConvexPoly(target, diamond, ink, cv2.LINE_AA)
        cv2.putText(target, "?", (x - 5, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.62, dark, 2, cv2.LINE_AA)
        return "UNKNOWN_PICTOGRAM"

    rendered_ids: list[str] = []
    glyphs: dict[str, str] = {}
    projected_counts: dict[str, int] = {}
    for item in tracked_objects:
        object_id = str(item["object_id"])
        uv = np.asarray(projected_uv_by_object_id.get(object_id), dtype=np.float64)
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError(f"projected raw support must be [N,2]: {object_id}")
        finite = np.isfinite(uv).all(axis=1)
        visible = finite & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
        uv = uv[visible]
        projected_counts[object_id] = int(len(uv))
        if not len(uv):
            continue
        points = np.rint(np.column_stack((
            uv[:, 0] / max(width - 1, 1) * (map_width - 1),
            uv[:, 1] / max(height - 1, 1) * (map_height - 1),
        ))).astype(np.int32)
        colour = zone_colours[str(item["zone_display"])]
        layer = map_image.copy()
        if len(points) >= 3:
            hull = cv2.convexHull(points)
            cv2.fillConvexPoly(layer, hull, colour, cv2.LINE_AA)
            cv2.addWeighted(layer, 0.72, map_image, 0.28, 0.0, map_image)
            cv2.polylines(map_image, [hull], True, (255, 255, 255), 6, cv2.LINE_AA)
            cv2.polylines(map_image, [hull], True, colour, 3, cv2.LINE_AA)
        else:
            for point in points:
                cv2.circle(map_image, tuple(point), 8, colour, -1, cv2.LINE_AA)
        centre_array = np.rint(np.median(points, axis=0)).astype(int)
        centre = (int(centre_array[0]), int(centre_array[1]))
        label = str(item.get("label", "UNKNOWN_OBSTACLE"))
        glyphs[object_id] = draw_glyph(map_image, centre, label)
        cv2.putText(map_image, label.replace("_OBSTACLE", ""), (centre[0] + 27, centre[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(map_image, label.replace("_OBSTACLE", ""), (centre[0] + 27, centre[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, colour, 1, cv2.LINE_AA)
        rendered_ids.append(object_id)

    canvas[map_top:map_bottom, map_left:map_left + map_width] = map_image
    cv2.putText(canvas, "E1  LiDAR DRIVER ZONE MAP", (36, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.84, (24, 28, 33), 2, cv2.LINE_AA)
    cv2.putText(canvas, "NO RGB / HUMAN RAIL ZONES + PROJECTED RAW LiDAR", (36, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (83, 89, 96), 1, cv2.LINE_AA)
    ribbon = (("TRACK", "ON_TRACK"), ("CORE", "CORE_ADJACENT"), ("CAUTION", "APPROACH_CAUTION"))
    for index, (name, zone) in enumerate(ribbon):
        x0 = 540 + index * 112
        cv2.rectangle(canvas, (x0, 23), (x0 + 102, 56), zone_colours[zone], -1)
        cv2.putText(canvas, name, (x0 + 10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

    panel_x = 925
    cv2.putText(canvas, "TRACKED OBJECTS", (panel_x, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (25, 25, 25), 2, cv2.LINE_AA)
    zone_names = {"ON_TRACK": "ON TRACK", "CORE_ADJACENT": "CORE SIDE", "APPROACH_CAUTION": "CAUTION"}
    for index, item in enumerate(tracked_objects):
        y = 154 + index * 170
        zone = str(item["zone_display"])
        colour = zone_colours[zone]
        cv2.rectangle(canvas, (panel_x, y), (1248, y + 138), (255, 255, 255), -1)
        cv2.rectangle(canvas, (panel_x, y), (panel_x + 10, y + 138), colour, -1)
        label = str(item.get("label", "UNKNOWN_OBSTACLE")).replace("_OBSTACLE", "")
        cv2.putText(canvas, label, (panel_x + 25, y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.63, colour, 2, cv2.LINE_AA)
        cv2.putText(canvas, zone_names[zone], (panel_x + 25, y + 76), cv2.FONT_HERSHEY_SIMPLEX, 0.67, colour, 2, cv2.LINE_AA)
        path = str(item.get("classification_path", "UNKNOWN")).replace("CAMERA_LIDAR_FUSION", "RGB+LiDAR").replace("LIDAR_ONLY", "LiDAR-only")
        cv2.putText(canvas, path, (panel_x + 25, y + 106), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (78, 78, 78), 1, cv2.LINE_AA)
        point_text = f"projected LiDAR: {projected_counts.get(str(item['object_id']), 0)} pts"
        cv2.putText(canvas, point_text, (panel_x + 25, y + 129), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (95, 95, 95), 1, cv2.LINE_AA)

    footer_y = canvas_h - 58
    cv2.putText(canvas, f"static background hidden: {int(suppressed_static_background_count)}", (925, footer_y - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (75, 75, 75), 1, cv2.LINE_AA)
    cv2.putText(canvas, "DRAFT pixel-zone projection / alarm not authorized", (925, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (35, 35, 180), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError("failed to encode tracked driver zone map")
    return encoded.tobytes(), {
        "schema": "e1_driver_zone_map_render.v1",
        "selection_mode": "ESTABLISHED_TRACKS_ONLY",
        "rendered_object_ids": rendered_ids,
        "rendered_object_count": len(rendered_ids),
        "top_k_truncation_applied": False,
        "coordinate_system": "RECTIFIED_FRONT_L_PIXELS",
        "camera_rgb_pixels_rendered": False,
        "raw_lidar_support_projected": True,
        "calibration_projection_used": True,
        "zone_background_source": "HUMAN_IMAGE_TRACE_MASK_V2",
        "rail_line_source": "HUMAN_TRACE_TOTAL_LEAST_SQUARES_FITTED_RAIL_LINES",
        "metric_ground_plane_used": False,
        "semantic_glyphs": glyphs,
        "semantic_glyphs_are_measured_shapes": False,
        "projected_raw_support_point_counts": projected_counts,
        "static_background_suppressed_count": int(suppressed_static_background_count),
        "operational_alarm_authorized": False,
    }


def render_tracked_driver_topdown_map(
    *,
    tracked_objects: Sequence[Mapping[str, Any]],
    projected_uv_by_object_id: Mapping[str, np.ndarray],
    selected_zone_uv_by_object_id: Mapping[str, np.ndarray],
    image_size_wh: tuple[int, int],
    fitted_rails_pixel_xy: Sequence[Sequence[Sequence[float]]],
    nominal_gauge_m_ratio_only: float,
    core_margin_label_m: float,
    caution_margin_label_m: float,
    supported_geometry: Mapping[str, Any],
    suppressed_static_background_count: int,
    crossing_passage_polygon_pixel_xy: Sequence[Sequence[float]] | None = None,
    rail_outer_width_px: int = 22,
    rail_inner_width_px: int = 10,
    sleeper_width_px: int = 7,
) -> tuple[bytes, dict[str, Any]]:
    """Straighten the two human image rails into a top-down schematic.

    The vertical axis is normalized progress along the fitted image rails and
    the horizontal axis is local apparent rail-gap units.  It is deliberately
    not labelled as a metric BEV: the metre labels from the source artifact are
    ratios only, and no ground-plane or surveyed transform is introduced.
    """

    import cv2

    width, height = map(int, image_size_wh)
    if width <= 1 or height <= 1:
        raise ValueError("invalid image size")
    if len(tracked_objects) > 3:
        raise ValueError("DRIVER display supports at most three priority objects")
    if len(fitted_rails_pixel_xy) != 2:
        raise ValueError("exactly two fitted image rails are required")
    rail_outer_width_px = int(rail_outer_width_px)
    rail_inner_width_px = int(rail_inner_width_px)
    sleeper_width_px = int(sleeper_width_px)
    if not 0 < rail_inner_width_px < rail_outer_width_px:
        raise ValueError("rail widths must satisfy 0 < inner < outer")
    if sleeper_width_px <= 0:
        raise ValueError("sleeper width must be positive")
    gauge = float(nominal_gauge_m_ratio_only)
    core_ratio = float(core_margin_label_m) / gauge
    caution_ratio = float(caution_margin_label_m) / gauge
    if not 0.0 < core_ratio < caution_ratio:
        raise ValueError("zone ratios must satisfy 0 < core < caution")
    support_length_m = float(supported_geometry["common_length_m"])
    support_progress = np.asarray(
        supported_geometry["image_progress_interval"], dtype=np.float64
    )
    if (
        support_progress.shape != (2,)
        or not np.isfinite(support_progress).all()
        or not 0.0 <= support_progress[0] < support_progress[1] <= 1.0
        or support_length_m <= 0.0
    ):
        raise ValueError("invalid supported geometry display interval")

    rails = np.asarray(fitted_rails_pixel_xy, dtype=np.float64)
    if rails.shape != (2, 2, 2) or not np.isfinite(rails).all():
        raise ValueError("fitted rails must be finite [2,2,2]")

    def rail_y(rail: np.ndarray, u: np.ndarray) -> np.ndarray:
        denominator = rail[1, 0] - rail[0, 0]
        if abs(float(denominator)) < 1e-9:
            raise ValueError("fitted image rail cannot be vertical in this rectification")
        return rail[0, 1] + (u - rail[0, 0]) * (rail[1, 1] - rail[0, 1]) / denominator

    canvas_h, canvas_w = max(800, 165 + len(tracked_objects) * 170 + 100), 1280
    map_left, map_top, map_right, map_bottom = 55, 90, 855, canvas_h - 55
    map_width, map_height = map_right - map_left, map_bottom - map_top
    canvas = np.full((canvas_h, canvas_w, 3), 246, dtype=np.uint8)
    map_image = np.full((map_height, map_width, 3), (50, 55, 61), dtype=np.uint8)

    zone_colours = {
        "ON_TRACK": (235, 99, 37),
        "CORE_ADJACENT": (38, 38, 220),
        "APPROACH_CAUTION": (0, 145, 245),
    }
    behavior_colours = {
        "NORMAL_CROSSING": (64, 148, 55),
        "CROSSING_AT_RISK": (0, 145, 245),
        "TRACK_REMAINING_EXPECTED": (38, 38, 220),
        "UNKNOWN": (142, 146, 151),
    }
    lateral_min = -caution_ratio - 0.28
    lateral_max = 1.0 + caution_ratio + 0.28

    # Reframe only the human-readable longitudinal display.  When an accepted
    # image polygon is present, it is *not* warped vertex-by-vertex into the
    # schematic: that would retain perspective as an oblique/trapezoidal BEV
    # passage.  Instead, find the longest image-x interval for which both rail
    # heads lie inside the polygon.  That interval supplies only passage
    # position/width; the DRIVER view renders it as a band perpendicular to the
    # straightened rails.  Raw image/LiDAR coordinates and every zone/motion
    # decision remain untouched.
    car_anchor_progresses: list[float] = []
    for item in tracked_objects:
        if str(item.get("label", "")).replace("_OBSTACLE", "") != "CAR":
            continue
        object_id = str(item["object_id"])
        anchor_uv = np.asarray(
            selected_zone_uv_by_object_id.get(object_id), dtype=np.float64
        )
        if anchor_uv.ndim != 2 or anchor_uv.shape[1] != 2 or not len(anchor_uv):
            anchor_uv = np.asarray(
                projected_uv_by_object_id.get(object_id), dtype=np.float64
            )
        if anchor_uv.ndim == 2 and anchor_uv.shape[1] == 2 and len(anchor_uv):
            finite_u = anchor_uv[:, 0][np.isfinite(anchor_uv[:, 0])]
            if len(finite_u):
                car_anchor_progresses.append(
                    float(np.median(finite_u) / float(width - 1))
                )
    crossing_reference_progress = (
        float(np.median(car_anchor_progresses))
        if car_anchor_progresses else 0.5
    )
    crossing_half_height_ratio = 0.115
    passage_raw_progress_interval: list[float] | None = None
    passage_source = "CAR_CENTRED_RECTANGLE_FALLBACK"
    passage_input_vertex_count = 0
    if crossing_passage_polygon_pixel_xy is not None:
        passage_uv = np.asarray(
            crossing_passage_polygon_pixel_xy, dtype=np.float64
        )
        if (
            passage_uv.ndim != 2
            or passage_uv.shape[1] != 2
            or len(passage_uv) < 3
            or not np.isfinite(passage_uv).all()
        ):
            raise ValueError("crossing passage polygon must be finite [N>=3,2]")
        passage_input_vertex_count = int(len(passage_uv))
        polygon = passage_uv.astype(np.float32)
        sample_u = np.arange(width, dtype=np.float64)
        rail_a = rail_y(rails[0], sample_u)
        rail_b = rail_y(rails[1], sample_u)
        both_rails_inside = np.asarray([
            (
                cv2.pointPolygonTest(polygon, (float(u), float(va)), False) >= 0.0
                and cv2.pointPolygonTest(polygon, (float(u), float(vb)), False) >= 0.0
            )
            for u, va, vb in zip(sample_u, rail_a, rail_b)
        ], dtype=bool)
        indices = np.flatnonzero(both_rails_inside)
        if not len(indices):
            raise ValueError(
                "accepted crossing polygon has no interval containing both fitted rails"
            )
        split_at = np.flatnonzero(np.diff(indices) > 1) + 1
        runs = np.split(indices, split_at)
        run = max(runs, key=lambda value: (len(value), -int(value[0])))
        if len(run) < 2:
            raise ValueError("accepted crossing polygon rail intersection is too short")
        passage_raw_progress_interval = [
            float(run[0]) / float(width - 1),
            float(run[-1]) / float(width - 1),
        ]
        crossing_reference_progress = float(np.mean(passage_raw_progress_interval))
        passage_source = (
            "HUMAN_ACCEPTED_POLYGON_RAIL_GAUGE_INTERSECTION_"
            "TO_PERPENDICULAR_BAND"
        )

    def lateral_x(value: float | np.ndarray) -> np.ndarray:
        return (np.asarray(value, dtype=np.float64) - lateral_min) / (lateral_max - lateral_min) * (map_width - 1)

    def raw_to_display_progress(value: float | np.ndarray) -> np.ndarray:
        return 0.5 + np.asarray(value, dtype=np.float64) - crossing_reference_progress

    def display_progress_y(value: float | np.ndarray) -> np.ndarray:
        return (1.0 - np.asarray(value, dtype=np.float64)) * (map_height - 1)

    def progress_y(value: float | np.ndarray) -> np.ndarray:
        return display_progress_y(raw_to_display_progress(value))

    def band(left: float, right: float, colour: tuple[int, int, int], alpha: float) -> None:
        x0 = int(round(float(lateral_x(left))))
        x1 = int(round(float(lateral_x(right))))
        layer = map_image.copy()
        cv2.rectangle(layer, (x0, 0), (x1, map_height - 1), colour, -1)
        cv2.addWeighted(layer, alpha, map_image, 1.0 - alpha, 0.0, map_image)
        cv2.line(map_image, (x0, 0), (x0, map_height - 1), colour, 2, cv2.LINE_AA)
        cv2.line(map_image, (x1, 0), (x1, map_height - 1), colour, 2, cv2.LINE_AA)

    band(-caution_ratio, 1.0 + caution_ratio, zone_colours["APPROACH_CAUTION"], 0.30)
    band(-core_ratio, 1.0 + core_ratio, zone_colours["CORE_ADJACENT"], 0.37)
    band(0.0, 1.0, zone_colours["ON_TRACK"], 0.50)

    passage_layer = map_image.copy()
    crossing_passage_polygon_int: np.ndarray | None = None
    if passage_raw_progress_interval is not None:
        passage_display_progress = raw_to_display_progress(
            np.asarray(passage_raw_progress_interval, dtype=np.float64)
        )
        passage_y_values = np.rint(
            display_progress_y(passage_display_progress)
        ).astype(np.int32)
        passage_y0 = int(np.clip(passage_y_values.min(), 0, map_height - 1))
        passage_y1 = int(np.clip(passage_y_values.max(), 0, map_height - 1))
        crossing_passage_polygon_int = np.asarray([
            [0, passage_y0],
            [map_width - 1, passage_y0],
            [map_width - 1, passage_y1],
            [0, passage_y1],
        ], dtype=np.int32)
        cv2.fillPoly(
            passage_layer, [crossing_passage_polygon_int],
            (112, 116, 121), cv2.LINE_AA,
        )
        passage_progress_interval = [
            float(np.clip(passage_display_progress.min(), 0.0, 1.0)),
            float(np.clip(passage_display_progress.max(), 0.0, 1.0)),
        ]
        label_x = int(np.clip(crossing_passage_polygon_int[:, 0].min() + 18, 0, map_width - 220))
        label_y = int(np.clip(crossing_passage_polygon_int[:, 1].min() + 26, 28, map_height - 8))
        passage_label_in_map = False
    else:
        passage_y0 = int(round(float(display_progress_y(0.5 + crossing_half_height_ratio))))
        passage_y1 = int(round(float(display_progress_y(0.5 - crossing_half_height_ratio))))
        cv2.rectangle(
            passage_layer, (0, passage_y0), (map_width - 1, passage_y1),
            (112, 116, 121), -1,
        )
        passage_progress_interval = [
            0.5 - crossing_half_height_ratio,
            0.5 + crossing_half_height_ratio,
        ]
        label_x, label_y = 18, passage_y0 + 26
        passage_label_in_map = True
    cv2.addWeighted(passage_layer, 0.58, map_image, 0.42, 0.0, map_image)
    if passage_label_in_map:
        cv2.putText(
            map_image, "CROSSING PASSAGE", (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (250, 250, 250), 2, cv2.LINE_AA,
        )

    rail_x = [int(round(float(lateral_x(0.0)))), int(round(float(lateral_x(1.0))))]
    for progress in np.linspace(0.04, 0.96, 13):
        y = int(round(float(display_progress_y(progress))))
        cv2.line(
            map_image,
            (rail_x[0] - rail_outer_width_px // 2, y),
            (rail_x[1] + rail_outer_width_px // 2, y),
            (75, 75, 78),
            sleeper_width_px,
            cv2.LINE_AA,
        )
    for x in rail_x:
        cv2.line(
            map_image, (x, 0), (x, map_height - 1),
            (18, 20, 24), rail_outer_width_px, cv2.LINE_AA,
        )
        cv2.line(
            map_image, (x, 0), (x, map_height - 1),
            (245, 245, 245), rail_inner_width_px, cv2.LINE_AA,
        )

    cv2.arrowedLine(map_image, (52, map_height - 45), (52, 42), (240, 240, 240), 4, cv2.LINE_AA, tipLength=0.045)
    cv2.putText(map_image, "FORWARD", (68, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(map_image, "LEFT", (12, map_height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(map_image, "RIGHT", (map_width - 64, map_height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 210, 210), 1, cv2.LINE_AA)

    def uv_to_schematic(uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = uv[:, 0]
        v = uv[:, 1]
        y0 = rail_y(rails[0], u)
        y1 = rail_y(rails[1], u)
        low = np.minimum(y0, y1)
        gap = np.abs(y1 - y0)
        finite = np.isfinite(uv).all(axis=1) & np.isfinite(gap) & (gap > 1e-6)
        lateral = np.full(len(uv), np.nan, dtype=np.float64)
        lateral[finite] = (v[finite] - low[finite]) / gap[finite]
        progress = u / float(width - 1)
        display_progress = raw_to_display_progress(progress)
        display = (
            finite & (u >= 0.0) & (u < width) & (v >= 0.0) & (v < height)
            & (lateral >= lateral_min) & (lateral <= lateral_max)
            & (display_progress >= 0.0) & (display_progress <= 1.0)
        )
        xy = np.column_stack((lateral_x(lateral), progress_y(progress)))
        return xy, display, lateral

    def draw_glyph(target: np.ndarray, centre: tuple[int, int], label: str) -> str:
        x, y = centre
        ink = (255, 255, 255)
        dark = (20, 24, 28)
        normalized = label.replace("_OBSTACLE", "")
        if normalized == "PERSON":
            cv2.circle(target, (x, y - 11), 6, ink, -1, cv2.LINE_AA)
            cv2.line(target, (x, y - 4), (x, y + 11), ink, 3, cv2.LINE_AA)
            cv2.line(target, (x - 9, y + 1), (x + 9, y + 1), ink, 3, cv2.LINE_AA)
            cv2.line(target, (x, y + 10), (x - 8, y + 21), ink, 3, cv2.LINE_AA)
            cv2.line(target, (x, y + 10), (x + 8, y + 21), ink, 3, cv2.LINE_AA)
            return "PERSON_PICTOGRAM"
        if normalized == "CAR":
            cv2.rectangle(target, (x - 19, y - 8), (x + 19, y + 10), ink, -1, cv2.LINE_AA)
            cv2.polylines(target, [np.asarray([[x - 12, y - 8], [x - 5, y - 16], [x + 10, y - 16], [x + 16, y - 8]], dtype=np.int32)], False, ink, 3, cv2.LINE_AA)
            cv2.circle(target, (x - 12, y + 12), 4, dark, -1, cv2.LINE_AA)
            cv2.circle(target, (x + 12, y + 12), 4, dark, -1, cv2.LINE_AA)
            return "CAR_PICTOGRAM"
        diamond = np.asarray([[x, y - 17], [x + 17, y], [x, y + 17], [x - 17, y]], dtype=np.int32)
        cv2.fillConvexPoly(target, diamond, ink, cv2.LINE_AA)
        cv2.putText(target, "?", (x - 5, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.62, dark, 2, cv2.LINE_AA)
        return "UNKNOWN_PICTOGRAM"

    rendered_ids: list[str] = []
    projected_counts: dict[str, int] = {}
    display_counts: dict[str, int] = {}
    zone_support_counts: dict[str, int] = {}
    displayed_zone_support_counts: dict[str, int] = {}
    glyphs: dict[str, str] = {}
    driver_zone_by_object_id: dict[str, str] = {}
    driver_display_zone_by_object_id: dict[str, str] = {}
    behavior_state_by_object_id: dict[str, str] = {}
    behavior_reason_by_object_id: dict[str, str] = {}
    geometry_supported_by_object_id: dict[str, bool] = {}
    footprint_point_counts: dict[str, int] = {}
    for item in tracked_objects:
        object_id = str(item["object_id"])
        uv = np.asarray(projected_uv_by_object_id.get(object_id), dtype=np.float64)
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError(f"projected raw support must be [N,2]: {object_id}")
        selected_uv = np.asarray(
            selected_zone_uv_by_object_id.get(object_id), dtype=np.float64
        )
        if selected_uv.ndim != 2 or selected_uv.shape[1] != 2:
            raise ValueError(f"selected zone support must be [N,2]: {object_id}")
        xy, display, _lateral = uv_to_schematic(uv)
        projected_counts[object_id] = int(len(uv))
        points = np.rint(xy[display]).astype(np.int32)
        display_counts[object_id] = int(len(points))
        if not len(points):
            continue
        zone = str(item["zone_display"])
        colour = zone_colours[zone]
        selected_xy, selected_display, _selected_lateral = uv_to_schematic(selected_uv)
        zone_points = np.rint(selected_xy[selected_display]).astype(np.int32)
        zone_support_counts[object_id] = int(len(selected_uv))
        displayed_zone_support_counts[object_id] = int(len(zone_points))
        anchor_uv = selected_uv if len(selected_uv) else uv
        anchor_progress = float(np.median(anchor_uv[:, 0]) / float(width - 1))
        geometry_supported = bool(
            support_progress[0] <= anchor_progress <= support_progress[1]
        )
        geometry_supported_by_object_id[object_id] = geometry_supported
        if not geometry_supported:
            driver_zone = "GEOMETRY UNKNOWN"
        elif zone in {"ON_TRACK", "CORE_ADJACENT"}:
            driver_zone = "INSIDE CORE"
        else:
            driver_zone = "CAUTION"
        driver_zone_by_object_id[object_id] = driver_zone
        display_anchor_progress = float(raw_to_display_progress(anchor_progress))
        if crossing_passage_polygon_int is not None:
            passage_points = zone_points if len(zone_points) else points
            in_crossing_passage = any(
                cv2.pointPolygonTest(
                    crossing_passage_polygon_int,
                    (float(point[0]), float(point[1])),
                    False,
                ) >= 0.0
                for point in passage_points
            )
        else:
            in_crossing_passage = bool(
                abs(display_anchor_progress - 0.5) <= crossing_half_height_ratio
            )
        if in_crossing_passage:
            driver_display_zone = "CROSSING PASSAGE"
        elif zone in {"ON_TRACK", "CORE_ADJACENT"}:
            driver_display_zone = "INSIDE CORE"
        else:
            driver_display_zone = "CAUTION"
        driver_display_zone_by_object_id[object_id] = driver_display_zone
        behavior = item.get("crossing_behavior")
        if not isinstance(behavior, Mapping):
            raise ValueError(f"tracked object lacks crossing behavior: {object_id}")
        behavior_state = str(behavior.get("behavior_state", "UNKNOWN"))
        behavior_reason = str(behavior.get("reason", "TRACKING_UNCERTAIN"))
        if behavior_state not in behavior_colours:
            raise ValueError(f"unsupported crossing behavior: {behavior_state}")
        behavior_state_by_object_id[object_id] = behavior_state
        behavior_reason_by_object_id[object_id] = behavior_reason
        display_colour = behavior_colours[behavior_state]
        for point in points:
            cv2.circle(map_image, tuple(point), 3, (188, 192, 197), -1, cv2.LINE_AA)
        if len(points) >= 3:
            footprint = cv2.convexHull(points)
            cv2.polylines(map_image, [footprint], True, display_colour, 2, cv2.LINE_AA)
            footprint_point_counts[object_id] = int(len(footprint))
        else:
            footprint_point_counts[object_id] = int(len(points))
        for point in zone_points:
            cv2.circle(map_image, tuple(point), 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(map_image, tuple(point), 5, display_colour, -1, cv2.LINE_AA)
        anchor_points = zone_points if len(zone_points) else points
        centre_array = np.rint(np.median(anchor_points, axis=0)).astype(int)
        centre = (int(centre_array[0]), int(centre_array[1]))
        label = str(item.get("label", "UNKNOWN_OBSTACLE"))
        glyphs[object_id] = draw_glyph(map_image, centre, label)
        map_label = f"{label.replace('_OBSTACLE', '')} / {behavior_state}"
        cv2.putText(map_image, map_label, (centre[0] + 27, centre[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(map_image, map_label, (centre[0] + 27, centre[1] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, display_colour, 1, cv2.LINE_AA)
        cv2.putText(map_image, behavior_reason, (centre[0] + 27, centre[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(map_image, behavior_reason, (centre[0] + 27, centre[1] + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.34, display_colour, 1, cv2.LINE_AA)
        rendered_ids.append(object_id)

    canvas[map_top:map_bottom, map_left:map_right] = map_image
    cv2.putText(canvas, "E1  CROSSING BEHAVIOR", (36, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (24, 28, 33), 2, cv2.LINE_AA)
    subtitle = (
        "GRAY = RAIL-PERPENDICULAR CROSSING PASSAGE / SCHEMATIC / NOT METRIC"
        if crossing_passage_polygon_int is not None
        else "LiDAR DRIVER BEV / CLASS + STATE + REASON / NOT A METRIC BEV"
    )
    cv2.putText(canvas, subtitle, (36, 69), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (83, 89, 96), 1, cv2.LINE_AA)
    ribbon = (
        ("NORMAL", "NORMAL_CROSSING", 88),
        ("AT RISK", "CROSSING_AT_RISK", 100),
        ("REMAINING", "TRACK_REMAINING_EXPECTED", 118),
        ("UNKNOWN", "UNKNOWN", 104),
    )
    x0 = 438
    for name, behavior_state, box_width in ribbon:
        cv2.rectangle(canvas, (x0, 23), (x0 + box_width, 56), behavior_colours[behavior_state], -1)
        cv2.putText(canvas, name, (x0 + 8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        x0 += box_width + 7

    panel_x = 895
    cv2.putText(canvas, "BEHAVIOR / REASON", (panel_x, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (25, 25, 25), 2, cv2.LINE_AA)
    motion_state_by_object_id: dict[str, str] = {}
    risk_disposition_by_object_id: dict[str, str] = {}
    priority_eligible_by_object_id: dict[str, bool] = {}
    for index, item in enumerate(tracked_objects):
        y = 154 + index * 170
        zone = str(item["zone_display"])
        object_id = str(item["object_id"])
        behavior_state = behavior_state_by_object_id[object_id]
        behavior_reason = behavior_reason_by_object_id[object_id]
        diagnostic = item.get("motion_risk", {})
        motion_state = str(diagnostic.get("motion_state", "UNKNOWN"))
        risk_disposition = str(diagnostic.get("risk_disposition", "NOT_EVALUATED"))
        priority_eligible = bool(diagnostic.get("priority_eligible", True))
        motion_state_by_object_id[object_id] = motion_state
        risk_disposition_by_object_id[object_id] = risk_disposition
        priority_eligible_by_object_id[object_id] = priority_eligible
        colour = behavior_colours[behavior_state]
        cv2.rectangle(canvas, (panel_x, y), (1248, y + 138), (255, 255, 255), -1)
        cv2.rectangle(canvas, (panel_x, y), (panel_x + 10, y + 138), colour, -1)
        label = str(item.get("label", "UNKNOWN_OBSTACLE")).replace("_OBSTACLE", "")
        cv2.putText(canvas, label, (panel_x + 25, y + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, colour, 2, cv2.LINE_AA)
        cv2.putText(canvas, behavior_state, (panel_x + 25, y + 67), cv2.FONT_HERSHEY_SIMPLEX, 0.47, colour, 2, cv2.LINE_AA)
        cv2.putText(canvas, behavior_reason, (panel_x + 25, y + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (48, 48, 48), 1, cv2.LINE_AA)
        cv2.putText(canvas, "DRAFT BEHAVIOR SUMMARY", (panel_x + 25, y + 124), cv2.FONT_HERSHEY_SIMPLEX, 0.34, colour, 1, cv2.LINE_AA)

    footer_y = canvas_h - 58
    cv2.putText(canvas, f"static background hidden: {int(suppressed_static_background_count)}", (895, footer_y - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (75, 75, 75), 1, cv2.LINE_AA)
    cv2.putText(canvas, "DRAFT schematic / alarm not authorized", (895, footer_y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (35, 35, 180), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError("failed to encode tracked top-down map")
    return encoded.tobytes(), {
        "schema": "e1_driver_topdown_zone_map_render.v8",
        "selection_mode": "ESTABLISHED_TRACKS_ONLY",
        "rendered_object_ids": rendered_ids,
        "rendered_object_count": len(rendered_ids),
        "top_k_truncation_applied": False,
        "priority_object_capacity": 3,
        "coordinate_system": "STRAIGHTENED_HUMAN_IMAGE_RAIL_COORDINATES",
        "metric_bev": False,
        "camera_rgb_pixels_rendered": False,
        "radial_range_rendered": False,
        "raw_lidar_support_projected": True,
        "calibration_projection_used": True,
        "rail_line_source": "HUMAN_TRACE_TOTAL_LEAST_SQUARES_FITTED_RAIL_LINES",
        "rail_display_style": "THICK_HIGH_CONTRAST_BAND",
        "rail_display_width_px": {
            "outer": rail_outer_width_px,
            "inner": rail_inner_width_px,
            "sleeper": sleeper_width_px,
        },
        "display_only_rail_thickening": True,
        "rail_centre_coordinates_unchanged": True,
        "zone_geometry_unchanged": True,
        "zone_background_source": "HUMAN_IMAGE_TRACE_RATIO_RULE_V3_IMAGE_CLIPPED",
        "zone_ratios_in_local_rail_gaps": {
            "core_each_side": core_ratio,
            "caution_each_side": caution_ratio,
        },
        "semantic_glyphs": glyphs,
        "semantic_glyphs_are_measured_shapes": False,
        "projected_raw_support_point_counts": projected_counts,
        "displayed_raw_support_point_counts": display_counts,
        "selected_zone_support_point_counts": zone_support_counts,
        "displayed_selected_zone_support_point_counts": displayed_zone_support_counts,
        "object_hull_rendered": True,
        "object_footprint_source": "CONVEX_HULL_OF_DISPLAYED_RAW_LIDAR_SUPPORT_AFTER_SCHEMATIC_TRANSFORM",
        "object_footprint_hull_vertex_counts": footprint_point_counts,
        "neutral_support_colour_semantics": "ALL_DISPLAYED_RAW_SUPPORT_AS_INDIVIDUAL_DOTS",
        "zone_colour_semantics": "BACKGROUND_ONLY; OBJECT_SUPPORT_AND_GLYPH_USE_CROSSING_BEHAVIOR_COLOUR",
        "selected_zone_membership_source": "EXACT_SOURCE_RASTER_MASK_MEMBERSHIP",
        "driver_zone_by_object_id": driver_zone_by_object_id,
        "driver_display_zone_by_object_id": driver_display_zone_by_object_id,
        "behavior_state_by_object_id": behavior_state_by_object_id,
        "behavior_reason_by_object_id": behavior_reason_by_object_id,
        "driver_primary_semantics": "CROSSING_BEHAVIOR_STATE_AND_REASON",
        "zone_and_geometry_status_rendered_as_primary_text": False,
        "zone_and_geometry_status_preserved_in_audit": True,
        "source_zone_display_by_object_id": {
            str(item["object_id"]): str(item["zone_display"])
            for item in tracked_objects
        },
        "motion_state_by_object_id": motion_state_by_object_id,
        "risk_disposition_by_object_id": risk_disposition_by_object_id,
        "priority_eligible_by_object_id": priority_eligible_by_object_id,
        "motion_judgment_source": "CLASS_AWARE_MOTION_RISK_V1_CONSTANT_VELOCITY_DIAGNOSTIC",
        "geometry_supported_by_object_id": geometry_supported_by_object_id,
        "supported_geometry": dict(supported_geometry),
        "outside_supported_geometry_display": "NOT_SEPARATELY_LABELLED_IN_DRIVER_VIEW_STATUS_RETAINED_IN_AUDIT",
        "supported_geometry_text_rendered": False,
        "geometry_unknown_text_rendered": False,
        "underlying_supported_geometry_preserved_in_audit": True,
        "crossing_passage_display": {
            "enabled": True,
            "label": "CROSSING PASSAGE",
            "boundary_lines_rendered": False,
            "boundary_style": "NONE; WHITE_DASHED_GUIDES_REMOVED_FOR_DRIVER_CLARITY",
            "display_progress_interval": passage_progress_interval,
            "reference_source": passage_source,
            "input_polygon_vertex_count": (
                passage_input_vertex_count
            ),
            "label_location": (
                "HEADER_LEGEND" if crossing_passage_polygon_int is not None
                else "IN_MAP"
            ),
            "source_reference_progress": crossing_reference_progress,
            "source_raw_progress_interval": passage_raw_progress_interval,
            "construction_rule": (
                "LONGEST_IMAGE_X_INTERVAL_WITH_BOTH_FITTED_RAILS_INSIDE_"
                "ACCEPTED_POLYGON_THEN_FULL_LATERAL_PERPENDICULAR_BAND"
                if passage_raw_progress_interval is not None
                else "CAR_CENTRED_FIXED_HEIGHT_FALLBACK"
            ),
            "full_lateral_width": True,
            "source_polygon_shape_preserved": False,
        },
        "longitudinal_display_reframing": {
            "applied": True,
            "rule": "DISPLAY_PROGRESS_EQUALS_0.5_PLUS_SOURCE_PROGRESS_MINUS_CROSSING_REFERENCE",
            "source_geometry_and_object_coordinates_modified": False,
        },
        "display_lateral_clip_rule": "CAUTION_OUTER_PLUS_0.28_LOCAL_RAIL_GAP_PADDING",
        "static_background_suppressed_count": int(suppressed_static_background_count),
        "operational_alarm_authorized": False,
    }
