"""Display-only E1 ROI-pillar BEV renderer.

The serialized E1 pillar records and object geometry remain authoritative.
Morphology is applied only to temporary display masks; it never feeds back to
the payload, proposal geometry, zone decision, or measured object fields.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from final_warning.communication.pillar_evidence import (
    FLAG_PROTECTED,
    PILLAR_SCHEMA_ID,
    render_pillar_bev_png,
)
from final_warning.io_utils import content_sha256, sha256_bytes


RENDER_SCHEMA_ID = "e1_bev_render.v4"
RENDER_MODES = ("debug", "driver", "operator")

CLASS_COLOURS_BGR = {
    "PERSON": (35, 65, 230),
    "CAR": (215, 125, 35),
    "UNKNOWN_OBSTACLE": (40, 170, 220),
}


@dataclass(frozen=True)
class RenderedBev:
    png_bytes: bytes
    audit: dict[str, Any]


_GEOMETRY_FIELDS = (
    "object_id", "label", "classification_path", "classification_score",
    "physical_state", "center_track_m", "center_os2_m", "extent_os2_m",
    "range_m", "raw_lidar_support_point_count", "intersects_core",
    "intersects_approach", "geometry_authority", "speed_mps", "heading_deg",
)


def object_geometry_snapshot(header: Mapping[str, Any]) -> dict[str, Any]:
    """Return only existing geometry/class/zone values, without deriving any."""

    rows = []
    for source in header.get("objects", []):
        rows.append({key: deepcopy(source.get(key)) for key in _GEOMETRY_FIELDS if key in source})
    return {
        "sequence": header.get("sequence"),
        "sync_frame": header.get("sync_frame"),
        "coordinate_frame": header.get("coordinate_frame"),
        "geometry_status": header.get("geometry_status"),
        "geometry_sha256": header.get("geometry_sha256"),
        "objects": rows,
    }

def existing_track_geometry_from_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Expose only the rail pair already bound into a geometry receipt."""

    selected = receipt.get("selected_rail_pair")
    if not isinstance(selected, Mapping):
        return {
            "status": "TRACK_GEOMETRY_NOT_AVAILABLE",
            "reason": "selected_rail_pair is absent from the bound geometry receipt",
            "rail_polylines_track_xy": [],
        }
    try:
        direction_deg = float(selected["direction_deg"])
        normal_offsets = np.asarray(selected["rail_normal_offsets_m"], dtype=np.float64)
        common_start = float(selected["common_start_m"])
        common_stop = float(selected["common_stop_m"])
        measured_separation = float(selected["measured_separation_m"])
        transform = np.asarray(receipt["T_track_from_os2"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return {
            "status": "TRACK_GEOMETRY_NOT_AVAILABLE",
            "reason": "selected rail-pair fields are incomplete",
            "rail_polylines_track_xy": [],
        }
    if normal_offsets.shape != (2,) or transform.shape != (4, 4) or common_stop <= common_start:
        return {
            "status": "TRACK_GEOMETRY_NOT_AVAILABLE",
            "reason": "selected rail-pair shapes or longitudinal bounds are invalid",
            "rail_polylines_track_xy": [],
        }
    angle = np.deg2rad(direction_deg)
    centre_normal = float(normal_offsets.mean())
    expected = np.eye(4, dtype=np.float64)
    expected[0, :2] = [np.cos(angle), np.sin(angle)]
    expected[0, 3] = -common_start
    expected[1, :2] = [-np.sin(angle), np.cos(angle)]
    expected[1, 3] = -centre_normal
    if not np.allclose(transform, expected, atol=1e-8, rtol=0.0):
        return {
            "status": "TRACK_GEOMETRY_NOT_AVAILABLE",
            "reason": "selected rail pair is inconsistent with T_track_from_os2",
            "rail_polylines_track_xy": [],
        }
    length = common_stop - common_start
    rail_y = normal_offsets - centre_normal
    return {
        "status": "AVAILABLE_DRAFT_EXISTING_LIDAR_RAIL_PAIR",
        "source": "geometry_receipt.selected_rail_pair",
        "rail_polylines_track_xy": [[[0.0, float(y)], [length, float(y)]] for y in rail_y],
        "common_length_m": float(length),
        "measured_separation_m": measured_separation,
        "direction_deg": direction_deg,
    }

def attach_display_geometry(
    header: Mapping[str, Any],
    *,
    t_track_from_os2: np.ndarray,
    core_polygon_track_xy: np.ndarray,
    approach_polygon_track_xy: np.ndarray,
    track_geometry: Mapping[str, Any] | None = None,
    geometry_warnings: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Attach rendering context without changing the serialized E1 payload."""

    transform = np.asarray(t_track_from_os2, dtype=np.float64)
    core = np.asarray(core_polygon_track_xy, dtype=np.float64)
    approach = np.asarray(approach_polygon_track_xy, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("T_track_from_os2 must be 4x4")
    if core.ndim != 2 or core.shape[1:] != (2,) or approach.ndim != 2 or approach.shape[1:] != (2,):
        raise ValueError("zone polygons must have shape [N,2]")
    result = deepcopy(dict(header))
    result["core_polygon_track_xy"] = core.round(6).tolist()
    result["approach_polygon_track_xy"] = approach.round(6).tolist()
    lidar = transform @ np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    result["display_lidar_track_m"] = lidar[:3].round(6).tolist()
    result["display_rotation_track_from_os2_xy"] = transform[:2, :2].round(12).tolist()
    result["display_track_geometry"] = deepcopy(dict(track_geometry or {
        "status": "TRACK_GEOMETRY_NOT_AVAILABLE",
        "reason": "no existing rail geometry was supplied to the display renderer",
        "rail_polylines_track_xy": [],
    }))
    warnings = [deepcopy(dict(item)) for item in (geometry_warnings or [])]
    result["display_geometry_warnings"] = warnings
    result["display_geometry_warnings_by_object_id"] = {
        str(item["object_id"]): item for item in warnings if item.get("object_id") is not None
    }
    result["display_context_only"] = True
    return result


def _object_polygon(obj: Mapping[str, Any], header: Mapping[str, Any]) -> tuple[np.ndarray | None, str]:
    explicit = obj.get("footprint_track_xy")
    if isinstance(explicit, list):
        polygon = np.asarray(explicit, dtype=np.float64)
        if polygon.ndim == 2 and polygon.shape[0] >= 3 and polygon.shape[1] == 2 and np.isfinite(polygon).all():
            return polygon, "EXISTING_PROPOSAL_FOOTPRINT_TRACK_XY"
    centre = obj.get("center_track_m")
    extent = obj.get("extent_os2_m")
    rotation = header.get("display_rotation_track_from_os2_xy")
    if not (
        isinstance(centre, list) and len(centre) >= 2
        and isinstance(extent, list) and len(extent) >= 2
        and isinstance(rotation, list)
    ):
        return None, "NO_EXISTING_FOOTPRINT_OR_EXTENT"
    c = np.asarray(centre[:2], dtype=np.float64)
    size = np.asarray(extent[:2], dtype=np.float64)
    rotate = np.asarray(rotation, dtype=np.float64)
    if rotate.shape != (2, 2) or not np.isfinite(c).all() or not np.isfinite(size).all() or np.any(size < 0.0):
        return None, "INVALID_EXISTING_GEOMETRY"
    offsets = np.asarray([
        [-size[0] / 2.0, -size[1] / 2.0],
        [size[0] / 2.0, -size[1] / 2.0],
        [size[0] / 2.0, size[1] / 2.0],
        [-size[0] / 2.0, size[1] / 2.0],
    ])
    return c + (rotate @ offsets.T).T, "EXISTING_PROPOSAL_OS2_AABB_TRANSFORMED_FOR_DISPLAY"


def _zone(obj: Mapping[str, Any]) -> str:
    if bool(obj.get("intersects_core")):
        return "CORE"
    if bool(obj.get("intersects_approach")):
        return "APPROACH"
    return "OUTSIDE"


def _risk_object(obj: Mapping[str, Any]) -> bool:
    return str(obj.get("physical_state")) != "STATIC_BACKGROUND"


def _priority(obj: Mapping[str, Any]) -> tuple[int, float, str]:
    zone_rank = {"CORE": 0, "APPROACH": 1, "OUTSIDE": 2}[_zone(obj)]
    value = obj.get("range_m")
    distance = float(value) if isinstance(value, (int, float)) and np.isfinite(value) else float("inf")
    return zone_rank, distance, str(obj.get("object_id", ""))


def _fmt_number(value: Any, digits: int = 1) -> str:
    if isinstance(value, (int, float)) and np.isfinite(value):
        return f"{float(value):.{digits}f}"
    return "n/a"


def _draw_text(cv2, canvas: np.ndarray, text: str, origin: tuple[int, int], *,
               scale: float = 0.48, colour: tuple[int, int, int] = (25, 25, 25),
               weight: int = 1) -> None:
    x, y = origin
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), weight + 3, cv2.LINE_AA)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, weight, cv2.LINE_AA)
def _draw_class_marker(cv2, canvas: np.ndarray, centre: tuple[int, int], label: str,
                       colour: tuple[int, int, int], *, prominent: bool) -> None:
    """Draw a semantic glyph; the marker deliberately does not imply shape."""

    x, y = centre
    scale = 1.0 if prominent else 0.72
    if label == "PERSON":
        cv2.circle(canvas, (x, y), round(7 * scale), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), round(6 * scale), colour, -1, cv2.LINE_AA)
    elif label == "CAR":
        dx, dy = round(9 * scale), round(6 * scale)
        cv2.rectangle(canvas, (x - dx - 1, y - dy - 1), (x + dx + 1, y + dy + 1), (255, 255, 255), -1)
        cv2.rectangle(canvas, (x - dx, y - dy), (x + dx, y + dy), colour, -1)
    else:
        radius = round(8 * scale)
        points = np.asarray([[x, y - radius], [x + radius, y], [x, y + radius], [x - radius, y]], dtype=np.int32)
        cv2.polylines(canvas, [points], True, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.fillPoly(canvas, [points], colour)


def _draw_number_badge(cv2, canvas: np.ndarray, centre: tuple[int, int], number: int,
                       colour: tuple[int, int, int]) -> None:
    cv2.circle(canvas, centre, 12, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, centre, 10, colour, -1, cv2.LINE_AA)
    text = str(number)
    size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
    origin = (centre[0] - size[0] // 2, centre[1] + size[1] // 2)
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)


def _draw_existing_track_context(cv2, canvas: np.ndarray, header: Mapping[str, Any], pixel,
                                 *, left: int, top: int, x_min: float, x_max: float,
                                 y_min: float, y_max: float) -> tuple[bool, str]:
    track = header.get("display_track_geometry", {})
    rail_lines = track.get("rail_polylines_track_xy", []) if isinstance(track, Mapping) else []
    status = str(track.get("status", "TRACK_GEOMETRY_NOT_AVAILABLE")) if isinstance(track, Mapping) else "TRACK_GEOMETRY_NOT_AVAILABLE"
    available = status == "AVAILABLE_DRAFT_EXISTING_LIDAR_RAIL_PAIR" and len(rail_lines) == 2
    parsed = []
    if available:
        for line in rail_lines:
            value = np.asarray(line, dtype=np.float64)
            if value.shape != (2, 2) or not np.isfinite(value).all():
                available = False
                status = "TRACK_GEOMETRY_NOT_AVAILABLE"
                break
            parsed.append(value)
    if not available:
        _draw_text(cv2, canvas, "TRACK_GEOMETRY_NOT_AVAILABLE", (left + 12, top + 72), scale=0.43, colour=(20, 20, 190), weight=2)
        return False, status
    for value in parsed:
        points = np.asarray([pixel(float(x), float(y)) for x, y in value], dtype=np.int32)
        cv2.polylines(canvas, [points], False, (255, 255, 255), 7, cv2.LINE_AA)
        cv2.polylines(canvas, [points], False, (125, 135, 145), 3, cv2.LINE_AA)
    track_length = float(track["common_length_m"])
    direction_y = max(float(value[0, 1]) for value in parsed) + 0.35
    arrow_stop_x = min(x_max - 0.3, track_length - 0.3)
    arrow_start_x = max(x_min + 0.3, arrow_stop_x - 1.5)
    arrow_start = pixel(arrow_start_x, direction_y)
    arrow_stop = pixel(arrow_stop_x, direction_y)
    cv2.arrowedLine(canvas, arrow_start, arrow_stop, (65, 65, 65), 2, cv2.LINE_AA, tipLength=0.22)
    _draw_text(cv2, canvas, "Train", (arrow_stop[0] + 8, arrow_stop[1] + 5), scale=0.40, weight=2)
    _draw_text(cv2, canvas, "existing LiDAR rail pair", (left + 12, top + 72), scale=0.38, colour=(100, 105, 110))
    return True, status




def _validate_input(header: Mapping[str, Any], records: np.ndarray, mode: str) -> None:
    if mode not in RENDER_MODES:
        raise ValueError(f"unsupported E1 BEV mode: {mode}")
    if header.get("schema") != PILLAR_SCHEMA_ID:
        raise ValueError("unexpected E1 pillar schema")
    required = {"ix", "iy", "z_max_mm", "point_count", "protected_point_count", "flags"}
    if records.dtype.names is None or not required.issubset(records.dtype.names):
        raise ValueError("pillar records are missing required fields")
    if int(header.get("record_count", -1)) != len(records):
        raise ValueError("pillar record count differs from header")


def render_e1_bev(
    header: Mapping[str, Any],
    records: np.ndarray,
    *,
    mode: str,
    close_iterations: int = 1,
    dilation_cells: int = 1,
) -> RenderedBev:
    """Render debug/driver/operator views from one immutable E1 payload."""

    import cv2

    _validate_input(header, records, mode)
    if close_iterations not in (0, 1, 2) or dilation_cells not in (0, 1, 2):
        raise ValueError("display morphology must remain in the bounded 0--2 cell range")
    geometry_before = object_geometry_snapshot(header)
    digest_before = content_sha256(geometry_before)
    records_before = sha256_bytes(records.tobytes(order="C"))
    if mode == "debug":
        png = render_pillar_bev_png(header, records)
        geometry_after = object_geometry_snapshot(header)
        digest_after = content_sha256(geometry_after)
        if digest_before != digest_after or records_before != sha256_bytes(records.tobytes(order="C")):
            raise RuntimeError("debug rendering mutated E1 authority data")
        return RenderedBev(png, {
            "schema": RENDER_SCHEMA_ID, "mode": mode,
            "legacy_debug_renderer_reused": True,
            "geometry_digest_before": digest_before, "geometry_digest_after": digest_after,
            "geometry_consistent": True, "record_bytes_unchanged": True,
            "morphology": "NOT_APPLIED", "connected_component_fallback_used": False,
        })

    roi = header["roi_track_m"]
    x_min, x_max = float(roi["x_min_m"]), float(roi["x_max_m"])
    y_min, y_max = float(roi["y_min_m"]), float(roi["y_max_m"])
    if not x_max > x_min or not y_max > y_min:
        raise ValueError("invalid ROI")
    cell = float(header["cell_size_m"])
    nx, ny = (int(value) for value in header["grid_shape_xy"])
    plot_width = 820
    panel_width = 330 if mode == "driver" else 540
    height = 940 if mode == "driver" else 1040
    width = plot_width + panel_width
    canvas = np.full((height, width, 3), 247, dtype=np.uint8)
    plot = (36, 80, plot_width - 24, height - 48)
    left, top, right, bottom = plot

    def pixel(x: float, y: float) -> tuple[int, int]:
        px = int(np.clip(round(left + (y - y_min) / (y_max - y_min) * (right - left)), left, right))
        py = int(np.clip(round(top + (x_max - x) / (x_max - x_min) * (bottom - top)), top, bottom))
        return px, py

    def polygon_pixels(polygon: Any) -> np.ndarray | None:
        value = np.asarray(polygon, dtype=np.float64)
        if value.ndim != 2 or value.shape[0] < 3 or value.shape[1] != 2 or not np.isfinite(value).all():
            return None
        return np.asarray([pixel(float(x), float(y)) for x, y in value], dtype=np.int32)

    overlay = canvas.copy()
    approach_pixels = polygon_pixels(header.get("approach_polygon_track_xy", []))
    core_pixels = polygon_pixels(header.get("core_polygon_track_xy", []))
    if approach_pixels is not None:
        cv2.fillPoly(overlay, [approach_pixels], (247, 245, 235))
    if core_pixels is not None:
        cv2.fillPoly(overlay, [core_pixels], (240, 238, 248))
    cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0.0, canvas)
    if approach_pixels is not None:
        cv2.polylines(canvas, [approach_pixels], True, (195, 165, 115), 1, cv2.LINE_AA)
    if core_pixels is not None:
        cv2.polylines(canvas, [core_pixels], True, (125, 105, 185), 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (left, top), (right, bottom), (95, 105, 115), 2)

    track_available, track_status = _draw_existing_track_context(
        cv2, canvas, header, pixel, left=left, top=top,
        x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
    )

    lidar = header.get("display_lidar_track_m")
    lidar_visible = isinstance(lidar, list) and len(lidar) >= 2
    if lidar_visible:
        lidar_px = pixel(float(lidar[0]), float(lidar[1]))
        cv2.circle(canvas, lidar_px, 6, (20, 20, 20), -1, cv2.LINE_AA)
        label_origin = (max(left + 10, lidar_px[0] + 11), min(bottom - 10, max(top + 18, lidar_px[1] - 10)))
        _draw_text(cv2, canvas, "LiDAR", label_origin, scale=0.44, weight=2)

    scale_x = x_min + 1.0
    scale_start, scale_stop = pixel(scale_x, y_min + 0.5), pixel(scale_x, min(y_max, y_min + 2.5))
    cv2.line(canvas, scale_start, scale_stop, (35, 35, 35), 4, cv2.LINE_AA)
    cv2.line(canvas, (scale_start[0], scale_start[1] - 6), (scale_start[0], scale_start[1] + 6), (35, 35, 35), 2)
    cv2.line(canvas, (scale_stop[0], scale_stop[1] - 6), (scale_stop[0], scale_stop[1] + 6), (35, 35, 35), 2)
    _draw_text(cv2, canvas, "2 m", ((scale_start[0] + scale_stop[0]) // 2 - 16, scale_start[1] - 10), scale=0.44)

    occupancy = np.zeros((nx, ny), dtype=np.uint8)
    protected = (records["flags"].astype(np.uint8) & FLAG_PROTECTED) != 0
    occupancy[records["ix"][protected].astype(int), records["iy"][protected].astype(int)] = 1
    kernel = np.ones((3, 3), dtype=np.uint8)
    objects = [deepcopy(dict(item)) for item in header.get("objects", [])]
    foreground = [item for item in objects if _risk_object(item)]
    important = sorted(foreground, key=_priority)[:3]
    priority_numbers = {str(item.get("object_id", "UNKNOWN")): index for index, item in enumerate(important, start=1)}
    warnings_by_id = header.get("display_geometry_warnings_by_object_id", {})
    warnings_by_id = warnings_by_id if isinstance(warnings_by_id, Mapping) else {}
    mask_sources: Counter[str] = Counter()
    footprint_audits: list[dict[str, Any]] = []
    object_centres_px: dict[str, tuple[int, int]] = {}
    priority_label_boxes: list[tuple[int, int, int, int]] = []

    def grid_polygon(polygon: np.ndarray) -> np.ndarray:
        points = []
        for x, y in polygon:
            gx = int(np.clip(round((x - x_min) / cell), 0, nx - 1))
            gy = int(np.clip(round((y - y_min) / cell), 0, ny - 1))
            points.append([gy, gx])  # cv2 x=iy, y=ix
        return np.asarray(points, dtype=np.int32)

    for obj in objects:
        polygon, source = _object_polygon(obj, header)
        mask_sources[source] += 1
        object_id = str(obj.get("object_id", "UNKNOWN"))
        centre = obj.get("center_track_m")
        if isinstance(centre, list) and len(centre) >= 2:
            object_centres_px[object_id] = pixel(float(centre[0]), float(centre[1]))
        if polygon is None:
            footprint_audits.append({"object_id": object_id, "source": source, "occupied_cells": 0, "display_cells": 0})
            continue
        outline = polygon_pixels(polygon)
        if outline is None:
            continue
        is_foreground = _risk_object(obj)
        label = str(obj.get("label", "UNKNOWN_OBSTACLE"))
        colour = CLASS_COLOURS_BGR.get(label, (115, 115, 115))
        zone_name = _zone(obj)
        fill_alpha = {"CORE": 0.72, "APPROACH": 0.52, "OUTSIDE": 0.34}[zone_name]
        outline_width = {"CORE": 4, "APPROACH": 3, "OUTSIDE": 2}[zone_name]
        priority_number = priority_numbers.get(object_id)
        if not is_foreground:
            if mode == "operator":
                cv2.polylines(canvas, [outline], True, (205, 205, 205), 1, cv2.LINE_AA)
            continue
        polygon_mask = np.zeros_like(occupancy)
        cv2.fillPoly(polygon_mask, [grid_polygon(polygon)], 1)
        raw_mask = occupancy & polygon_mask
        display_mask = raw_mask.copy()
        if close_iterations:
            display_mask = cv2.morphologyEx(display_mask, cv2.MORPH_CLOSE, kernel, iterations=close_iterations)
        if dilation_cells:
            display_mask = cv2.dilate(display_mask, kernel, iterations=dilation_cells)
        display_mask &= polygon_mask
        display_pixels = np.zeros((height, width), dtype=np.uint8)
        for gx, gy in np.argwhere(display_mask > 0):
            x0 = x_min + gx * cell
            x1 = min(x_max, x0 + cell)
            y0 = y_min + gy * cell
            y1 = min(y_max, y0 + cell)
            corners = np.asarray([pixel(x0, y0), pixel(x0, y1), pixel(x1, y1), pixel(x1, y0)], dtype=np.int32)
            cv2.fillPoly(display_pixels, [corners], 255)
        contours, _ = cv2.findContours(display_pixels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        layer = canvas.copy()
        if contours:
            cv2.fillPoly(layer, contours, colour)
            cv2.addWeighted(layer, fill_alpha, canvas, 1.0 - fill_alpha, 0.0, canvas)
            cv2.polylines(canvas, contours, True, colour, outline_width, cv2.LINE_AA)
        cv2.polylines(canvas, [outline], True, colour, outline_width, cv2.LINE_AA)
        centre_px = object_centres_px.get(object_id)
        if centre_px is not None:
            _draw_class_marker(cv2, canvas, centre_px, label, colour, prominent=priority_number is not None)
            if priority_number is not None:
                badge = (
                    int(np.clip(centre_px[0] + 15, left + 14, right - 14)),
                    int(np.clip(centre_px[1] - 15, top + 14, bottom - 14)),
                )
                _draw_number_badge(cv2, canvas, badge, priority_number, colour)
                line1 = f"{priority_number} {label.replace('_OBSTACLE', '')}"
                line2 = f"{_fmt_number(obj.get('range_m'))} m | {zone_name}"
                text_width = max(
                    cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 2)[0][0],
                    cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0],
                )
                box_width = text_width + 16
                box_x = centre_px[0] + 29
                if box_x + box_width > right - 4:
                    box_x = centre_px[0] - box_width - 29
                box_x = int(np.clip(box_x, left + 4, right - box_width - 4))
                box_y = int(np.clip(centre_px[1] - 22 + (priority_number - 1) * 3, top + 4, bottom - 48))
                for _ in range(6):
                    candidate = (box_x, box_y, box_x + box_width, box_y + 43)
                    overlaps = any(not (
                        candidate[2] + 4 < prior[0] or prior[2] + 4 < candidate[0]
                        or candidate[3] + 4 < prior[1] or prior[3] + 4 < candidate[1]
                    ) for prior in priority_label_boxes)
                    if not overlaps:
                        break
                    next_y = max(top + 4, box_y - 49)
                    if next_y == box_y:
                        break
                    box_y = next_y
                priority_label_boxes.append((box_x, box_y, box_x + box_width, box_y + 43))
                cv2.rectangle(canvas, (box_x, box_y), (box_x + box_width, box_y + 43), (252, 252, 252), -1)
                cv2.rectangle(canvas, (box_x, box_y), (box_x + box_width, box_y + 43), colour, 1)
                _draw_text(cv2, canvas, line1, (box_x + 8, box_y + 17), scale=0.42, colour=colour, weight=2)
                _draw_text(cv2, canvas, line2, (box_x + 8, box_y + 36), scale=0.36)
        footprint_audits.append({
            "object_id": object_id, "source": source,
            "occupied_cells": int(raw_mask.sum()), "display_cells": int(display_mask.sum()),
            "morphology_display_only": True,
        })

    panel_x = plot_width + 18
    cv2.line(canvas, (plot_width, 0), (plot_width, height), (205, 210, 218), 2)
    _draw_text(cv2, canvas, "Priority objects", (panel_x, 90), scale=0.65, weight=2)
    label_ids = []
    for index, obj in enumerate(important, start=1):
        object_id = str(obj.get("object_id", "UNKNOWN"))
        label_ids.append(object_id)
        y0 = 130 + (index - 1) * 126
        label = str(obj.get("label", "UNKNOWN_OBSTACLE"))
        colour = CLASS_COLOURS_BGR.get(label, (115, 115, 115))
        cv2.rectangle(canvas, (panel_x, y0 - 26), (width - 18, y0 + 82), (238, 241, 245), -1)
        cv2.rectangle(canvas, (panel_x, y0 - 26), (panel_x + 7, y0 + 82), colour, -1)
        _draw_number_badge(cv2, canvas, (panel_x + 24, y0 - 4), index, colour)
        _draw_text(cv2, canvas, label.replace("_OBSTACLE", ""), (panel_x + 44, y0), scale=0.55, colour=colour, weight=2)
        _draw_text(cv2, canvas, f"{_fmt_number(obj.get('range_m'))} m | {_zone(obj)}", (panel_x + 15, y0 + 28), scale=0.48)
        if mode == "driver":
            extent = obj.get("extent_os2_m")
            if isinstance(extent, list) and len(extent) >= 3:
                size = " x ".join(_fmt_number(value) for value in extent[:3]) + " m"
                _draw_text(cv2, canvas, size, (panel_x + 15, y0 + 54), scale=0.42)
        if object_id in warnings_by_id:
            _draw_text(cv2, canvas, "! partial geometry review", (panel_x + 15, y0 + 76), scale=0.36, colour=(20, 20, 190), weight=2)

    if mode == "operator":
        summary_y = 500
        _draw_text(cv2, canvas, "Detected objects", (panel_x, summary_y), scale=0.64, weight=2)
        summary_y += 32
        operator_limit = 5
        operator_objects = sorted(objects, key=_priority)
        displayed_operator_objects = operator_objects[:operator_limit]
        for index, obj in enumerate(displayed_operator_objects, start=1):
            colour = CLASS_COLOURS_BGR.get(str(obj.get("label")), (115, 115, 115))
            state = "FG" if _risk_object(obj) else "STATIC"
            _draw_text(cv2, canvas, f"#{index} {obj.get('label', 'UNKNOWN')}  {_fmt_number(obj.get('range_m'))}m  {_zone(obj)} [{state}]", (panel_x, summary_y), scale=0.42, colour=colour, weight=2)
            summary_y += 20
            centre = obj.get("center_track_m")
            extent = obj.get("extent_os2_m")
            if isinstance(centre, list) and len(centre) >= 3:
                text = "pos " + ", ".join(_fmt_number(value, 2) for value in centre[:3]) + " m"
                _draw_text(cv2, canvas, text, (panel_x + 10, summary_y), scale=0.34)
                summary_y += 17
            if isinstance(extent, list) and len(extent) >= 3:
                text = "size " + " x ".join(_fmt_number(value, 2) for value in extent[:3]) + " m"
                _draw_text(cv2, canvas, text, (panel_x + 10, summary_y), scale=0.34)
                summary_y += 17
            _draw_text(cv2, canvas, f"id {str(obj.get('object_id', 'UNKNOWN'))[:28]}", (panel_x + 10, summary_y), scale=0.31)
            summary_y += 24
        omitted = len(operator_objects) - len(displayed_operator_objects)
        if omitted > 0:
            _draw_text(cv2, canvas, f"+ {omitted} more in HTML/JSON metadata", (panel_x, summary_y + 4), scale=0.39, weight=2)

    _draw_text(cv2, canvas, f"E1 LiDAR-only BEV / {mode.upper()}", (36, 34), scale=0.72, weight=2)
    _draw_text(cv2, canvas, "APPROACH", (left + 10, top + 25), scale=0.42, colour=(150, 125, 80), weight=2)
    _draw_text(cv2, canvas, "CORE / DANGER", (left + 10, top + 48), scale=0.44, colour=(90, 70, 170), weight=2)
    _draw_text(cv2, canvas, "Geometry: DRAFT / UNAPPROVED | Visualization only", (36, height - 16), scale=0.40, colour=(60, 60, 60), weight=2)

    legend_x, legend_y = panel_x + 8, height - 112
    for offset, label in enumerate(("PERSON", "CAR", "UNKNOWN_OBSTACLE")):
        y = legend_y + offset * 24
        _draw_class_marker(cv2, canvas, (legend_x + 7, y - 3), label, CLASS_COLOURS_BGR[label], prominent=False)
        _draw_text(cv2, canvas, label.replace("_OBSTACLE", ""), (legend_x + 24, y + 2), scale=0.38)
    _draw_text(cv2, canvas, "glyph = class, outline = raw footprint", (panel_x, height - 18), scale=0.31, colour=(80, 80, 80))

    ok, encoded = cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError("failed to encode E1 human-readable BEV")
    geometry_after = object_geometry_snapshot(header)
    digest_after = content_sha256(geometry_after)
    records_after = sha256_bytes(records.tobytes(order="C"))
    if digest_before != digest_after or records_before != records_after:
        raise RuntimeError("display rendering mutated E1 authority data")
    core_foreground = sum(_risk_object(obj) and bool(obj.get("intersects_core")) for obj in objects)
    present_classes = sorted({str(obj.get("label")) for obj in foreground})
    audit = {
        "schema": RENDER_SCHEMA_ID, "mode": mode,
        "camera_projection_used": False, "lidar_only_top_view": True,
        "geometry_digest_before": digest_before, "geometry_digest_after": digest_after,
        "geometry_consistent": True, "record_bytes_unchanged": True,
        "object_count": len(objects), "foreground_object_count": len(foreground),
        "core_foreground_object_count": core_foreground,
        "labelled_object_ids": label_ids, "label_count": len(label_ids),
        "priority_number_by_object_id": priority_numbers,
        "label_layout": "NUMBERED_BADGE_NO_LEADER_LINES",
        "leader_line_count": 0,
        "label_overlap_count": sum(not (a[2] + 4 < b[0] or b[2] + 4 < a[0] or a[3] + 4 < b[1] or b[3] + 4 < a[1]) for index, a in enumerate(priority_label_boxes) for b in priority_label_boxes[index + 1:]),
        "semantic_glyphs_are_display_only": True,
        "track_geometry_status": track_status,
        "track_geometry_rendered": bool(track_available),
        "track_rail_polyline_count": 2 if track_available else 0,
        "geometry_warning_count": len(warnings_by_id),
        "operator_detail_count": min(5, len(objects)) if mode == "operator" else 0,
        "operator_detail_omitted_count": max(0, len(objects) - 5) if mode == "operator" else 0,
        "morphology": {
            "scope": "TEMPORARY_DISPLAY_MASK_ONLY", "closing_iterations": close_iterations,
            "dilation_cells": dilation_cells, "erosion_used": False,
            "feeds_back_to_payload_or_geometry": False,
        },
        "footprints": footprint_audits,
        "mask_source_counts": dict(mask_sources),
        "connected_component_fallback_used": False,
        "lidar_marker_rendered": bool(lidar_visible),
        "class_colours_distinct": len(present_classes) == len({CLASS_COLOURS_BGR.get(value, (115, 115, 115)) for value in present_classes}),
        "zone_polygons_rendered": approach_pixels is not None and core_pixels is not None,
        "limitations": [
            "E1 v1 has no per-object pillar-owner index; protected pillars are intersected with each existing proposal footprint.",
            "When footprint_track_xy is absent, the existing OS2 proposal AABB is transformed for display only.",
            "Motion arrows are omitted when speed/heading metadata is absent.",
        ],
    }
    return RenderedBev(encoded.tobytes(), audit)
