"""Image-space rail corridor derived from human front_l rail traces.

This module intentionally does not create a metric LiDAR/track geometry.  It
turns two reviewed image traces into a filled pixel mask for visualization and
camera-space experiments only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from final_warning.trace_geometry import fit_straight_trace


@dataclass(frozen=True)
class ImageTraceZone:
    polygon_xy: np.ndarray
    fitted_rails_xy: np.ndarray
    mask: np.ndarray
    coverage: float


@dataclass(frozen=True)
class NestedImageTraceZones:
    """Nested image-space bands derived from two human rail traces.

    The nominal metre values are used only as ratios to the local apparent
    rail separation.  They are not a metric ground-plane measurement.
    """

    track_polygon_xy: np.ndarray
    core_outer_polygon_xy: np.ndarray
    caution_outer_polygon_xy: np.ndarray
    fitted_rails_xy: np.ndarray
    track_mask: np.ndarray
    core_outer_mask: np.ndarray
    caution_outer_mask: np.ndarray
    coverage: dict[str, float]
    nominal_gauge_m: float
    core_margin_m: float
    caution_margin_m: float


def build_image_trace_zone(
    image_size_wh: tuple[int, int],
    rail_0_clicks: np.ndarray,
    rail_1_clicks: np.ndarray,
) -> ImageTraceZone:
    """Fit two straight rails and fill only the region between them."""

    width, height = map(int, image_size_wh)
    if width <= 1 or height <= 1:
        raise ValueError("invalid image size")

    line_0 = fit_straight_trace(rail_0_clicks, image_size_wh)
    line_1 = fit_straight_trace(rail_1_clicks, image_size_wh)
    if np.dot(line_0[1] - line_0[0], line_1[1] - line_1[0]) < 0.0:
        line_1 = line_1[::-1]

    polygon = np.vstack((line_0, line_1[::-1]))
    polygon[:, 0] = np.clip(polygon[:, 0], 0.0, width - 1.0)
    polygon[:, 1] = np.clip(polygon[:, 1], 0.0, height - 1.0)

    mask_image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask_image).polygon(
        [tuple(map(float, point)) for point in polygon],
        fill=255,
    )
    mask = np.asarray(mask_image, dtype=np.uint8)
    if not np.any(mask):
        raise RuntimeError("image trace zone is empty")

    coverage = float(np.count_nonzero(mask) / mask.size)
    return ImageTraceZone(
        polygon_xy=polygon,
        fitted_rails_xy=np.stack((line_0, line_1)),
        mask=mask,
        coverage=coverage,
    )


def render_filled_zone(
    image: Image.Image,
    zone: ImageTraceZone,
    *,
    fill_rgba: tuple[int, int, int, int] = (255, 48, 80, 92),
) -> Image.Image:
    """Return an image with a uniform translucent fill and no rail outlines."""

    base = image.convert("RGBA")
    if zone.mask.shape != (base.height, base.width):
        raise ValueError("zone mask and image dimensions differ")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    layer_pixels = np.zeros((base.height, base.width, 4), dtype=np.uint8)
    selected = zone.mask > 0
    layer_pixels[selected] = np.asarray(fill_rgba, dtype=np.uint8)
    layer = Image.fromarray(layer_pixels, mode="RGBA")
    return Image.alpha_composite(base, layer).convert("RGB")


def _line_y_at_x(line_xy: np.ndarray, x: np.ndarray) -> np.ndarray:
    delta = np.asarray(line_xy[1] - line_xy[0], dtype=np.float64)
    if abs(float(delta[0])) < 1e-9:
        raise ValueError("near-vertical rail trace cannot define a y(x) corridor")
    return line_xy[0, 1] + (x - line_xy[0, 0]) * delta[1] / delta[0]


def _polygon_mask(
    image_size_wh: tuple[int, int],
    polygon_xy: np.ndarray,
) -> np.ndarray:
    width, height = image_size_wh
    image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(image).polygon(
        [tuple(map(float, point)) for point in polygon_xy],
        fill=255,
    )
    return np.asarray(image, dtype=np.uint8)


def build_nested_image_trace_zones(
    image_size_wh: tuple[int, int],
    rail_0_clicks: np.ndarray,
    rail_1_clicks: np.ndarray,
    *,
    nominal_gauge_m: float = 1.435,
    core_margin_m: float = 1.0,
    caution_margin_m: float = 2.0,
) -> NestedImageTraceZones:
    """Build track/core/caution fills using local apparent rail separation.

    ``ON_TRACK`` is the region between the two TLS-fitted traces.  The outer
    bands are expanded in image y by ``local rail gap * margin / gauge``.
    This preserves perspective for a fixed camera while deliberately making
    no claim that pixels have been converted to surveyed metres.
    """

    width, height = map(int, image_size_wh)
    if width <= 1 or height <= 1:
        raise ValueError("invalid image size")
    if nominal_gauge_m <= 0.0:
        raise ValueError("nominal_gauge_m must be positive")
    if not (0.0 <= core_margin_m <= caution_margin_m):
        raise ValueError("margins must satisfy 0 <= core <= caution")

    line_0 = fit_straight_trace(rail_0_clicks, image_size_wh)
    line_1 = fit_straight_trace(rail_1_clicks, image_size_wh)
    x = np.arange(width, dtype=np.float64)
    y_0 = _line_y_at_x(line_0, x)
    y_1 = _line_y_at_x(line_1, x)
    upper = np.minimum(y_0, y_1)
    lower = np.maximum(y_0, y_1)
    gap = lower - upper
    # Keep every column where the fitted rail corridor intersects the image.
    # Requiring both rail centres to be visible used to discard the near left
    # side when the lower rail continued below the image.  The TLS line is
    # already the accepted image-space model, so clip its corridor to the
    # image boundary instead of shortening the zone.
    valid = (
        np.isfinite(upper)
        & np.isfinite(lower)
        & (lower >= 0.0)
        & (upper <= height - 1.0)
        & (gap >= 2.0)
    )
    valid_x = np.flatnonzero(valid)
    if valid_x.size < 2:
        raise RuntimeError("accepted traces have no usable common image span")
    # Keep the longest contiguous visible interval to avoid a disconnected mask.
    split_at = np.flatnonzero(np.diff(valid_x) > 1) + 1
    runs = np.split(valid_x, split_at)
    x_index = max(runs, key=len)
    if x_index.size < 2:
        raise RuntimeError("accepted traces have insufficient common image span")

    x_visible = x[x_index]
    upper_visible = upper[x_index]
    lower_visible = lower[x_index]
    gap_visible = gap[x_index]

    def polygon_for_margin(margin_m: float) -> np.ndarray:
        expansion = gap_visible * (float(margin_m) / float(nominal_gauge_m))
        upper_outer = np.clip(upper_visible - expansion, 0.0, height - 1.0)
        lower_outer = np.clip(lower_visible + expansion, 0.0, height - 1.0)
        return np.vstack(
            (
                np.column_stack((x_visible, upper_outer)),
                np.column_stack((x_visible[::-1], lower_outer[::-1])),
            )
        )

    track_polygon = polygon_for_margin(0.0)
    core_polygon = polygon_for_margin(core_margin_m)
    caution_polygon = polygon_for_margin(caution_margin_m)
    track_mask = _polygon_mask((width, height), track_polygon)
    core_mask = _polygon_mask((width, height), core_polygon)
    caution_mask = _polygon_mask((width, height), caution_polygon)
    # Enforce exact nesting even at rasterized polygon edges.
    core_mask = np.maximum(core_mask, track_mask)
    caution_mask = np.maximum(caution_mask, core_mask)

    if not np.any(track_mask):
        raise RuntimeError("image trace track zone is empty")
    coverage = {
        "on_track": float(np.count_nonzero(track_mask) / track_mask.size),
        "core_outer": float(np.count_nonzero(core_mask) / core_mask.size),
        "caution_outer": float(np.count_nonzero(caution_mask) / caution_mask.size),
    }
    return NestedImageTraceZones(
        track_polygon_xy=track_polygon,
        core_outer_polygon_xy=core_polygon,
        caution_outer_polygon_xy=caution_polygon,
        fitted_rails_xy=np.stack((line_0, line_1)),
        track_mask=track_mask,
        core_outer_mask=core_mask,
        caution_outer_mask=caution_mask,
        coverage=coverage,
        nominal_gauge_m=float(nominal_gauge_m),
        core_margin_m=float(core_margin_m),
        caution_margin_m=float(caution_margin_m),
    )


def render_nested_filled_zones(
    image: Image.Image,
    zones: NestedImageTraceZones,
    *,
    track_rgba: tuple[int, int, int, int] = (30, 64, 175, 92),
    core_rgba: tuple[int, int, int, int] = (220, 38, 38, 76),
    caution_rgba: tuple[int, int, int, int] = (245, 158, 11, 66),
) -> Image.Image:
    """Render nested fills only; no rail or polygon boundary lines."""

    base = image.convert("RGBA")
    expected = (base.height, base.width)
    if any(
        mask.shape != expected
        for mask in (zones.track_mask, zones.core_outer_mask, zones.caution_outer_mask)
    ):
        raise ValueError("zone masks and image dimensions differ")

    pixels = np.zeros((base.height, base.width, 4), dtype=np.uint8)
    caution_only = zones.caution_outer_mask > 0
    core_only = zones.core_outer_mask > 0
    track = zones.track_mask > 0
    pixels[caution_only] = np.asarray(caution_rgba, dtype=np.uint8)
    pixels[core_only] = np.asarray(core_rgba, dtype=np.uint8)
    pixels[track] = np.asarray(track_rgba, dtype=np.uint8)
    layer = Image.fromarray(pixels, mode="RGBA")
    return Image.alpha_composite(base, layer).convert("RGB")
