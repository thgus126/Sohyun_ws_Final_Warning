import numpy as np
from PIL import Image

from final_warning.image_trace_zone import (
    build_image_trace_zone,
    build_nested_image_trace_zones,
    render_filled_zone,
    render_nested_filled_zones,
)


def test_image_trace_zone_is_fill_only_and_preserves_outside_pixels():
    size = (100, 80)
    rail_0 = np.asarray([[5, 60], [50, 45], [95, 30]], dtype=np.float64)
    rail_1 = np.asarray([[5, 75], [50, 60], [95, 45]], dtype=np.float64)
    zone = build_image_trace_zone(size, rail_0, rail_1)

    assert zone.mask.shape == (80, 100)
    assert 0.0 < zone.coverage < 1.0
    assert zone.mask[52, 50] == 255
    assert zone.mask[5, 50] == 0

    source = Image.new("RGB", size, (100, 120, 140))
    rendered = np.asarray(render_filled_zone(source, zone))
    assert np.array_equal(rendered[5, 50], [100, 120, 140])
    assert not np.array_equal(rendered[52, 50], [100, 120, 140])


def test_image_trace_zone_aligns_opposite_line_directions():
    size = (120, 90)
    rail_0 = np.asarray([[0, 55], [119, 25]], dtype=np.float64)
    rail_1 = np.asarray([[119, 45], [0, 75]], dtype=np.float64)
    zone = build_image_trace_zone(size, rail_0, rail_1)
    assert zone.mask[50, 60] == 255
    assert np.dot(
        zone.fitted_rails_xy[0, 1] - zone.fitted_rails_xy[0, 0],
        zone.fitted_rails_xy[1, 1] - zone.fitted_rails_xy[1, 0],
    ) > 0.0


def test_nested_image_trace_zones_are_strictly_nested():
    size = (120, 90)
    rail_0 = np.asarray([[0, 45], [60, 35], [119, 25]], dtype=np.float64)
    rail_1 = np.asarray([[0, 70], [60, 60], [119, 50]], dtype=np.float64)
    zones = build_nested_image_trace_zones(size, rail_0, rail_1)

    track = zones.track_mask > 0
    core = zones.core_outer_mask > 0
    caution = zones.caution_outer_mask > 0
    assert np.all(~track | core)
    assert np.all(~core | caution)
    assert zones.coverage["on_track"] < zones.coverage["core_outer"]
    assert zones.coverage["core_outer"] < zones.coverage["caution_outer"]


def test_nested_zone_render_preserves_pixels_outside_all_bands():
    size = (100, 80)
    rail_0 = np.asarray([[5, 55], [50, 45], [95, 35]], dtype=np.float64)
    rail_1 = np.asarray([[5, 65], [50, 55], [95, 45]], dtype=np.float64)
    zones = build_nested_image_trace_zones(size, rail_0, rail_1)
    source = Image.new("RGB", size, (80, 100, 120))
    rendered = np.asarray(render_nested_filled_zones(source, zones))
    assert np.array_equal(rendered[2, 50], [80, 100, 120])
    assert not np.array_equal(rendered[50, 50], [80, 100, 120])


def test_nested_zone_clips_partly_visible_corridor_to_left_image_edge():
    size = (100, 80)
    rail_0 = np.asarray([[0, 60], [50, 45], [99, 30]], dtype=np.float64)
    # The fitted second rail exits through the bottom near x=30.  Its line
    # extension still bounds a visible corridor between rail_0 and the image
    # bottom for x<30, which must not be discarded.
    rail_1 = np.asarray([[30, 79], [65, 64], [99, 50]], dtype=np.float64)
    zones = build_nested_image_trace_zones(size, rail_0, rail_1)

    assert zones.track_polygon_xy[:, 0].min() == 0.0
    assert zones.track_mask[70, 0] == 255
    assert zones.track_mask[20, 0] == 0
    assert np.all(~(zones.track_mask > 0) | (zones.core_outer_mask > 0))
    assert np.all(~(zones.core_outer_mask > 0) | (zones.caution_outer_mask > 0))
