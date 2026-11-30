from __future__ import annotations

import numpy as np

from final_warning.trace_geometry import fit_straight_trace, prepare_trace


def test_fit_straight_trace_returns_one_image_spanning_line() -> None:
    clicks = np.asarray(
        [[2.0, 42.0], [25.0, 37.0], [50.0, 31.5], [74.0, 28.0], [96.0, 20.0]]
    )

    line = fit_straight_trace(clicks, (100, 50))

    assert line.shape == (2, 2)
    assert np.all(line >= 0.0)
    assert np.all(line <= np.asarray([99.0, 49.0]))
    assert all(
        np.isclose(point[0], 0.0)
        or np.isclose(point[0], 99.0)
        or np.isclose(point[1], 0.0)
        or np.isclose(point[1], 49.0)
        for point in line
    )
    assert np.linalg.norm(line[1] - line[0]) > 90.0


def test_polyline_mode_preserves_submitted_points() -> None:
    clicks = np.asarray([[1.0, 2.0], [4.0, 5.0], [8.0, 7.0]])

    prepared = prepare_trace(clicks, "polyline", (10, 10))

    np.testing.assert_array_equal(prepared, clicks)
