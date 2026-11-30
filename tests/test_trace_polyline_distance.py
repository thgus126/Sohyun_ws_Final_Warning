from __future__ import annotations

import numpy as np

from tools.build_rail_head_trace_extrinsic_review import _signed_line_distance


def test_signed_distance_uses_all_polyline_segments() -> None:
    trace = np.asarray([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    query = np.asarray([[1.5, 1.0]])

    distance = _signed_line_distance(query, trace)

    np.testing.assert_allclose(distance, [np.sqrt(0.125)])


def test_signed_distance_ignores_duplicate_trace_points() -> None:
    trace = np.asarray([[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]])
    query = np.asarray([[1.0, -2.0], [1.0, 3.0]])

    distance = _signed_line_distance(query, trace)

    np.testing.assert_allclose(distance, [-2.0, 3.0])
