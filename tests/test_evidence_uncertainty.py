import math

import numpy as np
import pytest

from final_warning.evidence_uncertainty import BoundedHistogramStats, StreamingBivariateStats


def test_bounded_histogram_stats_aggregate_batches_and_boundary_fractions() -> None:
    stats = BoundedHistogramStats(-8.0, 8.0, bins=16_000, near_tolerance=0.01)
    stats.update(np.asarray([-8.0, -7.995, -4.0], dtype=np.float32))
    stats.update(np.asarray([0.0, 4.0, 7.995, 8.0], dtype=np.float64))

    summary = stats.summary()
    values = np.asarray([-8.0, -7.995, -4.0, 0.0, 4.0, 7.995, 8.0], dtype=np.float64)
    assert summary["count"] == len(values)
    # One update intentionally arrives as float32, as model output commonly
    # does, so allow its representational rounding in the exact moments.
    assert summary["mean"] == pytest.approx(float(values.mean()), abs=1e-7)
    assert summary["std_population"] == pytest.approx(float(values.std()), abs=1e-7)
    assert summary["min"] == -8.0
    assert summary["max"] == 8.0
    assert summary["fraction_exactly_at_lower_bound"] == pytest.approx(1.0 / 7.0)
    assert summary["fraction_exactly_at_upper_bound"] == pytest.approx(1.0 / 7.0)
    assert summary["fraction_within_tolerance_of_lower_bound"] == pytest.approx(2.0 / 7.0)
    assert summary["fraction_within_tolerance_of_upper_bound"] == pytest.approx(2.0 / 7.0)
    assert float(summary["p50"]) == pytest.approx(
        0.0, abs=float(summary["percentile_max_bin_width_error"])
    )
    assert summary["percentile_method"] == (
        "DETERMINISTIC_FIXED_RANGE_HISTOGRAM_LINEAR_WITHIN_BIN"
    )


def test_bounded_histogram_stats_preserve_exact_bound_percentiles() -> None:
    stats = BoundedHistogramStats(-8.0, 8.0, bins=256, near_tolerance=0.01)
    stats.update(np.asarray([-8.0] * 20 + [0.0] * 60 + [8.0] * 20))

    assert stats.percentile(0.05) == -8.0
    assert stats.percentile(0.95) == 8.0
    assert math.isfinite(float(stats.summary()["std_population"]))


@pytest.mark.parametrize(
    "values",
    (
        np.asarray([np.nan]),
        np.asarray([np.inf]),
        np.asarray([-8.0001]),
        np.asarray([8.0001]),
    ),
)
def test_bounded_histogram_stats_fail_closed(values: np.ndarray) -> None:
    stats = BoundedHistogramStats(-8.0, 8.0)
    with pytest.raises(ValueError):
        stats.update(values)


def test_bounded_histogram_stats_reject_empty_summary_and_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="zero values"):
        BoundedHistogramStats(-8.0, 8.0).summary()
    with pytest.raises(ValueError, match="bounds"):
        BoundedHistogramStats(8.0, -8.0)
    with pytest.raises(ValueError, match="tolerance"):
        BoundedHistogramStats(-8.0, 8.0, near_tolerance=9.0)


def test_streaming_bivariate_stats_match_direct_population_moments_across_batches() -> None:
    x = np.asarray([0.2, 0.5, 1.0, 2.0, 3.5], dtype=np.float64)
    y = np.asarray([0.1, 0.4, 0.8, 1.7, 3.0], dtype=np.float64)
    stats = StreamingBivariateStats()
    stats.update(x[:2], y[:2])
    stats.update(x[2:], y[2:])

    summary = stats.summary()
    assert summary["count"] == x.size
    assert summary["x_mean"] == pytest.approx(float(x.mean()))
    assert summary["y_mean"] == pytest.approx(float(y.mean()))
    assert summary["x_std_population"] == pytest.approx(float(x.std()))
    assert summary["y_std_population"] == pytest.approx(float(y.std()))
    assert summary["covariance_population"] == pytest.approx(
        float(np.mean((x - x.mean()) * (y - y.mean())))
    )
    assert summary["pearson_r"] == pytest.approx(float(np.corrcoef(x, y)[0, 1]))
    assert summary["pearson_status"] == "DEFINED"


def test_streaming_bivariate_stats_reports_undefined_zero_variance() -> None:
    stats = StreamingBivariateStats()
    stats.update(np.ones(4), np.asarray([0.1, 0.2, 0.3, 0.4]))

    summary = stats.summary()
    assert summary["pearson_r"] is None
    assert summary["pearson_status"] == "UNDEFINED_ZERO_VARIANCE"
    assert summary["y_mean"] == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("x", "y", "message"),
    (
        (np.ones(2), np.ones(3), "matching shapes"),
        (np.asarray([1.0, np.nan]), np.ones(2), "NaN or Inf"),
        (np.ones(2), np.asarray([1.0, np.inf]), "NaN or Inf"),
    ),
)
def test_streaming_bivariate_stats_fail_closed(
    x: np.ndarray, y: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        StreamingBivariateStats().update(x, y)


def test_streaming_bivariate_stats_reject_empty_summary() -> None:
    with pytest.raises(ValueError, match="zero paired values"):
        StreamingBivariateStats().summary()
