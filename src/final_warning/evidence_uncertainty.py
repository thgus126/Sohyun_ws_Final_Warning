"""Pure streaming statistics for Evidence U-Net uncertainty diagnostics."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


class BoundedHistogramStats:
    """Accumulate finite bounded values without retaining dense prediction maps.

    Means, population standard deviations, extrema, and boundary fractions are
    accumulated directly.  Percentiles are deterministic histogram estimates;
    their maximum bin-width error is included in :meth:`summary`.
    """

    def __init__(
        self,
        lower: float,
        upper: float,
        *,
        bins: int = 65_536,
        near_tolerance: float = 0.01,
    ) -> None:
        lower = float(lower)
        upper = float(upper)
        near_tolerance = float(near_tolerance)
        if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
            raise ValueError("statistics bounds must be finite and increasing")
        if int(bins) < 2:
            raise ValueError("histogram bins must be at least two")
        if not math.isfinite(near_tolerance) or not 0.0 <= near_tolerance <= (upper - lower) / 2.0:
            raise ValueError("near-bound tolerance is outside the bounded range")
        self.lower = lower
        self.upper = upper
        self.bins = int(bins)
        self.near_tolerance = near_tolerance
        self.histogram = np.zeros(self.bins, dtype=np.int64)
        self.count = 0
        self.total = 0.0
        self.total_squared = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf
        self.at_lower_count = 0
        self.at_upper_count = 0
        self.near_lower_count = 0
        self.near_upper_count = 0

    @property
    def bin_width(self) -> float:
        return (self.upper - self.lower) / self.bins

    def update(self, values: np.ndarray | Iterable[float]) -> None:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if array.size == 0:
            return
        if not np.isfinite(array).all():
            raise ValueError("uncertainty statistics received NaN or Inf")
        if bool((array < self.lower).any()) or bool((array > self.upper).any()):
            raise ValueError("uncertainty statistics received an out-of-range value")
        counts, _ = np.histogram(array, bins=self.bins, range=(self.lower, self.upper))
        self.histogram += counts.astype(np.int64, copy=False)
        self.count += int(array.size)
        self.total += float(array.sum(dtype=np.float64))
        self.total_squared += float(np.square(array).sum(dtype=np.float64))
        self.minimum = min(self.minimum, float(array.min()))
        self.maximum = max(self.maximum, float(array.max()))
        self.at_lower_count += int(np.count_nonzero(array == self.lower))
        self.at_upper_count += int(np.count_nonzero(array == self.upper))
        self.near_lower_count += int(np.count_nonzero(array <= self.lower + self.near_tolerance))
        self.near_upper_count += int(np.count_nonzero(array >= self.upper - self.near_tolerance))

    def percentile(self, probability: float) -> float:
        probability = float(probability)
        if self.count <= 0:
            raise ValueError("cannot compute a percentile from zero values")
        if not 0.0 <= probability <= 1.0:
            raise ValueError("percentile probability must be in [0,1]")
        if probability == 0.0:
            return self.minimum
        if probability == 1.0:
            return self.maximum
        rank = probability * (self.count - 1)
        if rank < self.at_lower_count:
            return self.lower
        if rank >= self.count - self.at_upper_count:
            return self.upper
        cumulative = np.cumsum(self.histogram, dtype=np.int64)
        index = int(np.searchsorted(cumulative, rank, side="right"))
        index = min(index, self.bins - 1)
        previous = int(cumulative[index - 1]) if index else 0
        in_bin = int(self.histogram[index])
        fraction = 0.0 if in_bin <= 0 else min(max((rank - previous) / in_bin, 0.0), 1.0)
        estimate = self.lower + (index + fraction) * self.bin_width
        return min(max(estimate, self.minimum), self.maximum)

    def summary(self) -> dict[str, float | int | str]:
        if self.count <= 0:
            raise ValueError("cannot summarize zero values")
        mean = self.total / self.count
        variance = max(self.total_squared / self.count - mean * mean, 0.0)
        return {
            "count": self.count,
            "mean": mean,
            "std_population": math.sqrt(variance),
            "p05": self.percentile(0.05),
            "p50": self.percentile(0.50),
            "p95": self.percentile(0.95),
            "min": self.minimum,
            "max": self.maximum,
            "lower_bound": self.lower,
            "upper_bound": self.upper,
            "fraction_exactly_at_lower_bound": self.at_lower_count / self.count,
            "fraction_exactly_at_upper_bound": self.at_upper_count / self.count,
            "near_bound_tolerance": self.near_tolerance,
            "fraction_within_tolerance_of_lower_bound": self.near_lower_count / self.count,
            "fraction_within_tolerance_of_upper_bound": self.near_upper_count / self.count,
            "percentile_method": "DETERMINISTIC_FIXED_RANGE_HISTOGRAM_LINEAR_WITHIN_BIN",
            "histogram_bins": self.bins,
            "percentile_max_bin_width_error": self.bin_width,
        }


class StreamingBivariateStats:
    """Numerically stable streaming moments and Pearson correlation."""

    def __init__(self) -> None:
        self.count = 0
        self.mean_x = 0.0
        self.mean_y = 0.0
        self.m2_x = 0.0
        self.m2_y = 0.0
        self.co_moment = 0.0

    def update(
        self,
        x_values: np.ndarray | Iterable[float],
        y_values: np.ndarray | Iterable[float],
    ) -> None:
        x = np.asarray(x_values, dtype=np.float64).reshape(-1)
        y = np.asarray(y_values, dtype=np.float64).reshape(-1)
        if x.shape != y.shape:
            raise ValueError("paired statistics require matching shapes")
        if x.size == 0:
            return
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("paired statistics received NaN or Inf")

        batch_count = int(x.size)
        batch_mean_x = float(x.mean(dtype=np.float64))
        batch_mean_y = float(y.mean(dtype=np.float64))
        centered_x = x - batch_mean_x
        centered_y = y - batch_mean_y
        batch_m2_x = float(np.dot(centered_x, centered_x))
        batch_m2_y = float(np.dot(centered_y, centered_y))
        batch_co_moment = float(np.dot(centered_x, centered_y))
        if self.count == 0:
            self.count = batch_count
            self.mean_x = batch_mean_x
            self.mean_y = batch_mean_y
            self.m2_x = batch_m2_x
            self.m2_y = batch_m2_y
            self.co_moment = batch_co_moment
            return

        old_count = self.count
        combined_count = old_count + batch_count
        weight = old_count * batch_count / combined_count
        delta_x = batch_mean_x - self.mean_x
        delta_y = batch_mean_y - self.mean_y
        self.mean_x += delta_x * batch_count / combined_count
        self.mean_y += delta_y * batch_count / combined_count
        self.m2_x += batch_m2_x + delta_x * delta_x * weight
        self.m2_y += batch_m2_y + delta_y * delta_y * weight
        self.co_moment += batch_co_moment + delta_x * delta_y * weight
        self.count = combined_count

    def summary(self) -> dict[str, float | int | str | None]:
        if self.count <= 0:
            raise ValueError("cannot summarize zero paired values")
        variance_x = max(self.m2_x / self.count, 0.0)
        variance_y = max(self.m2_y / self.count, 0.0)
        covariance = self.co_moment / self.count
        denominator = math.sqrt(max(self.m2_x, 0.0) * max(self.m2_y, 0.0))
        if denominator == 0.0:
            correlation = None
            status = "UNDEFINED_ZERO_VARIANCE"
        else:
            correlation = self.co_moment / denominator
            if not math.isfinite(correlation):
                raise FloatingPointError("non-finite Pearson correlation")
            correlation = min(max(correlation, -1.0), 1.0)
            status = "DEFINED"
        return {
            "count": self.count,
            "x_mean": self.mean_x,
            "y_mean": self.mean_y,
            "x_std_population": math.sqrt(variance_x),
            "y_std_population": math.sqrt(variance_y),
            "covariance_population": covariance,
            "pearson_r": correlation,
            "pearson_status": status,
            "method": "STREAMING_PARALLEL_WELFORD_POPULATION_MOMENTS",
        }
