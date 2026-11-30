from __future__ import annotations

import numpy as np

from final_warning.camera_occlusion import (
    apply_protection_window_contamination,
    build_protection_window_contamination,
)


def test_sequence_occlusion_is_seeded_and_static() -> None:
    first = build_protection_window_contamination((320, 240), seed=20260916)
    second = build_protection_window_contamination((320, 240), seed=20260916)

    np.testing.assert_array_equal(first.alpha, second.alpha)
    np.testing.assert_array_equal(first.binary_mask, second.binary_mask)
    np.testing.assert_array_equal(first.tint_rgb, second.tint_rgb)
    assert 0.05 < float(first.binary_mask.mean()) < 0.75


def test_occlusion_does_not_modify_clean_input() -> None:
    rng = np.random.default_rng(4)
    clean = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    original = clean.copy()
    contamination = build_protection_window_contamination((160, 120), seed=9)

    occluded = apply_protection_window_contamination(clean, contamination)

    np.testing.assert_array_equal(clean, original)
    assert occluded.shape == clean.shape
    assert occluded.dtype == np.uint8
    assert not np.array_equal(occluded, clean)
