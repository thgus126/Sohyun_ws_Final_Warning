from __future__ import annotations

import numpy as np

from occlusion.dataset_generator import CONDITION_ORDER, prepare_condition_states
from occlusion.effects import apply_occlusion_effect
from occlusion.mask_generator import build_rail_corridor_mask


def _config() -> dict:
    conditions = {}
    for index, name in enumerate(CONDITION_ORDER):
        severity = "moderate" if name.endswith("moderate") else "severe"
        conditions[name] = {
            "type": name.split("_", 1)[0],
            "severity": severity,
            "coverage_range": [0.15, 0.30] if severity == "moderate" else [0.35, 0.55],
            "opacity_range": [0.5, 0.7] if severity == "moderate" else [0.75, 0.9],
            "blur_sigma": float(index + 1),
            "blob_count": 6 if severity == "moderate" else 10,
        }
    return {
        "global_seed": 807001,
        "conditions": conditions,
        "mask": {
            "coverage_threshold": 0.02,
            "low_frequency_grid_wh": [10, 8],
            "gaussian_edge_sigma_px": 3.0,
            "brush_strokes": True,
        },
        "rail_target": {"placement_bias": 2.5},
    }


def test_fixed_masks_are_deterministic_and_rail_targeted() -> None:
    size = (160, 120)
    rail_0 = np.asarray([[5, 110], [100, 60], [150, 35]], dtype=np.float64)
    rail_1 = np.asarray([[35, 115], [120, 70], [155, 50]], dtype=np.float64)
    corridor, prior, lines = build_rail_corridor_mask(size, rail_0, rail_1, dilation_px=8)
    from occlusion.dataset_generator import RailTarget

    target = RailTarget(corridor, prior, lines, __file__, "0807_1", "000166", {})  # type: ignore[arg-type]
    first = prepare_condition_states(size, _config(), target)
    second = prepare_condition_states(size, _config(), target)
    for name in CONDITION_ORDER:
        assert np.array_equal(first[name].mask.soft, second[name].mask.soft)
        assert first[name].opacity == second[name].opacity
        low, high = first[name].config["coverage_range"]
        assert low <= first[name].mask.coverage <= high
        assert first[name].mask.rail_corridor_coverage >= first[name].mask.coverage


def test_effect_preserves_source_and_returns_uint8() -> None:
    clean = np.full((32, 48, 3), 120, dtype=np.uint8)
    original = clean.copy()
    mask = np.zeros((32, 48), dtype=np.float32)
    mask[:, 12:36] = 1.0
    texture = np.full_like(clean, 220, dtype=np.float32)
    condition = {"type": "frost", "blur_sigma": 3.0}
    output = apply_occlusion_effect(clean, mask, texture, condition, opacity=0.7)
    assert output.dtype == np.uint8
    assert output.shape == clean.shape
    assert np.array_equal(clean, original)
    assert not np.array_equal(output, clean)
