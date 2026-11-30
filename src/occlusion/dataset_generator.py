"""Configuration and deterministic state construction for occlusion datasets."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .effects import build_effect_texture
from .mask_generator import GeneratedMask, build_rail_corridor_mask, generate_condition_mask
from .utils import derive_seed


CONDITION_ORDER = (
    "dirt_moderate",
    "dirt_severe",
    "smudge_moderate",
    "smudge_severe",
    "frost_moderate",
    "frost_severe",
)


@dataclass(frozen=True)
class RailTarget:
    """Fixed image-space rail corridor used only as an occlusion placement prior."""

    corridor: np.ndarray
    placement_prior: np.ndarray
    fitted_lines: np.ndarray
    submission_path: Path
    sequence: str
    sync_frame: str
    submission_row: dict[str, Any]


@dataclass(frozen=True)
class ConditionState:
    """All fixed per-condition values shared by the complete sequence."""

    name: str
    config: dict[str, Any]
    seed: int
    opacity: float
    mask: GeneratedMask
    texture_rgb: np.ndarray


def load_occlusion_config(path: str | Path) -> tuple[Path, dict[str, Any]]:
    """Load and strictly validate the v1 six-condition configuration."""

    target = Path(path).resolve(strict=True)
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("occlusion config must be a schema-v1 mapping")
    if payload.get("sequence") != "0807_1":
        raise ValueError("this v1 generator is restricted to sequence 0807_1")
    if payload.get("camera") != "front_l" or payload.get("lidar") != "ouster2":
        raise ValueError("occlusion input contract must remain front_l + ouster2")
    temporal = payload.get("temporal", {})
    if temporal.get("fixed_mask_per_sequence") is not True:
        raise ValueError("fixed_mask_per_sequence must be true")
    if temporal.get("temporal_jitter") is not False:
        raise ValueError("v1 baseline requires temporal_jitter=false")
    conditions = payload.get("conditions")
    if not isinstance(conditions, dict) or tuple(conditions) != CONDITION_ORDER:
        raise ValueError(f"conditions must appear exactly in this order: {CONDITION_ORDER}")
    for name, condition in conditions.items():
        if not isinstance(condition, dict):
            raise ValueError(f"condition {name} is not a mapping")
        low, high = map(float, condition["coverage_range"])
        opacity_low, opacity_high = map(float, condition["opacity_range"])
        if not 0.0 < low < high < 1.0:
            raise ValueError(f"invalid coverage range for {name}")
        if not 0.0 < opacity_low <= opacity_high <= 1.0:
            raise ValueError(f"invalid opacity range for {name}")
        if float(condition["blur_sigma"]) <= 0.0:
            raise ValueError(f"invalid blur sigma for {name}")
    return target, payload


def load_rail_target(
    project_root: Path,
    image_size_wh: tuple[int, int],
    config: dict[str, Any],
) -> RailTarget:
    """Load the configured human trace and turn it into a fixed straight corridor."""

    section = config["rail_target"]
    submission_path = Path(section["trace_submission"])
    if not submission_path.is_absolute():
        submission_path = project_root / submission_path
    submission_path = submission_path.resolve(strict=True)
    submission = json.loads(submission_path.read_text(encoding="utf-8"))
    target_sequence = str(section["trace_sequence"])
    target_frame = str(section["trace_sync_frame"])
    rows = [
        row
        for row in submission.get("rows", [])
        if str(row.get("sequence")) == target_sequence
        and str(row.get("sync_frame")) == target_frame
    ]
    if len(rows) != 1:
        raise ValueError(
            f"expected one trace row for {target_sequence}/{target_frame}, found {len(rows)}"
        )
    row = rows[0]
    rail_0 = np.asarray(row["rail_0_pixel_polyline"], dtype=np.float64)
    rail_1 = np.asarray(row["rail_1_pixel_polyline"], dtype=np.float64)
    corridor, prior, fitted_lines = build_rail_corridor_mask(
        image_size_wh,
        rail_0,
        rail_1,
        dilation_px=int(section["corridor_dilation_px"]),
    )
    return RailTarget(
        corridor=corridor,
        placement_prior=prior,
        fitted_lines=fitted_lines,
        submission_path=submission_path,
        sequence=target_sequence,
        sync_frame=target_frame,
        submission_row=row,
    )


def prepare_condition_states(
    image_size_wh: tuple[int, int],
    config: dict[str, Any],
    rail_target: RailTarget,
) -> dict[str, ConditionState]:
    """Construct one deterministic fixed mask, opacity, and texture per condition."""

    return prepare_selected_condition_states(
        image_size_wh,
        config,
        rail_target,
        CONDITION_ORDER,
    )


def prepare_selected_condition_states(
    image_size_wh: tuple[int, int],
    config: dict[str, Any],
    rail_target: RailTarget,
    condition_names: tuple[str, ...],
    *,
    seed_namespace: str | None = None,
) -> dict[str, ConditionState]:
    """Construct selected fixed conditions, optionally namespaced per sequence."""

    global_seed = int(config["global_seed"])
    result: dict[str, ConditionState] = {}
    for name in condition_names:
        if name not in config["conditions"]:
            raise KeyError(f"condition is absent from config: {name}")
        condition = dict(config["conditions"][name])
        seed_name = name if seed_namespace is None else f"{seed_namespace}:{name}"
        seed = derive_seed(global_seed, seed_name)
        rng = np.random.default_rng(derive_seed(seed, "opacity"))
        opacity_low, opacity_high = map(float, condition["opacity_range"])
        opacity = float(rng.uniform(opacity_low, opacity_high))
        mask = generate_condition_mask(
            image_size_wh,
            rail_target.placement_prior,
            rail_target.corridor,
            condition,
            config["mask"],
            placement_bias=float(config["rail_target"]["placement_bias"]),
            seed=derive_seed(seed, "mask"),
        )
        texture = build_effect_texture(
            image_size_wh,
            str(condition["type"]),
            seed=derive_seed(seed, "texture"),
        )
        result[name] = ConditionState(
            name=name,
            config=condition,
            seed=seed,
            opacity=opacity,
            mask=mask,
            texture_rgb=texture,
        )
    return result
