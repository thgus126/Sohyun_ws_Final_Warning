"""Deterministic camera-occlusion dataset construction."""

from .dataset_generator import ConditionState, prepare_condition_states, prepare_selected_condition_states
from .effects import apply_occlusion_effect
from .mask_generator import build_rail_corridor_mask, generate_condition_mask

__all__ = [
    "ConditionState",
    "apply_occlusion_effect",
    "build_rail_corridor_mask",
    "generate_condition_mask",
    "prepare_condition_states",
    "prepare_selected_condition_states",
]
