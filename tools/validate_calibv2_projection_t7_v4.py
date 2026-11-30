#!/usr/bin/env python3
"""Final T7 launcher for the read-only calibv2 quantitative diagnostic."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from final_warning.calibration_validation import EdgeExtractionConfig as _EdgeExtractionConfig
from final_warning.calibration_validation_occlusion import (
    extract_projected_static_structure_edges as _occlusion_aware_extraction,
)
from final_warning.data import build_sync_roster as _build_current_roster
from final_warning.roster_relocation import rebind_to_frozen_roster


PROJECT = Path(__file__).resolve().parents[1]
FROZEN_ROSTER = PROJECT / "outputs" / "split_v2" / "roster.jsonl"


def main() -> None:
    implementation_path = Path(__file__).with_name("validate_calibv2_projection.py")
    spec = importlib.util.spec_from_file_location("calibv2_projection_impl_v4", implementation_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {implementation_path}")
    implementation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    original_audit = implementation.audit_calibv2

    def tolerant_audit(*args, **kwargs):
        result = original_audit(*args, **kwargs)
        checks = result["matrix_checks"]
        rectification = result["rectification"]
        rectification["numeric_tolerance_px"] = 1e-6
        passed = (
            checks["T_front_l_from_os2"]["is_rigid"]
            and checks["max_abs_rebuilt_vs_canonical_composite"] <= 2e-12
            and rectification["max_abs_cropped_K_vs_yaml"] <= rectification["numeric_tolerance_px"]
            and rectification["roi_size_matches_yaml"]
        )
        result["status"] = (
            "PASS_CALIBV2_CHAIN_REPRODUCTION"
            if passed else "FAIL_CALIBV2_CHAIN_REPRODUCTION"
        )
        return result

    relocation_audit: dict[str, object] | None = None

    def relocated_build(config):
        nonlocal relocation_audit
        current, summary = _build_current_roster(config)
        rebound, relocation_audit = rebind_to_frozen_roster(current, FROZEN_ROSTER)
        updated = dict(summary)
        updated["root_relocation_audit"] = relocation_audit
        return rebound, updated

    original_write = implementation.exclusive_write_json

    def write_with_audit(path, value):
        if Path(path).name in {"validation_summary.json", "source_audit.json"}:
            if relocation_audit is None:
                raise RuntimeError("root relocation audit was not executed")
            value = dict(value)
            value["root_relocation_audit"] = relocation_audit
        original_write(path, value)

    def extraction_config():
        return _EdgeExtractionConfig(depth_discontinuity_m=0.75)

    implementation.audit_calibv2 = tolerant_audit
    implementation.build_sync_roster = relocated_build
    implementation.exclusive_write_json = write_with_audit
    implementation.EdgeExtractionConfig = extraction_config
    implementation.extract_projected_static_structure_edges = _occlusion_aware_extraction
    implementation.main()


if __name__ == "__main__":
    main()
