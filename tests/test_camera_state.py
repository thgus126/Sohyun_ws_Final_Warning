from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from final_warning.camera_state import (
    apply_camera_state,
    compare_camera_images,
    label_from_visual_score,
    validate_camera_state_record,
    validate_camera_state_config,
)
from final_warning.io_utils import content_sha256
from final_warning.perception_adapter import UNITS


CONFIG = {
    "comparison_width_px": 320,
    "canny_low": 80,
    "canny_high": 160,
    "edge_tolerance_radius_px": 2,
    "minimum_reference_edge_pixels": 10,
    "luma_difference_scale": 0.5,
    "weights": {
        "reference_edge_retention": 0.35,
        "pixel_similarity": 0.25,
        "contrast_preservation": 0.15,
        "blur_preservation": 0.15,
        "luma_similarity": 0.10,
    },
    "clean_score_min": 0.990,
    "partial_score_min": 0.967,
    "eligible_physical_states": ["RISK_CANDIDATE", "LOW_PROFILE_CHANGE_CANDIDATE"],
}


def _image(path: Path, occluded: bool = False) -> None:
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    for x in range(10, 310, 20):
        cv2.line(image, (x, 0), (x, 179), (255, 255, 255), 2)
    for y in range(10, 170, 20):
        cv2.line(image, (0, y), (319, y), (255, 255, 255), 2)
    if occluded:
        image[:, :190] = cv2.GaussianBlur(image[:, :190], (0, 0), 12)
        image[:, :190] = (0.25 * image[:, :190] + 150).clip(0, 255)
    assert cv2.imwrite(str(path), image)


def _object() -> dict:
    return {
        "detection_id": "object-1",
        "track_id": None,
        "classification": {"label": "UNKNOWN", "score": None, "path": "LIDAR_ONLY"},
        "geometry": {"coordinate_frame": "os2"},
        "motion": {"velocity_mps": None},
        "camera_association": {"status": "NOT_MATCHED", "association_score": None},
        "zone": {"physical_state": "RISK_CANDIDATE"},
        "validation": {},
        "evidence_ids": ["image"],
    }


def _record(image_path: Path, input_status: str = "PRESENT") -> dict:
    return {
        "schema": "perception.v1",
        "identity": {"run_id": "source", "scene_id": "scene", "frame_id": "000001", "split": "train"},
        "observation_time": {"time_basis": "TEST", "front_l_timestamp_ns": 1, "os2_timestamp_ns": 1, "sync_timestamp_ns": 1, "sync_span_ns": 0},
        "execution": {"adapter_generated_at_utc": "2026-01-01T00:00:00Z", "execution_time_basis": "UTC"},
        "status": {"frame_status": "OK", "detail": None, "object_count": 1, "deleted_source_object_count": 0},
        "sensors": {
            "front_l": {"input_status": input_status, "availability_score": 0.8, "availability_score_type": "TEST"},
            "os2": {"input_status": "PRESENT", "availability_score": 0.9},
        },
        "processing": {},
        "units": dict(UNITS),
        "objects": [_object()],
        "warnings": [],
        "evidence": [{
            "evidence_id": "image", "kind": "SOURCE_IMAGE_REFERENCE",
            "generation_status": "REFERENCED_EXISTING", "path": str(image_path),
            "byte_size": image_path.stat().st_size, "generated_at_utc": None,
        }],
        "source_binding": {},
    }


def test_clean_and_occluded_reference_scores(tmp_path: Path) -> None:
    clean = tmp_path / "clean.png"
    occluded = tmp_path / "occluded.png"
    _image(clean)
    _image(occluded, occluded=True)
    clean_result = compare_camera_images(clean, clean, config=CONFIG)
    bad_result = compare_camera_images(occluded, clean, config=CONFIG)
    assert label_from_visual_score(clean_result["visual_condition_score"], CONFIG) == "CLEAN"
    assert bad_result["visual_condition_score"] < CONFIG["partial_score_min"]
    assert label_from_visual_score(bad_result["visual_condition_score"], CONFIG) == "DEGRADED"


def test_sidecar_preserves_perception_and_adds_fusion_diagnostic(tmp_path: Path) -> None:
    clean = tmp_path / "clean.png"
    _image(clean)
    source = _record(clean)
    original = deepcopy(source)
    digest = content_sha256(source)
    outputs, summary = apply_camera_state(
        [source], config=CONFIG,
        references={("scene", "000001"): {"path": str(clean), "kind": "TEST_CLEAN"}},
        output_run_id="camera-state",
    )
    assert source == original
    assert content_sha256(source) == digest
    assert outputs[0]["objects"] == source["objects"]
    state = outputs[0]["sensors"]["front_l"]["camera_state"]
    assert state["label"] == "CLEAN"
    assert state["fusion_consistency"]["eligible_object_count"] == 1
    assert state["fusion_consistency"]["matched_and_used_count"] == 0
    assert summary["deleted_object_count"] == 0
    validate_camera_state_record(outputs[0])


def test_missing_input_and_reference_are_not_guessed(tmp_path: Path) -> None:
    clean = tmp_path / "clean.png"
    _image(clean)
    missing_input, _ = apply_camera_state(
        [_record(clean, "MISSING")], config=CONFIG, references={}, output_run_id="out",
    )
    assert missing_input[0]["sensors"]["front_l"]["camera_state"]["label"] == "UNAVAILABLE"
    unknown, _ = apply_camera_state(
        [_record(clean)], config=CONFIG, references={}, output_run_id="out",
    )
    state = unknown[0]["sensors"]["front_l"]["camera_state"]
    assert state["label"] == "UNKNOWN"
    assert state["visual_condition_score"] is None


def test_config_rejects_nonunit_weights() -> None:
    bad = deepcopy(CONFIG)
    bad["weights"]["pixel_similarity"] = 0.5
    try:
        validate_camera_state_config(bad)
    except ValueError as exc:
        assert "sum to one" in str(exc)
    else:
        raise AssertionError("invalid weights were accepted")
