import csv
import json
from pathlib import Path

import numpy as np
import pytest

from final_warning.data import SyncRecord
from final_warning.evidence_unet_data import (
    EvidenceCacheIndex,
    configured_condition_sets,
    load_verified_occlusion_rows,
)
from final_warning.gpu_audit import validate_gpu_binding
from final_warning.io_utils import sha256_file


OCCLUSION_FIELDS = (
    "scene_id",
    "split",
    "frame_id",
    "camera_frame",
    "lidar_frame",
    "camera_timestamp_ns",
    "lidar_timestamp_ns",
    "sync_timestamp_ns",
    "sync_span_ns",
    "clean_rgb_path",
    "lidar_path",
    "condition",
    "occluded_rgb_path",
    "mask_path",
    "mask_coverage",
    "seed",
    "source_record_sha256",
)


def _record(
    root: Path,
    *,
    sequence: str,
    split: str,
    sync_frame: str,
    timestamp_base: int,
) -> SyncRecord:
    camera_frame = f"camera_{sync_frame}"
    lidar_frame = f"lidar_{sync_frame}"
    return SyncRecord(
        sequence=sequence,
        split=split,  # type: ignore[arg-type]
        sync_frame=sync_frame,
        camera_frame=camera_frame,
        lidar_frame=lidar_frame,
        camera_path=str(root / "dataset" / sequence / "front_l" / f"{camera_frame}.png"),
        lidar_path=str(root / "dataset" / sequence / "ouster2" / f"{lidar_frame}.npy"),
        camera_timestamp_ns=timestamp_base,
        lidar_timestamp_ns=timestamp_base + 10,
        sync_timestamp_ns=timestamp_base + 5,
        sync_span_ns=10,
        record_sha256=(sequence + sync_frame).encode("utf-8").hex().ljust(64, "0")[:64],
    )


def _manifest_row(record: SyncRecord, *, condition: str = "dirt_severe") -> dict[str, object]:
    stale_root = Path("/retired/T71/workspace")
    camera_name = Path(record.camera_path).name
    lidar_name = Path(record.lidar_path).name
    return {
        "scene_id": record.sequence,
        "split": record.split,
        "frame_id": record.sync_frame,
        "camera_frame": record.camera_frame,
        "lidar_frame": record.lidar_frame,
        "camera_timestamp_ns": record.camera_timestamp_ns,
        "lidar_timestamp_ns": record.lidar_timestamp_ns,
        "sync_timestamp_ns": record.sync_timestamp_ns,
        "sync_span_ns": record.sync_span_ns,
        "clean_rgb_path": stale_root / "dataset" / record.sequence / "front_l" / camera_name,
        "lidar_path": stale_root / "dataset" / record.sequence / "ouster2" / lidar_name,
        "condition": condition,
        "occluded_rgb_path": (
            stale_root
            / "artifacts"
            / "occluded_rgb"
            / condition
            / record.split
            / record.sequence
            / camera_name
        ),
        "mask_path": (
            stale_root / "artifacts" / "masks" / condition / record.sequence / "base_mask.png"
        ),
        "mask_coverage": 0.25,
        "seed": 17,
        "source_record_sha256": record.record_sha256,
    }


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OCCLUSION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _materialize_artifacts(
    artifact_root: Path,
    record: SyncRecord,
    *,
    condition: str = "dirt_severe",
) -> tuple[Path, Path]:
    occluded = (
        artifact_root
        / "occluded_rgb"
        / condition
        / record.split
        / record.sequence
        / Path(record.camera_path).name
    )
    mask = artifact_root / "masks" / condition / record.sequence / "base_mask.png"
    occluded.parent.mkdir(parents=True, exist_ok=True)
    mask.parent.mkdir(parents=True, exist_ok=True)
    occluded.write_bytes(b"synthetic occluded image identity")
    mask.write_bytes(b"synthetic mask identity")
    return occluded.resolve(), mask.resolve()


def test_manifest_filters_test_before_resolving_payload_paths(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifact"
    artifact_root.mkdir()
    records = [
        _record(tmp_path, sequence="0807_1", split="train", sync_frame="000001", timestamp_base=100),
        _record(tmp_path, sequence="0807_6", split="val", sync_frame="000002", timestamp_base=200),
        _record(tmp_path, sequence="0807_5", split="test", sync_frame="000003", timestamp_base=300),
    ]
    expected_paths = [_materialize_artifacts(artifact_root, row) for row in records[:2]]
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [_manifest_row(row) for row in records])

    selected, audit = load_verified_occlusion_rows(
        manifest,
        artifact_root,
        records,
        allowed_splits={"train", "val"},
        conditions={"dirt_severe"},
    )

    assert [(row.sequence, row.split) for row in selected] == [
        ("0807_1", "train"),
        ("0807_6", "val"),
    ]
    assert [Path(row.occluded_rgb_path) for row in selected] == [item[0] for item in expected_paths]
    assert audit["excluded_split_row_count"] == 1
    assert audit["test_payload_paths_resolved"] == 0
    with pytest.raises(ValueError, match="test is sealed"):
        load_verified_occlusion_rows(
            manifest,
            artifact_root,
            records,
            allowed_splits={"test"},
        )


def test_manifest_rejects_duplicate_scene_frame_condition(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifact"
    artifact_root.mkdir()
    record = _record(
        tmp_path, sequence="0807_1", split="train", sync_frame="000001", timestamp_base=100
    )
    _materialize_artifacts(artifact_root, record)
    row = _manifest_row(record)
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [row, dict(row)])

    with pytest.raises(ValueError, match="duplicate occlusion sample key"):
        load_verified_occlusion_rows(manifest, artifact_root, [record])


@pytest.mark.parametrize(
    ("field", "bad_value"),
    (
        ("camera_frame", "wrong-camera-frame"),
        ("camera_timestamp_ns", 101),
        ("sync_span_ns", 11),
        ("source_record_sha256", "f" * 64),
    ),
)
def test_manifest_rejects_roster_identity_mismatch(
    tmp_path: Path,
    field: str,
    bad_value: object,
) -> None:
    artifact_root = tmp_path / "artifact"
    artifact_root.mkdir()
    record = _record(
        tmp_path, sequence="0807_1", split="train", sync_frame="000001", timestamp_base=100
    )
    _materialize_artifacts(artifact_root, record)
    row = _manifest_row(record)
    row[field] = bad_value
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [row])

    with pytest.raises(ValueError, match=field):
        load_verified_occlusion_rows(manifest, artifact_root, [record])


@pytest.mark.parametrize("field", ("clean_rgb_path", "lidar_path", "occluded_rgb_path", "mask_path"))
def test_stale_path_relocation_rejects_wrong_basename_or_layout(
    tmp_path: Path,
    field: str,
) -> None:
    artifact_root = tmp_path / "artifact"
    artifact_root.mkdir()
    record = _record(
        tmp_path, sequence="0807_1", split="train", sync_frame="000001", timestamp_base=100
    )
    _materialize_artifacts(artifact_root, record)
    row = _manifest_row(record)
    row[field] = Path(str(row[field])).with_name("wrong-name.bin")
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, [row])

    with pytest.raises(ValueError, match="identity mismatch|layout mismatch"):
        load_verified_occlusion_rows(manifest, artifact_root, [record])


def _write_cache(root: Path, *, split: str = "train") -> dict[str, Path]:
    root.mkdir()
    files = {
        "frame": root / "frames" / "sample.npz",
        "degraded": root / "images" / "degraded.png",
        "clean": root / "images" / "clean.png",
        "validity": root / "masks" / "validity.png",
    }
    for name, path in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if name != "frame":
            path.write_bytes(f"synthetic-{name}".encode("utf-8"))
    np.savez_compressed(
        files["frame"],
        projected_lidar=np.zeros((5, 4, 5), dtype=np.float16),
        evidence_target=np.zeros((4, 5), dtype=np.uint8),
        object_tokens=np.zeros((2, 275), dtype=np.float16),
        proposal_ids=np.asarray(["proposal-0", "proposal-1"], dtype="U32"),
    )
    row = {
        "sample_id": "0807_1/000001/dirt_severe",
        "sequence": "0807_1",
        "sync_frame": "000001",
        "split": split,
        "condition": "dirt_severe",
        "frame_cache_path": str(files["frame"].relative_to(root)),
        "frame_cache_sha256": sha256_file(files["frame"]),
        "degraded_rgb_path": str(files["degraded"].relative_to(root)),
        "degraded_rgb_sha256": sha256_file(files["degraded"]),
        "clean_rgb_path": str(files["clean"].relative_to(root)),
        "clean_rgb_sha256": sha256_file(files["clean"]),
        "camera_validity_path": str(files["validity"].relative_to(root)),
        "camera_validity_sha256": sha256_file(files["validity"]),
        "camera_availability": 0.25,
        "clean_camera_availability": 1.0,
        "lidar_availability": 1.0,
        "proposal_count": 2,
        "source_record_sha256": "a" * 64,
        "source_degraded_rgb_sha256": "b" * 64,
        "source_mask_sha256": "c" * 64,
    }
    index_path = root / "index.jsonl"
    index_path.write_text(json.dumps(row, sort_keys=True) + "\n", encoding="utf-8")
    receipt = {
        "sequence": "0807_1",
        "sync_frame": "000001",
        "split": split,
        "source_record_sha256": "a" * 64,
    }
    receipt_path = root / "frame_receipts.jsonl"
    receipt_path.write_text(json.dumps(receipt, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 2,
        "status": "COMPLETE_TRAIN_VAL_ONLY",
        "index_jsonl": "index.jsonl",
        "index_jsonl_sha256": sha256_file(index_path),
        "sample_count": 1,
        "unique_frame_count": 1,
        "conditions": ["dirt_severe"],
        "frame_receipts_jsonl": "frame_receipts.jsonl",
        "frame_receipts_jsonl_sha256": sha256_file(receipt_path),
        "raster_config": {"output_size_wh": [5, 4]},
        "object_token_dim": 275,
        "evidence_target_scope": "ALL_PHYSICAL_PROPOSAL_RAW_SUPPORT",
        "calibration_file_sha256": "calibration-sha256",
        "base_checkpoint_sha256": "base-checkpoint-sha256",
        "split_manifest_logical_sha256": "split-manifest-sha256",
    }
    (root / "cache_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf-8"
    )
    files["index"] = index_path
    return files


def _load_cache(root: Path) -> EvidenceCacheIndex:
    return EvidenceCacheIndex.load(
        root,
        expected_calibration_sha256="calibration-sha256",
        expected_base_checkpoint_sha256="base-checkpoint-sha256",
        expected_split_manifest_sha256="split-manifest-sha256",
    )


def test_cache_validates_identity_index_hash_and_file_hashes(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    files = _write_cache(root)
    cache = _load_cache(root)
    assert len(cache.rows) == 1

    files["frame"].write_bytes(b"tampered frame cache")
    with pytest.raises(ValueError, match="cache file SHA-256 mismatch"):
        _load_cache(root)

    files = _write_cache(tmp_path / "second-cache")
    files["index"].write_text(files["index"].read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cache index SHA-256 mismatch"):
        _load_cache(tmp_path / "second-cache")


@pytest.mark.parametrize(
    "keyword",
    (
        "expected_calibration_sha256",
        "expected_base_checkpoint_sha256",
        "expected_split_manifest_sha256",
    ),
)
def test_cache_rejects_parent_identity_mismatch(tmp_path: Path, keyword: str) -> None:
    root = tmp_path / "cache"
    _write_cache(root)
    arguments = {
        "expected_calibration_sha256": "calibration-sha256",
        "expected_base_checkpoint_sha256": "base-checkpoint-sha256",
        "expected_split_manifest_sha256": "split-manifest-sha256",
    }
    arguments[keyword] = "wrong-identity"

    with pytest.raises(ValueError, match="cache identity mismatch"):
        EvidenceCacheIndex.load(root, **arguments)


def test_cache_rejects_sealed_test_row(tmp_path: Path) -> None:
    root = tmp_path / "cache"
    _write_cache(root, split="test")

    with pytest.raises(ValueError, match="sealed test row|invalid or duplicate frame receipt"):
        _load_cache(root)


def test_gpu_audit_records_physical_gpu_2_uuid_and_logical_mapping() -> None:
    receipt = validate_gpu_binding(
        physical_index=2,
        expected_uuid="GPU-physical-two",
        visible_devices="2",
        nvidia_rows=(
            {"index": "0", "uuid": "GPU-zero", "name": "other"},
            {"index": "2", "uuid": "GPU-physical-two", "name": "target"},
        ),
        torch_device_name="target",
        torch_device_count=1,
    )

    assert receipt["status"] == "PASS_EXACT_PHYSICAL_GPU_BINDING"
    assert receipt["physical_index"] == 2
    assert receipt["physical_uuid"] == "GPU-physical-two"
    assert receipt["logical_device"] == "cuda:0"
    assert receipt["cuda_visible_devices"] == "2"
    assert receipt["mapping"] == "physical_gpu_2->logical_cuda_0"


@pytest.mark.parametrize(
    ("override", "message"),
    (
        ({"visible_devices": "3"}, "CUDA_VISIBLE_DEVICES"),
        ({"expected_uuid": "GPU-wrong"}, "GPU UUID mismatch"),
        ({"torch_device_count": 2}, "exactly one logical CUDA device"),
    ),
)
def test_gpu_audit_fails_closed_on_ambiguous_binding(
    override: dict[str, object],
    message: str,
) -> None:
    arguments: dict[str, object] = {
        "physical_index": 2,
        "expected_uuid": "GPU-physical-two",
        "visible_devices": "2",
        "nvidia_rows": ({"index": "2", "uuid": "GPU-physical-two", "name": "target"},),
        "torch_device_name": "target",
        "torch_device_count": 1,
    }
    arguments.update(override)

    with pytest.raises(RuntimeError, match=message):
        validate_gpu_binding(**arguments)  # type: ignore[arg-type]

def test_condition_sets_support_split_specific_weather_training() -> None:
    legacy = configured_condition_sets({"conditions": ["dirt_severe", "frost_severe"]})
    assert legacy["train"] == legacy["val"] == frozenset(
        {"dirt_severe", "frost_severe"}
    )

    mixed = configured_condition_sets({
        "conditions": [
            "clean_reference", "dirt_severe", "frost_severe",
            "rain_heavy", "snow_heavy",
        ],
        "train_conditions": [
            "clean_reference", "dirt_severe", "frost_severe",
            "rain_heavy", "snow_heavy",
        ],
        "validation_conditions": ["dirt_severe", "frost_severe"],
    })
    assert mixed["train"] == frozenset({
        "clean_reference", "dirt_severe", "frost_severe",
        "rain_heavy", "snow_heavy",
    })
    assert mixed["val"] == frozenset({"dirt_severe", "frost_severe"})

    with pytest.raises(ValueError, match="duplicates"):
        configured_condition_sets({"conditions": ["rain_heavy", "rain_heavy"]})
    with pytest.raises(ValueError, match="exact union"):
        configured_condition_sets({
            "conditions": ["dirt_severe", "rain_heavy"],
            "train_conditions": ["dirt_severe"],
            "validation_conditions": ["dirt_severe"],
        })
