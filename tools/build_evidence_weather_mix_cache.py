#!/usr/bin/env python3
"""Build a no-clobber Evidence U-Net cache with severe rain/snow RGB.

The expensive projected-LiDAR, proposal-token, and target tensors are copied
byte-for-byte from an already verified Evidence U-Net cache.  Only the new
weather RGB and alpha masks are rectified/resized.  Test payloads are never
resolved or read.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid

import yaml


WEATHER_CONDITIONS = ("rain_heavy", "snow_heavy")
TRAIN_CONDITIONS = (
    "clean_reference",
    "dirt_severe",
    "frost_severe",
    "rain_heavy",
    "snow_heavy",
)
VALIDATION_CONDITIONS = ("dirt_severe", "frost_severe")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value.lower())


def _free_gib(path: Path) -> float:
    return float(shutil.disk_usage(path).free) / float(1024 ** 3)


def _canonical_weather_path(
    root: Path,
    declared: str,
    *,
    kind: str,
    condition: str,
    sequence: str,
    filename: str,
) -> Path:
    expected = (root / kind / condition / sequence / filename).resolve(strict=True)
    actual = Path(declared).resolve(strict=True)
    if actual != expected or root not in actual.parents:
        raise ValueError(f"weather payload path is not canonical: {declared}")
    return actual


def _load_weather_rows(
    manifest_path: Path,
    weather_root: Path,
    expected_train_keys: set[tuple[str, str]],
    sha256_file,
) -> tuple[dict[tuple[str, str, str], dict[str, object]], dict[str, object]]:
    parent_path = (weather_root / "manifest.json").resolve(strict=True)
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    checks = {
        "status": parent.get("status") == "PASS_FULL_TRAIN_DATASET",
        "split": parent.get("split") == "train",
        "conditions": tuple(parent.get("conditions", ())) == WEATHER_CONDITIONS,
        "surface_model": parent.get("surface_contamination_model")
        == "SEVERE_PROTECTION_WINDOW_ADHESION_V2",
        "source_unchanged": int(parent.get("source_changed_file_count", -1)) == 0,
        "validation_access": int(parent.get("validation_payload_access_count", -1)) == 0,
        "test_access": int(parent.get("test_payload_access_count", -1)) == 0,
        "split_unmodified": parent.get("split_modified") is False,
        "manifest_sha": parent.get("manifest_csv_sha256") == sha256_file(manifest_path),
    }
    if not all(checks.values()):
        raise ValueError(
            "weather parent audit failed: "
            + str(sorted(name for name, passed in checks.items() if not passed))
        )
    required = {
        "scene_id", "split", "frame_id", "condition", "weather_rgb_path",
        "degradation_alpha_path", "source_record_sha256", "weather_rgb_sha256",
        "degradation_alpha_sha256",
    }
    rows: dict[tuple[str, str, str], dict[str, object]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"weather manifest is missing fields: {sorted(required - set(reader.fieldnames or ())) }"
            )
        for raw in reader:
            sequence = str(raw["scene_id"])
            frame = str(raw["frame_id"])
            condition = str(raw["condition"])
            if raw["split"] != "train" or condition not in WEATHER_CONDITIONS:
                raise ValueError("weather manifest contains a non-train or unexpected condition row")
            if (sequence, frame) not in expected_train_keys:
                raise ValueError(f"weather row is outside the base train cache: {sequence}/{frame}")
            key = (sequence, frame, condition)
            if key in rows:
                raise ValueError(f"duplicate weather row: {key}")
            rgb_declared = Path(str(raw["weather_rgb_path"]))
            alpha_declared = Path(str(raw["degradation_alpha_path"]))
            rgb = _canonical_weather_path(
                weather_root,
                str(rgb_declared),
                kind="images",
                condition=condition,
                sequence=sequence,
                filename=rgb_declared.name,
            )
            alpha = _canonical_weather_path(
                weather_root,
                str(alpha_declared),
                kind="alpha",
                condition=condition,
                sequence=sequence,
                filename=alpha_declared.name,
            )
            digests = (
                str(raw["source_record_sha256"]),
                str(raw["weather_rgb_sha256"]),
                str(raw["degradation_alpha_sha256"]),
            )
            if not all(_is_sha256(value) for value in digests):
                raise ValueError(f"invalid weather manifest SHA-256: {key}")
            rows[key] = {
                "sequence": sequence,
                "sync_frame": frame,
                "condition": condition,
                "rgb_source": rgb,
                "alpha_source": alpha,
                "source_record_sha256": digests[0],
                "source_rgb_sha256": digests[1],
                "source_alpha_sha256": digests[2],
            }
    expected = {
        (sequence, frame, condition)
        for sequence, frame in expected_train_keys
        for condition in WEATHER_CONDITIONS
    }
    if set(rows) != expected:
        raise ValueError(
            f"weather manifest keyset differs from base train cache: "
            f"missing={len(expected - set(rows))}, extra={len(set(rows) - expected)}"
        )
    return rows, {
        "status": "PASS_EXACT_TRAIN_WEATHER_KEYSET",
        "row_count": len(rows),
        "manifest_sha256": sha256_file(manifest_path),
        "parent_manifest_sha256": sha256_file(parent_path),
        "checks": checks,
        "test_payload_paths_resolved": 0,
    }


def _copy_base_payload(
    base_root: Path,
    output_root: Path,
    relative: str,
    expected_sha256: str,
    copied: dict[str, str],
    sha256_file,
) -> int:
    previous = copied.setdefault(relative, expected_sha256)
    if previous != expected_sha256:
        raise ValueError(f"conflicting base payload digest: {relative}")
    destination = output_root / relative
    if destination.exists():
        return 0
    source = (base_root / relative).resolve(strict=True)
    if base_root not in source.parents:
        raise ValueError(f"base payload escaped cache root: {relative}")
    if sha256_file(source) != expected_sha256:
        raise ValueError(f"base payload changed before copy: {relative}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if sha256_file(destination) != expected_sha256:
        raise RuntimeError(f"base payload copy digest mismatch: {relative}")
    return int(destination.stat().st_size)


def _write_png(path: Path, value, cv2, *, rgb: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    encoded = cv2.cvtColor(value, cv2.COLOR_RGB2BGR) if rgb else value
    if not cv2.imwrite(str(path), encoded, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise RuntimeError(f"failed to write PNG: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/evidence_unet_weather_mix_v2.yaml")
    parser.add_argument("--base-cache", default="outputs/evidence_unet_cache_gpu2_v1")
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-frames-per-split", type=int, default=None)
    parser.add_argument("--development-run", action="store_true")
    parser.add_argument("--skip-base-file-hash-verification", action="store_true")
    args = parser.parse_args()

    if args.max_frames_per_split is not None and args.max_frames_per_split <= 0:
        raise ValueError("--max-frames-per-split must be positive")
    if args.max_frames_per_split is not None and not args.development_run:
        raise ValueError("frame-limited cache requires --development-run")

    import cv2
    import numpy as np

    from final_warning.availability import camera_health_features, heuristic_camera_availability
    from final_warning.calibration_approval import load_research_approved_front_l_calibration
    from final_warning.config import load_project_config
    from final_warning.data import build_sync_roster
    from final_warning.evidence_unet_data import EvidenceCacheIndex
    from final_warning.io_utils import (
        content_sha256,
        exclusive_write_json,
        exclusive_write_jsonl,
        sha256_file,
    )
    from final_warning.roster_relocation import rebind_to_frozen_roster

    project = Path.cwd().resolve(strict=True)
    config_path = (project / args.config).resolve(strict=True)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = (project / (args.output or config["cache"]["default_output"])).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    before_free = _free_gib(project)
    minimum_before = float(config["cache"]["minimum_free_gib_before"])
    minimum_after = float(config["cache"]["minimum_free_gib_after"])
    if before_free < minimum_before:
        raise RuntimeError(f"insufficient disk before build: {before_free:.2f} < {minimum_before:.2f} GiB")

    base_root = (project / args.base_cache).resolve(strict=True)
    base = EvidenceCacheIndex.load(
        base_root,
        verify_files=not args.skip_base_file_hash_verification,
    )
    if tuple(base.manifest.get("conditions", ())) != ("dirt_severe", "frost_severe"):
        raise ValueError("base cache must contain dirt_severe and frost_severe")
    base_manifest_path = base_root / "cache_manifest.json"
    base_manifest_sha_before = sha256_file(base_manifest_path)
    base_index_sha_before = sha256_file(base_root / str(base.manifest["index_jsonl"]))
    base_receipts_path = base_root / str(base.manifest["frame_receipts_jsonl"])
    base_receipts_sha_before = sha256_file(base_receipts_path)

    rows_by_key = {(row.sequence, row.sync_frame, row.condition): row for row in base.rows}
    frame_splits: dict[tuple[str, str], str] = {}
    for row in base.rows:
        key2 = (row.sequence, row.sync_frame)
        previous = frame_splits.setdefault(key2, row.split)
        if previous != row.split:
            raise ValueError(f"base frame has conflicting split: {key2}")
    selected_frames: set[tuple[str, str]] = set(frame_splits)
    if args.max_frames_per_split is not None:
        selected_frames = set()
        for split in ("train", "val"):
            candidates = sorted(
                (key for key, value in frame_splits.items() if value == split),
                key=lambda key: (key[0], int(key[1])),
            )
            selected_frames.update(candidates[: args.max_frames_per_split])
    selected_train_keys = {key for key in selected_frames if frame_splits[key] == "train"}
    selected_val_keys = {key for key in selected_frames if frame_splits[key] == "val"}
    all_train_keys = {key for key, split in frame_splits.items() if split == "train"}

    project_config = load_project_config(project / config["project_config"])
    current_roster, current_split_manifest = build_sync_roster(project_config)
    if current_split_manifest["logical_sha256"] != base.manifest["split_manifest_logical_sha256"]:
        raise ValueError("current split manifest differs from the frozen base cache")
    frozen_roster_path = (project / config["data"]["frozen_roster"]).resolve(strict=True)
    frozen_roster, roster_relocation_audit = rebind_to_frozen_roster(
        current_roster, frozen_roster_path
    )
    current_by_key = {(row.sequence, row.sync_frame): row for row in current_roster}
    frozen_by_key = {(row.sequence, row.sync_frame): row for row in frozen_roster}
    expected_cache_frames = {
        key for key, row in frozen_by_key.items() if row.split in {"train", "val"}
    }
    if set(frame_splits) != expected_cache_frames:
        raise ValueError("base cache frame keyset differs from the rebound frozen roster")

    weather_root = (project / config["data"]["weather_root"]).resolve(strict=True)
    weather_manifest = (project / config["data"]["weather_manifest"]).resolve(strict=True)
    all_weather, weather_audit = _load_weather_rows(
        weather_manifest, weather_root, all_train_keys, sha256_file
    )
    weather_rows = {
        key: value for key, value in all_weather.items() if key[:2] in selected_train_keys
    }

    calibration_path = (project / config["calibration"]["file"]).resolve(strict=True)
    approval_path = (project / config["calibration"]["approval_receipt"]).resolve(strict=True)
    calibration, approval = load_research_approved_front_l_calibration(
        calibration_path, approval_path
    )
    if approval["approval_status"] != config["calibration"]["required_status"]:
        raise ValueError("calibration approval status differs from weather-mix config")
    if sha256_file(calibration_path) != base.manifest["calibration_file_sha256"]:
        raise ValueError("base cache and weather-mix calibration differ")

    width, height = map(int, base.manifest["raster_config"]["output_size_wh"])
    map_x, map_y = cv2.initUndistortRectifyMap(
        calibration.raw_k,
        calibration.raw_d,
        np.eye(3, dtype=np.float64),
        calibration.rectified_k,
        calibration.rectified_size_wh,
        cv2.CV_32FC1,
    )
    partial = output.with_name(f"{output.name}.partial-{uuid.uuid4().hex[:10]}")
    partial.mkdir(parents=True, exist_ok=False)
    (partial / ".incomplete").write_text("INCOMPLETE\n", encoding="utf-8")
    started = time.time()

    copied: dict[str, str] = {}
    copied_bytes = 0
    selected_base_rows = [
        row for row in base.rows if (row.sequence, row.sync_frame) in selected_frames
    ]
    for row in selected_base_rows:
        for relative, digest in (
            (row.frame_cache_path, row.frame_cache_sha256),
            (row.degraded_rgb_path, row.degraded_rgb_sha256),
            (row.clean_rgb_path, row.clean_rgb_sha256),
            (row.camera_validity_path, row.camera_validity_sha256),
        ):
            copied_bytes += _copy_base_payload(
                base_root, partial, relative, digest, copied, sha256_file
            )

    clean_validity = np.full((height, width), 255, dtype=np.uint8)
    clean_validity_rel = Path("validity") / "clean_reference.png"
    _write_png(partial / clean_validity_rel, clean_validity, cv2, rgb=False)
    clean_validity_sha = sha256_file(partial / clean_validity_rel)
    clean_policy_sha = hashlib.sha256(b"CLEAN_REFERENCE_VALIDITY_ALL_ONE_V1").hexdigest()

    weather_derived: dict[tuple[str, str, str], dict[str, object]] = {}
    for number, (key, source) in enumerate(sorted(weather_rows.items()), start=1):
        rgb_payload = Path(source["rgb_source"]).read_bytes()
        alpha_payload = Path(source["alpha_source"]).read_bytes()
        if hashlib.sha256(rgb_payload).hexdigest() != source["source_rgb_sha256"]:
            raise ValueError(f"source weather RGB hash mismatch: {key}")
        if hashlib.sha256(alpha_payload).hexdigest() != source["source_alpha_sha256"]:
            raise ValueError(f"source weather alpha hash mismatch: {key}")
        rgb_bgr = cv2.imdecode(np.frombuffer(rgb_payload, np.uint8), cv2.IMREAD_COLOR)
        alpha_u8 = cv2.imdecode(np.frombuffer(alpha_payload, np.uint8), cv2.IMREAD_GRAYSCALE)
        if rgb_bgr is None or alpha_u8 is None:
            raise ValueError(f"failed to decode weather payload: {key}")
        expected_wh = tuple(map(int, calibration.raw_size_wh))
        if (rgb_bgr.shape[1], rgb_bgr.shape[0]) != expected_wh or alpha_u8.shape != rgb_bgr.shape[:2]:
            raise ValueError(f"weather payload shape differs from calibration: {key}")
        rectified_bgr = cv2.remap(
            rgb_bgr, map_x, map_y, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        rectified_alpha = cv2.remap(
            alpha_u8.astype(np.float32) / 255.0,
            map_x, map_y, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        resized_bgr = cv2.resize(rectified_bgr, (width, height), interpolation=cv2.INTER_AREA)
        validity = 1.0 - cv2.resize(
            rectified_alpha, (width, height), interpolation=cv2.INTER_LINEAR
        )
        validity_u8 = np.clip(np.rint(validity * 255.0), 0, 255).astype(np.uint8)
        condition = str(source["condition"])
        sequence = str(source["sequence"])
        filename = Path(source["rgb_source"]).name
        rgb_rel = Path("rgb") / condition / "train" / sequence / filename
        validity_rel = Path("validity") / condition / "train" / sequence / filename
        rgb_value = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        _write_png(partial / rgb_rel, rgb_value, cv2, rgb=True)
        _write_png(partial / validity_rel, validity_u8, cv2, rgb=False)
        camera_availability = heuristic_camera_availability(
            camera_health_features(cv2.cvtColor(rectified_bgr, cv2.COLOR_BGR2RGB))
        )
        weather_derived[key] = {
            "degraded_rgb_path": str(rgb_rel),
            "degraded_rgb_sha256": sha256_file(partial / rgb_rel),
            "camera_validity_path": str(validity_rel),
            "camera_validity_sha256": sha256_file(partial / validity_rel),
            "camera_availability": float(camera_availability),
        }
        if number % 100 == 0 or number == len(weather_rows):
            print(json.dumps({
                "weather_rows": number,
                "weather_total": len(weather_rows),
                "elapsed_seconds": round(time.time() - started, 1),
            }), flush=True)

    base_receipts: dict[tuple[str, str], dict[str, object]] = {}
    for line in base_receipts_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            receipt = json.loads(line)
            base_receipts[(str(receipt["sequence"]), str(receipt["sync_frame"]))] = receipt
    selected_receipts = [base_receipts[key] for key in sorted(selected_frames, key=lambda x: (x[0], int(x[1])))]

    cache_rows: list[dict[str, object]] = []
    for sequence, frame in sorted(selected_train_keys, key=lambda x: (x[0], int(x[1]))):
        dirt = rows_by_key[(sequence, frame, "dirt_severe")]
        frost = rows_by_key[(sequence, frame, "frost_severe")]
        receipt = base_receipts[(sequence, frame)]
        clean = asdict(dirt)
        clean.update({
            "sample_id": f"{sequence}/{frame}/clean_reference",
            "condition": "clean_reference",
            "degraded_rgb_path": dirt.clean_rgb_path,
            "degraded_rgb_sha256": dirt.clean_rgb_sha256,
            "camera_validity_path": str(clean_validity_rel),
            "camera_validity_sha256": clean_validity_sha,
            "camera_availability": float(dirt.clean_camera_availability),
            "source_degraded_rgb_sha256": str(receipt["source_clean_rgb_sha256"]),
            "source_mask_sha256": clean_policy_sha,
        })
        cache_rows.extend((clean, asdict(dirt), asdict(frost)))
        for condition in WEATHER_CONDITIONS:
            key = (sequence, frame, condition)
            source = weather_rows[key]
            derived = weather_derived[key]
            current_record = current_by_key[(sequence, frame)]
            frozen_record = frozen_by_key[(sequence, frame)]
            if source["source_record_sha256"] != current_record.record_sha256:
                raise ValueError(f"weather row differs from the current roster: {key}")
            if dirt.source_record_sha256 != frozen_record.record_sha256:
                raise ValueError(f"base row differs from the frozen roster: {key}")
            value = asdict(dirt)
            value.update({
                "sample_id": f"{sequence}/{frame}/{condition}",
                "condition": condition,
                **derived,
                "source_record_sha256": frozen_record.record_sha256,
                "source_degraded_rgb_sha256": source["source_rgb_sha256"],
                "source_mask_sha256": source["source_alpha_sha256"],
            })
            cache_rows.append(value)
    for sequence, frame in sorted(selected_val_keys, key=lambda x: (x[0], int(x[1]))):
        cache_rows.extend((
            asdict(rows_by_key[(sequence, frame, "dirt_severe")]),
            asdict(rows_by_key[(sequence, frame, "frost_severe")]),
        ))
    cache_rows.sort(key=lambda row: (
        str(row["split"]), str(row["sequence"]), int(row["sync_frame"]), str(row["condition"])
    ))
    _, index_sha = exclusive_write_jsonl(partial / "index.jsonl", cache_rows)
    _, receipts_sha = exclusive_write_jsonl(partial / "frame_receipts.jsonl", selected_receipts)

    split_counts = Counter(str(row["split"]) for row in cache_rows)
    train_condition_counts = Counter(
        str(row["condition"]) for row in cache_rows if row["split"] == "train"
    )
    val_condition_counts = Counter(
        str(row["condition"]) for row in cache_rows if row["split"] == "val"
    )
    if set(train_condition_counts.values()) != {len(selected_train_keys)}:
        raise RuntimeError("train condition mix is not exactly balanced")
    expected_val_counts = {condition: len(selected_val_keys) for condition in VALIDATION_CONDITIONS}
    if dict(val_condition_counts) != expected_val_counts:
        raise RuntimeError("validation conditions changed from the frozen base cache")
    if sha256_file(base_manifest_path) != base_manifest_sha_before:
        raise RuntimeError("base cache manifest changed during weather mix build")
    if sha256_file(base_root / str(base.manifest["index_jsonl"])) != base_index_sha_before:
        raise RuntimeError("base cache index changed during weather mix build")
    if sha256_file(base_receipts_path) != base_receipts_sha_before:
        raise RuntimeError("base cache frame receipts changed during weather mix build")

    after_free = _free_gib(project)
    if after_free < minimum_after:
        raise RuntimeError(f"insufficient disk after build: {after_free:.2f} < {minimum_after:.2f} GiB")
    development = args.max_frames_per_split is not None or args.development_run
    manifest = {
        "schema_version": 2,
        "artifact_type": "evidence_unet_frame_cache",
        "status": "DEVELOPMENT_SMOKE_TRAIN_VAL_SUBSET" if development else "COMPLETE_TRAIN_VAL_ONLY",
        "development_frame_limit_per_selected_split": args.max_frames_per_split,
        "sample_count": len(cache_rows),
        "unique_frame_count": len(selected_frames),
        "split_sample_counts": dict(split_counts),
        "conditions": list(TRAIN_CONDITIONS),
        "train_condition_counts": dict(train_condition_counts),
        "validation_condition_counts": dict(val_condition_counts),
        "train_condition_mix_policy": "EXACT_ONE_ROW_PER_FRAME_PER_CONDITION",
        "validation_condition_policy": "FROZEN_BASE_DIRT_AND_FROST_ONLY",
        "clean_reference_probability_policy": "ZERO_EXPLICIT_CLEAN_ROWS_IN_CACHE",
        "index_jsonl": "index.jsonl",
        "index_jsonl_sha256": index_sha,
        "frame_receipts_jsonl": "frame_receipts.jsonl",
        "frame_receipts_jsonl_sha256": receipts_sha,
        "project_config_sha256": base.manifest["project_config_sha256"],
        "frozen_roster_file_sha256": base.manifest["frozen_roster_file_sha256"],
        "split_manifest_logical_sha256": base.manifest["split_manifest_logical_sha256"],
        "current_split_manifest_logical_sha256": current_split_manifest["logical_sha256"],
        "roster_relocation_audit": roster_relocation_audit,
        "calibration_file_sha256": base.manifest["calibration_file_sha256"],
        "calibration_approval_sha256": base.manifest["calibration_approval_sha256"],
        "calibration_status": base.manifest["calibration_status"],
        "base_checkpoint_sha256": base.manifest["base_checkpoint_sha256"],
        "base_cache_manifest_sha256": base_manifest_sha_before,
        "base_cache_index_sha256_before_after": base_index_sha_before,
        "base_cache_frame_receipts_sha256_before_after": base_receipts_sha_before,
        "occlusion_parent_validation": base.manifest["occlusion_parent_validation"],
        "historical_parent_test_derivative_count": base.manifest[
            "historical_parent_test_derivative_count"
        ],
        "base_cache_unchanged": True,
        "base_payload_reuse_policy": "BYTE_IDENTICAL_COPY_NO_SOURCE_WRITE_NO_HARDLINK",
        "base_payload_unique_file_count": len(copied),
        "base_payload_copied_bytes": copied_bytes,
        "weather_source_audit": weather_audit,
        "weather_record_rebinding_policy": "CURRENT_ROSTER_SHA_VERIFIED_THEN_FROZEN_ROSTER_SHA_PRESERVED",
        "weather_selected_row_count": len(weather_rows),
        "weather_surface_contamination_model": "SEVERE_PROTECTION_WINDOW_ADHESION_V2",
        "weather_rgb_policy": "SOURCE_SHA_VERIFIED_RECTIFIED_AND_AREA_RESIZED_LOSSLESS_PNG",
        "weather_validity_policy": "ONE_MINUS_RECTIFIED_FULL_DEGRADATION_ALPHA",
        "source_payload_access_counts": {"train": 0, "val": 0},
        "synthetic_weather_payload_access_count": len(weather_rows) * 2,
        "test_payload_access_count": 0,
        "evidence_unet_independent_test_status": base.manifest["evidence_unet_independent_test_status"],
        "evidence_target_scope": base.manifest["evidence_target_scope"],
        "object_token_dim": base.manifest["object_token_dim"],
        "raster_config": base.manifest["raster_config"],
        "cache_quantization_policy": base.manifest["cache_quantization_policy"],
        "disk_free_gib_before": before_free,
        "disk_free_gib_after": after_free,
        "minimum_free_gib_before": minimum_before,
        "minimum_free_gib_after": minimum_after,
        "gpu_used": False,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "TRAIN_VAL_SYNTHETIC_WEATHER_MIX_NO_TEST_READ_NO_REAL_WEATHER_OR_SAFETY_CLAIM",
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(partial / "cache_manifest.json", manifest)
    (partial / ".incomplete").unlink()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial.rename(output)
    print(json.dumps({
        "status": manifest["status"],
        "output": str(output),
        "sample_count": len(cache_rows),
        "train_condition_counts": dict(train_condition_counts),
        "validation_condition_counts": dict(val_condition_counts),
        "gpu_used": False,
    }, indent=2))


if __name__ == "__main__":
    main()
