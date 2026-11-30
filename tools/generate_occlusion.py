#!/usr/bin/env python3
"""Generate a no-clobber, sequence-fixed, rail-targeted camera occlusion dataset."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from io import StringIO
import json
import logging
import os
from pathlib import Path
import random
import re
import shlex
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from final_warning.config import load_project_config
from final_warning.data import SyncRecord, build_sync_roster
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)
from occlusion.dataset_generator import (
    CONDITION_ORDER,
    ConditionState,
    load_occlusion_config,
    load_rail_target,
    prepare_condition_states,
)
from occlusion.effects import apply_occlusion_effect
from occlusion.utils import save_png_no_clobber
from occlusion.visualization import (
    build_condition_panel,
    build_rail_target_panel,
    open_video_writer,
    write_video_frame,
)


MANIFEST_FIELDS = (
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
    "rail_corridor_coverage",
    "seed",
    "opacity",
    "blur_sigma",
    "fixed_mask_per_sequence",
    "temporal_jitter",
    "source_record_sha256",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-config", default="configs/project.yaml")
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preview-only", action="store_true")
    return parser.parse_args()


def _fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(path),
    }


def _configure_logging(output: Path) -> logging.Logger:
    logger = logging.getLogger("occlusion_generation")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(output / "logs" / "generation.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def _audit_sources(
    sequence_root: Path,
    rows: list[SyncRecord],
    sync_path: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    camera_dir = (sequence_root / "front_l").resolve(strict=True)
    lidar_dir = (sequence_root / "ouster2").resolve(strict=True)
    camera_files = sorted(camera_dir.glob("*.png"))
    lidar_files = sorted(lidar_dir.glob("*.npy"))
    all_paths = [*camera_files, *lidar_files]
    unreadable: list[dict[str, str]] = []
    camera_formats: set[str] = set()
    camera_modes: set[str] = set()
    camera_sizes: set[tuple[int, int]] = set()
    camera_dtypes: set[str] = set()
    lidar_dtypes: set[str] = set()
    lidar_shapes: set[tuple[int, ...]] = set()
    for path in camera_files:
        try:
            with Image.open(path) as image:
                image.load()
                array = np.asarray(image)
                camera_formats.add(str(image.format))
                camera_modes.add(str(image.mode))
                camera_sizes.add(tuple(map(int, image.size)))
                camera_dtypes.add(str(array.dtype))
        except Exception as error:  # fail-closed audit receipt records the exact file
            unreadable.append({"path": str(path), "error": repr(error)})
    for path in lidar_files:
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            lidar_dtypes.add(str(array.dtype))
            lidar_shapes.add(tuple(map(int, array.shape)))
        except Exception as error:  # fail-closed audit receipt records the exact file
            unreadable.append({"path": str(path), "error": repr(error)})
    fingerprints = [_fingerprint(path.resolve(strict=True)) for path in all_paths]
    camera_pattern = re.compile(r"^\d{6}_\d+\.png$")
    lidar_pattern = re.compile(r"^\d{6}_\d+\.npy$")
    paired_camera = {Path(row.camera_path).resolve(strict=True) for row in rows}
    paired_lidar = {Path(row.lidar_path).resolve(strict=True) for row in rows}
    audit: dict[str, Any] = {
        "schema_version": 1,
        "artifact_type": "front_l_os2_occlusion_source_audit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not unreadable else "FAIL_UNREADABLE_SOURCE",
        "sequence": "0807_1",
        "split": "train",
        "sequence_root": str(sequence_root),
        "front_l_directory": str(camera_dir),
        "os2_directory": str(lidar_dir),
        "sync_metadata_path": str(sync_path),
        "sync_metadata_sha256": sha256_file(sync_path),
        "front_l_raw_file_count": len(camera_files),
        "os2_raw_file_count": len(lidar_files),
        "synchronized_pair_count": len(rows),
        "paired_unique_front_l_count": len(paired_camera),
        "paired_unique_os2_count": len(paired_lidar),
        "front_l_filename_pattern": "<6-digit-frame>_<timestamp>.png",
        "os2_filename_pattern": "<6-digit-frame>_<timestamp>.npy",
        "front_l_pattern_mismatch_count": sum(not camera_pattern.match(path.name) for path in camera_files),
        "os2_pattern_mismatch_count": sum(not lidar_pattern.match(path.name) for path in lidar_files),
        "front_l": {
            "formats": sorted(camera_formats),
            "modes": sorted(camera_modes),
            "decoded_dtypes": sorted(camera_dtypes),
            "channel_order": "RGB_AFTER_PIL_DECODE",
            "sizes_wh": [list(value) for value in sorted(camera_sizes)],
        },
        "os2": {
            "container": "NPY",
            "dtypes": sorted(lidar_dtypes),
            "shapes": [list(value) for value in sorted(lidar_shapes)],
            "semantic_layout": ["x", "y", "z", "intensity"],
        },
        "unreadable_file_count": len(unreadable),
        "unreadable_files": unreadable,
        "source_file_count_fingerprinted": len(fingerprints),
        "source_policy": "READ_ONLY_REFERENCE; NO COPY, RENAME, MOVE, OR OVERWRITE",
    }
    audit["logical_sha256"] = content_sha256(audit)
    return audit, fingerprints


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    exclusive_write_bytes(path, stream.getvalue().encode("utf-8"))


def _preview_indices(count: int, desired: int) -> list[int]:
    if count < desired:
        raise ValueError(f"cannot select {desired} unique preview frames from {count}")
    return sorted(set(map(int, np.rint(np.linspace(0, count - 1, desired)))))


def _save_fixed_masks(
    output: Path,
    states: dict[str, ConditionState],
    camera_names: list[str],
    *,
    full: bool,
) -> dict[str, Path]:
    bases: dict[str, Path] = {}
    for name, state in states.items():
        mask_dir = output / "masks" / name
        base = mask_dir / "base_mask.png"
        mask_u8 = np.rint(state.mask.soft * 255.0).astype(np.uint8)
        save_png_no_clobber(base, mask_u8)
        bases[name] = base
        if full:
            base_payload = base.read_bytes()
            for camera_name in camera_names:
                target = mask_dir / camera_name
                if target.exists():
                    raise FileExistsError(target)
                exclusive_write_bytes(target, base_payload)
    return bases


def _validate_outputs(rows: list[dict[str, Any]], image_size_wh: tuple[int, int]) -> dict[str, int]:
    width, height = image_size_wh
    counts = {
        "missing_pair": 0,
        "unreadable_output": 0,
        "nan_or_inf_output": 0,
        "wrong_image_shape": 0,
        "all_black_output": 0,
        "all_white_output": 0,
        "mask_shape_mismatch": 0,
    }
    for row in rows:
        clean_path = Path(row["clean_rgb_path"])
        lidar_path = Path(row["lidar_path"])
        output_path = Path(row["occluded_rgb_path"])
        mask_path = Path(row["mask_path"])
        if not all(path.is_file() for path in (clean_path, lidar_path, output_path, mask_path)):
            counts["missing_pair"] += 1
            continue
        try:
            with Image.open(output_path) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.uint8)
        except Exception:
            counts["unreadable_output"] += 1
            continue
        if array.shape != (height, width, 3):
            counts["wrong_image_shape"] += 1
        if not np.isfinite(array).all():
            counts["nan_or_inf_output"] += 1
        if int(array.max()) == 0:
            counts["all_black_output"] += 1
        if int(array.min()) == 255:
            counts["all_white_output"] += 1
        try:
            with Image.open(mask_path) as image:
                mask_shape = np.asarray(image.convert("L")).shape
        except Exception:
            counts["mask_shape_mismatch"] += 1
            continue
        if mask_shape != (height, width):
            counts["mask_shape_mismatch"] += 1
    return counts


def _source_integrity(
    before: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    after = [_fingerprint(Path(row["path"])) for row in before]
    comparison = [
        {"path": old["path"], "before": old, "after": new, "unchanged": old == new}
        for old, new in zip(before, after)
    ]
    changed = [row for row in comparison if not row["unchanged"]]
    return comparison, changed


def _build_report(
    *,
    output: Path,
    audit: dict[str, Any],
    states: dict[str, ConditionState],
    condition_counts: dict[str, int],
    validation: dict[str, int],
    source_changed_count: int,
    command: str,
    config_path: Path,
    preview_only: bool,
) -> str:
    generated_rows = []
    for name in CONDITION_ORDER:
        state = states[name]
        generated_rows.append(
            f"| {name} | {condition_counts[name]} | {state.mask.coverage:.6f} / 0 / "
            f"{state.mask.coverage:.6f} / {state.mask.coverage:.6f} | {state.mask.rail_corridor_coverage:.6f} | "
            f"{state.opacity:.6f} | {float(state.config['blur_sigma']):.3f} |"
        )
    mode = "PREVIEW_ONLY" if preview_only else "FULL_DATASET"
    return f"""# Synthetic Occlusion 0807_1 Generation Report

## Status

- Mode: `{mode}`
- Source policy: read-only reference; no source payload copied, renamed, moved, or overwritten.
- Targeting policy: fixed image-space rail-corridor placement prior; no per-frame object GT, SAM3, or model prediction was used.
- Claim boundary: corridor-targeted occlusion raises overlap probability for rail-interior objects but does not guarantee per-object coverage.

## Source

- Sequence root: `{audit['sequence_root']}`
- `front_l` directory: `{audit['front_l_directory']}`
- OS2 directory: `{audit['os2_directory']}`
- Raw `front_l` frames: {audit['front_l_raw_file_count']}
- Raw OS2 frames: {audit['os2_raw_file_count']}
- Synchronized pairs: {audit['synchronized_pair_count']}
- Processed frames: {next(iter(condition_counts.values()))}
- Split: train; frozen split membership was not changed.

## Generated

| Condition | Frames | Mask coverage mean/std/min/max | Rail-corridor coverage | Opacity | Blur sigma |
|---|---:|---:|---:|---:|---:|
{chr(10).join(generated_rows)}

Masks, texture fields, opacity, and blur are exactly fixed within each condition for the full sequence (`temporal_jitter=false`).

## Integrity

- Source changed files: {source_changed_count}
- Missing pair outputs: {validation['missing_pair']}
- Unreadable outputs: {validation['unreadable_output']}
- NaN/Inf outputs: {validation['nan_or_inf_output']}
- Wrong image shapes: {validation['wrong_image_shape']}
- All-black outputs: {validation['all_black_output']}
- All-white outputs: {validation['all_white_output']}
- Mask shape mismatches: {validation['mask_shape_mismatch']}

## Reproducibility

- Global seed: 807001
- Config source: `{config_path}`
- Command: `{command}`
- Condition seeds are SHA-256-derived from the global seed and condition name.

## Output paths

- Root: `{output}`
- Images: `{output / 'occluded_rgb'}`
- Masks: `{output / 'masks'}`
- Previews: `{output / 'previews'}`
- Videos: `{output / 'videos'}`
- Manifest: `{output / 'manifest.csv'}`

Video rate is the configured review rate, not a measured sensor-frame-rate claim.
"""


def main() -> None:
    args = _parse_args()
    project_config = load_project_config(args.project_config)
    config_path, config = load_occlusion_config(args.config)
    if args.sequence != "0807_1" or config["sequence"] != args.sequence:
        raise ValueError("sequence and config must both be 0807_1")
    if args.sequence not in project_config.split_membership["train"]:
        raise ValueError("0807_1 must remain in the frozen train split")
    if any(args.sequence in project_config.split_membership[name] for name in ("val", "test")):
        raise ValueError("sequence leakage detected")

    dataset_root = project_config.dataset_root
    sequence_root = (dataset_root / args.sequence).resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"no-clobber output already exists: {output}")
    if output == dataset_root or dataset_root in output.parents:
        raise ValueError("output must be completely outside the source dataset")
    output.mkdir(parents=True, exist_ok=False)
    for directory in ("logs", "previews", "videos", "reports", "masks", "occluded_rgb"):
        (output / directory).mkdir()
    (output / ".incomplete").touch(exist_ok=False)
    logger = _configure_logging(output)

    random.seed(int(config["global_seed"]))
    np.random.seed(int(config["global_seed"]))
    command = shlex.join([sys.executable, *sys.argv])
    logger.info("starting source audit before generation")
    roster, split_summary = build_sync_roster(project_config)
    rows = [row for row in roster if row.sequence == args.sequence]
    if len(rows) != 460 or any(row.split != "train" for row in rows):
        raise RuntimeError(f"expected exactly 460 train pairs, got {len(rows)}")
    if rows != sorted(rows, key=lambda row: int(row.sync_frame)):
        raise RuntimeError("synchronized sequence order is not deterministic")
    sync_path = sequence_root / project_config.raw["sensors"]["sync_dir"] / "sync_metadata.json"
    audit, source_before = _audit_sources(sequence_root, rows, sync_path.resolve(strict=True))
    exclusive_write_json(output / "source_audit.json", audit)
    exclusive_write_jsonl(output / "logs" / "source_inventory_before.jsonl", source_before)
    exclusive_write_bytes(output / "config.yaml", config_path.read_bytes())
    if audit["status"] != "PASS":
        raise RuntimeError(f"source audit failed: {audit['status']}")
    if audit["front_l"] != {
        "formats": ["PNG"],
        "modes": ["RGB"],
        "decoded_dtypes": ["uint8"],
        "channel_order": "RGB_AFTER_PIL_DECODE",
        "sizes_wh": [[1920, 1536]],
    }:
        raise RuntimeError(f"unexpected front_l contract: {audit['front_l']}")
    if audit["os2"]["dtypes"] != ["float32"] or audit["os2"]["shapes"] != [[131072, 4]]:
        raise RuntimeError(f"unexpected OS2 contract: {audit['os2']}")
    logger.info("source audit PASS: %d synchronized pairs", len(rows))

    image_size_wh = (1920, 1536)
    rail_target = load_rail_target(PROJECT_ROOT, image_size_wh, config)
    states = prepare_condition_states(image_size_wh, config, rail_target)
    rail_reference = next(row for row in rows if row.sync_frame == rail_target.sync_frame)
    with Image.open(rail_reference.camera_path) as image:
        rail_reference_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    exclusive_write_bytes(
        output / "previews" / "rail_target_corridor.png",
        build_rail_target_panel(
            rail_reference_rgb,
            rail_target.corridor,
            rail_target.placement_prior,
            rail_target.fitted_lines,
        ),
    )
    exclusive_write_json(
        output / "previews" / "rail_target_receipt.json",
        {
            "schema_version": 1,
            "usage": "OCCLUSION_PLACEMENT_PRIOR_ONLY_NOT_APPROVED_TRACK_GEOMETRY",
            "trace_submission_path": str(rail_target.submission_path),
            "trace_submission_sha256": sha256_file(rail_target.submission_path),
            "trace_sequence": rail_target.sequence,
            "trace_sync_frame": rail_target.sync_frame,
            "straight_fitted_lines_xy": rail_target.fitted_lines.tolist(),
            "rail_corridor_fraction": float(rail_target.corridor.mean()),
            "placement_prior_fraction": float(rail_target.placement_prior.mean()),
            "per_frame_object_gt_used": False,
            "camera_model_predictions_used": False,
        },
    )
    mask_bases = _save_fixed_masks(
        output,
        states,
        [Path(row.camera_path).name for row in rows],
        full=not args.preview_only,
    )
    logger.info(
        "fixed masks ready: %s",
        json.dumps(
            {
                name: {
                    "coverage": state.mask.coverage,
                    "rail_corridor_coverage": state.mask.rail_corridor_coverage,
                    "seed": state.seed,
                }
                for name, state in states.items()
            },
            sort_keys=True,
        ),
    )

    preview_ids = set(_preview_indices(len(rows), int(config["preview"]["frame_count"])))
    manifest_rows: list[dict[str, Any]] = []
    condition_counts = {name: 0 for name in CONDITION_ORDER}
    video_writers: dict[str, cv2.VideoWriter] = {}
    video_temporary: dict[str, Path] = {}
    if not args.preview_only:
        video_size = tuple(map(int, config["preview"]["video_size_wh"]))
        for name in CONDITION_ORDER:
            temporary = output / "videos" / f"{name}.incomplete.mp4"
            video_temporary[name] = temporary
            video_writers[name] = open_video_writer(
                temporary,
                codec=str(config["preview"]["video_codec"]),
                fps=float(config["preview"]["preview_fps"]),
                size_wh=video_size,
            )
    try:
        process_rows = [rows[index] for index in sorted(preview_ids)] if args.preview_only else rows
        for processed_index, row in enumerate(process_rows):
            source_camera = Path(row.camera_path).resolve(strict=True)
            source_lidar = Path(row.lidar_path).resolve(strict=True)
            with Image.open(source_camera) as image:
                clean = np.asarray(image.convert("RGB"), dtype=np.uint8)
            clean_before = clean.copy()
            preview_outputs: dict[str, np.ndarray] = {}
            preview_masks: dict[str, np.ndarray] = {}
            for name in CONDITION_ORDER:
                state = states[name]
                generated = apply_occlusion_effect(
                    clean,
                    state.mask.soft,
                    state.texture_rgb,
                    state.config,
                    opacity=state.opacity,
                )
                if not np.array_equal(clean, clean_before):
                    raise RuntimeError("effect unexpectedly mutated the clean image")
                if args.preview_only:
                    preview_outputs[name] = generated
                    preview_masks[name] = state.mask.soft
                    condition_counts[name] += 1
                    continue
                target = output / "occluded_rgb" / name / source_camera.name
                save_png_no_clobber(target, generated)
                mask_path = output / "masks" / name / source_camera.name
                write_video_frame(video_writers[name], generated, video_size)
                condition_counts[name] += 1
                manifest_rows.append(
                    {
                        "scene_id": row.sequence,
                        "split": row.split,
                        "frame_id": row.sync_frame,
                        "camera_frame": row.camera_frame,
                        "lidar_frame": row.lidar_frame,
                        "camera_timestamp_ns": row.camera_timestamp_ns,
                        "lidar_timestamp_ns": row.lidar_timestamp_ns,
                        "sync_timestamp_ns": row.sync_timestamp_ns,
                        "sync_span_ns": row.sync_span_ns,
                        "clean_rgb_path": str(source_camera),
                        "lidar_path": str(source_lidar),
                        "condition": name,
                        "occluded_rgb_path": str(target),
                        "mask_path": str(mask_path),
                        "mask_coverage": f"{state.mask.coverage:.9f}",
                        "rail_corridor_coverage": f"{state.mask.rail_corridor_coverage:.9f}",
                        "seed": state.seed,
                        "opacity": f"{state.opacity:.9f}",
                        "blur_sigma": f"{float(state.config['blur_sigma']):.6f}",
                        "fixed_mask_per_sequence": "true",
                        "temporal_jitter": "false",
                        "source_record_sha256": row.record_sha256,
                    }
                )
                if int(row.sync_frame) in preview_ids:
                    preview_outputs[name] = generated
                    preview_masks[name] = state.mask.soft
            if args.preview_only or int(row.sync_frame) in preview_ids:
                exclusive_write_bytes(
                    output / "previews" / f"panel_{row.sync_frame}.png",
                    build_condition_panel(
                        clean,
                        preview_outputs,
                        preview_masks,
                        sequence=row.sequence,
                        sync_frame=row.sync_frame,
                    ),
                )
            if (processed_index + 1) % 10 == 0 or processed_index + 1 == len(process_rows):
                logger.info("processed %d/%d source frames", processed_index + 1, len(process_rows))
    finally:
        for writer in video_writers.values():
            writer.release()
    if not args.preview_only:
        for name, temporary in video_temporary.items():
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError(f"video writer produced no payload for {name}")
            os.replace(temporary, output / "videos" / f"{name}.mp4")
        _write_csv(output / "manifest.csv", manifest_rows)
    else:
        preview_manifest = {
            "schema_version": 1,
            "artifact_type": "occlusion_preview_only",
            "preview_sync_frames": [rows[index].sync_frame for index in sorted(preview_ids)],
            "conditions": list(CONDITION_ORDER),
            "generated_preview_condition_images_in_memory": sum(condition_counts.values()),
            "full_dataset_generated": False,
        }
        exclusive_write_json(output / "preview_manifest.json", preview_manifest)

    validation = (
        _validate_outputs(manifest_rows, image_size_wh)
        if not args.preview_only
        else {
            "missing_pair": 0,
            "unreadable_output": 0,
            "nan_or_inf_output": 0,
            "wrong_image_shape": 0,
            "all_black_output": 0,
            "all_white_output": 0,
            "mask_shape_mismatch": 0,
        }
    )
    exclusive_write_json(output / "reports" / "output_validation.json", validation)
    if any(validation.values()):
        raise RuntimeError(f"output validation failed: {validation}")

    logger.info("checking full source fingerprints after generation")
    source_comparison, changed = _source_integrity(source_before)
    exclusive_write_jsonl(output / "logs" / "source_integrity_after.jsonl", source_comparison)
    if changed:
        raise RuntimeError(f"source integrity failed for {len(changed)} files")
    logger.info("source integrity PASS: changed files=0")

    report = _build_report(
        output=output,
        audit=audit,
        states=states,
        condition_counts=condition_counts,
        validation=validation,
        source_changed_count=0,
        command=command,
        config_path=config_path,
        preview_only=args.preview_only,
    )
    exclusive_write_bytes(output / "reports" / "generation_report.md", report.encode("utf-8"))
    receipt = {
        "schema_version": 1,
        "artifact_type": "rail_corridor_targeted_sequence_fixed_camera_occlusion_dataset",
        "status": "PASS_PREVIEW_ONLY" if args.preview_only else "PASS_FULL_DATASET",
        "sequence": args.sequence,
        "split": "train",
        "preview_only": bool(args.preview_only),
        "source_audit_logical_sha256": audit["logical_sha256"],
        "source_changed_file_count": 0,
        "synchronized_pair_count": len(rows),
        "processed_source_frame_count": next(iter(condition_counts.values())),
        "condition_count": len(CONDITION_ORDER),
        "generated_occluded_image_count": 0 if args.preview_only else len(manifest_rows),
        "condition_counts": condition_counts,
        "global_seed": int(config["global_seed"]),
        "fixed_mask_per_sequence": True,
        "temporal_jitter": False,
        "per_frame_object_gt_used": False,
        "rail_target_source": str(rail_target.submission_path),
        "rail_target_usage": "PLACEMENT_PRIOR_ONLY_NOT_GEOMETRY_APPROVAL",
        "condition_receipts": {
            name: {
                "seed": state.seed,
                "coverage": state.mask.coverage,
                "rail_corridor_coverage": state.mask.rail_corridor_coverage,
                "opacity": state.opacity,
                "blur_sigma": float(state.config["blur_sigma"]),
                "base_mask_path": str(mask_bases[name]),
                "base_mask_sha256": sha256_file(mask_bases[name]),
            }
            for name, state in states.items()
        },
        "configured_preview_fps": float(config["preview"]["preview_fps"]),
        "fps_claim": str(config["preview"]["fps_claim"]),
        "split_summary_logical_sha256": split_summary["logical_sha256"],
        "split_modified": False,
        "camera_source_modified": False,
        "lidar_source_modified": False,
        "lidar_copied": False,
        "command": command,
        "validation": validation,
    }
    if not args.preview_only:
        receipt["manifest_csv_sha256"] = sha256_file(output / "manifest.csv")
    receipt["logical_sha256"] = content_sha256(receipt)
    exclusive_write_json(output / "manifest.json", receipt)
    (output / ".incomplete").unlink()
    logger.info("completed: %s", receipt["status"])
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
