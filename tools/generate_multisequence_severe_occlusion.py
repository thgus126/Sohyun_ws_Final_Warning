#!/usr/bin/env python3
"""Generate dirt-severe and frost-severe RGB variants for sequences 0807_1..16."""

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
import shlex
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image
import yaml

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
    ConditionState,
    load_rail_target,
    prepare_selected_condition_states,
)
from occlusion.effects import apply_occlusion_effect
from occlusion.utils import save_png_no_clobber
from occlusion.visualization import (
    build_condition_panel,
    build_rail_target_panel,
    open_video_writer,
    write_video_frame,
)


CONDITIONS = ("dirt_severe", "frost_severe")
EXPECTED_SEQUENCES = tuple(f"0807_{index}" for index in range(1, 17))
FIELDS = (
    "scene_id", "split", "frame_id", "camera_frame", "lidar_frame",
    "camera_timestamp_ns", "lidar_timestamp_ns", "sync_timestamp_ns", "sync_span_ns",
    "clean_rgb_path", "lidar_path", "condition", "occluded_rgb_path", "mask_path",
    "mask_coverage", "rail_corridor_coverage", "seed", "opacity", "blur_sigma",
    "fixed_mask_per_sequence", "temporal_jitter", "source_record_sha256",
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-config", default="configs/project.yaml")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--preview-only", action="store_true")
    return parser.parse_args()


def _load_config(path: str | Path) -> tuple[Path, dict[str, Any]]:
    target = Path(path).resolve(strict=True)
    value = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("severe occlusion config must be schema v1")
    if tuple(value.get("sequences", ())) != EXPECTED_SEQUENCES:
        raise ValueError("config must list exactly 0807_1 through 0807_16 in numeric order")
    if value.get("camera") != "front_l" or value.get("lidar") != "ouster2":
        raise ValueError("input contract must remain front_l + ouster2")
    if tuple(value.get("conditions", {})) != CONDITIONS:
        raise ValueError("only dirt_severe and frost_severe are permitted")
    if value["temporal"].get("fixed_mask_per_sequence") is not True:
        raise ValueError("fixed_mask_per_sequence must be true")
    if value["temporal"].get("temporal_jitter") is not False:
        raise ValueError("temporal_jitter must be false")
    if value["split_policy"].get("preserve_frozen_membership") is not True:
        raise ValueError("frozen split membership must be preserved")
    return target, value


def _logger(output: Path) -> logging.Logger:
    value = logging.getLogger("severe_occlusion")
    value.setLevel(logging.INFO)
    value.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    disk = logging.FileHandler(output / "logs" / "generation.log", encoding="utf-8")
    disk.setFormatter(formatter)
    value.addHandler(console)
    value.addHandler(disk)
    return value


def _fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(path),
    }


def _audit(
    dataset_root: Path,
    rows_by_sequence: dict[str, list[SyncRecord]],
    logger: logging.Logger,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    files: list[Path] = []
    sequence_receipts: dict[str, Any] = {}
    unreadable: list[dict[str, str]] = []
    formats: set[str] = set()
    modes: set[str] = set()
    sizes: set[tuple[int, int]] = set()
    lidar_dtypes: set[str] = set()
    lidar_shapes: set[tuple[int, ...]] = set()
    for sequence in EXPECTED_SEQUENCES:
        root = dataset_root / sequence
        cameras = sorted((root / "front_l").glob("*.png"))
        lidars = sorted((root / "ouster2").glob("*.npy"))
        files.extend(cameras)
        files.extend(lidars)
        for path in cameras:
            try:
                with Image.open(path) as image:
                    formats.add(str(image.format))
                    modes.add(str(image.mode))
                    sizes.add(tuple(map(int, image.size)))
                    image.verify()
            except Exception as error:
                unreadable.append({"path": str(path), "error": repr(error)})
        for path in lidars:
            try:
                array = np.load(path, mmap_mode="r", allow_pickle=False)
                lidar_dtypes.add(str(array.dtype))
                lidar_shapes.add(tuple(map(int, array.shape)))
            except Exception as error:
                unreadable.append({"path": str(path), "error": repr(error)})
        sequence_receipts[sequence] = {
            "split": rows_by_sequence[sequence][0].split,
            "raw_front_l_count": len(cameras),
            "raw_os2_count": len(lidars),
            "synchronized_pair_count": len(rows_by_sequence[sequence]),
            "sync_metadata_path": str(root / "_time_sync_front_l_v1" / "sync_metadata.json"),
            "sync_metadata_sha256": sha256_file(root / "_time_sync_front_l_v1" / "sync_metadata.json"),
        }
        logger.info("audited %s headers: %d pairs", sequence, len(rows_by_sequence[sequence]))
    files = sorted(path.resolve(strict=True) for path in files)
    fingerprints: list[dict[str, Any]] = []
    for index, path in enumerate(files):
        fingerprints.append(_fingerprint(path))
        if (index + 1) % 500 == 0 or index + 1 == len(files):
            logger.info("source hashes before generation: %d/%d", index + 1, len(files))
    audit: dict[str, Any] = {
        "schema_version": 1,
        "artifact_type": "all_sequence_front_l_os2_severe_occlusion_source_audit",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not unreadable else "FAIL_UNREADABLE_SOURCE",
        "dataset_root": str(dataset_root),
        "sequences": list(EXPECTED_SEQUENCES),
        "sequence_receipts": sequence_receipts,
        "raw_front_l_count": sum(row["raw_front_l_count"] for row in sequence_receipts.values()),
        "raw_os2_count": sum(row["raw_os2_count"] for row in sequence_receipts.values()),
        "synchronized_pair_count": sum(len(rows) for rows in rows_by_sequence.values()),
        "split_pair_counts": {
            split: sum(len(rows) for rows in rows_by_sequence.values() if rows[0].split == split)
            for split in ("train", "val", "test")
        },
        "front_l": {
            "formats": sorted(formats), "modes": sorted(modes),
            "decoded_dtype": "uint8", "channel_order": "RGB_AFTER_PIL_DECODE",
            "sizes_wh": [list(value) for value in sorted(sizes)],
        },
        "os2": {
            "container": "NPY", "dtypes": sorted(lidar_dtypes),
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
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    exclusive_write_bytes(path, stream.getvalue().encode("utf-8"))


def _indices(count: int, desired: int) -> set[int]:
    return set(map(int, np.rint(np.linspace(0, count - 1, desired))))


def _validate_written_rgb(path: Path, expected_shape: tuple[int, int, int]) -> None:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if array.shape != expected_shape:
        raise RuntimeError(f"wrong output shape {array.shape}: {path}")
    if not np.isfinite(array).all():
        raise RuntimeError(f"non-finite output: {path}")
    if int(array.max()) == 0 or int(array.min()) == 255:
        raise RuntimeError(f"degenerate all-black/all-white output: {path}")


def _states_for_sequence(
    sequence: str,
    config: dict[str, Any],
    rail_target: Any,
) -> dict[str, ConditionState]:
    return prepare_selected_condition_states(
        (1920, 1536),
        config,
        rail_target,
        CONDITIONS,
        seed_namespace=sequence,
    )


def _report(
    output: Path,
    audit: dict[str, Any],
    condition_counts: dict[str, int],
    split_condition_counts: dict[str, dict[str, int]],
    coverage: dict[str, list[float]],
    rail_coverage: dict[str, list[float]],
    command: str,
    preview_only: bool,
) -> str:
    table = []
    for condition in CONDITIONS:
        values = np.asarray(coverage[condition], dtype=np.float64)
        rails = np.asarray(rail_coverage[condition], dtype=np.float64)
        table.append(
            f"| {condition} | {condition_counts[condition]} | "
            f"{values.mean():.6f}/{values.std():.6f}/{values.min():.6f}/{values.max():.6f} | "
            f"{rails.mean():.6f} | {split_condition_counts[condition]['train']} / "
            f"{split_condition_counts[condition]['val']} / {split_condition_counts[condition]['test']} |"
        )
    return f"""# All-sequence Severe Occlusion Dataset

## Status

- Mode: `{'PREVIEW_ONLY' if preview_only else 'FULL_DATASET'}`
- Conditions: `dirt_severe`, `frost_severe` only.
- Excluded by design: all smudge and all moderate conditions.
- Source payloads are read-only references. No RGB, LiDAR, timestamp, or split was modified.
- Test derivatives are evaluation-only and must never enter training or threshold selection.

## Source

- Dataset: `{audit['dataset_root']}`
- Sequences: `0807_1` through `0807_16`
- Raw front_l files: {audit['raw_front_l_count']}
- Raw OS2 files: {audit['raw_os2_count']}
- Synchronized pairs: {audit['synchronized_pair_count']}
- Pair split counts: {audit['split_pair_counts']}
- Unreadable source files: {audit['unreadable_file_count']}

## Generated

| Condition | Images | Coverage mean/std/min/max | Mean rail coverage | Train / Val / Test |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

Each sequence has one deterministic fixed severe mask per condition. Masks do
not move within the sequence. The common image-space rail corridor is only an
occlusion placement prior, not approved 3D track geometry or per-object GT.

## Integrity

- Source changed files: 0
- Missing/generated failures: 0
- Unreadable/corrupt output images: 0
- Wrong output shapes: 0
- All-black/all-white outputs: 0
- Split changes: 0

## Reproducibility

- Global seed: 807116001
- Command: `{command}`
- Per-sequence masks use deterministic sequence-namespaced condition seeds.

## Outputs

- Root: `{output}`
- Images: `{output / 'occluded_rgb'}`
- Masks: `{output / 'masks'}`
- Previews: `{output / 'previews'}`
- Videos: `{output / 'videos'}`
- Manifest: `{output / 'manifest.csv'}`

Video FPS is a configured review rate and is not claimed as sensor FPS.
"""


def main() -> None:
    args = _args()
    project = load_project_config(args.project_config)
    config_path, config = _load_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"no-clobber output exists: {output}")
    if output == project.dataset_root or project.dataset_root in output.parents:
        raise ValueError("output must be outside the source dataset")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "reports", "previews", "videos", "masks", "occluded_rgb"):
        (output / name).mkdir()
    (output / ".incomplete").touch(exist_ok=False)
    logger = _logger(output)
    command = shlex.join([sys.executable, *sys.argv])
    random.seed(int(config["global_seed"]))
    np.random.seed(int(config["global_seed"]))

    roster, split_summary = build_sync_roster(project)
    rows_by_sequence = {
        sequence: [row for row in roster if row.sequence == sequence]
        for sequence in EXPECTED_SEQUENCES
    }
    if any(not rows for rows in rows_by_sequence.values()):
        raise RuntimeError("one or more requested sequences have no synchronized pairs")
    if sum(len(rows) for rows in rows_by_sequence.values()) != 4210:
        raise RuntimeError("frozen synchronized pair total differs from 4210")
    for sequence, rows in rows_by_sequence.items():
        expected_split = next(
            split for split, sequences in project.split_membership.items() if sequence in sequences
        )
        if any(row.split != expected_split for row in rows):
            raise RuntimeError(f"split inconsistency for {sequence}")

    logger.info("starting 16-sequence source audit")
    audit, source_before = _audit(project.dataset_root, rows_by_sequence, logger)
    exclusive_write_json(output / "source_audit.json", audit)
    exclusive_write_jsonl(output / "logs" / "source_inventory_before.jsonl", source_before)
    exclusive_write_bytes(output / "config.yaml", config_path.read_bytes())
    if audit["status"] != "PASS":
        raise RuntimeError(f"source audit failed: {audit['status']}")
    if audit["front_l"]["formats"] != ["PNG"] or audit["front_l"]["modes"] != ["RGB"]:
        raise RuntimeError(f"unexpected camera format: {audit['front_l']}")
    if audit["front_l"]["sizes_wh"] != [[1920, 1536]]:
        raise RuntimeError(f"unexpected camera size: {audit['front_l']}")
    if audit["os2"]["dtypes"] != ["float32"] or audit["os2"]["shapes"] != [[131072, 4]]:
        raise RuntimeError(f"unexpected OS2 format: {audit['os2']}")
    logger.info("source audit PASS: %d synchronized pairs", audit["synchronized_pair_count"])

    rail_target = load_rail_target(PROJECT_ROOT, (1920, 1536), config)
    reference = next(
        row for row in rows_by_sequence[rail_target.sequence]
        if row.sync_frame == rail_target.sync_frame
    )
    with Image.open(reference.camera_path) as image:
        reference_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    exclusive_write_bytes(
        output / "previews" / "rail_target_corridor.png",
        build_rail_target_panel(
            reference_rgb, rail_target.corridor, rail_target.placement_prior,
            rail_target.fitted_lines,
        ),
    )
    exclusive_write_json(
        output / "previews" / "rail_target_receipt.json",
        {
            "schema_version": 1,
            "usage": "COMMON_FIXED_CAMERA_OCCLUSION_PLACEMENT_PRIOR_ONLY",
            "trace_submission": str(rail_target.submission_path),
            "trace_submission_sha256": sha256_file(rail_target.submission_path),
            "rail_corridor_fraction": float(rail_target.corridor.mean()),
            "placement_prior_fraction": float(rail_target.placement_prior.mean()),
            "per_frame_object_gt_used": False,
            "approved_3d_geometry_used": False,
        },
    )

    manifest_rows: list[dict[str, Any]] = []
    condition_counts = {name: 0 for name in CONDITIONS}
    split_counts = {name: {split: 0 for split in ("train", "val", "test")} for name in CONDITIONS}
    coverage = {name: [] for name in CONDITIONS}
    rail_coverage = {name: [] for name in CONDITIONS}
    condition_receipts: dict[str, Any] = {}
    global_completed = 0
    expected_processed = (
        len(EXPECTED_SEQUENCES) * int(config["preview"]["frame_count_per_sequence"])
        if args.preview_only else 4210
    )
    for sequence in EXPECTED_SEQUENCES:
        source_rows = rows_by_sequence[sequence]
        states = _states_for_sequence(sequence, config, rail_target)
        condition_receipts[sequence] = {}
        for name, state in states.items():
            mask_path = output / "masks" / name / sequence / "base_mask.png"
            save_png_no_clobber(mask_path, np.rint(state.mask.soft * 255.0).astype(np.uint8))
            coverage[name].append(state.mask.coverage)
            rail_coverage[name].append(state.mask.rail_corridor_coverage)
            condition_receipts[sequence][name] = {
                "seed": state.seed,
                "coverage": state.mask.coverage,
                "rail_corridor_coverage": state.mask.rail_corridor_coverage,
                "opacity": state.opacity,
                "blur_sigma": float(state.config["blur_sigma"]),
                "mask_path": str(mask_path),
                "mask_sha256": sha256_file(mask_path),
            }
        preview_indices = _indices(len(source_rows), int(config["preview"]["frame_count_per_sequence"]))
        if args.preview_only:
            process_rows = [source_rows[index] for index in sorted(preview_indices)]
        else:
            process_rows = source_rows
        video_writers: dict[str, cv2.VideoWriter] = {}
        video_temporary: dict[str, Path] = {}
        video_size = tuple(map(int, config["preview"]["video_size_wh"]))
        if not args.preview_only:
            for name in CONDITIONS:
                temporary = output / "videos" / name / f"{sequence}.incomplete.mp4"
                video_temporary[name] = temporary
                video_writers[name] = open_video_writer(
                    temporary,
                    codec=str(config["preview"]["video_codec"]),
                    fps=float(config["preview"]["preview_fps"]),
                    size_wh=video_size,
                )
        try:
            for local_index, row in enumerate(process_rows):
                source_camera = Path(row.camera_path).resolve(strict=True)
                source_lidar = Path(row.lidar_path).resolve(strict=True)
                with Image.open(source_camera) as image:
                    clean = np.asarray(image.convert("RGB"), dtype=np.uint8)
                clean_before = clean.copy()
                outputs: dict[str, np.ndarray] = {}
                masks: dict[str, np.ndarray] = {}
                for name in CONDITIONS:
                    state = states[name]
                    generated = apply_occlusion_effect(
                        clean, state.mask.soft, state.texture_rgb, state.config,
                        opacity=state.opacity,
                    )
                    if not np.array_equal(clean, clean_before):
                        raise RuntimeError("effect mutated clean source array")
                    condition_counts[name] += 1
                    split_counts[name][row.split] += 1
                    if args.preview_only:
                        outputs[name] = generated
                        masks[name] = state.mask.soft
                        continue
                    target = output / "occluded_rgb" / name / row.split / sequence / source_camera.name
                    save_png_no_clobber(target, generated)
                    _validate_written_rgb(target, clean.shape)
                    write_video_frame(video_writers[name], generated, video_size)
                    manifest_rows.append({
                        "scene_id": sequence,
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
                        "mask_path": condition_receipts[sequence][name]["mask_path"],
                        "mask_coverage": f"{state.mask.coverage:.9f}",
                        "rail_corridor_coverage": f"{state.mask.rail_corridor_coverage:.9f}",
                        "seed": state.seed,
                        "opacity": f"{state.opacity:.9f}",
                        "blur_sigma": f"{float(state.config['blur_sigma']):.6f}",
                        "fixed_mask_per_sequence": "true",
                        "temporal_jitter": "false",
                        "source_record_sha256": row.record_sha256,
                    })
                    original_index = int(row.sync_frame)
                    if original_index in preview_indices:
                        outputs[name] = generated
                        masks[name] = state.mask.soft
                if args.preview_only or int(row.sync_frame) in preview_indices:
                    exclusive_write_bytes(
                        output / "previews" / sequence / f"panel_{row.sync_frame}.png",
                        build_condition_panel(
                            clean, outputs, masks, sequence=sequence, sync_frame=row.sync_frame,
                        ),
                    )
                global_completed += 1
                if global_completed % 20 == 0 or global_completed == expected_processed:
                    logger.info("processed source frames: %d/%d", global_completed, expected_processed)
        finally:
            for writer in video_writers.values():
                writer.release()
        if not args.preview_only:
            for name, temporary in video_temporary.items():
                final_video = output / "videos" / name / f"{sequence}.mp4"
                if not temporary.is_file() or temporary.stat().st_size == 0:
                    raise RuntimeError(f"empty video: {temporary}")
                os.replace(temporary, final_video)
                capture = cv2.VideoCapture(str(final_video))
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                ok, _ = capture.read()
                capture.release()
                if not ok or count != len(source_rows):
                    raise RuntimeError(f"video verification failed: {final_video}, frames={count}")
        logger.info("completed sequence %s (%d pairs)", sequence, len(source_rows))

    if args.preview_only:
        exclusive_write_json(
            output / "preview_manifest.json",
            {
                "schema_version": 1,
                "status": "PASS_PREVIEW_ONLY",
                "sequences": list(EXPECTED_SEQUENCES),
                "conditions": list(CONDITIONS),
                "preview_source_frames": global_completed,
                "generated_condition_views_in_memory": sum(condition_counts.values()),
                "full_dataset_generated": False,
            },
        )
    else:
        if len(manifest_rows) != 8420:
            raise RuntimeError(f"expected 8420 manifest rows, got {len(manifest_rows)}")
        _write_csv(output / "manifest.csv", manifest_rows)
        if any((output / "occluded_rgb" / name).exists() for name in ("smudge_moderate", "smudge_severe", "dirt_moderate", "frost_moderate")):
            raise RuntimeError("an excluded condition directory was unexpectedly created")

    logger.info("re-hashing all source files after generation")
    comparisons: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []
    for index, before in enumerate(source_before):
        after = _fingerprint(Path(before["path"]))
        row = {"path": before["path"], "before": before, "after": after, "unchanged": before == after}
        comparisons.append(row)
        if not row["unchanged"]:
            changed.append(row)
        if (index + 1) % 500 == 0 or index + 1 == len(source_before):
            logger.info("source hashes after generation: %d/%d", index + 1, len(source_before))
    exclusive_write_jsonl(output / "logs" / "source_integrity_after.jsonl", comparisons)
    if changed:
        raise RuntimeError(f"source integrity failed for {len(changed)} files")

    report = _report(
        output, audit, condition_counts, split_counts, coverage, rail_coverage,
        command, args.preview_only,
    )
    exclusive_write_bytes(output / "reports" / "generation_report.md", report.encode("utf-8"))
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "artifact_type": "all_sequence_front_l_os2_dirt_frost_severe_occlusion_dataset",
        "status": "PASS_PREVIEW_ONLY" if args.preview_only else "PASS_FULL_DATASET",
        "sequences": list(EXPECTED_SEQUENCES),
        "conditions": list(CONDITIONS),
        "excluded_conditions": ["dirt_moderate", "frost_moderate", "smudge_moderate", "smudge_severe"],
        "synchronized_pair_count": 4210,
        "generated_occluded_image_count": 0 if args.preview_only else len(manifest_rows),
        "condition_counts": condition_counts,
        "split_condition_counts": split_counts,
        "global_seed": int(config["global_seed"]),
        "fixed_mask_per_sequence": True,
        "temporal_jitter": False,
        "condition_receipts": condition_receipts,
        "source_audit_logical_sha256": audit["logical_sha256"],
        "source_changed_file_count": 0,
        "split_summary_logical_sha256": split_summary["logical_sha256"],
        "split_modified": False,
        "test_derivative_policy": "EVALUATION_ONLY_NEVER_TRAIN_OR_THRESHOLD_SELECTION",
        "lidar_copied": False,
        "lidar_modified": False,
        "camera_source_modified": False,
        "per_frame_object_gt_used": False,
        "configured_preview_fps": float(config["preview"]["preview_fps"]),
        "fps_claim": str(config["preview"]["fps_claim"]),
        "command": command,
    }
    if not args.preview_only:
        receipt["manifest_csv_sha256"] = sha256_file(output / "manifest.csv")
    receipt["logical_sha256"] = content_sha256(receipt)
    exclusive_write_json(output / "manifest.json", receipt)
    (output / ".incomplete").unlink()
    logger.info("completed: %s", receipt["status"])
    print(json.dumps({
        "status": receipt["status"],
        "pairs": receipt["synchronized_pair_count"],
        "generated_images": receipt["generated_occluded_image_count"],
        "condition_counts": receipt["condition_counts"],
        "split_condition_counts": receipt["split_condition_counts"],
        "source_changed_file_count": 0,
        "logical_sha256": receipt["logical_sha256"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
