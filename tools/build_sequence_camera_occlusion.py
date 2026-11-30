#!/usr/bin/env python3
"""Publish deterministic, sequence-fixed front_l protection-window occlusion."""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from final_warning.camera_occlusion import (
    ProtectionWindowOcclusionConfig,
    apply_protection_window_contamination,
    build_protection_window_contamination,
)
from final_warning.config import load_project_config
from final_warning.data import build_sync_roster
from final_warning.io_utils import (
    content_sha256,
    exclusive_write_bytes,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)


def _fingerprint(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(path),
    }


def _save_png(target: Path, array: np.ndarray, *, mode: str | None = None) -> None:
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".incomplete")
    image = Image.fromarray(array, mode=mode)
    image.save(temporary, format="PNG", compress_level=6, optimize=False)
    os.replace(temporary, target)


def _preview(clean: np.ndarray, occluded: np.ndarray, mask: np.ndarray, title: str) -> bytes:
    width = 720
    height = int(round(clean.shape[0] * width / clean.shape[1]))
    clean_image = Image.fromarray(clean, mode="RGB").resize((width, height), Image.Resampling.LANCZOS)
    occluded_image = Image.fromarray(occluded, mode="RGB").resize((width, height), Image.Resampling.LANCZOS)
    mask_image = Image.fromarray(mask * 255, mode="L").resize((width, height), Image.Resampling.NEAREST).convert("RGB")
    header = 42
    canvas = Image.new("RGB", (width * 3, height + header), (16, 24, 36))
    canvas.paste(clean_image, (0, header))
    canvas.paste(occluded_image, (width, header))
    canvas.paste(mask_image, (width * 2, header))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((12, 14), f"{title} | SOURCE REVIEW ONLY", font=font, fill="white")
    draw.text((width + 12, 14), "SYNTHETIC OCCLUSION", font=font, fill="white")
    draw.text((width * 2 + 12, 14), "FIXED BINARY MASK", font=font, fill="white")
    buffer = BytesIO()
    canvas.save(buffer, format="PNG", compress_level=6, optimize=False)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--sequence", default="0807_1")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = load_project_config(args.config)
    if args.sequence != "0807_1":
        raise ValueError("this milestone is restricted to sequence 0807_1")
    if args.sequence not in config.split_membership["train"]:
        raise ValueError("target sequence is not in the frozen train split")
    seed = int(config.raw["seed"] if args.seed is None else args.seed)

    dataset_root = config.dataset_root.resolve(strict=True)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    if output.is_relative_to(dataset_root):
        raise ValueError("output must not be inside the source dataset")
    output.mkdir(parents=True)
    (output / ".incomplete").touch(exist_ok=False)

    roster, split_summary = build_sync_roster(config)
    rows = [row for row in roster if row.sequence == args.sequence]
    if not rows or any(row.split != "train" for row in rows):
        raise RuntimeError("expected a non-empty train-only sequence roster")
    if rows != sorted(rows, key=lambda row: int(row.sync_frame)):
        raise RuntimeError("synchronized sequence order is not deterministic")

    source_paths = sorted(
        {Path(row.camera_path).resolve(strict=True) for row in rows}
        | {Path(row.lidar_path).resolve(strict=True) for row in rows},
        key=str,
    )
    before = [_fingerprint(path) for path in source_paths]
    exclusive_write_jsonl(output / "source_inventory_before.jsonl", before)

    observed_image_formats: set[str] = set()
    observed_image_modes: set[str] = set()
    observed_image_sizes: set[tuple[int, int]] = set()
    observed_lidar_dtypes: set[str] = set()
    observed_lidar_shapes: set[tuple[int, int]] = set()
    for row in rows:
        with Image.open(row.camera_path) as image:
            observed_image_formats.add(str(image.format))
            observed_image_modes.add(str(image.mode))
            observed_image_sizes.add(tuple(map(int, image.size)))
        lidar = np.load(row.lidar_path, mmap_mode="r", allow_pickle=False)
        observed_lidar_dtypes.add(str(lidar.dtype))
        observed_lidar_shapes.add(tuple(map(int, lidar.shape)))
    if observed_image_formats != {"PNG"} or observed_image_modes != {"RGB"} or len(observed_image_sizes) != 1:
        raise ValueError("front_l source format is not uniformly PNG/RGB with one size")
    if observed_lidar_dtypes != {"float32"} or observed_lidar_shapes != {(131072, 4)}:
        raise ValueError("OS2 source format differs from audited float32 [131072,4]")

    image_size = next(iter(observed_image_sizes))
    occlusion_config = ProtectionWindowOcclusionConfig()
    contamination = build_protection_window_contamination(image_size, seed=seed, config=occlusion_config)
    alpha_u16 = np.rint(contamination.alpha * 65535.0).astype(np.uint16)
    binary_u8 = contamination.binary_mask.astype(np.uint8) * 255
    _save_png(output / "occlusion_alpha_u16.png", alpha_u16, mode="I;16")
    _save_png(output / "occlusion_binary_mask.png", binary_u8, mode="L")

    recipe = {
        "schema_version": 1,
        "artifact_type": "sequence_fixed_protection_window_occlusion_recipe",
        "sequence": args.sequence,
        "seed": seed,
        "image_size_wh": list(image_size),
        "coordinate_space": "RAW_FRONT_L_IMAGE_PIXELS",
        "temporal_policy": "EXACT_SAME_ALPHA_AND_TINT_FIELD_FOR_EVERY_SEQUENCE_FRAME",
        "config": occlusion_config.to_dict(),
        "alpha_statistics": {
            "minimum": float(contamination.alpha.min()),
            "maximum": float(contamination.alpha.max()),
            "mean": float(contamination.alpha.mean()),
            "binary_coverage_fraction": float(contamination.binary_mask.mean()),
        },
        "alpha_file_sha256": sha256_file(output / "occlusion_alpha_u16.png"),
        "binary_mask_file_sha256": sha256_file(output / "occlusion_binary_mask.png"),
    }
    recipe["logical_sha256"] = content_sha256(recipe)
    exclusive_write_json(output / "occlusion_recipe.json", recipe)

    output_camera = output / "front_l_occluded"
    pair_rows: list[dict[str, object]] = []
    preview_indices = {0, len(rows) // 2, len(rows) - 1}
    preview_names: list[str] = []
    for index, row in enumerate(rows):
        source_camera = Path(row.camera_path).resolve(strict=True)
        source_lidar = Path(row.lidar_path).resolve(strict=True)
        with Image.open(source_camera) as image:
            clean = np.asarray(image.convert("RGB"), dtype=np.uint8)
        occluded = apply_protection_window_contamination(clean, contamination)
        target = output_camera / source_camera.name
        _save_png(target, occluded, mode="RGB")
        pair_rows.append({
            "schema_version": 1,
            "sequence": row.sequence,
            "split": row.split,
            "sync_frame": row.sync_frame,
            "camera_frame": row.camera_frame,
            "lidar_frame": row.lidar_frame,
            "camera_timestamp_ns": row.camera_timestamp_ns,
            "lidar_timestamp_ns": row.lidar_timestamp_ns,
            "sync_timestamp_ns": row.sync_timestamp_ns,
            "sync_span_ns": row.sync_span_ns,
            "clean_front_l_source_path": str(source_camera),
            "clean_front_l_source_sha256": sha256_file(source_camera),
            "occluded_front_l_path": str(target),
            "occluded_front_l_sha256": sha256_file(target),
            "os2_source_path": str(source_lidar),
            "os2_source_sha256": sha256_file(source_lidar),
            "os2_source_format": "float32[N,4]=[x,y,z,intensity]",
            "occlusion_recipe_logical_sha256": recipe["logical_sha256"],
            "occlusion_binary_mask_path": str(output / "occlusion_binary_mask.png"),
            "source_record_sha256": row.record_sha256,
        })
        if index in preview_indices:
            name = f"preview_{row.sync_frame}.png"
            exclusive_write_bytes(output / name, _preview(clean, occluded, contamination.binary_mask, f"{row.sequence}/{row.sync_frame}"))
            preview_names.append(name)
        if (index + 1) % 25 == 0 or index + 1 == len(rows):
            print(json.dumps({"completed": index + 1, "total": len(rows)}), flush=True)

    pair_count, pair_index_sha = exclusive_write_jsonl(output / "pairs.jsonl", pair_rows)
    if pair_count != len(rows):
        raise RuntimeError("generated pair inventory is incomplete")

    after = [_fingerprint(path) for path in source_paths]
    comparison = []
    for before_row, after_row in zip(before, after, strict=True):
        unchanged = before_row == after_row
        comparison.append({"before": before_row, "after": after_row, "unchanged": unchanged})
    exclusive_write_jsonl(output / "source_integrity_after.jsonl", comparison)
    changed = [row for row in comparison if not row["unchanged"]]
    if changed:
        raise RuntimeError(f"source integrity check failed for {len(changed)} files")

    split_manifest = Path("outputs/split_v2/split_manifest.json").resolve(strict=True)
    audit = {
        "schema_version": 1,
        "artifact_type": "sequence_camera_occlusion_source_and_output_audit",
        "status": "PASS_SOURCE_UNCHANGED_AND_COMPLETE",
        "sequence": args.sequence,
        "split": "train",
        "synchronized_pair_count": len(rows),
        "source_file_count": len(source_paths),
        "source_changed_file_count": len(changed),
        "source_camera_write_count": 0,
        "source_lidar_write_count": 0,
        "generated_occluded_image_count": len(list(output_camera.glob("*.png"))),
        "observed_camera": {
            "formats": sorted(observed_image_formats),
            "modes": sorted(observed_image_modes),
            "sizes_wh": [list(value) for value in sorted(observed_image_sizes)],
        },
        "observed_os2": {
            "dtypes": sorted(observed_lidar_dtypes),
            "shapes": [list(value) for value in sorted(observed_lidar_shapes)],
            "semantic_layout": ["x", "y", "z", "intensity"],
        },
        "source_inventory_before_sha256": sha256_file(output / "source_inventory_before.jsonl"),
        "source_integrity_after_sha256": sha256_file(output / "source_integrity_after.jsonl"),
        "frozen_split_manifest_file_sha256": sha256_file(split_manifest),
        "frozen_split_manifest_logical_sha256": json.loads(split_manifest.read_text(encoding="utf-8"))["logical_sha256"],
        "current_split_summary_logical_sha256": split_summary["logical_sha256"],
        "split_membership_modified": False,
        "timestamp_modified": False,
        "sequence_order_modified": False,
        "failure_policy": "FAIL_CLOSED_WITH_DOT_INCOMPLETE_MARKER; NO_SKIPPED_FILES",
    }
    audit["logical_sha256"] = content_sha256(audit)
    exclusive_write_json(output / "audit.json", audit)

    cards = "".join(f"<figure><img src='{name}'><figcaption>{name}</figcaption></figure>" for name in preview_names)
    html = f"""<!doctype html><html lang='ko'><meta charset='utf-8'><title>0807_1 fixed camera occlusion</title>
<style>body{{font:16px sans-serif;background:#09131f;color:#eef5ff;max-width:1500px;margin:24px auto}}img{{width:100%;border:1px solid #42627c}}figure{{margin:24px 0}}code{{background:#15263a;padding:2px 5px}}</style>
<h1>0807_1 — Sequence-fixed front_l protection-window contamination</h1>
<p><b>PASS_SOURCE_UNCHANGED_AND_COMPLETE</b> · {len(rows)} synchronized train pairs · seed <code>{seed}</code></p>
<p>각 preview는 왼쪽 source review, 가운데 synthetic occlusion, 오른쪽 고정 mask입니다. 원본 RGB와 OS2는 수정·복사·대체하지 않았으며 학습 pair는 <code>pairs.jsonl</code>에 원본 경로와 생성 경로로 결합됩니다.</p>{cards}</html>"""
    exclusive_write_bytes(output / "index.html", html.encode("utf-8"))

    fixed_files = [
        "occlusion_alpha_u16.png", "occlusion_binary_mask.png", "occlusion_recipe.json",
        "source_inventory_before.jsonl", "source_integrity_after.jsonl", "pairs.jsonl",
        "audit.json", "index.html", *preview_names,
    ]
    manifest = {
        "schema_version": 1,
        "artifact_type": "sequence_fixed_front_l_synthetic_occlusion_dataset",
        "status": "PASS_SYNTHETIC_OCCLUSION_DATASET",
        "sequence": args.sequence,
        "split": "train",
        "seed": seed,
        "pair_count": pair_count,
        "output_image_count": len(list(output_camera.glob("*.png"))),
        "pairs_index_sha256": pair_index_sha,
        "occlusion_recipe_logical_sha256": recipe["logical_sha256"],
        "source_integrity_status": audit["status"],
        "source_changed_file_count": 0,
        "source_payloads_copied": False,
        "lidar_payloads_modified": False,
        "camera_payloads_modified": False,
        "split_modified": False,
        "generated_files": {name: sha256_file(output / name) for name in fixed_files},
        "generated_image_inventory": {
            "directory": str(output_camera),
            "count": len(list(output_camera.glob("*.png"))),
            "filenames_content_sha256": content_sha256([path.name for path in sorted(output_camera.glob("*.png"))]),
        },
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    (output / ".incomplete").unlink()
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
