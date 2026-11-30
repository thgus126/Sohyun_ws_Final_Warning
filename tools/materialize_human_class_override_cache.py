#!/usr/bin/env python3
"""Materialize a no-clobber train cache index with bound human class overrides."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from final_warning.io_utils import (
    content_sha256,
    exclusive_write_json,
    exclusive_write_jsonl,
    sha256_file,
)
from final_warning.training_data import CLASS_TO_INDEX, read_jsonl


def _resolve_cache(recorded: str, index_path: Path) -> Path:
    source = Path(recorded)
    if source.is_file():
        return source.resolve(strict=True)
    relocated = index_path.parent / "objects" / source.name
    return relocated.resolve(strict=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-index", default="outputs/annotations_train_v1/cache/index.jsonl")
    parser.add_argument("--human-labels", default="outputs/gt/train_composite_hardcase_v1/labels.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source_index = Path(args.source_index).resolve(strict=True)
    label_path = Path(args.human_labels).resolve(strict=True)
    rows = read_jsonl(source_index)
    labels = read_jsonl(label_path)
    if not rows or not labels:
        raise ValueError("source index and human labels must be non-empty")
    row_by_id = {str(row["object_id"]): row for row in rows}
    label_by_id = {str(row["object_id"]): row for row in labels}
    if len(row_by_id) != len(rows) or len(label_by_id) != len(labels):
        raise ValueError("duplicate object ID")
    if set(label_by_id) - set(row_by_id):
        raise ValueError("human label object is absent from source cache")

    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    objects_dir = output / "cache" / "objects"
    objects_dir.mkdir(parents=True)

    output_rows: list[dict[str, object]] = []
    overrides: list[dict[str, object]] = []
    source_snapshots: list[dict[str, object]] = []
    changed_count = 0
    for source_row in rows:
        row = dict(source_row)
        object_id = str(row["object_id"])
        source = _resolve_cache(str(row["cache_path"]), source_index)
        source_sha = sha256_file(source)
        if source_sha != str(row["cache_sha256"]):
            raise ValueError(f"source cache hash mismatch: {object_id}")
        label = label_by_id.get(object_id)
        if label is None:
            row["cache_path"] = str(source)
            output_rows.append(row)
            continue
        if label.get("selection_scope") != "TRAIN_COMPOSITE_HARDCASE_LABEL_ACQUISITION":
            raise ValueError(f"invalid label selection scope: {object_id}")
        if label.get("source_training_cache_mutated") is not False:
            raise ValueError(f"label does not preserve source cache: {object_id}")
        if label.get("association_decision") != "CONFIRMED_CURRENT_PROPOSAL":
            raise ValueError(f"label is not bound to current proposal: {object_id}")
        if (
            str(label.get("sequence")) != str(row["sequence"])
            or str(label.get("sync_frame")) != str(row["sync_frame"])
            or str(label.get("selected_proposal_id")) != str(row["proposal_id"])
        ):
            raise ValueError(f"label/cache binding mismatch: {object_id}")
        primary = str(label.get("primary_class", ""))
        if primary not in CLASS_TO_INDEX:
            raise ValueError(f"non-trainable primary class: {object_id}/{primary}")
        before_stat = source.stat()
        with np.load(source, allow_pickle=False) as data:
            arrays = {name: data[name] for name in data.files}
        old_index = int(arrays["class_index"])
        new_index = CLASS_TO_INDEX[primary]
        changed = old_index != new_index
        if changed:
            target = objects_dir / source.name
            if target.exists():
                raise FileExistsError(target)
            arrays["class_index"] = np.asarray(new_index, dtype=arrays["class_index"].dtype)
            np.savez_compressed(target, **arrays)
            row["cache_path"] = str(target.resolve(strict=True))
            row["cache_sha256"] = sha256_file(target)
            changed_count += 1
        else:
            row["cache_path"] = str(source)
        row["class"] = primary
        row["class_label_source"] = "HUMAN_REVIEWED_TRAIN_HARDCASE"
        row["human_label_target_id"] = label["target_id"]
        output_rows.append(row)
        after_stat = source.stat()
        after_sha = sha256_file(source)
        if (
            source_sha != after_sha
            or before_stat.st_size != after_stat.st_size
            or before_stat.st_mtime_ns != after_stat.st_mtime_ns
        ):
            raise RuntimeError(f"source cache changed during materialization: {object_id}")
        source_snapshots.append({
            "object_id": object_id,
            "source_path": str(source),
            "source_sha256": source_sha,
            "source_size": before_stat.st_size,
            "source_mtime_ns": before_stat.st_mtime_ns,
        })
        overrides.append({
            "schema_version": 1,
            "object_id": object_id,
            "sequence": row["sequence"],
            "sync_frame": row["sync_frame"],
            "proposal_id": row["proposal_id"],
            "old_class_index": old_index,
            "old_class": source_row["class"],
            "new_class_index": new_index,
            "new_class": primary,
            "changed": changed,
            "components": label["components"],
            "human_label_target_id": label["target_id"],
        })

    index_count, index_sha = exclusive_write_jsonl(output / "cache" / "index.jsonl", output_rows)
    override_count, override_sha = exclusive_write_jsonl(output / "overrides.jsonl", overrides)
    manifest = {
        "schema_version": 1,
        "artifact_type": "human_class_override_train_cache_successor",
        "status": "PASS_NO_CLOBBER_TRAIN_CACHE_SUCCESSOR",
        "split": "train",
        "source_index_sha256": sha256_file(source_index),
        "human_labels_sha256": sha256_file(label_path),
        "output_index_sha256": index_sha,
        "overrides_file_sha256": override_sha,
        "source_object_count": len(rows),
        "output_object_count": index_count,
        "human_label_count": override_count,
        "changed_class_count": changed_count,
        "unchanged_human_confirmed_count": override_count - changed_count,
        "new_npz_count": changed_count,
        "source_changed_count": 0,
        "source_snapshot_digest": content_sha256(source_snapshots),
        "validation_payload_access_count": 0,
        "test_payload_access_count": 0,
        "model_forward_calls": 0,
        "claim_boundary": (
            "Train cache successor only. Original cache files are read-only and unchanged; no model "
            "training, validation metric update, checkpoint promotion, or test access is performed."
        ),
    }
    manifest["logical_sha256"] = content_sha256(manifest)
    exclusive_write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
