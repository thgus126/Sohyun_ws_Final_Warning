"""Verified train/validation data contracts for the Evidence U-Net branch.

The severe-occlusion manifest was generated before the workspace root moved.
Paths in that CSV are therefore treated only as identity declarations.  They
are rebound to the current frozen roster and artifact root by exact
sequence/frame/filename/timestamp identity; blind string replacement is never
used.  Test rows are metadata-filtered before any payload path is resolved.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .data import SyncRecord
from .io_utils import sha256_file


SUPPORTED_CONDITIONS = ("dirt_severe", "frost_severe")
TRAINABLE_SPLITS = ("train", "val")


def configured_condition_sets(data_config: Mapping[str, object]) -> dict[str, frozenset[str]]:
    """Return split-specific conditions with a backward-compatible fallback."""

    declared = tuple(str(value) for value in data_config.get("conditions", ()))
    train = tuple(str(value) for value in data_config.get("train_conditions", declared))
    validation = tuple(
        str(value) for value in data_config.get("validation_conditions", declared)
    )
    if not declared or not train or not validation:
        raise ValueError("Evidence U-Net condition sets must be non-empty")
    if len(set(declared)) != len(declared) or len(set(train)) != len(train) or len(set(validation)) != len(validation):
        raise ValueError("Evidence U-Net condition sets contain duplicates")
    union = frozenset(train) | frozenset(validation)
    if union != frozenset(declared):
        raise ValueError("conditions must be the exact union of train and validation conditions")
    return {"train": frozenset(train), "val": frozenset(validation)}


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value.lower())


def _tail_matches(path: str, expected: Sequence[str]) -> bool:
    parts = Path(path).parts
    return len(parts) >= len(expected) and tuple(parts[-len(expected):]) == tuple(expected)


@dataclass(frozen=True)
class VerifiedOcclusionRow:
    sequence: str
    split: str
    sync_frame: str
    camera_frame: str
    lidar_frame: str
    condition: str
    clean_rgb_path: str
    lidar_path: str
    occluded_rgb_path: str
    mask_path: str
    camera_timestamp_ns: int
    lidar_timestamp_ns: int
    sync_timestamp_ns: int
    sync_span_ns: int
    source_record_sha256: str
    mask_coverage: float
    seed: int
    opacity: float

    @property
    def sample_id(self) -> str:
        return f"{self.sequence}/{self.sync_frame}/{self.condition}"


def load_verified_occlusion_rows(
    manifest_path: str | Path,
    artifact_root: str | Path,
    roster: Sequence[SyncRecord],
    *,
    allowed_splits: Iterable[str] = TRAINABLE_SPLITS,
    conditions: Iterable[str] = SUPPORTED_CONDITIONS,
) -> tuple[list[VerifiedOcclusionRow], dict[str, object]]:
    """Rebind selected rows without resolving or reading sealed-test payloads."""

    manifest = Path(manifest_path).resolve(strict=True)
    artifact = Path(artifact_root).resolve(strict=True)
    allowed = frozenset(str(value) for value in allowed_splits)
    wanted = frozenset(str(value) for value in conditions)
    if not allowed or not allowed.issubset(TRAINABLE_SPLITS):
        raise ValueError("Evidence training cache may contain train/val only; test is sealed")
    if not wanted or not wanted.issubset(SUPPORTED_CONDITIONS):
        raise ValueError(f"unsupported occlusion condition set: {sorted(wanted)}")

    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    if len(by_key) != len(roster):
        raise ValueError("duplicate sequence/frame keys in synchronized roster")
    selected: list[VerifiedOcclusionRow] = []
    seen: set[tuple[str, str, str]] = set()
    selected_keys: set[tuple[str, str, str]] = set()
    excluded_split_rows = 0
    excluded_condition_rows = 0

    with manifest.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "scene_id", "split", "frame_id", "camera_frame", "lidar_frame",
            "camera_timestamp_ns", "lidar_timestamp_ns", "sync_timestamp_ns",
            "sync_span_ns", "clean_rgb_path", "lidar_path", "condition",
            "occluded_rgb_path", "mask_path", "source_record_sha256",
            "mask_coverage", "seed",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"occlusion manifest is missing fields: {sorted(required - set(reader.fieldnames or ())) }")
        for raw in reader:
            sequence = str(raw["scene_id"])
            sync_frame = str(raw["frame_id"])
            condition = str(raw["condition"])
            key3 = (sequence, sync_frame, condition)
            if key3 in seen:
                raise ValueError(f"duplicate occlusion sample key: {key3}")
            seen.add(key3)

            split = str(raw["split"])
            # Metadata-only rejection occurs before any declared payload path
            # is resolved, so sealed test files are never touched here.
            if split not in allowed:
                excluded_split_rows += 1
                continue
            if condition not in wanted:
                excluded_condition_rows += 1
                continue
            roster_row = by_key.get((sequence, sync_frame))
            if roster_row is None:
                raise ValueError(f"manifest row is outside synchronized roster: {sequence}/{sync_frame}")
            identity = {
                "split": split,
                "camera_frame": str(raw["camera_frame"]),
                "lidar_frame": str(raw["lidar_frame"]),
                "camera_timestamp_ns": int(raw["camera_timestamp_ns"]),
                "lidar_timestamp_ns": int(raw["lidar_timestamp_ns"]),
                "sync_timestamp_ns": int(raw["sync_timestamp_ns"]),
                "sync_span_ns": int(raw["sync_span_ns"]),
                "source_record_sha256": str(raw["source_record_sha256"]),
            }
            expected = {
                "split": roster_row.split,
                "camera_frame": roster_row.camera_frame,
                "lidar_frame": roster_row.lidar_frame,
                "camera_timestamp_ns": roster_row.camera_timestamp_ns,
                "lidar_timestamp_ns": roster_row.lidar_timestamp_ns,
                "sync_timestamp_ns": roster_row.sync_timestamp_ns,
                "sync_span_ns": roster_row.sync_span_ns,
                "source_record_sha256": roster_row.record_sha256,
            }
            for field, value in expected.items():
                if identity[field] != value:
                    raise ValueError(f"manifest/roster identity mismatch: {sequence}/{sync_frame}/{field}")

            camera_name = Path(roster_row.camera_path).name
            lidar_name = Path(roster_row.lidar_path).name
            if not _tail_matches(str(raw["clean_rgb_path"]), (sequence, "front_l", camera_name)):
                raise ValueError(f"declared clean RGB identity mismatch: {sequence}/{sync_frame}")
            if not _tail_matches(str(raw["lidar_path"]), (sequence, "ouster2", lidar_name)):
                raise ValueError(f"declared LiDAR identity mismatch: {sequence}/{sync_frame}")
            occluded_tail = ("occluded_rgb", condition, split, sequence, camera_name)
            mask_tail = ("masks", condition, sequence, "base_mask.png")
            if not _tail_matches(str(raw["occluded_rgb_path"]), occluded_tail):
                raise ValueError(f"declared occluded RGB layout mismatch: {key3}")
            if not _tail_matches(str(raw["mask_path"]), mask_tail):
                raise ValueError(f"declared mask layout mismatch: {key3}")
            occluded = artifact.joinpath(*occluded_tail).resolve(strict=True)
            mask = artifact.joinpath(*mask_tail).resolve(strict=True)
            if artifact not in occluded.parents or artifact not in mask.parents:
                raise ValueError("resolved artifact escaped its root")
            selected_keys.add(key3)
            selected.append(VerifiedOcclusionRow(
                sequence=sequence,
                split=split,
                sync_frame=sync_frame,
                camera_frame=roster_row.camera_frame,
                lidar_frame=roster_row.lidar_frame,
                condition=condition,
                clean_rgb_path=roster_row.camera_path,
                lidar_path=roster_row.lidar_path,
                occluded_rgb_path=str(occluded),
                mask_path=str(mask),
                camera_timestamp_ns=roster_row.camera_timestamp_ns,
                lidar_timestamp_ns=roster_row.lidar_timestamp_ns,
                sync_timestamp_ns=roster_row.sync_timestamp_ns,
                sync_span_ns=roster_row.sync_span_ns,
                source_record_sha256=roster_row.record_sha256,
                mask_coverage=float(raw["mask_coverage"]),
                seed=int(raw["seed"]),
                opacity=float(raw.get("opacity") or 1.0),
            ))

    expected_keys = {
        (row.sequence, row.sync_frame, condition)
        for row in roster if row.split in allowed
        for condition in wanted
    }
    if selected_keys != expected_keys:
        missing = sorted(expected_keys - selected_keys)[:10]
        extra = sorted(selected_keys - expected_keys)[:10]
        raise ValueError(f"occlusion manifest keyset is incomplete or extra; missing={missing}, extra={extra}")
    selected.sort(key=lambda row: (row.split, row.sequence, int(row.sync_frame), row.condition))
    if not selected:
        raise ValueError("no train/validation occlusion rows were selected")
    counts = {
        split: sum(row.split == split for row in selected) for split in TRAINABLE_SPLITS
    }
    audit: dict[str, object] = {
        "status": "PASS_VERIFIED_ROOT_RELOCATION",
        "manifest_path": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "artifact_root": str(artifact),
        "selected_row_count": len(selected),
        "expected_selected_key_count": len(expected_keys),
        "exact_selected_keyset": True,
        "selected_split_counts": counts,
        "selected_conditions": sorted(wanted),
        "excluded_split_row_count": excluded_split_rows,
        "excluded_condition_row_count": excluded_condition_rows,
        "test_payload_paths_resolved": 0,
        "relocation_policy": "IDENTITY_AND_CANONICAL_RELATIVE_LAYOUT_NOT_STRING_REPLACEMENT",
    }
    return selected, audit


@dataclass(frozen=True)
class EvidenceCacheRow:
    sample_id: str
    sequence: str
    sync_frame: str
    split: str
    condition: str
    frame_cache_path: str
    frame_cache_sha256: str
    degraded_rgb_path: str
    degraded_rgb_sha256: str
    clean_rgb_path: str
    clean_rgb_sha256: str
    camera_validity_path: str
    camera_validity_sha256: str
    camera_availability: float
    clean_camera_availability: float
    lidar_availability: float
    proposal_count: int
    source_record_sha256: str = ""
    source_degraded_rgb_sha256: str = ""
    source_mask_sha256: str = ""


class EvidenceCacheIndex:
    def __init__(self, root: Path, manifest: dict[str, object], rows: Sequence[EvidenceCacheRow]) -> None:
        self.root = root
        self.manifest = manifest
        self.rows = tuple(rows)

    @classmethod
    def load(
        cls,
        root: str | Path,
        *,
        expected_calibration_sha256: str | None = None,
        expected_base_checkpoint_sha256: str | None = None,
        expected_split_manifest_sha256: str | None = None,
        verify_files: bool = True,
        allow_development_subset: bool = False,
    ) -> "EvidenceCacheIndex":
        cache_root = Path(root).resolve(strict=True)
        manifest_path = cache_root / "cache_manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(payload.get("schema_version", -1)) != 2:
            raise ValueError("unsupported or missing Evidence U-Net cache schema")
        if not isinstance(payload.get("raster_config"), dict) or not isinstance(payload.get("object_token_dim"), int):
            raise ValueError("cache manifest is missing mandatory tensor schema fields")
        if payload.get("evidence_target_scope") != "ALL_PHYSICAL_PROPOSAL_RAW_SUPPORT":
            raise ValueError("cache manifest has an unexpected evidence target scope")
        status = payload.get("status")
        allowed_statuses = {"COMPLETE_TRAIN_VAL_ONLY"}
        if allow_development_subset:
            allowed_statuses.add("DEVELOPMENT_SMOKE_TRAIN_VAL_SUBSET")
        if status not in allowed_statuses:
            raise ValueError("cache is not an allowed complete or explicit development artifact")
        if status == "COMPLETE_TRAIN_VAL_ONLY" and payload.get("development_frame_limit_per_selected_split") is not None:
            raise ValueError("a frame-limited cache cannot claim COMPLETE_TRAIN_VAL_ONLY")
        expected_fields = {
            "calibration_file_sha256": expected_calibration_sha256,
            "base_checkpoint_sha256": expected_base_checkpoint_sha256,
            "split_manifest_logical_sha256": expected_split_manifest_sha256,
        }
        for field, expected in expected_fields.items():
            if expected is not None and payload.get(field) != expected:
                raise ValueError(f"cache identity mismatch: {field}")
        index_path = (cache_root / str(payload["index_jsonl"])).resolve(strict=True)
        if cache_root not in index_path.parents:
            raise ValueError("cache index path escaped cache root")
        if sha256_file(index_path) != payload.get("index_jsonl_sha256"):
            raise ValueError("cache index SHA-256 mismatch")
        receipts_name = payload.get("frame_receipts_jsonl")
        if receipts_name is None:
            raise ValueError("cache manifest has no frame receipts")
        receipts_path = (cache_root / str(receipts_name)).resolve(strict=True)
        if cache_root not in receipts_path.parents:
            raise ValueError("frame receipt path escaped cache root")
        if sha256_file(receipts_path) != payload.get("frame_receipts_jsonl_sha256"):
            raise ValueError("frame receipts SHA-256 mismatch")
        receipt_keys: set[tuple[str, str]] = set()
        for receipt_line in receipts_path.read_text(encoding="utf-8").splitlines():
            if not receipt_line.strip():
                continue
            receipt = json.loads(receipt_line)
            receipt_key = (str(receipt["sequence"]), str(receipt["sync_frame"]))
            if receipt_key in receipt_keys or str(receipt.get("split")) not in TRAINABLE_SPLITS:
                raise ValueError(f"invalid or duplicate frame receipt: {receipt_key}")
            if not _is_sha256(str(receipt.get("source_record_sha256", ""))):
                raise ValueError(f"invalid source-record SHA in frame receipt: {receipt_key}")
            receipt_keys.add(receipt_key)

        rows: list[EvidenceCacheRow] = []
        keys: set[str] = set()
        files: dict[Path, str] = {}
        for line in index_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = EvidenceCacheRow(**json.loads(line))
            if row.split not in TRAINABLE_SPLITS:
                raise ValueError(f"sealed test row found in cache index: {row.sample_id}")
            if row.sample_id in keys:
                raise ValueError(f"duplicate cache sample_id: {row.sample_id}")
            if row.sample_id != f"{row.sequence}/{row.sync_frame}/{row.condition}":
                raise ValueError(f"cache sample_id does not match row identity: {row.sample_id}")
            if row.condition not in set(str(value) for value in payload.get("conditions", [])):
                raise ValueError(f"unexpected cache condition: {row.sample_id}")
            for digest_name, digest in (
                ("source_record", row.source_record_sha256),
                ("source_degraded_rgb", row.source_degraded_rgb_sha256),
                ("source_mask", row.source_mask_sha256),
            ):
                if not _is_sha256(digest):
                    raise ValueError(f"invalid {digest_name} SHA-256: {row.sample_id}")
            if row.proposal_count < 0:
                raise ValueError(f"negative proposal count: {row.sample_id}")
            scores = (row.camera_availability, row.clean_camera_availability, row.lidar_availability)
            if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in scores):
                raise ValueError(f"invalid availability score: {row.sample_id}")
            keys.add(row.sample_id)
            for path_text, digest in (
                (row.frame_cache_path, row.frame_cache_sha256),
                (row.degraded_rgb_path, row.degraded_rgb_sha256),
                (row.clean_rgb_path, row.clean_rgb_sha256),
                (row.camera_validity_path, row.camera_validity_sha256),
            ):
                path = (cache_root / path_text).resolve(strict=True)
                if cache_root not in path.parents:
                    raise ValueError(f"cache file escaped root: {path}")
                previous = files.setdefault(path, digest)
                if previous != digest:
                    raise ValueError(f"conflicting cache file digest: {path}")
            rows.append(row)
        if len(rows) != int(payload.get("sample_count", -1)):
            raise ValueError("cache row count differs from manifest")
        row_frame_keys = {(row.sequence, row.sync_frame) for row in rows}
        if receipt_keys != row_frame_keys or len(receipt_keys) != int(payload.get("unique_frame_count", -1)):
            raise ValueError("cache frame receipts differ from index/manifest")
        if verify_files:
            for path, digest in files.items():
                if sha256_file(path) != digest:
                    raise ValueError(f"cache file SHA-256 mismatch: {path}")
        raster_config = payload["raster_config"]
        token_dim = int(payload["object_token_dim"])
        width, height = map(int, raster_config["output_size_wh"])
        frame_counts: dict[str, int] = {}
        for row in rows:
            previous = frame_counts.setdefault(row.frame_cache_path, row.proposal_count)
            if previous != row.proposal_count:
                raise ValueError(f"conflicting proposal count for {row.frame_cache_path}")
        for relative, proposal_count in frame_counts.items():
            frame_path = (cache_root / relative).resolve(strict=True)
            with np.load(frame_path, allow_pickle=False) as frame:
                lidar = frame["projected_lidar"]
                target = frame["evidence_target"]
                tokens = frame["object_tokens"]
                proposal_ids = frame["proposal_ids"]
                if lidar.shape != (5, height, width) or lidar.dtype != np.float16:
                    raise ValueError(f"invalid projected_lidar array: {relative}")
                if target.shape != (height, width) or target.dtype != np.uint8:
                    raise ValueError(f"invalid evidence_target array: {relative}")
                if np.any((target != 0) & (target != 1)):
                    raise ValueError(f"evidence_target is not binary: {relative}")
                if tokens.shape != (proposal_count, token_dim) or tokens.dtype != np.float16:
                    raise ValueError(f"invalid object_tokens array: {relative}")
                if proposal_ids.shape != (proposal_count,) or proposal_ids.dtype.kind != "U":
                    raise ValueError(f"invalid proposal_ids array: {relative}")
                if len(set(proposal_ids.tolist())) != proposal_count:
                    raise ValueError(f"duplicate proposal_ids array: {relative}")
                if not np.isfinite(lidar).all() or not np.isfinite(tokens).all():
                    raise ValueError(f"NaN/Inf in frame cache: {relative}")
        return cls(cache_root, payload, rows)


class EvidenceUNetDataset(Dataset[dict[str, object]]):
    """Load cached tensors while optionally substituting deterministic clean RGB."""

    def __init__(
        self,
        index: EvidenceCacheIndex,
        split: str,
        *,
        clean_reference_probability: float = 0.0,
        seed: int = 0,
    ) -> None:
        if split not in TRAINABLE_SPLITS:
            raise ValueError("Evidence U-Net dataset supports train/val only")
        if not 0.0 <= clean_reference_probability <= 1.0:
            raise ValueError("clean_reference_probability must be in [0,1]")
        self.index = index
        self.rows = tuple(row for row in index.rows if row.split == split)
        if not self.rows:
            raise ValueError(f"cache has no {split} rows")
        self.split = split
        self.clean_reference_probability = float(clean_reference_probability)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def _use_clean(self, row: EvidenceCacheRow) -> bool:
        if self.split != "train" or self.clean_reference_probability <= 0.0:
            return False
        token = f"{self.seed}:{self.epoch}:{row.sample_id}".encode("utf-8")
        import hashlib
        value = int.from_bytes(hashlib.sha256(token).digest()[:8], "big") / float(2**64)
        return value < self.clean_reference_probability

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        frame_path = self.index.root / row.frame_cache_path
        with np.load(frame_path, allow_pickle=False) as frame:
            lidar = frame["projected_lidar"].astype(np.float32)
            target = frame["evidence_target"].astype(np.float32)
            tokens = frame["object_tokens"].astype(np.float32)
        use_clean = self._use_clean(row)
        rgb_rel = row.clean_rgb_path if use_clean else row.degraded_rgb_path
        rgb_bgr = cv2.imread(str(self.index.root / rgb_rel), cv2.IMREAD_COLOR)
        if rgb_bgr is None:
            raise ValueError(f"failed to decode cached RGB: {rgb_rel}")
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if use_clean:
            validity = np.ones(target.shape, dtype=np.float32)
            camera_availability = row.clean_camera_availability
            condition = "clean_reference"
        else:
            validity_u8 = cv2.imread(
                str(self.index.root / row.camera_validity_path), cv2.IMREAD_GRAYSCALE
            )
            if validity_u8 is None:
                raise ValueError(f"failed to decode camera validity: {row.camera_validity_path}")
            validity = validity_u8.astype(np.float32) / 255.0
            camera_availability = row.camera_availability
            condition = row.condition
        arrays = (rgb, lidar, target, tokens, validity)
        if any(not np.isfinite(value).all() for value in arrays):
            raise ValueError(f"NaN/Inf in cached sample: {row.sample_id}")
        return {
            "degraded_rgb": torch.from_numpy(rgb.transpose(2, 0, 1).copy()),
            "projected_lidar": torch.from_numpy(lidar.copy()),
            "evidence_target": torch.from_numpy(target[None].copy()),
            "camera_validity_target": torch.from_numpy(validity[None].copy()),
            "object_tokens": torch.from_numpy(tokens.copy()),
            "camera_availability": torch.tensor(camera_availability, dtype=torch.float32),
            "lidar_availability": torch.tensor(row.lidar_availability, dtype=torch.float32),
            "sample_id": row.sample_id,
            "condition": condition,
        }


def collate_evidence_samples(samples: Sequence[dict[str, object]]) -> dict[str, object]:
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    token_dim = int(samples[0]["object_tokens"].shape[1])  # type: ignore[union-attr]
    maximum = max(1, max(int(item["object_tokens"].shape[0]) for item in samples))  # type: ignore[union-attr]
    tokens = torch.zeros((len(samples), maximum, token_dim), dtype=torch.float32)
    mask = torch.zeros((len(samples), maximum), dtype=torch.bool)
    for index, item in enumerate(samples):
        value = item["object_tokens"]
        count = int(value.shape[0])  # type: ignore[union-attr]
        if count:
            tokens[index, :count] = value  # type: ignore[index]
            mask[index, :count] = True
    tensor_fields = (
        "degraded_rgb", "projected_lidar", "evidence_target",
        "camera_validity_target", "camera_availability", "lidar_availability",
    )
    result: dict[str, object] = {
        key: torch.stack([item[key] for item in samples]) for key in tensor_fields
    }
    result.update({
        "object_tokens": tokens,
        "object_mask": mask,
        "sample_id": [str(item["sample_id"]) for item in samples],
        "condition": [str(item["condition"]) for item in samples],
    })
    return result
