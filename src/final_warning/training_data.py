"""Split-bound cached-object datasets with deterministic train-only corruption."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


CLASS_TO_INDEX = {"PERSON": 0, "CAR": 1, "UNKNOWN_OBSTACLE": 2}


def read_jsonl(path: str | Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


class ObjectCacheDataset(Dataset[dict[str, object]]):
    def __init__(
        self,
        cache_index: str | Path,
        geometry_labels: str | Path,
        *,
        expected_split: str,
        training: bool,
        seed: int,
        frame_labels: str | Path | None = None,
        human_class_labels: str | Path | None = None,
    ) -> None:
        cache_index_path = Path(cache_index).resolve(strict=True)
        self.rows = read_jsonl(cache_index_path)
        labels = {str(row["object_id"]): int(row["alarm_target"]) for row in read_jsonl(geometry_labels)}
        if not self.rows:
            raise ValueError("empty cache index")
        if any(str(row["split"]) != expected_split for row in self.rows):
            raise ValueError("cache split mismatch")
        missing = [str(row["object_id"]) for row in self.rows if str(row["object_id"]) not in labels]
        if missing:
            raise ValueError(f"geometry labels missing for {len(missing)} objects")
        if frame_labels is not None:
            frame_targets = {
                (str(row["sequence"]), str(row["sync_frame"])): int(row["alarm_target"])
                for row in read_jsonl(frame_labels)
            }
            missing_frames = [
                (str(row["sequence"]), str(row["sync_frame"])) for row in self.rows
                if (str(row["sequence"]), str(row["sync_frame"])) not in frame_targets
            ]
            if missing_frames:
                raise ValueError(f"frame geometry labels missing for {len(missing_frames)} cached objects")
            self.alarm_targets = {
                str(row["object_id"]): frame_targets[(str(row["sequence"]), str(row["sync_frame"]))]
                for row in self.rows
            }
        else:
            self.alarm_targets = labels
        self.expected_split = expected_split
        self.training = training
        self.seed = seed
        self.epoch = 0

        self.cache_paths: list[Path] = []
        self.cache_path_rebased_count = 0
        for row in self.rows:
            recorded = Path(str(row["cache_path"]))
            if recorded.is_file():
                resolved = recorded.resolve(strict=True)
            else:
                relocated = cache_index_path.parent / "objects" / recorded.name
                if not relocated.is_file():
                    raise FileNotFoundError(
                        "cache object is missing at recorded and relocation-safe paths: "
                        f"{recorded} / {relocated}"
                    )
                resolved = relocated.resolve(strict=True)
                self.cache_path_rebased_count += 1
            self.cache_paths.append(resolved)

        self.human_class_overrides: dict[str, int] = {}
        self.human_class_label_path: Path | None = None
        if human_class_labels is not None:
            if expected_split != "train":
                raise ValueError("human class overrides are train-only")
            label_path = Path(human_class_labels).resolve(strict=True)
            label_rows = read_jsonl(label_path)
            if not label_rows:
                raise ValueError("empty human class label sidecar")
            row_by_id = {str(row["object_id"]): row for row in self.rows}
            if len(row_by_id) != len(self.rows):
                raise ValueError("duplicate object ID in cache index")
            for label in label_rows:
                object_id = str(label.get("object_id", ""))
                if object_id in self.human_class_overrides:
                    raise ValueError(f"duplicate object ID in human label sidecar: {object_id}")
                if object_id not in row_by_id:
                    raise ValueError(f"human label object is absent from train cache: {object_id}")
                primary = str(label.get("primary_class", ""))
                if primary not in CLASS_TO_INDEX:
                    raise ValueError(
                        f"human label is not trainable as a single primary class: {object_id}/{primary}"
                    )
                if label.get("selection_scope") != "TRAIN_COMPOSITE_HARDCASE_LABEL_ACQUISITION":
                    raise ValueError(f"invalid human label selection scope: {object_id}")
                if label.get("source_training_cache_mutated") is not False:
                    raise ValueError(f"human label does not preserve the source cache: {object_id}")
                if label.get("association_decision") != "CONFIRMED_CURRENT_PROPOSAL":
                    raise ValueError(f"human label is not bound to the current proposal: {object_id}")
                cache_row = row_by_id[object_id]
                if (
                    str(label.get("sequence")) != str(cache_row["sequence"])
                    or str(label.get("sync_frame")) != str(cache_row["sync_frame"])
                    or str(label.get("selected_proposal_id")) != str(cache_row["proposal_id"])
                ):
                    raise ValueError(f"human label/cache binding mismatch: {object_id}")
                self.human_class_overrides[object_id] = CLASS_TO_INDEX[primary]
            self.human_class_label_path = label_path

        self.class_indices: list[int] = []
        self.human_override_changed_count = 0
        for row, cache_path in zip(self.rows, self.cache_paths, strict=True):
            with np.load(cache_path, allow_pickle=False) as data:
                cached = int(data["class_index"])
            effective = self.human_class_overrides.get(str(row["object_id"]), cached)
            self.class_indices.append(effective)
            self.human_override_changed_count += int(effective != cached)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def _choice(self, object_id: str, suffix: str, count: int) -> int:
        digest = hashlib.sha256(f"{self.seed}/{self.epoch}/{object_id}/{suffix}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "little") % count

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        object_id = str(row["object_id"])
        with np.load(self.cache_paths[index], allow_pickle=False) as data:
            clean_camera = data["camera_embedding"].astype(np.float32)
            clean_lidar = data["lidar_pillars"].astype(np.float32)
            camera = clean_camera
            lidar = clean_lidar
            clean_camera_health = data["camera_health"].astype(np.float32)
            clean_lidar_health = data["lidar_health"].astype(np.float32)
            camera_health = clean_camera_health
            lidar_health = clean_lidar_health
            camera_target = float(data["availability_target"][0])
            lidar_target = float(data["availability_target"][1])
            camera_present = 1.0
            lidar_present = 1.0
            if self.training:
                required = {
                    "camera_embedding_variants", "camera_health_variants", "camera_availability_targets",
                    "lidar_pillar_variants", "lidar_health_variants", "lidar_availability_targets",
                }
                if not required.issubset(data.files):
                    raise ValueError("train cache lacks raw-derived degradation variants")
                camera_index = self._choice(
                    object_id, "camera", data["camera_embedding_variants"].shape[0] + 1
                )
                lidar_index = self._choice(object_id, "lidar", data["lidar_pillar_variants"].shape[0])
                if camera_index == data["camera_embedding_variants"].shape[0]:
                    camera = np.zeros_like(clean_camera)
                    camera_health = np.zeros_like(camera_health)
                    camera_target = 0.0
                    camera_present = 0.0
                else:
                    camera = data["camera_embedding_variants"][camera_index].astype(np.float32)
                    camera_health = data["camera_health_variants"][camera_index].astype(np.float32)
                    camera_target = float(data["camera_availability_targets"][camera_index])
                lidar = data["lidar_pillar_variants"][lidar_index].astype(np.float32)
                lidar_health = data["lidar_health_variants"][lidar_index].astype(np.float32)
                lidar_target = float(data["lidar_availability_targets"][lidar_index])
                lidar_present = float(lidar_index != 1)
            return {
                "lidar_pillars": torch.from_numpy(lidar),
                "geometry": torch.from_numpy(data["geometry"].astype(np.float32)),
                "camera_embedding": torch.from_numpy(camera),
                "camera_health": torch.from_numpy(camera_health),
                "lidar_health": torch.from_numpy(lidar_health),
                "camera_present": torch.tensor(camera_present, dtype=torch.float32),
                "lidar_present": torch.tensor(lidar_present, dtype=torch.float32),
                "clean_lidar_pillars": torch.from_numpy(clean_lidar),
                "clean_camera_embedding": torch.from_numpy(clean_camera),
                "clean_camera_health": torch.from_numpy(clean_camera_health),
                "clean_lidar_health": torch.from_numpy(clean_lidar_health),
                "class_index": torch.tensor(
                    self.human_class_overrides.get(object_id, int(data["class_index"])),
                    dtype=torch.long,
                ),
                "alarm_target": torch.tensor(
                    1 if self.training and lidar_present == 0.0 else self.alarm_targets[object_id],
                    dtype=torch.float32,
                ),
                "availability_target": torch.tensor([camera_target, lidar_target], dtype=torch.float32),
                "geometry_target": torch.from_numpy(data["geometry_target"].astype(np.float32)),
                "sample_weight": torch.tensor(float(data["sample_weight"]), dtype=torch.float32),
                "teacher_embedding": torch.from_numpy(clean_camera),
                "object_id": object_id,
                "sequence": str(row["sequence"]),
                "sync_frame": str(row["sync_frame"]),
                "class_label_source": (
                    "HUMAN_REVIEWED_TRAIN_HARDCASE"
                    if object_id in self.human_class_overrides
                    else "CACHED_PSEUDO_LABEL"
                ),
            }

    def class_balanced_sampler(self) -> WeightedRandomSampler:
        counts = np.bincount(np.asarray(self.class_indices), minlength=3)
        weights = [1.0 / max(1, int(counts[index])) for index in self.class_indices]
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=generator)


def assert_disjoint_sequences(
    train: ObjectCacheDataset,
    validation: ObjectCacheDataset,
) -> None:
    train_sequences = {str(row["sequence"]) for row in train.rows}
    validation_sequences = {str(row["sequence"]) for row in validation.rows}
    overlap = train_sequences & validation_sequences
    if overlap:
        raise ValueError(f"train/validation sequence leakage: {sorted(overlap)}")
