from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from final_warning.training_data import ObjectCacheDataset


def _jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    object_id = "ai-draft:seq:000001:0000:abcd"
    cache = tmp_path / "cache" / "objects" / "sample.npz"
    cache.parent.mkdir(parents=True)
    np.savez_compressed(
        cache,
        class_index=np.asarray(0, dtype=np.int64),
        camera_embedding=np.zeros(768, dtype=np.float32),
        lidar_pillars=np.zeros((6, 4, 4), dtype=np.float32),
        camera_health=np.ones(8, dtype=np.float32),
        lidar_health=np.ones(8, dtype=np.float32),
        availability_target=np.ones(2, dtype=np.float32),
        geometry=np.zeros(10, dtype=np.float32),
        geometry_target=np.zeros(6, dtype=np.float32),
        sample_weight=np.asarray(1.0, dtype=np.float32),
    )
    index = tmp_path / "cache" / "index.jsonl"
    _jsonl(index, [{
        "cache_path": "/relocated/old/cache/objects/sample.npz",
        "object_id": object_id,
        "proposal_id": "proposal-1",
        "sequence": "seq",
        "split": "train",
        "sync_frame": "000001",
    }])
    geometry = tmp_path / "geometry.jsonl"
    _jsonl(geometry, [{"object_id": object_id, "alarm_target": 0}])
    labels = tmp_path / "labels.jsonl"
    _jsonl(labels, [{
        "object_id": object_id,
        "sequence": "seq",
        "sync_frame": "000001",
        "primary_class": "UNKNOWN_OBSTACLE",
        "selected_proposal_id": "proposal-1",
        "association_decision": "CONFIRMED_CURRENT_PROPOSAL",
        "selection_scope": "TRAIN_COMPOSITE_HARDCASE_LABEL_ACQUISITION",
        "source_training_cache_mutated": False,
    }])
    return index, geometry, labels, object_id


def test_relocated_cache_and_human_override(tmp_path: Path) -> None:
    index, geometry, labels, _ = _fixture(tmp_path)
    dataset = ObjectCacheDataset(
        index,
        geometry,
        expected_split="train",
        training=False,
        seed=1,
        human_class_labels=labels,
    )
    assert dataset.cache_path_rebased_count == 1
    assert dataset.human_override_changed_count == 1
    assert dataset.class_indices == [2]
    sample = dataset[0]
    assert int(sample["class_index"]) == 2
    assert sample["class_label_source"] == "HUMAN_REVIEWED_TRAIN_HARDCASE"


def test_human_override_rejects_unbound_association(tmp_path: Path) -> None:
    index, geometry, labels, _ = _fixture(tmp_path)
    row = json.loads(labels.read_text().strip())
    row["association_decision"] = "UNCERTAIN_NO_CHANGE"
    _jsonl(labels, [row])
    with pytest.raises(ValueError, match="not bound to the current proposal"):
        ObjectCacheDataset(
            index,
            geometry,
            expected_split="train",
            training=False,
            seed=1,
            human_class_labels=labels,
        )


def test_human_override_rejects_validation_use(tmp_path: Path) -> None:
    index, geometry, labels, _ = _fixture(tmp_path)
    row = json.loads(index.read_text().strip())
    row["split"] = "val"
    _jsonl(index, [row])
    with pytest.raises(ValueError, match="train-only"):
        ObjectCacheDataset(
            index,
            geometry,
            expected_split="val",
            training=False,
            seed=1,
            human_class_labels=labels,
        )
