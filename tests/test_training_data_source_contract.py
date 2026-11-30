from pathlib import Path

import json
import numpy as np

from final_warning.training_data import ObjectCacheDataset


def test_training_dataset_requires_degradation_variants_and_split_check() -> None:
    source = Path("src/final_warning/training_data.py").read_text(encoding="utf-8")
    assert "train cache lacks raw-derived degradation variants" in source
    assert "cache split mismatch" in source
    assert "train/validation sequence leakage" in source


def test_training_dataset_reads_raw_derived_variants(tmp_path: Path) -> None:
    cache = tmp_path / "sample.npz"
    np.savez_compressed(
        cache,
        lidar_pillars=np.zeros((6, 32, 32), np.float32),
        geometry=np.zeros(10, np.float32),
        camera_embedding=np.zeros(768, np.float32),
        camera_health=np.ones(8, np.float32),
        lidar_health=np.ones(8, np.float32),
        class_index=np.asarray(1, np.int64),
        availability_target=np.ones(2, np.float32),
        geometry_target=np.zeros(6, np.float32),
        sample_weight=np.asarray(0.5, np.float32),
        camera_embedding_variants=np.zeros((6, 768), np.float32),
        camera_health_variants=np.ones((6, 8), np.float32),
        camera_availability_targets=np.ones(6, np.float32),
        lidar_pillar_variants=np.zeros((6, 6, 32, 32), np.float32),
        lidar_health_variants=np.ones((6, 8), np.float32),
        lidar_availability_targets=np.ones(6, np.float32),
    )
    index = tmp_path / "index.jsonl"
    index.write_text(json.dumps({"object_id": "o1", "cache_path": str(cache), "split": "train", "sequence": "s1", "sync_frame": "0"}) + "\n")
    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps({"object_id": "o1", "alarm_target": 1}) + "\n")
    dataset = ObjectCacheDataset(index, labels, expected_split="train", training=True, seed=3)
    item = dataset[0]
    assert item["lidar_pillars"].shape == (6, 32, 32)
    assert item["camera_embedding"].shape == (768,)
    assert int(item["class_index"]) == 1
    if float(item["lidar_present"]) == 0.0:
        assert float(item["alarm_target"]) == 1.0
