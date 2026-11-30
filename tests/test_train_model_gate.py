import importlib.util
import json
from pathlib import Path

import pytest

from final_warning.io_utils import sha256_file


def _module():
    path = Path(__file__).parents[1] / "tools" / "train_model.py"
    spec = importlib.util.spec_from_file_location("train_model_tool", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_load_gpu_gate_verifies_bound_detail(tmp_path: Path) -> None:
    detail = {
        "status": "PASS_GPU3_PROVENANCE_IDLE_GATE",
        "selected_gpu": {"uuid": "GPU-test"},
    }
    detail_path = tmp_path / "gpu_gate.json"
    detail_path.write_text(json.dumps(detail), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "artifact_type": "gpu_gate_manifest",
        "status": detail["status"],
        "gpu_gate_sha256": sha256_file(detail_path),
    }), encoding="utf-8")
    loaded = _module()._load_gpu_gate(manifest_path)
    assert loaded["selected_gpu"]["uuid"] == "GPU-test"


def test_load_gpu_gate_rejects_modified_detail(tmp_path: Path) -> None:
    detail_path = tmp_path / "gpu_gate.json"
    detail_path.write_text("{}", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "artifact_type": "gpu_gate_manifest",
        "status": "PASS_GPU3_PROVENANCE_IDLE_GATE",
        "gpu_gate_sha256": "0" * 64,
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        _module()._load_gpu_gate(manifest_path)
