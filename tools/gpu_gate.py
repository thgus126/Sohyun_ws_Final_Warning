#!/usr/bin/env python3
"""Fail-closed physical-GPU-3 provenance and idleness gate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import torch

from final_warning.config import load_project_config
from final_warning.io_utils import content_sha256, exclusive_write_json, sha256_file


def _run(query: str) -> list[str]:
    result = subprocess.run(query.split(), check=True, capture_output=True, text=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--output", default="outputs/gpu3_gate_v1")
    args = parser.parse_args()
    config = load_project_config(args.config)
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    marker = output / ".incomplete"
    marker.touch(exist_ok=False)
    rows = _run("nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits")
    gpu_rows = []
    for line in rows:
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 8:
            raise RuntimeError(f"unexpected nvidia-smi row: {line}")
        gpu_rows.append({
            "index": int(fields[0]), "uuid": fields[1], "pci_bus_id": fields[2], "name": fields[3],
            "memory_total_mib": int(fields[4]), "memory_used_mib": int(fields[5]),
            "memory_free_mib": int(fields[6]), "utilization_percent": int(fields[7]),
        })
    physical_index = int(config.raw["gpu"]["physical_index"])
    selected = next((row for row in gpu_rows if row["index"] == physical_index), None)
    if selected is None:
        raise RuntimeError(f"physical GPU {physical_index} is absent")
    expected_uuid = str(config.raw["gpu"]["expected_uuid"])
    compute_lines = _run("nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader,nounits")
    selected_processes = [line for line in compute_lines if line.split(",", 1)[0].strip() == expected_uuid]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    disk = shutil.disk_usage(config.output_root.parent)
    gates = {
        "physical_index_matches": selected["index"] == physical_index,
        "uuid_matches": selected["uuid"] == expected_uuid,
        "no_compute_processes": len(selected_processes) == 0,
        "free_memory_pass": selected["memory_free_mib"] >= int(config.raw["gpu"]["minimum_free_memory_mib"]),
        "utilization_idle": selected["utilization_percent"] == 0,
        "cuda_visible_devices_exact": visible == str(physical_index),
        "torch_single_visible_device": torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "workspace_free_pass": disk.free >= int(config.raw["gpu"]["minimum_workspace_free_gib"]) * 1024**3,
    }
    status = "PASS_GPU3_PROVENANCE_IDLE_GATE" if all(gates.values()) else "BLOCKED_GPU3_GATE"
    report = {
        "schema_version": 1,
        "artifact_type": "physical_gpu_provenance_idle_gate",
        "status": status,
        "selected_gpu": selected,
        "all_gpus": gpu_rows,
        "selected_compute_processes": selected_processes,
        "environment": {"CUDA_VISIBLE_DEVICES": visible, "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda},
        "torch_visible_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and torch.cuda.device_count() else None,
        "gates": gates,
        "workspace_free_bytes": disk.free,
    }
    report["logical_sha256"] = content_sha256(report)
    exclusive_write_json(output / "gpu_gate.json", report)
    marker.unlink()
    exclusive_write_json(output / "manifest.json", {
        "schema_version": 1, "artifact_type": "gpu_gate_manifest", "status": status,
        "gpu_gate_sha256": sha256_file(output / "gpu_gate.json"), "logical_sha256": report["logical_sha256"],
    })
    print(json.dumps(report, indent=2))
    if status != "PASS_GPU3_PROVENANCE_IDLE_GATE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
