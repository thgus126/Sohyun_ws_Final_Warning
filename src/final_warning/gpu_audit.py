"""Fail-closed physical/logical CUDA binding audit."""

from __future__ import annotations

import csv
import io
import os
import subprocess
from typing import Mapping, Sequence


def validate_gpu_binding(
    *,
    physical_index: int,
    expected_uuid: str,
    visible_devices: str | None,
    nvidia_rows: Sequence[Mapping[str, str]],
    torch_device_name: str,
    torch_device_count: int,
) -> dict[str, object]:
    if visible_devices != str(int(physical_index)):
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES must be exactly {physical_index}, got {visible_devices!r}"
        )
    matches = [row for row in nvidia_rows if int(str(row["index"]).strip()) == int(physical_index)]
    if len(matches) != 1:
        raise RuntimeError(f"physical GPU {physical_index} was not uniquely reported by nvidia-smi")
    physical = matches[0]
    uuid = str(physical["uuid"]).strip()
    if uuid != expected_uuid:
        raise RuntimeError(f"GPU UUID mismatch for physical index {physical_index}: {uuid}")
    if int(torch_device_count) != 1:
        raise RuntimeError(
            f"the isolated process must expose exactly one logical CUDA device, got {torch_device_count}"
        )
    if not torch_device_name:
        raise RuntimeError("PyTorch returned an empty logical CUDA device name")
    return {
        "status": "PASS_EXACT_PHYSICAL_GPU_BINDING",
        "physical_index": int(physical_index),
        "physical_uuid": uuid,
        "physical_name": str(physical.get("name", "")).strip(),
        "logical_device": "cuda:0",
        "logical_device_name": str(torch_device_name),
        "cuda_visible_devices": visible_devices,
        "torch_visible_device_count": int(torch_device_count),
        "mapping": f"physical_gpu_{physical_index}->logical_cuda_0",
    }


def _query_nvidia_rows() -> list[dict[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    reader = csv.reader(io.StringIO(completed.stdout))
    rows: list[dict[str, str]] = []
    for values in reader:
        if not values:
            continue
        if len(values) != 5:
            raise RuntimeError(f"unexpected nvidia-smi row: {values}")
        rows.append({
            "index": values[0].strip(),
            "uuid": values[1].strip(),
            "name": values[2].strip(),
            "memory_total_mib": values[3].strip(),
            "memory_free_mib": values[4].strip(),
        })
    return rows


def audit_current_gpu(*, physical_index: int, expected_uuid: str) -> dict[str, object]:
    # Import only after the caller has fixed CUDA_VISIBLE_DEVICES.
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    receipt = validate_gpu_binding(
        physical_index=physical_index,
        expected_uuid=expected_uuid,
        visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        nvidia_rows=_query_nvidia_rows(),
        torch_device_name=torch.cuda.get_device_name(0),
        torch_device_count=torch.cuda.device_count(),
    )
    row = next(item for item in _query_nvidia_rows() if int(item["index"]) == physical_index)
    receipt["physical_memory_total_mib"] = int(row["memory_total_mib"])
    receipt["physical_memory_free_mib_at_start"] = int(row["memory_free_mib"])
    return receipt
