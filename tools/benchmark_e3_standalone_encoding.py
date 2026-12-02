#!/usr/bin/env python3
"""Measure only the standalone E3 H.264 encoding path on immutable RGB input."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import time

from final_warning.communication.evidence_materializer import (
    TimedFrame,
    encode_h264_mp4,
    measured_fps,
)
from final_warning.config import load_project_config
from final_warning.data import build_sync_roster
from final_warning.io_utils import exclusive_write_json, sha256_file


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _ffmpeg_version(binary: str) -> str:
    result = subprocess.run(
        [binary, "-version"], check=True, capture_output=True, text=True
    )
    return result.stdout.splitlines()[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project_t7_successor.yaml")
    parser.add_argument("--source-bundle", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--max-width", type=int, default=640)
    parser.add_argument("--crf", type=int, default=23)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 3:
        raise ValueError("warmup must be non-negative and repeats must be at least 3")

    source_bundle = Path(args.source_bundle).resolve(strict=True)
    source_manifest_path = source_bundle / "e3_bundle_manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    catalog = json.loads((source_bundle / "evidence_catalog.json").read_text(encoding="utf-8"))
    sequence = str(catalog["identity"]["scene_id"])
    frame_ids = [str(value) for value in source_manifest["source_frame_ids"]]
    timestamps = [int(value) for value in source_manifest["source_timestamps_ns"]]
    if len(frame_ids) != len(timestamps) or len(frame_ids) < 2:
        raise ValueError("invalid E3 source window")

    config = load_project_config(args.config)
    roster, _ = build_sync_roster(config)
    by_key = {(row.sequence, row.sync_frame): row for row in roster}
    selected = []
    for frame_id, timestamp in zip(frame_ids, timestamps):
        row = by_key.get((sequence, frame_id))
        if row is None:
            raise ValueError(f"E3 source is absent from frozen roster: {sequence}/{frame_id}")
        if row.split == "test":
            raise PermissionError("sealed test payload is forbidden for E3 benchmark")
        if int(row.sync_timestamp_ns) != timestamp:
            raise ValueError(f"synchronized sample timestamp mismatch: {sequence}/{frame_id}")
        selected.append(TimedFrame(Path(row.camera_path), timestamp, frame_id))
    if any(frame.path.suffix.lower() != ".png" for frame in selected):
        raise ValueError("E3 benchmark requires original lossless front_l PNG sources")

    before = {
        str(frame.path): {
            "byte_size": frame.path.stat().st_size,
            "mtime_ns": frame.path.stat().st_mtime_ns,
            "sha256": sha256_file(frame.path),
        }
        for frame in selected
    }
    fps = measured_fps(selected)
    capture_duration_ms = (timestamps[-1] - timestamps[0]) / 1_000_000.0
    output = Path(args.output).resolve(strict=False)
    if output.exists():
        raise FileExistsError(f"no-clobber output exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    samples: list[float] = []
    canonical: dict[str, object] | None = None
    try:
        for index in range(args.warmup + args.repeats):
            temporary = work / f"encode_{index:02d}.mp4"
            started = time.perf_counter_ns()
            descriptor = encode_h264_mp4(
                selected,
                temporary,
                fps=fps,
                max_width=args.max_width,
                crf=args.crf,
                ffmpeg=args.ffmpeg,
            )
            elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
            if index >= args.warmup:
                samples.append(elapsed_ms)
                if canonical is None:
                    target = work / "standalone_clip.mp4"
                    shutil.copy2(temporary, target)
                    canonical = {
                        "path": "standalone_clip.mp4",
                        "byte_size": target.stat().st_size,
                        "sha256": sha256_file(target),
                        "frame_count": descriptor["frame_count"],
                        "fps": descriptor["fps"],
                        "codec": descriptor["codec"],
                        "max_width": descriptor["max_width"],
                        "crf": descriptor["crf"],
                    }
            temporary.unlink()

        after = {
            str(frame.path): {
                "byte_size": frame.path.stat().st_size,
                "mtime_ns": frame.path.stat().st_mtime_ns,
                "sha256": sha256_file(frame.path),
            }
            for frame in selected
        }
        changed = sorted(path for path in before if before[path] != after[path])
        if changed:
            raise RuntimeError(f"source front_l files changed: {changed}")
        median_ms = _percentile(samples, 0.5)
        p95_ms = _percentile(samples, 0.95)
        receipt = {
            "schema": "e3_standalone_encoding_benchmark.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_bundle": str(source_bundle),
            "source_bundle_manifest_sha256": sha256_file(source_manifest_path),
            "sequence": sequence,
            "split": by_key[(sequence, frame_ids[0])].split,
            "frame_ids": frame_ids,
            "sync_timestamps_ns": timestamps,
            "raw_camera_timestamps_ns": [
                int(by_key[(sequence, frame_id)].camera_timestamp_ns)
                for frame_id in frame_ids
            ],
            "window_time_basis": "FROZEN_SYNCHRONIZED_SAMPLE_TIMESTAMP_NS",
            "frame_count": len(selected),
            "capture_duration_ms": capture_duration_ms,
            "fps_from_recorded_timestamps": fps,
            "codec_configuration": {
                "codec": "H264_LIBX264_YUV420P",
                "preset": "medium",
                "crf": args.crf,
                "max_width": args.max_width,
                "audio": False,
            },
            "measurement": {
                "scope": "STANDALONE_E3_H264_ENCODING_AND_MP4_FINALIZATION_ONLY",
                "excludes": [
                    "CAPTURE_WAIT", "PERCEPTION", "NETWORK_DELIVERY", "E2_ENCODING",
                    "E2_PREFIX_PACKAGING", "E4_HLS_MATERIALIZATION",
                ],
                "warmup_count": args.warmup,
                "repeat_count": args.repeats,
                "samples_ms": samples,
                "median_ms": median_ms,
                "p95_ms": p95_ms,
                "selected_encode_budget": "MEASURED_P95_MS",
            },
            "readiness_contract": {
                "formula": "ready_time_ms = trigger_time_ms + capture_duration_ms + measured_encode_p95_ms",
                "capture_duration_ms": capture_duration_ms,
                "measured_encode_p95_ms": p95_ms,
                "ready_offset_ms": capture_duration_ms + p95_ms,
            },
            "canonical_artifact": canonical,
            "source_integrity": {
                "file_count": len(before),
                "changed_file_count": len(changed),
                "changed_files": changed,
                "before": before,
                "after": after,
            },
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "ffmpeg": _ffmpeg_version(args.ffmpeg),
            },
            "sealed_test_payload_access_count": 0,
            "lidar_payload_access_count": 0,
            "claim_boundary": (
                "Offline server timing for one frozen validation clip; not an operational "
                "worst-case latency guarantee."
            ),
        }
        exclusive_write_json(work / "e3_standalone_benchmark.json", receipt)
        os.rename(work, output)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    print(json.dumps({"output": str(output), "median_ms": median_ms, "p95_ms": p95_ms}, indent=2))


if __name__ == "__main__":
    main()
