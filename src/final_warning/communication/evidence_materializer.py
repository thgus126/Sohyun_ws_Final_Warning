"""Measured E0--E4 evidence materialization helpers.

E3 is represented on the wire as an exact E2 byte prefix followed by a
stand-alone MP4 continuation.  E4 is a bounded HLS replay artifact for
development; the live spare-bandwidth controller remains outside this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import gzip
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Iterable, Sequence

from final_warning.io_utils import (
    canonical_json_bytes,
    exclusive_write_bytes,
    sha256_bytes,
    sha256_file,
)


E3_BUNDLE_SCHEMA_ID = "e3_e2_prefix_bundle.v1"
E4_STREAM_SCHEMA_ID = "e4_hls_replay_stream.v1"


@dataclass(frozen=True)
class TimedFrame:
    path: Path
    timestamp_ns: int
    frame_id: str


def deterministic_gzip_json(value: Any, *, compresslevel: int = 9) -> bytes:
    """Return deterministic gzip bytes for canonical JSON."""

    logical = canonical_json_bytes(value)
    stream = BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=stream, compresslevel=compresslevel, mtime=0
    ) as compressed:
        compressed.write(logical)
    return stream.getvalue()


def select_window(
    frames: Sequence[TimedFrame],
    *,
    anchor_frame_id: str,
    duration_s: float,
) -> list[TimedFrame]:
    """Select one same-sequence observation window using recorded timestamps."""

    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    matches = [index for index, row in enumerate(frames) if row.frame_id == anchor_frame_id]
    if len(matches) != 1:
        raise ValueError(f"anchor must occur exactly once: {anchor_frame_id}")
    anchor_index = matches[0]
    anchor_ns = frames[anchor_index].timestamp_ns
    end_ns = anchor_ns + int(round(duration_s * 1_000_000_000.0))
    selected = [
        row for row in frames[anchor_index:]
        if anchor_ns <= row.timestamp_ns <= end_ns
    ]
    if not selected or selected[0].frame_id != anchor_frame_id:
        raise RuntimeError("window selection lost its anchor")
    if any(b.timestamp_ns <= a.timestamp_ns for a, b in zip(selected, selected[1:])):
        raise ValueError("frame timestamps must be strictly increasing")
    return selected


def measured_fps(frames: Sequence[TimedFrame]) -> float:
    if len(frames) < 2:
        raise ValueError("at least two frames are required")
    deltas = sorted(
        (b.timestamp_ns - a.timestamp_ns) / 1_000_000_000.0
        for a, b in zip(frames, frames[1:])
    )
    if deltas[0] <= 0.0:
        raise ValueError("timestamps must be strictly increasing")
    middle = len(deltas) // 2
    median = deltas[middle] if len(deltas) % 2 else (deltas[middle - 1] + deltas[middle]) / 2.0
    return 1.0 / median


def _stage_sequence(frames: Sequence[TimedFrame], staging: Path, *, fps: float) -> str:
    """Create a tiny concat manifest; never copy/link/write source images."""

    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir(parents=True)
    duration = 1.0 / fps
    lines = ["ffconcat version 1.0"]
    for row in frames:
        source = row.path.resolve(strict=True)
        if source.suffix.lower() != ".png":
            raise ValueError(f"expected source PNG: {source}")
        if "'" in str(source) or "\n" in str(source):
            raise ValueError(f"unsupported source path for ffconcat: {source}")
        lines.append(f"file '{source}'")
        lines.append(f"duration {duration:.12f}")
    manifest = staging / "frames.ffconcat"
    exclusive_write_bytes(manifest, ("\n".join(lines) + "\n").encode("utf-8"))
    return str(manifest)


def encode_h264_mp4(
    frames: Sequence[TimedFrame],
    output: str | Path,
    *,
    fps: float,
    max_width: int = 640,
    crf: int = 23,
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """Encode a browser-readable review/replay MP4 from immutable PNG sources."""

    if len(frames) < 2:
        raise ValueError("MP4 encoding requires at least two frames")
    if not 1.0 <= fps <= 120.0:
        raise ValueError(f"implausible fps: {fps}")
    target = Path(output)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.name}.frames"
    manifest = _stage_sequence(frames, staging, fps=fps)
    gop = max(1, int(round(fps)))
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        "-f", "concat", "-safe", "0", "-i", manifest,
        "-vf", f"scale='min({max_width},iw)':-2", "-r", f"{fps:.9f}",
        "-vsync", "cfr",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-g", str(gop), "-keyint_min", str(gop),
        "-sc_threshold", "0", "-movflags", "+faststart", str(target),
    ]
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg MP4 failed ({result.returncode}): {result.stderr.strip()}")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if not target.is_file() or target.stat().st_size <= 0:
        raise RuntimeError(f"ffmpeg did not create a non-empty MP4: {target}")
    return {
        "path": str(target),
        "byte_size": target.stat().st_size,
        "sha256": sha256_file(target),
        "frame_count": len(frames),
        "fps": fps,
        "codec": "H264_LIBX264_YUV420P",
        "max_width": max_width,
        "crf": crf,
    }


def materialize_e3_prefix_bundle(
    e2_jpeg: str | Path,
    continuation_mp4: str | Path,
    output: str | Path,
) -> dict[str, Any]:
    """Create E3 as exact E2 bytes followed by the temporal continuation."""

    e2_path = Path(e2_jpeg).resolve(strict=True)
    continuation_path = Path(continuation_mp4).resolve(strict=True)
    e2 = e2_path.read_bytes()
    continuation = continuation_path.read_bytes()
    if not e2 or not continuation:
        raise ValueError("E2 and E3 continuation must both be non-empty")
    target = Path(output)
    exclusive_write_bytes(target, e2 + continuation)
    receipt = {
        "schema": E3_BUNDLE_SCHEMA_ID,
        "wire_format": "E2_JPEG_EXACT_PREFIX_THEN_MP4_CONTINUATION",
        "e2_prefix_bytes": len(e2),
        "e2_prefix_sha256": sha256_bytes(e2),
        "continuation_bytes": len(continuation),
        "continuation_sha256": sha256_bytes(continuation),
        "total_bytes": len(e2) + len(continuation),
        "bundle_sha256": sha256_file(target),
        "bundle_path": str(target),
    }
    validate_e3_prefix_bundle(target, e2_path, continuation_path, receipt)
    return receipt


def validate_e3_prefix_bundle(
    bundle: str | Path,
    e2_jpeg: str | Path,
    continuation_mp4: str | Path,
    receipt: dict[str, Any] | None = None,
) -> None:
    e2 = Path(e2_jpeg).read_bytes()
    continuation = Path(continuation_mp4).read_bytes()
    payload = Path(bundle).read_bytes()
    if payload[:len(e2)] != e2:
        raise ValueError("E3 does not begin with the exact E2 bytes")
    if payload[len(e2):] != continuation:
        raise ValueError("E3 continuation differs from its MP4 artifact")
    if receipt is not None:
        if receipt.get("schema") != E3_BUNDLE_SCHEMA_ID:
            raise ValueError("invalid E3 receipt schema")
        if int(receipt["e2_prefix_bytes"]) != len(e2):
            raise ValueError("E3 prefix length mismatch")
        if int(receipt["continuation_bytes"]) != len(continuation):
            raise ValueError("E3 continuation length mismatch")
        if int(receipt["total_bytes"]) != len(payload):
            raise ValueError("E3 total length mismatch")


def materialize_hls_vod(
    source_mp4: str | Path,
    output_dir: str | Path,
    *,
    segment_duration_s: float = 1.0,
    ffmpeg: str = "ffmpeg",
) -> dict[str, Any]:
    """Segment one bounded development replay into an HLS VOD stream."""

    source = Path(source_mp4).resolve(strict=True)
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    playlist = root / "stream.m3u8"
    segment_pattern = root / "segment_%03d.ts"
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        "-i", str(source), "-map", "0:v:0", "-c", "copy",
        "-hls_time", f"{segment_duration_s:.6f}",
        "-hls_playlist_type", "vod", "-hls_flags", "independent_segments",
        "-hls_segment_filename", str(segment_pattern), str(playlist),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg HLS failed ({result.returncode}): {result.stderr.strip()}")
    if not playlist.is_file():
        raise RuntimeError("HLS playlist was not created")
    text = playlist.read_text(encoding="utf-8")
    names = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    durations = [float(value) for value in re.findall(r"#EXTINF:([0-9.]+)", text)]
    if not names or len(names) != len(durations):
        raise ValueError("HLS playlist segment/duration mismatch")
    segments = []
    for name, duration in zip(names, durations):
        path = (root / name).resolve(strict=True)
        if root.resolve() not in path.parents:
            raise ValueError("HLS segment escapes its stream directory")
        segments.append({
            "path": str(path),
            "relative_path": name,
            "duration_s": duration,
            "byte_size": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    total = playlist.stat().st_size + sum(item["byte_size"] for item in segments)
    return {
        "schema": E4_STREAM_SCHEMA_ID,
        "stream_kind": "BOUNDED_DATASET_REPLAY_NOT_LIVE_NETWORK",
        "playlist": {
            "path": str(playlist.resolve()),
            "relative_path": playlist.name,
            "byte_size": playlist.stat().st_size,
            "sha256": sha256_file(playlist),
        },
        "segments": segments,
        "segment_target_duration_s": segment_duration_s,
        "total_duration_s": sum(durations),
        "total_stream_bytes": total,
        "stall_evaluation": {
            "status": "PENDING_PLAYER_OR_NS3_REPLAY",
            "startup_delay_ms": None,
            "stall_count": None,
            "stall_duration_ms": None,
        },
        "selection_scope": "OUTSIDE_MASKED_PPO",
    }


def artifact_descriptor(path: str | Path) -> dict[str, Any]:
    target = Path(path).resolve(strict=True)
    return {
        "path": str(target),
        "byte_size": target.stat().st_size,
        "sha256": sha256_file(target),
    }


def source_fingerprints(paths: Iterable[str | Path]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for value in sorted({str(Path(item).resolve(strict=True)) for item in paths}):
        path = Path(value)
        stat = path.stat()
        result[value] = {
            "byte_size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": sha256_file(path),
        }
    return result
