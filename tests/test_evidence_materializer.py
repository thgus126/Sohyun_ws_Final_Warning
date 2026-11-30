import gzip
from pathlib import Path

import pytest

from final_warning.communication.evidence_materializer import (
    TimedFrame,
    deterministic_gzip_json,
    materialize_e3_prefix_bundle,
    measured_fps,
    select_window,
    validate_e3_prefix_bundle,
)


def test_deterministic_gzip_json_round_trip() -> None:
    value = {"z": 2, "a": [1, "한글"]}
    first = deterministic_gzip_json(value)
    second = deterministic_gzip_json(value)
    assert first == second
    assert gzip.decompress(first).decode("utf-8") == '{"a":[1,"한글"],"z":2}\n'


def test_timestamp_window_and_measured_fps() -> None:
    frames = [
        TimedFrame(Path(f"{index}.png"), 1_000_000_000 + index * 100_000_000, f"{index:06d}")
        for index in range(30)
    ]
    selected = select_window(frames, anchor_frame_id="000005", duration_s=2.0)
    assert selected[0].frame_id == "000005"
    assert selected[-1].frame_id == "000025"
    assert len(selected) == 21
    assert measured_fps(selected) == pytest.approx(10.0)


def test_e3_is_exact_e2_prefix_plus_continuation(tmp_path: Path) -> None:
    e2 = tmp_path / "e2.jpg"
    continuation = tmp_path / "continuation.mp4"
    bundle = tmp_path / "e3.bundle"
    e2.write_bytes(b"\xff\xd8E2-JPEG\xff\xd9")
    continuation.write_bytes(b"MP4-CONTINUATION")
    receipt = materialize_e3_prefix_bundle(e2, continuation, bundle)
    assert bundle.read_bytes() == e2.read_bytes() + continuation.read_bytes()
    assert receipt["e2_prefix_bytes"] == e2.stat().st_size
    assert receipt["continuation_bytes"] == continuation.stat().st_size
    assert receipt["total_bytes"] - receipt["e2_prefix_bytes"] == continuation.stat().st_size
    validate_e3_prefix_bundle(bundle, e2, continuation, receipt)


def test_e3_rejects_mutated_prefix(tmp_path: Path) -> None:
    e2 = tmp_path / "e2.jpg"
    continuation = tmp_path / "continuation.mp4"
    bundle = tmp_path / "e3.bundle"
    e2.write_bytes(b"JPEG")
    continuation.write_bytes(b"MP4")
    bundle.write_bytes(b"XJPEGMP4")
    with pytest.raises(ValueError, match="exact E2"):
        validate_e3_prefix_bundle(bundle, e2, continuation)
