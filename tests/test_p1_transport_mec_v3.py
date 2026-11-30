import csv
import gzip
import json
from pathlib import Path

from final_warning.communication.contract import load_jsonl
from final_warning.communication.measured_offload import (
    measured_completion_estimate,
    sensitivity_rows,
    summarize_sensitivity,
)
from final_warning.communication.p1_transport import (
    build_p1_transport_conditions,
    deterministic_gzip,
    reassemble_p1_core_detail,
)
from final_warning.communication.secondary_verification import verify_secondary_descriptor
from final_warning.communication.telemetry import UPLINK_TELEMETRY_COLUMNS, load_uplink_telemetry_csv
from final_warning.io_utils import canonical_json_bytes, sha256_bytes


ROOT = Path(__file__).parents[1]


def _event(tmp_path: Path) -> dict:
    value = {
        "schema": "application_payload.p1.v1",
        "event_id": "scene:000001",
        "frame_id": "000001",
        "source_sync_timestamp_ns": 123,
        "sensor_availability": {"camera_available": False, "lidar_available": True},
        "objects": [{
            "object_id": "obj-1",
            "class": "UNKNOWN_OBSTACLE",
            "classification_path": "LIDAR_ONLY",
            "position_os2_m": [10.0, 0.2, -1.0],
            "extent_m": [0.4, 0.3, 0.2],
            "range_m": 10.01,
            "raw_lidar_support_point_count": 22,
            "zone": {"core_risk_zone_relation": "INTERSECTS"},
        }],
        "state_version": 1,
    }
    raw = canonical_json_bytes(value)
    path = tmp_path / "p1.json"
    path.write_bytes(raw)
    return {
        "schema": "edge_comm.v1",
        "message_type": "PERCEPTION_PAYLOAD",
        "message_id": "source-p1",
        "correlation_id": "scene:000001",
        "identity": {"run_id": "trace", "scene_id": "scene", "frame_id": "000001"},
        "time": {"t_obs_ms": 0.0, "t_ready_ms": 0.0, "time_basis": "TEST"},
        "payload_type": "P1_OBJECT_METADATA",
        "deadline_ms": 300.0,
        "ttl_ms": 1000.0,
        "payload": {
            "payload_id": "scene:000001:P1_OBJECT_METADATA",
            "payload_type": "P1_OBJECT_METADATA",
            "payload_size_bytes": len(raw),
            "deadline_ms": 300.0,
            "ttl_ms": 1000.0,
            "state_version": 1,
            "mandatory_candidate": False,
            "evidence_paths": [{"path": str(path), "byte_size": len(raw), "sha256": sha256_bytes(raw)}],
        },
    }


def test_gzip_is_deterministic_and_lossless() -> None:
    payload = b'{"hello":"rail"}\n' * 50
    left = deterministic_gzip(payload)
    right = deterministic_gzip(payload)
    assert left == right
    assert gzip.decompress(left) == payload


def test_three_conditions_and_core_detail_reconstruct(tmp_path: Path) -> None:
    event = _event(tmp_path)
    output = tmp_path / "transport"
    summary = build_p1_transport_conditions(
        events=[event], output_dir=output, run_id="test", fragment_pacing_ms=1.0,
    )
    assert set(summary["conditions"]) == {"RAW", "GZIP_FULL", "GZIP_CORE_DETAIL"}
    assert summary["conditions"]["GZIP_CORE_DETAIL"]["component_counts"] == {"CORE": 1, "DETAIL": 1}
    decisions = load_jsonl(output / "gzip_core_detail/policy_decisions.jsonl")
    core = next(row for row in decisions if row["source_payload"]["transport"]["component"] == "CORE")
    detail = next(row for row in decisions if row["source_payload"]["transport"]["component"] == "DETAIL")
    core_value = json.loads(gzip.decompress(Path(core["source_payload"]["evidence_paths"][0]["path"]).read_bytes()))
    detail_value = json.loads(gzip.decompress(Path(detail["source_payload"]["evidence_paths"][0]["path"]).read_bytes()))
    source = json.loads(Path(event["payload"]["evidence_paths"][0]["path"]).read_text())
    assert reassemble_p1_core_detail(core_value, detail_value) == source
    verification = verify_secondary_descriptor(core["source_payload"]["evidence_paths"][0])
    assert verification["status"] == "VERIFIED"
    assert verification["object_count"] == 1
    assert verification["core_zone_intersection_count"] == 1


def test_measured_boundary_and_sensitivity(tmp_path: Path) -> None:
    output = tmp_path / "transport"
    build_p1_transport_conditions(
        events=[_event(tmp_path)], output_dir=output, run_id="test", fragment_pacing_ms=1.0,
    )
    decisions = load_jsonl(output / "gzip_core_detail/policy_decisions.jsonl")
    core = next(row for row in decisions if row["source_payload"]["transport"]["component"] == "CORE")
    digest = core["source_payload"]["evidence_paths"][0]["sha256"]
    profile = {"logical_sha256": "profile", "payload_profiles": {
        digest: {"local": {"p95_ms": 50.0}, "mec": {"p95_ms": 5.0}},
    }}
    slow = measured_completion_estimate(
        input_bytes=10000, local_processing_ms=50, mec_processing_ms=5,
        goodput_mbps=0.1, queue_delay_ms=0, response_size_bytes=512,
        task_deadline_ms=2000, handover_active=False,
    )
    fast = measured_completion_estimate(
        input_bytes=10000, local_processing_ms=50, mec_processing_ms=5,
        goodput_mbps=100, queue_delay_ms=0, response_size_bytes=512,
        task_deadline_ms=2000, handover_active=False,
    )
    assert slow["execution_target"] == "LOCAL"
    assert fast["execution_target"] == "MEC"
    rows = sensitivity_rows(
        decisions=decisions, processing_profile=profile,
        goodput_mbps_values=[0.1, 100.0], queue_delay_ms_values=[0.0],
        response_size_bytes=512, task_deadline_ms=2000,
    )
    assert {row["execution_target"] for row in rows} == {"LOCAL", "MEC"}
    assert len(summarize_sensitivity(rows)) == 2


def test_causal_uplink_telemetry_loader(tmp_path: Path) -> None:
    path = tmp_path / "telemetry.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=UPLINK_TELEMETRY_COLUMNS)
        writer.writeheader()
        writer.writerow({
            "time_ms": 100, "rolling_window_ms": 1000,
            "tx_payload_bytes_window": 5000, "rx_payload_bytes_window": 4000,
            "rolling_tx_mbps": 0.04, "rolling_goodput_mbps": 0.032,
            "queue_bytes": 3000, "queue_messages": 2, "oldest_queue_age_ms": 12.5,
            "serving_cell": 1, "sinr_db": 8.0, "handover_active": 0,
        })
    rows = load_uplink_telemetry_csv(path, run_id="run", scene_id="scene")
    assert rows[0]["time"]["t_obs_ms"] == 100
    assert rows[0]["network"]["rolling_uplink_goodput_mbps"] == 0.032
    assert rows[0]["network"]["queue_bytes"] == 3000


def test_ns3_v3_is_paced_and_exports_telemetry() -> None:
    header = (ROOT / "ns3_integration/edge_trace_replay_v3.h").read_text(encoding="utf-8")
    source = (ROOT / "ns3_integration/lte_railway_edge_v3.cc").read_text(encoding="utf-8")
    assert "std::deque<QueuedFragmentV3> m_queue" in header
    assert "PumpOneFragment" in header
    assert "MilliSeconds(fragment.pacingMs)" in header
    assert "rolling_goodput_mbps" in header
    assert "oldest_queue_age_ms" in header
    assert "LoadScheduleCsvV3" in source
    assert "uplinkTelemetryCsv" in source

