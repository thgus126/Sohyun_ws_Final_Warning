import csv
from copy import deepcopy
import json
from pathlib import Path

from PIL import Image

from final_warning.communication.contract import validate_edge_record
from final_warning.communication.mec import simulate_secondary_verification
from final_warning.communication.metrics import compute_communication_metrics
from final_warning.communication.ns3_bridge import (
    NS3_RESULT_COLUMNS,
    export_ns3_schedule,
    import_ns3_results,
)
from final_warning.communication.policy import run_deterministic_policy
from final_warning.communication.trace import export_perception_events, load_communication_config
from final_warning.io_utils import content_sha256, sha256_file


CONFIG_PATH = Path(__file__).parents[1] / "configs/communication/edge_comm_v1.yaml"


def _perception(tmp_path: Path) -> dict:
    image_path = tmp_path / "source.png"
    Image.new("RGB", (96, 64), color=(12, 34, 56)).save(image_path)
    lidar_path = tmp_path / "source.npy"
    lidar_path.write_bytes(b"OS2" * 1000)
    return {
        "schema": "perception.v1",
        "identity": {"run_id": "perception", "scene_id": "scene", "frame_id": "000001", "split": "val"},
        "observation_time": {
            "time_basis": "DATASET_SENSOR_TIMESTAMP_NS_UNSPECIFIED_EPOCH",
            "front_l_timestamp_ns": 1_000_000_000,
            "os2_timestamp_ns": 1_000_010_000,
            "sync_timestamp_ns": 1_000_005_000,
            "sync_span_ns": 10_000,
        },
        "processing": {"perception_pipeline_ms": None},
        "status": {"frame_status": "OK", "object_count": 1},
        "sensors": {
            "front_l": {"input_status": "PRESENT", "availability_score": 0.8},
            "os2": {"input_status": "PRESENT", "availability_score": 0.9},
        },
        "objects": [{
            "detection_id": "obj-1",
            "classification": {"label": "UNKNOWN_OBSTACLE", "path": "LIDAR_ONLY"},
            "geometry": {
                "observed_center_m": [10.0, 0.1, -1.0],
                "estimated_extent_m": [0.5, 0.4, 0.2],
                "radial_range_m": 10.0,
                "raw_lidar_support_point_count": 20,
            },
            "zone": {"core_risk_zone_relation": "INTERSECTS", "geometry_approval": "SUPERSEDED"},
        }],
        "warnings": [{"alarm": "ON", "object_id": "obj-1", "reason": "CORE_RISK_ZONE_INTRUSION"}],
        "evidence": [
            {
                "kind": "SOURCE_IMAGE_REFERENCE", "generation_status": "REFERENCED_EXISTING",
                "path": str(image_path), "byte_size": image_path.stat().st_size,
            },
            {
                "kind": "SOURCE_POINT_CLOUD_REFERENCE", "generation_status": "REFERENCED_EXISTING",
                "path": str(lidar_path), "byte_size": lidar_path.stat().st_size,
            },
        ],
    }


def _network_state(throughput=100.0, handover=False):
    return {
        "schema": "edge_comm.v1",
        "message_type": "NETWORK_STATE",
        "message_id": "network-1",
        "correlation_id": "network:scene:1",
        "identity": {"run_id": "network", "scene_id": "scene", "frame_id": "NETWORK_STATE"},
        "time": {"t_obs_ms": 0.0, "t_ready_ms": 0.0, "time_basis": "NS3_SIMULATION_TIME"},
        "network": {
            "status": "AVAILABLE", "throughput_mbps": throughput, "handover_active": handover,
            "queue_bytes": 0, "queue_delay_ms": 0.0, "mec_queue_work_units": 0.0,
            "mec_service_units_per_ms": 2_000_000.0,
        },
    }


def _events(tmp_path):
    source = _perception(tmp_path)
    original = deepcopy(source)
    digest = content_sha256(source)
    output = tmp_path / "trace"
    output.mkdir()
    events, summary = export_perception_events(
        perception_rows=[source], output_dir=output, run_id="trace",
        config=load_communication_config(CONFIG_PATH), source_perception_sha256="a" * 64,
    )
    assert source == original and content_sha256(source) == digest
    return events, summary


def test_trace_export_is_exact_and_preserves_source(tmp_path) -> None:
    events, summary = _events(tmp_path)
    assert len(events) == 6
    assert summary["payload_counts"] == {
        "P0_ALERT_SUMMARY": 1,
        "P1_OBJECT_METADATA": 1,
        "P2_RGB_EVIDENCE": 3,
        "P3_LIDAR_EVIDENCE": 1,
    }
    for event in events:
        validate_edge_record(event, check_files=True)
    p0 = next(item for item in events if item["payload_type"] == "P0_ALERT_SUMMARY")
    assert p0["payload"]["mandatory_candidate"] is True
    assert p0["occupancy"] == "SOURCE_DIAGNOSTIC_OCCUPIED"
    assert p0["perception_state"]["unknown_present"] is True


def test_missing_network_holds_evidence_but_never_p0(tmp_path) -> None:
    events, _ = _events(tmp_path)
    decisions, summary = run_deterministic_policy(
        payload_events=events, network_states=[], config=load_communication_config(CONFIG_PATH), run_id="policy",
    )
    assert summary["selected_profile_counts"] == {"P0_P1": 1}
    p0 = next(item for item in decisions if item["source_payload"]["payload_type"] == "P0_ALERT_SUMMARY")
    assert p0["action"]["transmission_action"] == "SEND"
    evidence = [item for item in decisions if item["source_payload"]["payload_type"] in {"P2_RGB_EVIDENCE", "P3_LIDAR_EVIDENCE"}]
    assert {item["action"]["transmission_action"] for item in evidence} == {"HOLD"}
    assert {item["action"]["execution_target"] for item in decisions} == {"LOCAL"}


def test_good_network_selects_full_profile_and_mec(tmp_path) -> None:
    events, _ = _events(tmp_path)
    decisions, summary = run_deterministic_policy(
        payload_events=events, network_states=[_network_state()],
        config=load_communication_config(CONFIG_PATH), run_id="policy",
    )
    assert summary["selected_profile_counts"] == {"P4_FULL_EVIDENCE": 1}
    assert summary["execution_target_counts"] == {"MEC": 1}
    sent = [item for item in decisions if item["action"]["transmission_action"] == "SEND"]
    assert len(sent) == 4


def test_ns3_roundtrip_mec_and_metrics(tmp_path) -> None:
    events, _ = _events(tmp_path)
    config = load_communication_config(CONFIG_PATH)
    decisions, _ = run_deterministic_policy(
        payload_events=events, network_states=[_network_state()], config=config, run_id="policy",
    )
    schedule_path = tmp_path / "schedule.csv"
    count, _ = export_ns3_schedule(decisions, schedule_path)
    sent = [item for item in decisions if item["action"]["transmission_action"] == "SEND"]
    assert count == len(sent)
    result_path = tmp_path / "result.csv"
    with result_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=NS3_RESULT_COLUMNS)
        writer.writeheader()
        for decision in sent:
            size = int(decision["source_payload"]["payload_size_bytes"])
            tx = float(decision["time"]["t_ready_ms"])
            writer.writerow({
                "message_id": decision["message_id"], "tx_time_ms": tx, "rx_time_ms": tx + 5.0,
                "tx_bytes": size, "rx_bytes": size, "packets_tx": 1, "packets_rx": 1,
                "lost_packets": 0, "mean_delay_ms": 5.0, "serving_cell": "1",
                "rsrp_dbm": -80.0, "sinr_db": 20.0, "handover_active": 0, "status": "DELIVERED",
            })
    results = import_ns3_results(csv_path=result_path, decisions=decisions, run_id="network")
    assert len(results) == len(sent)
    mec_results, _ = simulate_secondary_verification(
        decisions=decisions, network_results=results, config=config, run_id="mec",
    )
    assert mec_results[0]["result"]["status"] == "COMPLETED_MEC"
    metrics = compute_communication_metrics(
        decisions=decisions, network_results=results, mec_results=mec_results,
    )
    assert metrics["adaptive_transmission"]["alert_deadline_success_rate"] == 1.0
    assert metrics["mec_offloading"]["task_deadline_success_rate"] == 1.0
