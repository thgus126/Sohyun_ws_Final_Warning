import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from final_warning.communication.ns3_bridge import load_normalized_network_state_csv


ROOT = Path(__file__).parents[1]


def test_preferred_ns3_successor_uses_v2_replay_contract() -> None:
    source = (ROOT / "ns3_integration/lte_railway_edge_v2.cc").read_text(encoding="utf-8")
    header = (ROOT / "ns3_integration/edge_trace_replay_v2.h").read_text(encoding="utf-8")
    assert '#include "edge_trace_replay_v2.h"' in source
    assert 'cmd.AddValue("scheduleCsv"' in source
    assert "g_edgeReplay->WriteResults();" in source
    assert "receivedDelaySumMs / state.packetsRx" in header
    assert "state.txPayloadBytes" in header
    assert "rsrp_dbm,sinr_db" in header


def test_ns3_result_to_causal_network_state(tmp_path: Path) -> None:
    policy_dir = tmp_path / "policy"
    policy_dir.mkdir()
    decision = {
        "schema": "edge_comm.v1",
        "message_type": "POLICY_DECISION",
        "message_id": "decision-1",
        "correlation_id": "scene:frame",
        "identity": {"run_id": "policy", "scene_id": "scene", "frame_id": "frame"},
        "time": {"t_obs_ms": 10.0, "t_ready_ms": 10.0, "time_basis": "TRACE_RELATIVE_MS"},
        "source_message_id": "source-1",
        "source_payload": {
            "payload_type": "P1_OBJECT_METADATA",
            "quality": None,
            "payload_size_bytes": 1000,
            "deadline_ms": 300.0,
            "ttl_ms": 1000.0,
        },
        "action": {"transmission_action": "SEND", "execution_target": "LOCAL", "reason": "TEST"},
    }
    (policy_dir / "policy_decisions.jsonl").write_text(
        json.dumps(decision, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    result_path = tmp_path / "network_result.csv"
    columns = [
        "message_id", "tx_time_ms", "rx_time_ms", "tx_bytes", "rx_bytes",
        "packets_tx", "packets_rx", "lost_packets", "mean_delay_ms", "serving_cell",
        "rsrp_dbm", "sinr_db", "handover_active", "status", "rsrp_trace_value",
    ]
    with result_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerow({
            "message_id": "decision-1", "tx_time_ms": 10.0, "rx_time_ms": 15.0,
            "tx_bytes": 1000, "rx_bytes": 1000, "packets_tx": 1, "packets_rx": 1,
            "lost_packets": 0, "mean_delay_ms": 5.0, "serving_cell": 1,
            "rsrp_dbm": "", "sinr_db": 20.0, "handover_active": 0,
            "status": "DELIVERED", "rsrp_trace_value": "1.0e-9",
        })
    output = tmp_path / "network_state.csv"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    subprocess.run([
        sys.executable,
        str(ROOT / "tools/build_network_state_from_ns3_results.py"),
        "--policy-dir", str(policy_dir),
        "--ns3-result-csv", str(result_path),
        "--config", str(ROOT / "configs/communication/edge_comm_v1.yaml"),
        "--run-id", "probe",
        "--output", str(output),
    ], check=True, cwd=ROOT, env=env)
    with output.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert float(rows[0]["time_ms"]) == 15.0
    assert float(rows[0]["throughput_mbps"]) == 1.6
    assert rows[0]["rsrp_dbm"] == ""
    assert rows[0]["throughput_source"] == "UPLINK_FIXED_PROBE_MESSAGE_COMPLETION_GOODPUT"
    normalized = load_normalized_network_state_csv(output, run_id="adaptive")
    assert normalized[0]["time"]["t_ready_ms"] == 15.0
    assert normalized[0]["network"]["rsrp_dbm"] is None

