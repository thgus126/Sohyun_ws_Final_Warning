import csv
from pathlib import Path

from final_warning.communication.experiment_v4 import analyze_run, build_experiment_matrix


ROOT = Path(__file__).parents[1]


def _config() -> dict:
    return {
        "conditions": ["RAW", "GZIP_FULL", "GZIP_CORE_DETAIL"],
        "schedule_files": {
            "RAW": "inputs/raw.csv", "GZIP_FULL": "inputs/gzip.csv",
            "GZIP_CORE_DETAIL": "inputs/chunked.csv",
        },
        "rng_seed": 12345, "trace_time_offset_sec": 35, "sim_time_sec": 70,
        "rolling_window_ms": 500, "baseline_seed_runs": [1, 2],
        "handover_runs": [1], "load_pacing_runs": [1], "core_policy_runs": [1],
        "baseline_telemetry_ms": 5, "handover_telemetry_ms": 1,
        "stress_telemetry_ms": 5, "baseline_pacing_ms": 1,
        "load_factors": [1, 2], "pacing_ms": [1, 5],
        "core_policy_load_factors": [5], "core_policy_pacing_ms": [5],
        "detail_delay_ms": [0, 100],
    }


def test_matrix_covers_all_requested_stages() -> None:
    rows = build_experiment_matrix(_config(), dataset_label="dev")
    assert {row["stage"] for row in rows} == {
        "baseline_seed", "handover_high_resolution", "load_pacing",
        "core_priority_detail_delay",
    }
    assert len({row["experiment_id"] for row in rows}) == len(rows)
    core = [row for row in rows if row["stage"] == "core_priority_detail_delay"]
    assert {row["strict_core_priority"] for row in core} == {0, 1}
    assert {row["detail_delay_ms"] for row in core} == {0.0, 100.0}
    assert all(row["condition"] == "GZIP_CORE_DETAIL" for row in core)


def test_frame_metrics_separate_core_and_full_completion() -> None:
    matrix = {
        "experiment_id": "x", "dataset_label": "dev", "stage": "core_priority_detail_delay",
        "condition": "GZIP_CORE_DETAIL", "schedule_file": "chunked.csv",
        "rng_seed": "12345", "rng_run": "1", "telemetry_sample_ms": "1",
        "rolling_window_ms": "100", "offered_load_factor": "2",
        "pacing_override_ms": "1", "strict_core_priority": "1",
        "detail_delay_ms": "100", "trace_time_offset_sec": "35", "sim_time_sec": "70",
    }
    base = {
        "source_message_id": "s", "correlation_id": "e", "scene_id": "scene",
        "frame_id": "1", "t_tx_ms": "200", "payload_type": "P1_OBJECT_METADATA",
        "quality": "NONE", "payload_size_bytes": "100", "deadline_ms": "300",
        "ttl_ms": "1000", "direction": "UPLINK", "destination": "REMOTE_HOST",
        "execution_target": "LOCAL", "representation": "GZIP_CORE_DETAIL",
        "content_encoding": "GZIP", "logical_payload_size_bytes": "200",
        "fragment_pacing_ms": "1",
    }
    schedule = [
        {**base, "message_id": "core", "component": "CORE"},
        {**base, "message_id": "detail", "component": "DETAIL"},
    ]
    result_base = {
        "tx_time_ms": "100", "tx_bytes": "100", "rx_bytes": "100",
        "packets_tx": "1", "packets_rx": "1", "lost_packets": "0",
        "status": "DELIVERED", "representation": "GZIP_CORE_DETAIL",
    }
    results = [
        {**result_base, "message_id": "core", "rx_time_ms": "120", "component": "CORE"},
        {**result_base, "message_id": "detail", "rx_time_ms": "230", "component": "DETAIL"},
    ]
    telemetry = [
        {"time_ms": "0", "rolling_goodput_mbps": "1", "queue_bytes": "0",
         "oldest_queue_age_ms": "0", "serving_cell": "1", "handover_active": "0"},
        {"time_ms": "100", "rolling_goodput_mbps": "2", "queue_bytes": "100",
         "oldest_queue_age_ms": "5", "serving_cell": "2", "handover_active": "1"},
    ]
    run, frames = analyze_run(matrix, schedule, results, telemetry)
    assert frames[0]["source_ready_ms"] == 100.0
    assert frames[0]["core_ready_ms"] == 20.0
    assert frames[0]["full_ready_ms"] == 130.0
    assert run["queue_bytes_max"] == 100
    assert run["handover_active_samples"] == 1
    assert run["serving_cell_transitions"] == 1


def test_ns3_v4_exposes_controlled_experiment_knobs() -> None:
    header = (ROOT / "ns3_integration/edge_trace_replay_v4.h").read_text(encoding="utf-8")
    source = (ROOT / "ns3_integration/lte_railway_edge_v4.cc").read_text(encoding="utf-8")
    for token in ("m_coreQueue", "m_regularQueue", "EffectiveTxMs", "detailDelayMs"):
        assert token in header
    for token in ("rngSeed", "rngRun", "offeredLoadFactor", "pacingOverrideMs",
                  "strictCorePriority", "auxOutputPrefix"):
        assert token in source


def test_heldout_sequence_filter_is_explicit() -> None:
    source = (ROOT / "tools/publish_perception_v1.py").read_text(encoding="utf-8")
    assert "--include-sequences" in source
    assert "--exclude-sequences" in source
    assert "selected_before_limit" in source


def test_bundle_builder_supports_pre_registered_stage_filter() -> None:
    source = (ROOT / "tools/build_p1_ns3_experiment_bundle_v4.py").read_text(
        encoding="utf-8"
    )
    assert '"--stage"' in source
    assert "unknown_stages" in source
    assert '"stage_filter": requested_stages' in source
    assert "_render_readme(list(stage_counts))" in source
