# P1 ns-3 Experiment Suite v4

## Outcome

The immutable v3 P1 payloads now have a no-clobber ns-3.47 experiment
successor at `outputs/communication/ns3_p1_experiment_bundle_v4/`. It adds
controlled multi-seed replay, 1--5 ms telemetry, load/pacing sweeps, strict
CORE fragment priority, DETAIL delay, frame-level result compilation, and a
LOCAL/MEC/ADAPTIVE research comparator. Perception, geometry, warning logic,
training, and the v3 uploads were not modified.

The server does not contain ns-3, so v4 has not been compiled or executed
against ns-3 here. Python syntax and focused contracts pass. The bundle is
`READY_FOR_LOCAL_NS3_3_47`, not a network-performance result.

## Prepared matrix

| Stage | Runs | Purpose |
|---|---:|---|
| `baseline_seed` | 30 | 3 representations x 10 RNG runs |
| `handover_high_resolution` | 9 | 1 ms telemetry around cell transition |
| `load_pacing` | 108 | representation x load x pacing x seed |
| `core_priority_detail_delay` | 72 | strict priority and 0/100/500 ms DETAIL delay |

The fixed ns-3 seed is 12345 and `rngRun` selects independent streams. The
matrix uses load factors 1/2/5 and pacing 0.5/1/2/5 ms. Exact settings are in
`configs/communication/p1_ns3_experiment_v4.yaml` and every run has a unique
result directory.

## Local execution

Copy the complete bundle to the local PC and first run one compile smoke:

```bash
cd /path/to/ns3_p1_experiment_bundle_v4
python3 run_local_ns3_matrix_v4.py \
  --bundle . \
  --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 \
  --install-sources --build --stage baseline_seed --max-runs 1
```

If that succeeds, remove or separately retain the one-run smoke bundle and run
the stages from a clean complete bundle. The runner is no-clobber; `--resume`
skips only runs with `run_complete.json` and rejects partial directories.

```bash
python3 run_local_ns3_matrix_v4.py --bundle . --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --install-sources --build --stage baseline_seed
python3 run_local_ns3_matrix_v4.py --bundle . --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --resume --stage handover_high_resolution
python3 run_local_ns3_matrix_v4.py --bundle . --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --resume --stage load_pacing
python3 run_local_ns3_matrix_v4.py --bundle . --ns3-root /home/ave/ns3/ns-allinone-3.47/ns-3.47 --resume --stage core_priority_detail_delay
```

## Server-side compilation

After returning the complete bundle, compile exact message coverage and
frame/seed metrics:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/analyze_p1_ns3_experiment_v4.py \
  --bundle outputs/communication/ns3_p1_experiment_bundle_v4 \
  --output outputs/communication/p1_ns3_experiment_analysis_v4
```

The compiler produces `run_metrics.csv`, `frame_metrics.csv`, and
`aggregate_metrics.csv`. Missing runs fail closed unless `--allow-incomplete`
is explicitly supplied; a partial result is labelled `PASS_PARTIAL_EXPLICIT`.

Compare offload modes only after the ns-3 analysis exists:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/compare_offload_policies_v4.py \
  --analysis-dir outputs/communication/p1_ns3_experiment_analysis_v4 \
  --condition-dir outputs/communication/p1_transport_dev20_v3/gzip_core_detail \
  --processing-profile outputs/communication/p1_transport_dev20_v3/secondary_verification_processing_profile_v1.json \
  --condition GZIP_CORE_DETAIL \
  --output outputs/communication/p1_offload_policy_comparison_v4
```

The current MEC processing profile is a same-host isolated-process reference,
and response transfer is estimated rather than downlink-replayed. Those fields
are explicit in the output manifest. A formal remote-MEC comparison requires a
profile measured on the target MEC and an actual response path.

## Sequence-exclusive held-out communication trace

The dev20 trace is from validation sequence `0807_10`. Use validation sequence
`0807_12` as a larger sequence-exclusive communication holdout. Do not tune on
or materialize sealed test sequences (`0807_5`, `0807_14`, `0807_15`) for this
experiment.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python tools/publish_perception_v1.py \
  --config configs/project_t7_successor.yaml \
  --source-inference outputs/inference_val_v1 \
  --geometry-receipt outputs/geometry_approval_v1.json \
  --run-id heldout-0807-12-perception-v1 \
  --include-sequences 0807_12 --max-frames 127 \
  --output outputs/communication/perception_v1_heldout_0807_12_v1

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python tools/export_edge_comm_trace.py \
  --perception-dir outputs/communication/perception_v1_heldout_0807_12_v1 \
  --run-id heldout-0807-12-edge-v1 --max-frames 127 \
  --output outputs/communication/edge_comm_v1_heldout_0807_12_trace_v1

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python tools/build_p1_transport_successor.py \
  --trace-dir outputs/communication/edge_comm_v1_heldout_0807_12_trace_v1 \
  --run-id heldout-0807-12-p1-v3 --fragment-pacing-ms 1 \
  --output outputs/communication/p1_transport_heldout_0807_12_v3

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python tools/build_p1_ns3_experiment_bundle_v4.py \
  --transport-dir outputs/communication/p1_transport_heldout_0807_12_v3 \
  --config configs/communication/p1_ns3_experiment_v4.yaml \
  --dataset-label heldout_0807_12 \
  --stage baseline_seed \
  --output outputs/communication/ns3_p1_experiment_heldout_0807_12_bundle_v4_1
```

The held-out bundle contains only the pre-registered baseline multi-seed
comparison. Load, pacing, CORE-priority, and DETAIL-delay choices must be made
from the development matrix before inspecting held-out network results; the
held-out sequence must not be used to retune those choices. This is
communication holdout evaluation over frozen perception output. It is not
independent perception ground truth or a railway-safety test.

## Verification performed

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python -m pytest \
  tests/test_p1_ns3_experiment_v4.py tests/test_p1_transport_mec_v3.py \
  tests/test_ns3_lte_replay_integration.py -q -p no:cacheprovider \
  --basetemp=/tmp/sohyun_p1_v4_pytest
```

Eleven focused tests pass. Actual ns-3 compilation and the 219-run matrix are
pending on the local PC.
