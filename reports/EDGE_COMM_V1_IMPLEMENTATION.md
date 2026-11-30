# Adaptive Transmission and Selective MEC Interface v1

## Outcome

An append-only communication/MEC successor was added after the existing
`perception.v1` adapter. It does not change the model, training, physical
proposal, geometry, risk, or warning code.

The frozen 20-frame development perception file produced 120 payload events:

| Payload | Count |
|---|---:|
| P0 alert summary | 20 |
| P1 object metadata | 20 |
| P2 RGB LOW/MEDIUM/HIGH | 60 |
| P3 original OS2 evidence | 20 |

P4 is a logical full-evidence profile comprising P0, P1, P2 HIGH, and P3. It
does not duplicate those bytes into a second artificial bundle file.

The source perception JSONL SHA-256 remained
`6162982ad9abd69878d23564815088d533582a0fca2fdad4fcb7e09d7a9095b9`.
The event trace SHA-256 is
`c54aa7f29ad9ddf2099c47b2f2220ef57eff004bec2970759cb3b62ee70dd048`.

## Implemented modules

- `src/final_warning/communication/contract.py`: strict `edge_comm.v1` validation;
- `trace.py`: sequence-relative time mapping and real payload publication;
- `policy.py`: deterministic adaptive transmission and LOCAL/MEC estimates;
- `policy_variants.py`: fixed/adaptive and local/adaptive-MEC comparison variants;
- `ns3_bridge.py`: canonical JSONL to strict ns-3 CSV schedule and back;
- `mec.py`: deterministic FIFO secondary-verification workload model;
- `metrics.py`: transmission and offloading metrics;
- `schemas/edge_comm.v1.schema.json`: common event envelope schema;
- `configs/communication/edge_comm_v1.yaml`: all draft assumptions and fixed settings.

No image, point cloud, token, or embedding array is placed inside JSON. P0 and
P1 are exact serialized JSON payload files. P2 LOW/MEDIUM are deterministic
JPEG derivatives, P2 HIGH references the existing lossless source image, and
P3 references the existing OS2 file. Every component stores actual bytes and a
SHA-256 digest.

## Deterministic policy smoke

The current session had no ns-3 radio-state trace. The fail-safe policy result
was therefore:

- 120 decisions;
- P0/P1 SEND: 40;
- P2/P3 HOLD: 80;
- LOCAL: 20 frame tasks;
- scheduled bytes: 627,969;
- mandatory P0 not dropped: PASS.

This is a policy contract smoke, not a communication result.

The same trace also produced a fixed-full/local-only comparison schedule:

- SEND: 80;
- unselected P2 quality variants DROP: 40;
- scheduled bytes: 150,137,137;
- source trace unchanged: PASS.

These byte counts show that the comparison paths are distinct. They do not
show network latency, loss, or deadline performance because ns-3 did not run.

## MEC behavior

`MEC_TASK=SECONDARY_VERIFICATION` is implemented as a modular workload model.
It compares estimated LOCAL completion against upload + MEC queue + MEC
processing + response. The actual verification model is not implemented and
the output explicitly says `verification_result=NOT_IMPLEMENTED_WORKLOAD_ONLY`.

Deadlines, compute units, service rates, response size, and JPEG quality are
explicit draft research assumptions in the YAML config, not measured hardware
values and not railway-safety requirements.

## ns-3 limitation found

The supplied ns-3.47 path
`/home/ave/ns3/ns-allinone-3.47/ns-3.47` did not exist, and a filesystem search
did not find `lte_railway_v1`. Therefore the existing topology source could not
be safely patched or compiled.

The current described v1 traffic is UDP downlink. MEC offloading requires
uplink replay from the Train UE. It also requires message fragmentation and a
message-level terminal result, because raw RGB and OS2 payloads are larger than
one UDP datagram. The exact schedule and result contracts are frozen in
`ns3_integration/README.md`.

No `railway_radio.csv`, `railway_throughput.csv`, `railway_handover.csv`, or
`railway_flow_summary.csv` was available in this session. Network metrics and
Fixed-vs-Adaptive performance remain not executed.

## Validation

The four new communication tests pass, covering source immutability, payload
files and hashes, mandatory P0 behavior, missing-network fallback, full-profile
selection, JSON-to-CSV-to-JSON round trip, MEC completion, and metrics.

The repository suite excluding the pre-existing moved-path
`tests/test_inference_fail_closed.py` passes with 61 tests. That excluded test
still hardcodes the former `/media/ave/T71/...` location and is unrelated to
this successor.

## Exact commands executed

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python tools/export_edge_comm_trace.py \
  --perception-dir outputs/communication/perception_v1_dev20_v1 \
  --config configs/communication/edge_comm_v1.yaml \
  --run-id edge-trace-dev20-v1 \
  --output outputs/communication/edge_comm_v1_dev20_trace_v1 \
  --max-frames 20

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python tools/run_edge_comm_policy.py \
  --trace-dir outputs/communication/edge_comm_v1_dev20_trace_v1 \
  --config configs/communication/edge_comm_v1.yaml \
  --run-id edge-policy-dev20-no-network-v1 \
  --output outputs/communication/edge_comm_v1_dev20_policy_no_network_v1

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python tools/run_edge_comm_experiment.py \
  --trace-dir outputs/communication/edge_comm_v1_dev20_trace_v1 \
  --config configs/communication/edge_comm_v1.yaml \
  --run-id edge-fixed-full-local-dev20-v1 \
  --output outputs/communication/edge_comm_v1_dev20_fixed_full_local_v1 \
  --transmission-mode FIXED_FULL --offload-mode LOCAL_ONLY

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. \
/home/ave/anaconda3/envs/sohyun_ws/bin/python -m pytest \
  -q -p no:cacheprovider --basetemp=/tmp/edge_comm_full_pytest \
  --ignore=tests/test_inference_fail_closed.py
```

## Claim boundary

This artifact proves serialization, deterministic policy decisions, payload
accounting, and an offline MEC workload contract. It does not prove LTE-R
performance, real MEC performance, secondary-verification accuracy, or railway
safety performance.
