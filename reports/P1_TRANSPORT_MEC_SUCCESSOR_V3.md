# P1 Transport and Measured MEC Successor v3

## Outcome

The immutable 20-frame `edge_comm.v1` development trace now has three
comparable P1 transport conditions and an ns-3.47 paced-uplink successor:

- `RAW`: one identity-encoded FULL P1 per frame;
- `GZIP_FULL`: one deterministic gzip FULL P1 per frame;
- `GZIP_CORE_DETAIL`: deterministic gzip CORE followed by DETAIL.

The existing perception output, communication v1 artifacts, ns-3 v2 source,
geometry, warning logic, model, and checkpoint were not modified. The new
artifact is `outputs/communication/p1_transport_dev20_v3/`.

## Implemented requirements

1. P1 gzip uses level 9, `mtime=0`, and verifies decompression against the
   exact logical bytes.
2. CORE carries object ID/class, raw-LiDAR centre/range/support count, and the
   existing zone record. DETAIL carries the exact remainder. Reassembly is
   verified against the canonical source P1 bytes.
3. `edge_trace_replay_v3.h` uses one global FIFO application queue and sends
   one fragment per configured pacing interval. The prepared comparison uses
   1.0 ms; v2 burst replay remains unchanged.
4. Three strict schedules are included in one local ns-3 bundle.
5. v3 exports rolling TX/goodput, actual sender queue bytes/message count,
   oldest queue age, cell, SINR, and handover state every 100 ms over a 1 s
   window.
6. A measured-time sensitivity publisher generated 1,080 event/grid rows and
   54 aggregate rows.
7. The successor policy consumes measured per-payload p95 time. It does not
   use the v1 abstract compute units. The available MEC reference is an
   isolated process on the same server, not remote MEC hardware.
8. An executable minimum-evidence verifier checks transport integrity, finite
   LiDAR geometry, range/support validity, object-ID uniqueness, and zone
   record presence. It does not reclassify, modify geometry, or issue alarms.

## Transport sizes

| Condition | Messages | Encoded bytes | Relative to raw |
|---|---:|---:|---:|
| RAW | 20 | 610,039 | 100.0% |
| GZIP_FULL | 20 | 116,607 | 19.11% |
| GZIP_CORE_DETAIL | 40 | 135,987 | 22.29% |
| GZIP CORE only | 20 | 82,252 | 13.48% |
| GZIP DETAIL only | 20 | 53,735 | 8.81% |

CORE/DETAIL has more total bytes than GZIP_FULL because the two independently
decodable records duplicate identity and binding fields. Its purpose is early
CORE completion and optional DETAIL deferral, not minimum total size.

## Actual verifier measurements

Each of 60 RAW/FULL/CORE payloads was measured after five warmups and 30 timed
runs. Timing includes file read, gzip decoding where applicable, JSON parsing,
and structural verification.

| Input | Mean payload bytes | Mean LOCAL p95 | Mean isolated-proxy p95 |
|---|---:|---:|---:|
| RAW FULL | 30,501.95 | 3.951 ms | 5.026 ms |
| GZIP FULL | 5,830.35 | 4.048 ms | 6.245 ms |
| GZIP CORE | 4,112.60 | 1.385 ms | 1.780 ms |

These are actual measurements on the current server. The `MEC` column is an
isolated-process reference on the same host and is deliberately labelled
`MEASURED_SAME_HOST_REFERENCE_ONLY`. It is not a measured edge server.

With this profile, zero queue, and the configured grid, MEC was selected for
5% of frames at 50 Mbps and 15% at 100 Mbps. With 10 ms or more queue delay it
was selected for 0% of frames. This is expected because the same-host isolated
proxy was usually slower than in-process LOCAL; it must not be presented as a
remote-MEC performance result.

## Secondary verification result

All 20 GZIP CORE records returned `VERIFIED`. This means only that their
minimum evidence is structurally consistent. It does not mean the object,
class, rail occupancy, or warning is correct against independent ground truth.

## ns-3 execution status

The server does not contain ns-3. The v3 source was generated and statically
tested but not compiled here. The local bundle is:

`outputs/communication/ns3_p1_transport_run_bundle_v3/`

Its `README.md` contains three commands with the same topology, seed, 35 s
handover-stress offset, 1 ms pacing, 100 ms telemetry sampling, and 1 s rolling
window. After the six result/telemetry CSVs are returned, run
`tools/compare_p1_transport_conditions.py`; only then can transport delivery
and queue-performance comparisons be reported.

## Verification

- focused communication tests: 11/11 passed;
- full repository collection: 69 tests;
- full run: 68 passed, one unrelated pre-existing path failure;
- failing test: `tests/test_inference_fail_closed.py` still hard-codes the old
  `/media/ave/T71/sohyun_ws/...` calibration path after the workspace moved to
  `/media/ave/T7/sohyun_ws`.

## Exact commands

```bash
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/build_ns3_lte_railway_successor_v3.py

PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/build_p1_transport_successor.py \
  --trace-dir outputs/communication/edge_comm_v1_dev20_trace_v1 \
  --run-id p1-transport-dev20-v3 \
  --output outputs/communication/p1_transport_dev20_v3 \
  --fragment-pacing-ms 1.0 --gzip-level 9

PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/benchmark_secondary_verification_v2.py \
  --transport-dir outputs/communication/p1_transport_dev20_v3 \
  --output outputs/communication/p1_transport_dev20_v3/secondary_verification_processing_profile_v1.json \
  --warmup 5 --repeats 30

PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/run_mec_sensitivity.py \
  --condition-dir outputs/communication/p1_transport_dev20_v3/gzip_core_detail \
  --processing-profile outputs/communication/p1_transport_dev20_v3/secondary_verification_processing_profile_v1.json \
  --output outputs/communication/p1_transport_dev20_v3/mec_sensitivity_v1 \
  --goodput-mbps 0.25,0.5,1,2,5,10,20,50,100 \
  --queue-delay-ms 0,10,50,100,250,500 \
  --response-size-bytes 512 --task-deadline-ms 2000 --percentile p95_ms

PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/run_secondary_verification.py \
  --policy-dir outputs/communication/p1_transport_dev20_v3/gzip_core_detail \
  --run-id secondary-verification-dev20-v1 \
  --output outputs/communication/p1_transport_dev20_v3/secondary_verification_dev20_v1

PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python \
  tools/build_ns3_p1_transport_bundle_v3.py \
  --transport-dir outputs/communication/p1_transport_dev20_v3 \
  --output outputs/communication/ns3_p1_transport_run_bundle_v3

PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python -m pytest \
  tests/test_p1_transport_mec_v3.py tests/test_edge_communication.py \
  tests/test_ns3_lte_replay_integration.py \
  -q -p no:cacheprovider --basetemp=/tmp/sohyun_p1_v3_pytest
```

