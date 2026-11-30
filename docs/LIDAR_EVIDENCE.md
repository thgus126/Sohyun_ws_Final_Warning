# Human-readable LiDAR occupancy evidence

The evidence publisher explains a frozen warning without rerunning SAM3,
SigLIP, or the warning model. It deterministically reconstructs the proposal
IDs from raw OS2 data and refuses publication if they differ from the frozen
inference JSONL.

## Screen layout

- Centre/left: rectified current `front_l` image with projected raw OS2 returns,
  selected proposal support, estimated 3-D AABB, and approved zone boundaries.
- Right: top-down LiDAR BEV with raw returns, zone polygons, proposal footprint,
  and selected support points.
- Header: observation state, alarm state, frame time, and adjusted sync span.
- Footer: explicit legend, support count, availability values, centre and extent.

The display never synthesizes a person or object appearance. Blue/cyan points
are observed LiDAR returns. The yellow dashed AABB is an estimate derived from
those returns. Risk-zone lines draped on the fitted ground in the camera view
are visualization aids; the actual zone decision is computed in track XY.

## Observation states

| State | Rule |
|---|---|
| `OCCUPIED_OBSERVED` | Valid LiDAR/synchronization and at least one preserved non-static raw proposal footprint intersects CORE |
| `UNOCCUPIED_OBSERVED` | Valid LiDAR/synchronization, sufficient CORE point/bin coverage, and no intersecting proposal |
| `INSUFFICIENT_OBSERVATION` | LiDAR/synchronization fails or a negative claim lacks sufficient CORE coverage |

A direct positive proposal can establish occupied observation under partial
scene coverage. Partial coverage cannot establish unoccupied observation.
These are evidence-display states, not formal safety certification.

## ROI and anti-leakage rule

The interest region is selected only from:

1. raw LiDAR proposal IDs;
2. approved `CORE_RISK_ZONE`;
3. approved `APPROACH_BUFFER`.

Camera ground-truth boxes, SAM3 masks, semantic labels, and normal-camera
annotations are not used to choose the region. The manifest records all such
access/forward counts as zero.

## Example command

```bash
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/build_lidar_evidence.py \
  --config configs/project.yaml \
  --inference outputs/inference_test_one_shot_v1/inference.jsonl \
  --inference-manifest outputs/inference_test_one_shot_v1/manifest.json \
  --geometry-receipt outputs/geometry_approval_v1.json \
  --sequence 0807_15 --sync-frame 000055 \
  --output outputs/lidar_evidence_0807_15_000055_v2
```

The resulting `observed_support.csv` preserves every raw support point shown in
the evidence. `evidence.json` records both raw sensor timestamp delta and the
offset-adjusted synchronization span.
