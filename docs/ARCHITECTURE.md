# Implemented architecture and loss boundary

## Forward graph

1. OS2 `[N,4]` is validated and ground-filtered deterministically.
2. Connected occupied 3-D voxels form class-agnostic physical proposals. No
   camera, SAM3, SigLIP, or learned semantic value is used in this step.
3. Each proposal's raw point support is converted to a local 6-channel
   `32×32` pillar grid. A lightweight SECOND-style CNN plus ten raw-derived
   geometry features produces a 256-D LiDAR object token.
4. Frozen SAM3 supplies camera masks. Frozen SigLIP maps masked crops to a
   normalized 768-D teacher/object embedding.
5. Separate two-layer UCP modules map Camera 768-D and LiDAR 256-D tokens into
   a common 256-D space.
6. Object-level CASAP attends across the available Camera/LiDAR tokens. Learned
   availability heads and hard presence masks control the token contribution.
7. Heads output three-class semantics, a LiDAR-only three-class prediction, an
   auxiliary alarm logit, a SigLIP-space semantic embedding, and availability.
8. Final position, range, extent, footprint, and zone intersection are always
   recomputed from raw OS2 XYZ. The auxiliary geometry head is never used to
   overwrite them.

`NONE` is a frame outcome when no raw proposal intersects the approved core
zone; it is not a fourth object class.

## Training losses actually implemented

For every geometrically eligible pair, the frozen-teacher draft stores
`w_i = max(minimum_weight, m_i * a_i * q_i)`, where `m_i` is the SAM3 mask
confidence, `a_i` the Camera-LiDAR association quality, and `q_i` the fused
SigLIP/category confidence. Object-wise supervised losses below are normalized
by the sum of these weights; the weight never deletes a traceable pair.

- confidence-normalized fused category cross entropy;
- LiDAR-only category cross entropy;
- confidence-normalized same-class multi-positive semantic contrastive loss;
- frozen SigLIP cosine distillation;
- Camera/LiDAR canonical cosine alignment;
- supervised Camera/LiDAR availability BCE;
- LiDAR-only auxiliary raw-geometry regression;
- auxiliary object alarm BCE after approved geometry binding;
- confidence-normalized project-local two-sensor SCL: task loss under full, Camera-only, and
  LiDAR-only combinations, plus a small canonical consistency term.

There is no learned proposal loss in v1. Proposal generation is deliberately
deterministic and class-agnostic, so `L_proposal` would be a false claim. This
is a documented difference from a learned PointPillars/SECOND detection head.
The learned geometry output is diagnostic only and cannot change physical
state.

## Failure behavior

- Missing/blocked Camera: every LiDAR proposal remains; semantics use the
  LiDAR-only head and geometry/zone evaluation continues.
- Missing/unavailable LiDAR: fail closed with `ALARM=ON`, position unavailable.
- Both unavailable: fail closed with reason
  `INSUFFICIENT_SENSOR_AVAILABILITY`.
- Unknown semantics never turn an intersecting physical proposal into safe.
