# Image-trace-derived crossing geometry v2

The rejected straight crossing extension is preserved as a historical draft.
This successor instead back-projects the existing reviewed rectified-image
polygon between the two human rail traces onto the frozen display ground plane.
Only the negative-track-x portion is retained as `CROSSING_CONFLICT`; the
existing `x=[0,5.255] m` LiDAR-supported `RAIL_EXCLUSION` remains unchanged.

The geometry is intentionally labelled `DRAFT_HUMAN_REVIEW_REQUIRED`. It is a
fixed-camera, human-trace-derived research polygon—not surveyed geometry and not
a claim that LiDAR rail-head support exists throughout the crossing extension.
Calibration, the ground plane, canonical geometry, and operational alarms are
not modified.

Object-zone assignment uses unchanged raw-LiDAR OS2 footprint points:

- inside the trace-derived polygon: `CROSSING_CONFLICT`;
- within measured geometry uncertainty: `BOUNDARY_UNCERTAIN`;
- within the existing 1 m policy margin: `CROSSING_CORE_ADJACENT`;
- within the existing 2 m policy margin: `CROSSING_APPROACH`;
- outside the modelled longitudinal domain: `GEOMETRY_UNKNOWN`.

The embedded review is at
`outputs/human_review/image_trace_crossing_zone_review_v2/index.html`. It shows
the clean image, complete source human trace, new clipped successor, and direct
comparison with the rejected straight extension on four train frames.
