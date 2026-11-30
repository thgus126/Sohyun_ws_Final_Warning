# Claim boundary

This project may demonstrate deterministic code execution, frozen-teacher
inference, pseudo-supervised training and diagnostic robustness.  It cannot
claim operational railway safety, hazard-detection accuracy or calibrated risk
until all of the following exist:

1. independently reviewed object and alarm ground truth for the sealed test set;
2. surveyed or traceable `T_track_from_os2` and risk-zone geometry;
3. field validation under representative sensor failures;
4. a documented operational threshold and fail-safe integration review.

AI-generated labels are localization/semantic proposals.  Validation metrics
against them are always named `PSEUDO_LABEL_DIAGNOSTIC_ONLY`.  Test metrics are
`NOT_EVALUABLE_PENDING_HUMAN_REVIEW` until a hash-bound reviewed successor is
provided.  An unapproved zone cannot turn a frame into `ALARM=OFF`; its result is
`BLOCKED_PENDING_GEOMETRY_APPROVAL`.

