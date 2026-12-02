# Train multi-event communication dataset v2

This bundle contains **30 train-only event candidates** from 10 sequence-exclusive train sequences.

- E0 is mandatory.
- E1 is a fixed LiDAR pillar fallback and is excluded from PPO.
- PPO selects only E2/E3; E3 is a standalone codec payload.
- E4 is a runtime best-effort stream and has no fabricated file in this dataset.
- Local ns-3 assigns absolute trigger and kinematic deadline times.

This is communication-policy development data, not hazard ground truth or a safety-performance dataset. E1 remains bound to DRAFT_UNAPPROVED geometry. Validation/test sensor payload access is zero.
