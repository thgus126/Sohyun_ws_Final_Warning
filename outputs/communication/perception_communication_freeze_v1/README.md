# Frozen perception-to-communication interface v1

Event: `0807_10:000029` from validation scene `0807_10`.

- E0 is mandatory and available at the event trigger.
- E1 is a deterministic fallback outside PPO.
- E2 and standalone E3 are the only Masked-PPO evidence candidates.
- E3 has no E2 codec dependency.
- E4 is a replay source for a separate best-effort stream controller.
- Every trigger/ready value is absolute ns-3 simulation time in milliseconds.
- The verification deadline is intentionally `null`; local ns-3 must derive it
  from `scenario_requirements.json` before policy inference.
- LightGBM and PPO schemas/actions are frozen, but trained checkpoints are not
  present in this workspace. This bundle is therefore not production eligible.

Validate after transfer:

```bash
python3 tools/validate_bundle.py .
```
