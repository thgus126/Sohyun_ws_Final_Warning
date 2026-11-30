# Purple Umbrella Proposal Association — AI Diagnostic v1

## Outcome

The ten `0807_6` ON_RAIL UNKNOWN objects were confirmed to be the same purple
folded umbrella. The original human reference remains unchanged. This review
is preserved separately as AI-assisted diagnostic evidence.

- Nine sufficiently visible frames: `MISSED_NO_PROPOSAL`.
- One materially truck-occluded frame (`000066`): retain `UNCERTAIN`.
- No frame has an umbrella-specific `MATCHED` raw proposal.

The purple image component was intersected with formula-projected raw OS2
returns and each proposal's immutable `raw_indices`. Seven clear frames had
62--95 projected raw returns in the dilated purple region and zero proposal
support. In `000033`, the apparent P006 overlap came from the passing truck.
In `000132`, the apparent P011 overlap came from the person/cart. Neither is an
umbrella proposal. In `000066`, the passing truck obscured the umbrella and its
LiDAR line of sight, so a definitive miss is not assigned.

## Diagnostic metric impact

If these AI diagnostic labels were applied, the reviewed ON_RAIL counts would
be 33 matched, 10 missed, and 1 uncertain out of 44 objects. Decidable recall
would be `33 / 43 = 0.767442`, association coverage would be
`43 / 44 = 0.977273`, and the matched fraction over all reviewed ON_RAIL
objects would remain `33 / 44 = 0.75`.

This exposes the actual bottleneck: low-profile UNKNOWN obstacles are not
forming class-agnostic proposals reliably. The earlier 0.970588 recall was only
over the 34 associations that the reviewer had already made decidable.

## Bound artifacts

- `outputs/diagnostics/umbrella_proposal_association_v1/raw_overlap_audit.json`
- `outputs/diagnostics/umbrella_proposal_association_v1/assessment.json`

The assessment is diagnostic only and was not promoted into the human GT,
runtime, checkpoint, geometry, or alarm outputs.
