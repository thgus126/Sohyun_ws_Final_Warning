# Evidence U-Net Weather-Mix v2

## Outcome

The Evidence U-Net sidecar was trained on the complete train split with an
exact five-way mix of clean, severe dirt, severe frost, heavy rain, and heavy
snow camera conditions. The validation-selected run completed on physical GPU
1 and stopped after five epochs. The best checkpoint is epoch 2.

This is a synthetic train/validation research result. It is not an independent
test result, real-weather performance result, human-readability result, hidden
on-rail-object recall result, or railway-safety claim.

## Bound training data

The cache is `outputs/evidence_unet_cache_weather_mix_v2/`.

| Split | Condition | Samples |
|---|---|---:|
| Train | clean reference | 2,947 |
| Train | severe dirt | 2,947 |
| Train | severe frost | 2,947 |
| Train | heavy rain on protection window | 2,947 |
| Train | heavy snow on protection window | 2,947 |
| Validation | severe dirt | 632 |
| Validation | severe frost | 632 |

The cache contains 15,999 rows over 3,579 unique frames. Rain and snow are
train-only synthetic conditions. Validation remains frozen to severe dirt and
frost so the new training conditions do not redefine the existing validation
set. Test payload access during cache construction was zero.

The source perception cache was copied byte-identically without hardlinks or
source writes. Its manifest, index, and frame-receipt hashes were unchanged.
The new cache occupies approximately 11 GiB.

## Training

- Config: `configs/evidence_unet_weather_mix_gpu1_v3.yaml`
- Output: `outputs/evidence_unet_weather_mix_training_gpu1_v3/`
- GPU: physical index 1, UUID
  `GPU-7d346768-283b-0319-d55c-35ed24586bf7`
- GPU binding: `PASS_EXACT_PHYSICAL_GPU_BINDING`
- Trainable parameters: 10,551,697
- AMP: enabled
- Epochs completed: 5 of 12
- Stop reason: validation early stopping
- Best epoch: 2
- Best validation total loss: -3.0346731937
- Best checkpoint SHA-256:
  `917b55ca8eae4393da5afe8642868db0c3323720790fe5fe857ea6f8e747aead`
- Training manifest SHA-256:
  `4bc3d97cc3b1a4d2935a11e5ff1e07f7565d832494bd80f45dc4cd4162a41b77`
- Peak allocated GPU memory: 10,583.56 MiB
- Current-run test payload access: 0

The original warning-model checkpoint stayed byte-identical at
`da67a78562feb1160eaf2deccccb74721eea5cfd6b9d2614e217ca5dddce0de0`.
The Evidence U-Net remains an append-only sidecar and does not change the
warning model, raw LiDAR geometry, or deterministic zone decision.

Earlier GPU 0 and GPU 2 attempts were interrupted while changing to an idle
GPU. Their partial directories are retained as diagnostics and are not the
promoted validation-selected run.

## Validation and uncertainty diagnostic

The complete 1,264-sample validation audit is at
`outputs/evidence_unet_weather_mix_uncertainty_gpu1_v3/`.

| Diagnostic | Value |
|---|---:|
| Plain evidence BCE | 0.0071542322 |
| Soft evidence Dice | 0.9904899373 |
| Camera-validity MAE | 0.0927046445 |
| Mean absolute evidence-probability error | 0.0033541183 |
| Pearson r(sigma, absolute error) | 0.6558806871 |

The learned log-variance is not calibrated: 96.9205% of all validation pixels
are exactly at the configured lower bound of -8. The fraction is 98.4811% on
negative-target pixels and 89.4843% on positive-target pixels. Therefore sigma
may only be displayed as a relative model-scale diagnostic; it must not be
interpreted as a probability, physical confidence, or safety confidence.

## Embedded visual review

The portable review page is
`outputs/evidence_unet_weather_mix_validation_review_gpu1_v3/index.html`.
It embeds 18 panels: first, middle, and last samples for each of the three
validation sequences and both severe dirt/frost conditions. Each panel shows
degraded RGB, observed LiDAR support, model evidence, camera-validity estimate,
the raw-support audit target, and fixed-scale aleatoric log-variance.

The page is for model inspection only. Its target is derived from raw LiDAR
proposal support rather than human object ground truth, and it does not measure
on-rail proposal recall or operator decision performance.

## Verification

- Full project suite: 151 tests passed.
- Cache manifest SHA-256:
  `aeccefe2b118185f2c85856ef6d0a44d12f62e97213bc563d640adbbbf38cda2`
- Cache index SHA-256:
  `719d6f24d3c622ef42beb0585f30f229c176ea1a69944f2b4602a597a920628c`
- Uncertainty diagnostic SHA-256:
  `990d225b7d77021bb298f5b60807d5499be34754006e8b04d9552b196356ab6c`
- Review HTML SHA-256:
  `543b529095d97acd2a2ab24457172ea517abf15ac69ec580c85edbd35ffa3414`
- Review manifest SHA-256:
  `cef144a36fdac8c617e250ff2e50c4dfb83d20814ee12967af5efc01de14a0b9`
- Test payload access in the current cache, training, uncertainty, and review
  runs: zero.

## Remaining work

1. Human-inspect the 18 embedded validation panels for visual failure modes.
2. Improve or replace the saturated aleatoric uncertainty objective before
   using uncertainty in evidence-transmission policy state.
3. Evaluate on a future sequence-exclusive real or independently generated
   weather set that was not used during method development.
4. Measure on-rail proposal recall and human evidence readability separately;
   the current dense diagnostics do not establish either property.
5. Do not connect this checkpoint to operational warning decisions without
   those independent evaluations and a separate safety review.
