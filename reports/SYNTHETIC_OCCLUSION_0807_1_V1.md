# 0807_1 Sequence-fixed front_l Synthetic Occlusion v1

## Outcome

A deterministic protection-window contamination dataset was generated from the
actual synchronized `0807_1` train roster. The run completed all 460 pairs and
published `PASS_SYNTHETIC_OCCLUSION_DATASET` at
`outputs/synthetic_occlusion_0807_1_v1/`.

The source dataset was treated as read-only. Before generation, all 460 source
PNG files and 460 source OS2 files were bound by SHA-256, size, and mtime. The
same 920 files were checked again after publication; changed files were zero.
No source payload was copied, renamed, moved, deleted, or overwritten.

## Audited source contract

- sequence/split: `0807_1` / `train`;
- synchronized pairs: 460, ordered `000000` through `000459`;
- camera: raw `front_l`, PNG, RGB, `1920x1536`;
- LiDAR: OS2 NPY, `float32 [131072,4]`, interpreted as
  `[x,y,z,intensity]`;
- generated LiDAR variants: zero;
- split membership changes: zero.

The pair publisher uses the frozen synchronization roster. It does not infer a
pair from matching filenames: for example, synchronized row `000000` binds
camera frame `000000` to LiDAR frame `000007`.

## Occlusion model

- seed: `20260916`;
- coordinate space: raw `front_l` image pixels;
- temporal policy: one identical alpha and colour-texture field for all 460
  frames;
- binary mask coverage: `0.394001`;
- alpha mean/max: `0.171271 / 0.820000`;
- output: lossless RGB PNG at the original `1920x1536` dimensions;
- clean RGB: referenced by immutable source path and SHA-256, not re-encoded;
- OS2: referenced by immutable source path and SHA-256, not copied or changed.

The procedural model combines broad translucent dirt/smear regions, localized
specks, low-frequency tint variation, and spatially local image blur. The
seeded alpha/tint field is generated once per sequence, so the contamination
does not move with scene content.

## Published files

- `front_l_occluded/`: 460 generated images;
- `pairs.jsonl`: synchronized clean-source / occluded-image / source-OS2
  bindings with timestamps and hashes;
- `occlusion_recipe.json`: full seed, parameters, mask hashes and statistics;
- `occlusion_alpha_u16.png`: fixed 16-bit alpha target;
- `occlusion_binary_mask.png`: fixed binary target;
- `source_inventory_before.jsonl`: source baseline;
- `source_integrity_after.jsonl`: before/after equality evidence;
- `audit.json`: format, inventory, split and mutation audit;
- `index.html`: three-frame human-readable review.

The dataset consumes about 1.9 GiB. Its manifest logical SHA-256 is
`e38dc57283c228f67836d4273c4aff453d6a96462b48cc62c08ee48c2047a23b`.

## Exact command

```bash
PYTHONPATH=src /home/ave/anaconda3/envs/sohyun_ws/bin/python3.12 \
  tools/build_sequence_camera_occlusion.py \
  --config configs/project.yaml \
  --sequence 0807_1 \
  --seed 20260916 \
  --output outputs/synthetic_occlusion_0807_1_v1
```

## Claim boundary

This artifact is deterministic synthetic training data, not a measurement of
real contamination frequency, optical scattering, or camera-failure
probability. It has not yet been used to train or evaluate an RGB--LiDAR U-Net.
The three review previews are not training inputs.
