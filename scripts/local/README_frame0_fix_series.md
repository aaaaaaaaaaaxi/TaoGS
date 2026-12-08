# The frame-0 fix series (870-880)

This branch holds the scripts of the round of experiments that compared
the frame-0 reconstruction fixes against the unfixed baseline.  They are
kept here rather than on `main` because they do **not** run on `main`:
the switches they use were dropped from `main` when the fix that survived
was merged unconditionally (see `522428b`).

## The switches and where they live

| switch | branch that defines it |
| --- | --- |
| `--first_frame_sanitize` | `backup/pre-reset-b8b04e8`, `backup/pre-taogs-1b598ae` |
| `--first_frame_anchor_weight` | `backup/pre-reset-b8b04e8`, `backup/pre-taogs-1b598ae` |
| `--first_frame_scale_cap_mult` | `backup/pre-reset-b8b04e8`, `backup/pre-taogs-1b598ae` |
| `--densify_child_scale_parent` | `backup/pre-reset-b8b04e8`, `backup/pre-taogs-1b598ae` |
| `--enable_opacity_reset` | `backup/pre-reset-b8b04e8`, `backup/pre-taogs-1b598ae` |
| `--densify_child_color_parent` | `backup/pre-taogs-1b598ae` |
| `--init_color_gray` | `backup/pre-taogs-1b598ae` |
| `--sanitize_new_points` | `backup/pre-reset-b8b04e8` |

`train.py` parses its arguments with `parse_args`, so an unknown switch
is a hard error rather than a warning: running these scripts against
`main` stops immediately.

Two switches are on `main` and are used by the scripts here as well:
`--first_frame_color_margin` and `--dc_floor_projection`.

`test_frame0_fixes.py` is the unit test of the same round and has the
same problem: it reaches for `GaussianModel.set_anchor_reference`,
`GaussianModel.clamp_scale` and `dynamicGS_term.first_frame_anchor_loss`,
none of which exist on `main`.

## What each script is

| script | role |
| --- | --- |
| `pipeline_lilang_870_880_white_fix.sh` | round 1: scale cap + anchor + sanitised children + parent-scaled children |
| `pipeline_lilang_870_880_white_fix2.sh` | round 2: round 1 plus the colour margin, the opacity reset and the DC floor |
| `pipeline_lilang_870_880_white_fix3.sh` | round 3: round 2 with the grey initialisation |
| `pipeline_lilang_870_880_white_fix4.sh` | round 4: round 3 plus the children that inherit the parent colour |
| `pipeline_lilang_870_880_grayonly.sh` | the control that only changes the initial colour |
| `ab_sanitize_lilang_870.sh` | the A/B of the sanitised children alone |
| `after_fix_eval*.sh` | the evaluation driver of each round, run once its job leaves the queue |

## The measured result

The four rounds and their controls were all measured on the same
prepared sequence (frames 870-880, four cameras, the prepared images are
byte-identical between the arms), so that only one switch changes at a
time:

| run | switches | PSNR | foreground PSNR | magenta pixels (render only) |
| --- | --- | --- | --- | --- |
| `lilang_870_880_white` | none (upstream) | 22.57 | 15.98 | 83,011 |
| `..._white_fix` | round 1 | 23.09 | 16.53 | 26,804 |
| `..._white_fix2` | round 2 | 22.86 | 16.15 | 10,623 |
| `..._white_fix3` | round 3 | 22.94 | 16.21 | 9,482 |
| `..._white_fix4` | round 4 | 23.06 | 16.35 | 9,705 |

The result that reached `main` is the sanitised children of the first
appearance frame (`522428b`), measured on a longer sequence: +0.36 dB
over the whole frame and -28.9% of the magenta pixels of the render-only
comparison.

`--densify_child_color_parent` was the only switch that both lowered the
magenta count and raised the quality (-8.6% and +0.20 dB against round
2); it is still to be ported to `main`.
