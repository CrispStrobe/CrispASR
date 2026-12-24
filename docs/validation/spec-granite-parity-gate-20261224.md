# Granite parity gate calibration, 24 December 2026

The 5% whole-clip limit in `parity.py` rejected a correct build on a hosted
runner ([run 51572110071](https://github.com/CrispStrobe/CrispASR/actions/runs/51572110071),
block 11, 6.68%) after the transcript check had passed. The limit had been
set on one CPU. This replaces it with per-frame limits measured across three
instruction sets and tested against deliberate graph errors.

## Why the old limit was unreliable

Q8 activations are requantized before each linear, so CPU kernels round
differently. From block 7 onward a few frames amplify that rounding. On the
pinned English clip, AVX-512 and AVX2 builds of the same port differed by 6.0%
at block 13, with 84% of the squared error in one of 132 frames. All frame
argmaxes matched. The external runtime also exceeds 5% against itself when
rebuilt for another instruction set.

## Limits

Each frame's RMS difference is divided by that frame's reference RMS.

| Stage | Median frame | 90th percentile | Whole clip |
|---|---:|---:|---:|
| Input projection, blocks 0 to 6 | 1.5% | 2.5% | 2% |
| Blocks 7 to 15, intermediate logits and injection | 2.5% | 5% | reported only |
| Final logits | 0.65% | 5% | reported only |

The feature limit, exact collapsed IDs and exact transcripts are unchanged.
Whole-clip limits in the early stages are tighter than before.

## Evidence

The port and the #754 reference runtime were each built for AVX-512 (native),
AVX2 and SSE4.2. Every reference build was compared with every port build, and
the reference builds with each other: 12 pairings per clip. Limits were chosen
on 16 FLEURS test clips, then frozen and applied to 16 different ones.

| Correct builds | Calibration | Fresh clips |
|---|---:|---:|
| Old 5% limit, numerical failures | 15/192 | 8/192 |
| New limits, numerical failures | 0/192 | 0/192 |
| Largest median, blocks 7 to 15 | 1.94% | 1.91% |
| Largest 90th percentile, blocks 7 to 15 | 3.14% | 3.10% |
| Largest final-logit median | 0.43% | 0.55% |
| Largest whole-clip difference, any stage | 16.16% | 8.17% |

Fourteen graph errors were switched on one at a time in a scratch copy of the
port and compared with the native reference on four calibration clips each.

| Deliberate error | Rejected by old check | Rejected by new limits |
|---|---:|---:|
| Feed-forward residual scale 0.49 instead of 0.5 | 1/4 | 4/4 |
| Layer norm epsilon 1e-3 instead of 1e-5 | 0/4 | 0/4 |
| 12 others[^faults] | 48/48 | 48/48 |

The 0.49 scale, a missing block 10 attention bias and a missing padding mask
were repeated on the 16 fresh clips. The new limits rejected all 48 runs.

[^faults]: Batch norm epsilon 1e-3, feed-forward scale 0.45 everywhere, scale
    1.0 in block 14 only, GELU for SiLU, no SiLU in block 12's convolution,
    reversed relative positions, relative positions off by one, no relative
    positions in block 11, no padding mask, no mid-layer injection, first frame
    instead of the pair mean at strides, and no block 10 attention output bias.

## Limitations

- The final-logit margin is the thinnest: 0.55% seen against a 0.65% limit.
  The weakest detected error reached 2.89% in an encoder stage against a 2.5%
  limit. Other
  CPUs, including Arm, were not measured.
- An error limited to under a tenth of the frames in block 7 or later can pass
  the numerical limits. The early whole-clip limit covers errors in shared
  code, and exact IDs still apply.
- Neither check detects the layer norm epsilon error. Its effect is no larger
  than CPU rounding on this checkpoint.
- Exact IDs are not portable for every recording. They differed in 26 of 384
  correct pairings, on 3 of 32 clips. The two clips pinned in CI matched in all
  24. Do not extend the exact-ID requirement to more clips without checking.
- This compared stage dumps directly. The complete workflow, including the
  comparison with IBM's model, must still pass in CI.
