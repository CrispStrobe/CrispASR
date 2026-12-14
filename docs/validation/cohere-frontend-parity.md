# Cohere Transcribe 1 and 2: parity with transformers

Reference: transformers 5.27.1, native classes, fp32, CPU, dither off on both
sides. CrispASR on x86-64 CPU runners with the published GGUFs. All audio is
French meeting speech from SUMM-RE (`linagora/SUMM-RE`, test split).

## Two differences

1. **Rounded window and filterbank (v1 and v2).** The checkpoints store both
   rounded to bf16 and the GGUFs copy them; transformers computes them. They are
   now replaced by the exact values at load, only if they equal them up to that
   rounding. Checked on the stored tensors of all 24 published Cohere model
   files: both are recognized in each.
2. **One frame too many (v1).** The feature extractor returns n / hop + 1 frames
   and masks the last. v1 fed it, which disturbed the last encoder frames
   (cosine down to 0.09). v2 already dropped it.

## v2 Nano, 50 decodes (25 offsets of the #672 clip, two modes)

| | Before | After |
|---|---|---|
| Largest mel difference | 0.71 | 0.0007 |
| Largest encoder output difference | 0.012 | 0.00004 |
| Largest F16 logit difference | 0.17 | 0.033 |
| F16 transcripts identical to transformers | 44 | 48 |
| Q8_0 transcripts identical to transformers | 28 | 25 |

The two F16 differences are ties within 0.005 between the best two tokens. Q8_0
does not get closer: its error is dominated by quantization, and near-ties fall
either way.

## v1, 24 clips of 11 or 25 s

| | Extra frame | Without it |
|---|---|---|
| Lowest encoder output cosine, F16 | 0.093 | 0.99996 |
| F16 transcripts identical to transformers | 15 | 24 |
| Q8_0 transcripts identical to transformers | 16 | 24 |

Both columns use the exact window and filterbank; those alone changed no count in
a first run of 24 other clips (16 and 15 before and after).

## Limits

Identity with transformers is not accuracy: no WER was measured. Not tested:
CUDA, Metal, other languages, and decoding with the v1 Arabic model.
