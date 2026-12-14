# Issue #672: irregular Cohere v2 decoder loops

On one French excerpt, Cohere Transcribe 2 Nano transcribes the speech and then
continues with text such as "c'est, c, cest, quand,, que,,,, je dis,,", usually
until the 512-token limit. The retry added for #668 required 32 exact repeats of
a cycle of at most four tokens; this loop never becomes periodic.

## Input

SUMM-RE (`linagora/SUMM-RE`, CC BY-SA 4.0), test split, `007a_ECRH_022`, 33.41 s
from 1147.49 s, 16 kHz mono float32. The loop depends on tiny input changes, so
the cut was repeated at 25 starts, 25 ms apart (-300 to +300 ms). Each was
decoded in verbatim and clean mode with `cohere-transcribe-2.0-nano-GGUF`
revision `e6ea048e` in F16, Q8_0 and Q4_K, on GitHub x86-64 CPU runners.
Control: 15 minutes (600-1500 s) of four recordings of the same split, verbatim.

## Detection

Before the fix, 54 of 312 greedy and beam-5 decodes (these and a first cut) ran on past the speech.
Lowest number of distinct tokens in any 128 consecutive ones:

| Output | Distinct in 128 |
|---|---|
| 50 of the 54 runaway decodes | 15-33 |
| the other 4 (one repeated clause, then EOS) | 60-62, not detected |
| the same clip decoded correctly | >= 66 |
| control, four recordings, three precisions | >= 52 |
| Japanese of #668, without loops | >= 48 |

The trigger is <= 40. A window of 64 separates less well: loops reach 19 while
correct French goes down to 16. The exact-cycle rule stays for shorter loops.

## Result

| Nano | Greedy decodes | Loops | Recovered by the beam-5 retry | Other decodes changed |
|---|---|---|---|---|
| F16 | 50 | 11 | 10 | 0 |
| Q8_0 | 50 | 14 | 13 | 0 |
| Q4_K | 50 | 18 | 11 | 0 |

Recovered transcripts have 304-322 tokens, as the correct decodes do. No retry
fired in the control (77 chunks per precision). The Python `Session` path from
the report was run on two of the cuts and ends in "t'as ta tablette, tu lis".

## Limits

- When beam 5 loops as well, the original tokens were kept. Since #674 the chunk
  is decoded in parts instead, which [recovers all of them](issue674-loops-beyond-beam5.md).
- The report that F16 and transformers do not loop holds for single cuts only:
  both do at other offsets (next section).
- The failing set varies with the CPU: the same cuts gave other Q4_K loops on
  Intel and AMD runners.
- Not tested: CUDA, Metal, the 2B model, other languages with a loop of this kind.

## transformers loops too

The same 50 decodes, greedy, without any retry, on CPU with transformers 5.27.1:

| Engine | Loops | Same tokens as transformers fp32 |
|---|---|---|
| transformers, fp32 | 12 | - |
| transformers, bf16 (the checkpoint's type) | 12 | 28 |
| CrispASR F16 | 11 | 43 |
| CrispASR Q8_0 | 14 | 28 |

So the loop belongs to the model. Stage by stage against transformers fp32, with
dither off, F16 agrees to rounding when given the same input: encoder output
within 2e-5, projector within 4e-6, logits within 0.033. From our own mel the
logits differ by up to 0.17, because the checkpoint's window and filterbank are
rounded to bf16 and transformers computes them instead; that is a separate fix
and does not cause the loops. Every F16 split from transformers happened where
its two best tokens were less than 0.05 apart.

## Frequency penalty

`crispasr_session_set_frequency_penalty` and `--frequency-penalty` were ignored
by `cohere_v2`; greedy decoding now applies them. They are not a good remedy.
With 0.4, one looping cut ended properly, but a neighboring cut that is correct
without the penalty turned into nonsense, because commas and articles are
penalized over the whole chunk. Beam 5 is the better choice.

## Other implementations (2026-12-14)

transformers decodes greedily to `max_length` 512 without a penalty.
transcribe.cpp (`fcdf11c`) stops exact loops in other families, and documents
that `cohere_v2` has no such stop. audio.cpp (`6358c44`) has an optional guard
for exact loops and replays in Nemotron only. None handles an
irregular loop.
