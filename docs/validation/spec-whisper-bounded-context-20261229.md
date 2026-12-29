# SPEC-09 — bounded draft encoder context, repeated screening

2026-12-29. Follow-up to the [full-context Tiny -> Base qualification](spec-whisper-independent-20261229.md).
The context reduction is limited to the independent Q5_1 Tiny draft; the Base
F16 target retains its full audio context. The diagnostic runner uses actual
native `exp_n_audio_ctx` before draft encoding: round the complete signal
length up to encoder positions (320 samples each), add 100 positions (2 s),
round up to a multiple of 32 and cap at the model's 1500 positions. The
recordings of 11.00 and 11.16 s both use 672 positions, with no audio truncation.
The receipt parser rejects missing/wrong context evidence. No production
routing or default changed.

## Exact qualification

Same pinned MIT model/card and JFK / CC BY 4.0 FLEURS input hashes. Parent
`317f92266792bbb09a68da06c6fe1b61cd76ec99`, ggml `e91e3ae7eceba8c5f85fe59c43d708e8fae56c92`,
actual updated source/binary hashes in each receipt. Four threads, real
AVX2 and VNNI dispatch ceilings on the same Xeon worker. Three complete
80-case sweeps (each four modes × five K × two languages × two ceilings).
Each independently generated draft differs in actual IDs from target, and
there are real corrections. All four scalar target oracle prompt/ID sets
are identical to the full-context receipt in every repeat; committed target
sequence, result length and seek delta agree. No qualification based on
oracle length or target guidance in draft generation.

| Test | Run 1 | Run 2 | Run 3 | Total |
|---|---:|---:|---:|---:|
| Selected IDs / EOS / boundaries | 80/80 | 80/80 | 80/80 | 240/240 |
| Default legacy token times | 40/40 | 40/40 | 40/40 | 120/120 |
| Zero-threshold stress | 40/40 | 40/40 | 40/40 | 120/120 |
| Accepted / submitted proposals | 1534/4626 | 1534/4626 | 1534/4626 | 4602/13878 |

Raw per-case [run 1](spec-whisper-bounded-q5-r1-20261229.json),
[run 2](spec-whisper-bounded-q5-r2-20261229.json),
[run 3](spec-whisper-bounded-q5-r3-20261229.json) retain timing, hashes,
independent proposal IDs and auxiliary timestamp evidence. Exact repeats
of proposal/correction counts are retained, not used as a broad accuracy claim.
Original 7 parser tests + 7 independent tests + 3 context comparison tests
pass, including wrong length, duplicate observations, changed target oracle,
missing case and inconsistent cost controls. Existing Granite tests 23/23 pass.

## Cost screening — do not enable

| ISA / language | Full Q5_1 encoder ms (one observation) | Bounded encoder ms (median of 3) | Observed component ratio |
|---|---:|---:|---:|
| AVX2 EN | 487.6 | 240.0 | 2.03x |
| AVX2 DE | 532.3 | 214.0 | 2.49x |
| VNNI ceiling EN | 342.8 | 215.0 | 1.59x |
| VNNI ceiling DE | 397.3 | 154.8 | 2.57x |

This component screen suggests the cropped encoder is genuinely cheaper,
but the full baseline was measured once and these are nonrandomized local
observations. The total measured component cost includes both encoders and
prefill/decode, and excludes model loading and public-loop/postprocessing.
Median total scalar-to-independent ratios across cases were 0.887, 0.837,
0.853 in the three runs. Five apparent wins (largest 1.101x) in run 1 did
not repeat. Neither later run had a win; **0/80 cases had median ratio >1**
and none were faster in all three. Median of per-case medians 0.862, largest
case median 0.956. [Reproducible comparison](spec-whisper-bounded-context-20261229.json)
rejects changed target oracles, bounds, provenance, duplicates and missing
records. It is not a controlled, randomized end-to-end benchmark.

Do not enable the two-model speculative route by default. Next investigate
SPEC-10 target-resident multilingual heads or shared encoder features to
remove the second encoder cost, and SPEC-09 full native multi-window/retry,
prompt carryover, independent longer audio, word/DTW timestamps and
beam/sampling fallback before broader release qualification. No hosted CI,
model/audio redistribution, new ABI or production runtime changes.
