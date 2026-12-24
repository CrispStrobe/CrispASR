# Initial Cohere v2 speculative shadow CPU qualification (2026-12-23)

[Workflow run 51388109499](https://github.com/CrispStrobe/CrispASR/actions/runs/51388109499)
**PASS** on both pinned Q8_0 checkpoints. This is the corrected run after
[51387831758](https://github.com/CrispStrobe/CrispASR/actions/runs/51387831758)
failed at CMake generation (CLI-target registration); no model inference was
performed in the first run. Tested PR head `ed508fac`; actual merge checkout
`592b83068df996c639b43136109e1fb7b812aba0`; ggml `78f79429f4ed1a4051ca880b0c01a543f1e7ebff`.
The two retained ZIP artifacts were fetched and their advertised SHA-256 digests
matched independently. The [parsed raw reports](cohere-v2-spec-cpu-20261223.json)
are retained here; per-arm native stderr and CTest logs are in the CI artifacts
(Nano 17687015443, 2B 17686348452, 14-day retention).

11.0 s `samples/jfk.wav`, single-sequence EN verbatim, timestamps off, CPU,
4 threads, one warmup plus three measured resident AB/BA pairs per K. Nano ran
on AMD EPYC 9V74, 2B on Intel Xeon 6973P-C; do not compare absolute timings
as a controlled cross-model benchmark. Both native CTest targets passed and
both model reports had `complete=true`, `pass=true`; all tested chunks reached
EOS with exactly matching token IDs and returned text/logprobs within the
runner's defined tolerance. This tests one speech clip, not population WER.

## Perfect-draft ceiling, median of paired decoder-loop ratios

| Width K | Nano ratio | 2B ratio | Verify forwards per 26-token transcript |
|---:|---:|---:|---:|
| 2 | 1.46x | 1.68x | 13 |
| 4 | 2.41x | 2.76x | 7 |
| 8 | 3.04x | 3.47x | 4 |
| 16 | 3.40x | 4.34x | 2 |
| 32 | 3.92x | 4.76x | 1 |

K=32 median replay 19.384 ms Nano, 30.250 ms 2B. The paired median loop ratios
exclude prefill, encoding, drafting and production confidence extraction. The
ordinary resident call at K=32 took median 627.552 ms Nano and 2170.170 ms 2B;
encoder dominated each. These are not end-to-end speedup numbers.

## Existing alignment CTC head, K=8

| Metric | Nano | 2B |
|---|---:|---:|
| Target tokens per clip | 26 | 26 |
| Draft tokens per clip | 2 | 80 |
| Proposed / accepted verification tokens per clip | 0 / 0 | 0 / 0 |
| Verify forwards per clip | 26 | 26 |
| Median draft construction (ms) | 7.540 | 6.075 |
| Median paired encoder delta (ms) | +30 | +44 |
| Median loop ratio incl. construction | 0.957x | 1.055x |
| Median candidate loop ratio incl. positive encoder delta | 0.686x | 0.760x |

Both shadows preserved target IDs and EOS. No candidate alignment was found,
so the verifier performed ordinary single-token steps. The existing head is
not a viable draft on this test; do not enable it as a production accelerator.
The draft lengths (2 and 80 tokens for a 26-token transcript) are implausible for
a working CTC transcript of this clip, so check the draft construction before
reading this as a property of the head.
The extra encoder work and CTC construction exceeded avoided passes. Retain
SPEC-03 for a bounded EN/DE/timestamp-on and long-clip diagnostic, but prioritize
an independent, commercially cleared dedicated head. See [SPEC-04 rights
qualification](cohere-v2-dedicated-ctc-qualification.md). SPEC-01/03 remain
open for broader CPU/Metal/CUDA and tuned baseline measurements; SPEC-05 off.
