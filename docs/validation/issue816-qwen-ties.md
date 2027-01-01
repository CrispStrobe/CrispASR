# Issue #816: isolated Qwen3 timestamp cells

The fix landed in `66a7e093a9cf5d85d9809ed03d0e290773bd32fc`. On
2027-01-01 all 15 UBSan alignment/output checks passed against merged main
`73abb19868172d0134ad4f5ab604d31fcc2384b1`, including the recorded 74-unit
head and the strict pipeline fixture. This replay used the saved timestamp
head. The original native inference comparison is described below. The
published v0.8.61 predates the fix.

## Change

The shared Qwen3 forced-aligner wrapper keeps an isolated single zero-duration
unit in its own positive interval of at most 8 centiseconds. Its start stays at
the measured timestamp class. Its end is bounded by the next word and the
existing clip-end-plus-8-cs allowance. This is a quantization interval, not a
claim that the model measured an 80 ms word duration.

Existing touching ties still coalesce into measured positive spans, up to two
zero units. More than two equal-time collapsed units, isolated pairs, consecutive
isolated zero units at different ticks, all-zero results, invalid order,
overlap, negative raw timestamps and out-of-range results remain rejected.
Only original positive neighbours can support an isolated repair. The long
unanchored clip limit, anchored windows and transactional segment/cue boundary
checks are unchanged. No new dependencies or licence changes; project code and
tests remain MIT. Both downloaded Qwen GGUF model cards declare Apache-2.0.

## Reproduction and native verification

The published Linux CPU v0.8.61 executable identifies itself as `1c8cfaab`.
The issue's command was reproduced with `--no-gpu -t 2` and
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2`:

```sh
ffmpeg -i samples/multispeaker.wav -af atempo=1.5 -ar 16000 -ac 1 ms15.wav
crispasr --backend qwen3 -m qwen3-asr-0.6b-q8_0.gguf \
  -am qwen3-forced-aligner-0.6b-q8_0.gguf \
  --vad --vad-model ggml-silero-v6.2.0.bin -l en -f ms15.wav \
  -ojf -of ms15 --require-word-timestamps --no-gpu -t 2
```

Confirmed exit **31**, no JSON output, and these diagnostics:

```text
isolated zero-duration unit at 1611 cs; discarding alignment
slice returned 0 units for 74 inputs; keeping ASR timestamps
```

An initial attempt was killed with exit 137 before alignment. A later run after
memory pressure subsided reproduced the issue successfully. A separate bounded
ASR run also succeeded; its transcript is only a control, not the final
comparison input.

For the repaired native comparison, `src/crispasr_aligner.cpp` was compiled as a
shared library and linked to the published v0.8.61 Qwen/ggml runtime. The exact
74-word transcript emitted by the failing command and the same VAD-selected
samples `[3040, 336213)` were supplied at offset **19 cs**. The production
`crispasr_align_slice_segments` code and actual output writers were compiled
into a small native driver. The timestamp-head results were captured without
changing them and replayed through both old and new production coalescers.

| Observation | Result |
| --- | --- |
| Captured timestamp-head inputs | 74 units |
| Old coalescer on the capture | 0 spans; rejects at 1611 cs |
| Patched native alignment | 72 positive, non-overlapping spans |
| Input units/text covered | All 74 |
| Originally positive spans unchanged | All 71 |
| Raw zero units | `country` at 1459; `Ask` at 1611; `for` at 1715 cs |
| Isolated `Ask` | 1611–1619 cs |
| Neighbour `you.` | 1539–1571 cs, unchanged |
| Neighbour `what` | 1643–1651 cs, unchanged |
| Missing word-timestamp segments | 0 |
| Native driver exit | 0 |

The other two zero units touch positive neighbours and still coalesce under the
pre-existing policy. Thus 72 entries cover 74 words; the patch does not change
touching-tie granularity. JSON centiseconds/milliseconds, server JSON seconds,
and one-word SRT/VTT cues were checked against the actual native output.

This is real Q8 inference and production alignment/output integration, but not
a freshly rebuilt complete patched CLI executable. A live HTTP request and
separate language-binding runtimes were not exercised. GPU inference was not
run. These limits must not be described as a full release qualification.

## Permanent regression and output-path audit

`tests/fixtures/issue816-qwen-head.tsv` records the real 74-unit timestamp head.
The first line is sample count and unit count; remaining lines contain the
alignment unit and raw start/end milliseconds. The test restores the 19 cs
VAD offset. Capture SHA-256:
`76a6baebfe726ce050ddc01c530e41e795da4daabd8e20e82d8195f27b9c5040`.

`tests/test_issue668_qwen_alignment.py` now has **15 tests**. It compiles actual
production function definitions and the output writer translation unit with
UBSan (`-fsanitize=undefined -fno-sanitize-recover=all`). On the old source the
four new #816 tests fail and the eleven existing tests pass. On the patch all
15 pass. Coverage includes:

| Path | Verification |
| --- | --- |
| Shared Qwen aligner | Synthetic isolated/edge/overlap/invalid cases and captured real 74-word head |
| File CLI / bounded windows | Production slice replacement, input-unit counts, native offsets and transactional failure |
| Strict CLI / server predicate | Actual missing-word predicate; actual CLI strict checker returns 0 for repaired output and 31 for collapse |
| Align-only | Production grouping and JSON word serialization; cue boundaries preserved |
| File outputs / stdout | Real JSON, SRT, VTT, CSV, TXT, LRC and one-word display writers |
| HTTP server | Actual `crispasr_ctc_align` adapter and native/OpenAI/verbose/diarized/SRT/VTT formatters; no live HTTP request |
| C ABI / binding entry point | Actual alignment wrapper, count/text/time/free accessors, and null result on collapse, with injected head data |

All relevant alignment entry points converge on the corrected shared wrapper.
Native server JSON intentionally exposes segment timestamps rather than word
arrays; its existing schema is unchanged. The separate Ultra-head path is
unaffected. Bindings keep their existing ABI and time-unit conversions.

Additional local checks: **15/15** adjacent `test_alignment_*.py` tests;
**6/6** strict-pipeline unit checks against the published executable;
clang-format **18.1.8** and `git diff --check` pass. Compiler: GCC **14.2.0**;
audio preparation: FFmpeg **7.1.6**. No workflow changes or new CI jobs.

```sh
python3 tests/test_issue668_qwen_alignment.py -v
python3 -m unittest discover -s tests -p 'test_alignment_*.py' -v
bash tests/test_strict_pipeline.sh /path/to/v0.8.61/crispasr . unit
clang-format --dry-run --Werror src/crispasr_aligner.cpp \
  src/crispasr_aligner.h tests/fixtures/issue668-qwen-alignment.cpp
git diff --check
```

## Inputs

| Input | Pin / SHA-256 |
| --- | --- |
| ASR repository | `cstr/qwen3-asr-0.6b-GGUF` at `9583ae4cc0f74c1d1fa0e82f85657dbf876deb30` |
| ASR Q8_0 | `f547589d5ca582e093b2d3312ad9ff13b609b43d413f972c0e92b823dde70a00` |
| Aligner repository | `cstr/qwen3-forced-aligner-0.6b-GGUF` at `1ec5110602ccab18c878ddebedab0891e290a95c` |
| Aligner Q8_0 | `539df5dd0fe1721e378ac13bfac9a26b1260dafb62d892c518c1f21244762636` |
| Silero VAD | `2aa269b785eeb53a82983a20501ddf7c1d9c48e33ab63a41391ac6c9f7fb6987` |
| Repository multispeaker.wav | `89df66bf07244cdb967d5dea8c944f0920bc0ade2bb429a9c602947ea102784c` |
| Prepared ms15.wav | `212d619c0290466f6d8825137ba44778eeaa6a910c1cd1bc7a7fca2e76cf6236` |

No audio or model weights are added by this patch. The numeric/text capture
uses the existing repository sample and contains no new dependency.
