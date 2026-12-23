# Cohere Transcribe 2 / Nano speculative shadow benchmark

The [SPEC-01 and SPEC-03 gates](../PLAN.md) need a model-resident measured
ceiling and CTC draft acceptance data before anyone enables speculative
decoding. This is a measurement tool, **not an implementation of production
speculative decoding**. No real-model result or speedup is implied by installing
or running the model-free tests.

## Run locally

Build the exact branch/commit with a shared library exposing the existing
`cohere_v2_*` native entry points. The test-only shared probe avoids linking
unrelated ASR/TTS model backends:

```sh
cmake -S . -B build -DCRISPASR_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=ON \
  -DCRISPASR_BUILD_SERVER=OFF -DCRISPASR_BUILD_EXAMPLES=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test-spec-decode test-spec-ctc cohere-v2-spec-probe -j 4
ctest --test-dir build --no-tests=error --output-on-failure -R '^spec-(decode|ctc)$'
```

Keep the examples option enabled for configuration: other test registrations
reference the CLI target. The explicit build command still builds only the
listed probe/test targets. A compatible complete native library also works. The runner is standard-library Python 3 on
Linux/macOS; it makes direct C calls to retain the actual generated token IDs
rather than comparing only printed text. It uses a single resident model
context throughout a report, no model downloads and no subprocess stopwatch.
Use locally obtained, licensed, pinned weights and mono 16 kHz PCM16 speech
WAVs. For example (substitute the actual values and files):

```bash
python3 tools/benchmark_cohere_spec.py \
  --lib build/lib/libcohere-v2-spec-probe.so \
  --model "$MODEL_GGUF" --model-revision "$WEIGHTS_REV" --quant q8_0 \
  --build-revision "$(git rev-parse HEAD)" --build-label "Release; compiler/BLAS/ggml revision" \
  --device cpu --device-label "CPU model, RAM, BLAS implementation" \
  --threads 4 --language en --audio samples/jfk.wav --audio "$LONG_SPEECH_WAV" \
  --warmups 1 --runs 5 --output oracle-cpu-q8
```

On macOS use the matching `.dylib` and `--device metal` with Metal hardware and
OS/runtime versions in the label. For CUDA use `--device cuda` and record GPU,
driver, toolkit, BLAS/quant/build settings. The observed backend in the native
load log must match the requested backend or the run fails. Include both short
speech and >35-second long speech to exercise separate chunks. Repeat the
fixture per model (2B and Nano), language (EN/DE), device and quant; do not
aggregate results across these configurations. For real timing runs prefer
quiet dedicated hardware.

The default widths are 2, 4, 8, 16, 32 (one numeric oracle width per run rather
than an ordered sweep). Set `--widths 8` for focused diagnosis. Width includes
one committed-but-uncached seed row. For each clip/K pair both arms warm up and
then alternate baseline/shadow versus shadow/baseline. Baseline is the
unmodified greedy call; the shadow call decodes greedily too and then measures
a replay. Both use batch=1, plain greedy, verbatim mode and explicit language.
Use the normal tuned settings, then rerun the same command with the existing
KSTEP/STEP_CACHE knobs changed and an explanatory `--config-label` to determine
the fastest baseline. The report retains the numeric Cohere tuning environment
and actual backend. Record any other build/runtime/driver settings in the
labels. Nothing other than the benchmark/batch/draft toggles is tuned
automatically. Keep the optional boundary-casing experiment disabled for measurements.

For the existing CTC alignment head repeat the identical command with
`--draft ctc --output ctc-cpu-q8`. Run with and without `--timestamps` in
separate output directories, since generating a CTC path can add encoder work
when timestamps are off. CTC proposals support EN/DE verbatim only; rejected
proposals can never alter the returned greedy transcript.

## Read the evidence

Each output directory contains `report.json`, native initialization stderr and
one raw C stderr file per arm. The report includes exact file SHA-256s, supplied
source/model revisions, build/hardware labels, per-clip duration, warmup
markers and actual transcribe-call duration, per-pair raw text, token IDs,
logprobs, word timestamps when requested, native phase/oracle statistics,
system load averages and median/nearest-rank p95 per clip and width.

A valid measurement requires complete speech output, identical baseline/shadow
token IDs and text, logprobs within 1e-4, requested timestamp consistency,
complete phase/chunk coverage, valid statistics and `exact=1 eos=1` for every
chunk. Skipped/failed verifier rows, width mismatches, capped or empty
transcripts, and repetitive-decode recovery do **not** enter timing summaries.
A clip with a valid silent chunk can still pass if the whole clip transcribes
speech and every chunk's EOS and phase coverage is reported. Intentionally
empty/silence-only clips remain correctness fixtures, not a speed estimate.
Report `complete` and `pass` must both be true before using results. A failed
warmup or measured pair suppresses that clip/width's timing summary, and any
failure exits nonzero. Inspect the raw logs rather than relaxing gates. For a
true scale check use known short/long speech and confirm output token and word
counts against the fixture, independent of the runner's coverage checks.

Interpret `loop_ratio` as measured greedy-loop milliseconds /
(replay-loop milliseconds + CTC draft construction milliseconds, if present).
It excludes prefill, encoding, and the verifier's currently absent confidence
extraction. CTC construction time covers collapse/text retokenization only;
the extra encoder head/readback cost is in `encoder_delta_ms` (shadow minus
baseline encoder, a **signed noisy diagnostic**). The
`ctc_loop_ratio_with_encoder_delta` estimate adds the positive part of that
paired difference to the denominator, not crediting a noisy negative cost as
saved work. `draft_exact_chunks`, `draft_tokens`, accepted/proposed,
corrections, forwards and decode throughput accompany timing; replay computes
argmax, not a production logprob-bearing result. Oracle replay has no real
drafting cost.

Baseline `baseline_transcribe_ms` is the actual load-excluded native call.
Shadow wall time necessarily includes normal greedy decoding **and** replay;
it is not a speculative end-to-end latency number. Never compare the two as
a speedup. Report numbers with absolute milliseconds; p95 for a very small
sample is the maximum. No speed claim until real speculative output (SPEC-05)
passes its independent end-to-end gates against the fastest tuned baseline.

The report and logs include transcribed text. Keep private audio and logs
local unless the fixtures and their output are cleared for publication.

## Model-free check

```bash
python3 -m unittest discover -s tests -p test_cohere_spec_benchmark.py -v
```

This tests the parser/gates and a tiny fake C shared library emitting actual
stderr through the same file descriptors as the real model. It exercises warmup
and AB/BA ordering, CTC versus oracle cost accounting, token/result parity,
missing/capped/mismatched rows, and nonzero exit on failure. It proves benchmark
plumbing only, not numerical model or GPU parity.

## Native CTC experiment

Set `CRISPASR_COHERE_V2_BATCH=1` and
`CRISPASR_COHERE_V2_SPEC_CTC=sweep` (or a numeric K) for explicit `en`/`de`
verbatim, single-sequence greedy decoding. The existing encoder alignment
head is projected at its configured intermediate block, even without word
timestamps. It is not the final encoder embedding and it is not the external
22M-parameter CTC head. CTC frame argmax is collapsed before removing blanks;
labels are decoded to text and encoded with native target BPE. A malformed
or non-round-tripping draft is skipped. CTC labels are case-folded and omit
punctuation; the verifier must correct these differences, not output the draft.

`spec-ctc` lines contain both verification and draft construction statistics.
The `draft_ms` field measures collapse and retokenization only; any added CTC
head computation/readback is charged to the encoder. Compare the paired
encoder times, with and without timestamps, before evaluating viability.
The shadow greedy/replay ratio omits other production costs (e.g. verified
logprob extraction), so it is only a hypothesis for future performance.
A failed shadow verifier is logged; its partial output is discarded and its
potentially dirty KV/workspace is invalidated. The greedy transcript remains
untouched. No default changes or automatic draft selection are enabled.

## Evidence and remaining gates

- Standalone optimized C++17 and ASan/UBSan tests cover shared verifier and
  CTC draft fixtures. The verifier suite includes 10,000 seeded and 11,200
  systematic cases, with EOS proposals, rejection, capacity and failed KV
  simulation. CTC cases cover repeated labels, blank handling, invalid logits,
  native BPE and invalid round-tripping tokens. Leak checking was disabled in
  the sanitizer environment; no actual model inference was performed locally.
- The combined Cohere runtime translation unit and test-only probe compiled
  against the repository and pinned ggml headers. This is not a linked build.
- The Python runner is exercised against a fake shared library with actual C
  stderr capture, and success/failure, metadata and timing tests. This is not
  model parity evidence.
- The focused `Cohere v2 speculative shadow` workflow targets both already
  registered, hash-checked Q8_0 checkpoints on a short English CPU clip. It
  runs oracle widths 2/4/8/16/32 and CTC K=8, retaining raw JSON/log artifacts
  even for failed gates. It is an initial smoke/measurement, not the full DoD.
  The first hosted run (51387831758) stopped in CMake generation because
  examples were disabled and existing tests reference the CLI target.
  The corrected workflow enables example target registration, without
  building those targets; the initial model tests were not reached.
- Real EN/DE short/long, timestamp on/off, CPU/Metal/CUDA measurements and
  exact target parity are still outstanding. SPEC-01 and SPEC-03 stay open;
  SPEC-05 production decoding remains off until the cost and parity gates pass.

## Independent local head

The independent English verbatim draft head is a separate, teacher-bound
GGUF, not the alignment CTC head. Use the same paired runner with
`--draft head --head /path/to/local/head.gguf --language en`.
The report records head SHA-256, draft token and exact-chunk counts,
`draft_ms` and `head_loop_ratio_with_encoder_delta`. A skipped, mismatched,
or failed head cannot count as a passing measurement. See
[the independent-head guide](cohere-spec-draft.md) for extraction, export,
training, fixture and rights instructions. The CI all-blank head tests
fallback/identity only; it has no meaningful performance or quality claim.
