# SPEC-10/11: compare with untouched CPU defaults, 2026-12-30

The existing two-arm native decode benchmark constrains the CPU target to
`BATCH=1`, `KSTEP=0`, `STEP_CACHE=0`, `CPU_BLAS=0`, `GRAPH_CACHE=0` and
`FLASH=0`, as required by the current speculative verifier. It is not a
production-default comparison: CPU batch defaults to 8, and Apple CPU BLAS
may be enabled by default. In particular a win over forced scalar settings
cannot satisfy SPEC-11 on its own.

The opt-in `--compare-defaults` mode of
`tools/benchmark_cohere_spec_decode.py` adds a second resident CPU context
without a draft and with **all** Cohere environment overrides cleared except
benchmark logging. All three arms use the same local teacher, input PCM,
thread count, greedy verbatim request and timestamp setting. The two strict
arms retain their existing shared context. Reapply the environment contract
before each request (not inside measured time); interleave the three calls
using all six order permutations over the reserved clips and repetitions.
Model/context initialization is outside the measured resident-call time.
Record observed startup options, benchmark source hash and host load before
each call. Two resident contexts require additional memory; do not run this
mode concurrently with extraction/training or interpret timing on a busy
host as qualification. This does not measure long-audio batching, cold
starts, other inference modes, GPU or API-level concurrent requests.

All warmups and measured calls must preserve the frozen teacher IDs and
exact text, finite log probabilities (absolute tolerance 1e-4 to both
baseline arms), complete single-chunk accounting and actual SPEC trace/EOS.
The default arm must not contain speculative or shadow instrumentation.
No relaxed teacher-drift option is permitted in three-arm mode. Incomplete
or failed default-arm coverage prevents completion, including failed warmups.
With pinned human references, WER is necessarily identical across all three
arms when the report passes; the report also records default-relative
aggregate, paired wall/decode ratios, per-call latency and maximum logprob
error. `passed` means correctness and coverage, **not** a speed win.
The original two-arm invocation remains available and does not by itself
satisfy the release gate.

Local model-free qualification: 8/8 real-decode benchmark tests (including
compiled mock C ABI with separate context/environment checks), 4/4 pinned
reference tests and 12/12 native benchmark parser/runner controls. Tests
cover six-order balance, inherited environment removal, distinct startup
and in-call default settings, exact text/ID/logprob comparisons, missing
coverage, contaminated default, and incompatible teacher-drift option.
The existing CI step already invokes these tests; no new hosted jobs or
runtime changes. MIT code only, no model/data redistribution.

## Continue with the expanded Nano heads

The sequential native extraction journal advanced to 209/220 DE input rows
(192 accepted, 17 forbidden-target exclusions) from 145, with 133/284 EN
(132 accepted, one exclusion) unchanged. At this snapshot DE includes 178
accepted training, nine validation and five test samples. The last DE
batch waits for available-memory guard (at least 3 GiB); both complete
manifests are still pending. Do not train on the partial journal. After
full validation, train with the predeclared compact CPU recipe in PLAN,
then run `check_cohere_spec_head.py` on a validation feature and
`cohere_spec_draft.py evaluate-test` on the held-out split. Build the actual
reference map with `prepare_cohere_spec_references.py` as described in
[the reference receipt](cohere-spec-human-references-20261230.md).

For each language and predeclared width, on a quiet machine with enough
headroom for two native contexts, use:

```sh
python tools/benchmark_cohere_spec_decode.py \
  --lib "$NATIVE_PROBE" --model "$PINNED_NANO_GGUF" \
  --model-revision "$MODEL_REVISION" --build-revision "$BUILD_REVISION" \
  --device-label "$HARDWARE_AND_BUILD" --threads 4 --language "$LANGUAGE" \
  --training-dir "$TRAINED" --heldout-features "$FEATURES" \
  --heldout-audio-manifest "$AUDIO_MANIFEST" \
  --references "$REFERENCES" --reference-receipt "$REFERENCE_RECEIPT" \
  --width "$WIDTH" --warmups 1 --runs 3 --compare-defaults --output "$NEW_REPORT_DIR"
```

Predeclare K=2 and K=8, the previously timed pilot widths, before opening
the expanded reserved test set. Do not select a production width by tuning
on this reserved set; a new holdout would be required for such a selection.
Do not enable any model/quantization/language/hardware/mode until it wins
against tuned defaults with sufficient evidence; retain the exactness,
compatibility and opt-out requirements. No trained expanded checkpoint,
actual WER, default-relative latency or production qualification yet.
