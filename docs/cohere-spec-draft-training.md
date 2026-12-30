# Training the independent Cohere CTC draft head

Train one F32 head per teacher GGUF, ordered decoder vocabulary and verbatim
language (`en` or `de`). The teacher stays frozen. Its final-normalized
encoder features feed the [v1 graph](cohere-spec-draft.md#contract) and its
greedy token IDs supply the CTC targets. Evaluate each Nano/2B, language and
quantization combination independently. See the
[training and verification pilot](validation/cohere-spec-pilot-20261224.md)
for recorded configurations and results.

## Offline prerequisites and rights gate

- Install NumPy for validation, export and reference checks. Training also
  needs PyTorch. The trainer reads local files only.
- Review the teacher, audio and derivative model rights for the intended
  training, commercial use and distribution. Keep provenance and attribution.
  License fields and command-line attestations record the operator's review.
- Use the [extractor](cohere-spec-corpus.md) to create disjoint `train` and
  `val` splits. Include a separate `test` split for the native benchmarks.
  Split by speaker and recording before extraction. Hash and group checks
  cannot detect undisclosed speaker overlap or altered copies.

## Dataset interface

The extracted `manifest.json` contains `schema_version: 1`, `teacher_sha256`,
`tokenizer_sha256`, `input_dim`, `vocab_size`, `forbidden_ids`, `tap: "final_norm"`,
one `language`, `mode: "verbatim"` and `samples`. Each sample records its `id`,
`split`, relative NPZ `path`, `audio_sha256`, `feature_sha256`, `license`,
`source`, `rights`, `language` and `mode`. Three-way datasets require `group`
and `pcm_sha256` on every accepted row. All SHA-256 values are lowercase hex.

Each archive has exactly `features` (F32, time-major `[T,D]`) and `target_ids`
(integer `[L]`). Targets exclude prompt, control, EOS and CTC blank IDs.
A blank must separate adjacent equal labels, so `L + repeat_count <= 2*T`.
Retain the original audio manifest and WAVs to bind the test set later.

The [corpus guide](cohere-spec-corpus.md#prepare-a-licensed-local-corpus)
lists accepted data licenses. Model output licenses are `MIT`, `Apache-2.0`,
`BSD-2-Clause` or `BSD-3-Clause`. Select one only when entitled to do so.

## Validate, train, and export

Run from the repository root with `WORK` set to the private directory for
this teacher and language. The extractor writes `$WORK/features/manifest.json`.
Record the validated manifest digest before training. The example uses a
small compact head and assumes the operator has confirmed derivative rights.

```sh
FEATURES="$WORK/features/manifest.json"
TRAINED="$WORK/trained"
python3 tools/cohere_spec_draft.py validate --manifest "$FEATURES" > "$WORK/validation.json"
MANIFEST_SHA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$WORK/validation.json")
python3 tools/cohere_spec_draft.py train \
  --manifest "$FEATURES" --output-dir "$TRAINED" \
  --license Apache-2.0 --attest-derivative-rights --compact-vocab \
  --hidden-dim 128 --layers 2 --kernel-size 7 --epochs 14 \
  --device cpu --seed 20261224 --lr 0.001 --threads 1
```

Validation and training check all splits for hash, shape, rights and CTC
feasibility errors. Training uses AdamW with one unpadded utterance per step.
Only training rows update weights. Validation token error rate selects the
checkpoint, with lower validation CTC loss breaking ties. The trainer records
exact-ID rate and matching-prefix fraction too. These are teacher-ID metrics.
Human WER and verified proposal acceptance require separate measurements.

With `--checkpoint`, training saves its state in the output directory after
every epoch, and the same command continues an interrupted run. The result is
the same as without the interruption. The checkpoint is removed at the end.

The fresh output directory contains `head.gguf`, numeric `weights.npz`,
`contract.json` and `training-report.json`. The receipt records the seed,
versions, dimensions, hyperparameters, per-epoch validation metrics, split
counts and hashes. Deterministic PyTorch algorithms are requested. Results can
still vary across hardware or versions. To regenerate the standalone export
from those arrays, choose a new output file.

```sh
python3 tools/cohere_spec_draft.py export \
  --weights "$TRAINED/weights.npz" --contract "$TRAINED/contract.json" \
  --output "$WORK/exported-head.gguf" --attest-derivative-rights
```

The v1 limits are input dimension ≤4096, hidden ≤2048, layers ≤8, odd kernel
≤15, teacher vocabulary ≤65536, feature frames ≤1024, logit elements ≤32 Mi,
GGUF ≤512 MiB and at most 128,000,000 parameters in the exporter. All weights
and features must be finite with magnitude ≤1024.

## Compact vocabulary

`--compact-vocab` restricts the learned output projection to IDs observed in
**training only**, sorted in teacher order, plus the CTC blank. Omit the
flag for full-vocabulary training. Validation expands the logits back to
the full ID space and counts `unseen_target_tokens`. Every validation target
still contributes, including labels absent from training.

For larger CPU validation sets, add `--compact-validation` to an existing
`--compact-vocab` command. This opt-in path keeps one column per trained ID,
blank and distinct unseen reference ID instead of expanding every unused row.
The softmax denominator still incorporates **all** omitted logits at −1024;
the CTC recurrence uses the same reference IDs (including repeated unseen
IDs). Greedy argmax still compares to the earliest omitted teacher ID, so
ties agree with the dense projection. The path is not a new loss, vocabulary,
or model format. Floating-point reduction order can differ; dense validation
remains the default and reference. The checkpoint identity pins the validation
implementation, so a resumed run cannot change between the two paths.
Neither path touches the test split during checkpoint selection.

Both export paths produce the same full `V+1` output shape. Unseen rows in
compact exports have zero weights and bias −1024. The receipt includes
`training_classes` (including blank), `training_rows_sha256` (ordered
little-endian u32 IDs), and `unused_logit`. Checkpoint verification rebuilds
this mapping from training targets and checks every suppressed row. Native
CPU inference can skip repeated constant rows while preserving teacher-ID
ordering, including ties. Compact training trades coverage for a smaller
projection during optimization. Measure its effect on held-out proposals.

## Trained head parity

Before scoring the reserved test split, compare the actual GGUF with the
independent NumPy forward pass on the **first validation row in manifest
order**. Build [the probes](cohere-spec-benchmark.md#build-the-probes) first.

```sh
OPENBLAS_NUM_THREADS=1 python3 tools/check_cohere_spec_head.py \
  --manifest "$FEATURES" --manifest-sha256 "$MANIFEST_SHA" \
  --training-dir "$TRAINED" --probe build/bin/test-cohere-spec-head \
  --output "$WORK/head-parity.json"
```

The tool checks the pinned manifest, selected feature archive, training
receipt, model identities and exported weights. It regenerates the GGUF from
the numeric arrays for byte-level comparison. It reads training IDs for compact
heads and leaves test archives unopened. Temporary numeric files carry features,
all `2T × (V+1)` logits and collapsed IDs to the CPU probe.

Every finite logit must satisfy `abs(native − ref) ≤ 5e-5 × (1 + abs(ref))`,
the same tolerance used for the synthetic export. F32 reductions can accumulate
in different orders. The additive term controls error near zero, where ordinary
relative error can be large. The report includes `max_abs`,
`max_relative_nonzero`, `max_scaled` (absolute error divided by `1 + abs(ref)`),
`outside_tolerance`, `ids_exact` and hashes. A single failed logit or differing
collapsed sequence fails the command. An exact all-blank match is flagged
`blank_only` and demonstrates no draft coverage.

## Original graph and fixtures

See [the graph and smoke tests](cohere-spec-draft.md#local-smoke-tests) for
the deterministic tiny fixture and teacher-bound all-blank fixture. Run the
native parity tests against a local build without requiring a corpus.

```sh
python3 tests/test_cohere_spec_draft.py -v
COHERE_SPEC_HEAD_PROBE=build/bin/test-cohere-spec-head \
  python3 tests/test_cohere_spec_head_parity.py -v
```

## Exercising native correction without training

For an authorized local clip, append `--correction-fixture "$WORK/correction.gguf"`
to the extractor's `probe` command. This fixture encodes the first two
teacher IDs in its weights. Keep it private for private audio. It needs at
least three frames, three teacher tokens and a permitted token outside the
first three IDs. A fixed convolution emits the prefill seed, a matching
proposal and a deliberately wrong proposal, with blanks separating the IDs.
All subsequent rows predict blank.

Run the same clip and teacher with the shadow benchmark's
`--draft head --head "$WORK/correction.gguf" --widths 8` flags. The CI check
requires exact greedy replay including EOS and all four pairs to show three
draft IDs, two proposals, one acceptance and one correction. Such fixtures
test integration only.

## Independent test evaluation

Freeze the checkpoint and evaluation settings before examining test metrics.
Only the `test` split qualifies. Keep the local data, weights, references and
raw results private.

```sh
python3 tools/cohere_spec_draft.py evaluate-test \
  --manifest "$FEATURES" --training-dir "$TRAINED" > "$WORK/test-reference.json"
```

This checks all feature digests and checkpoint bindings, then reports teacher-ID
error, matching prefix, exact sequence rate and empty or forbidden drafts. A
forbidden token makes the whole draft unusable.

Both [held-out shadow replay](cohere-spec-benchmark.md#independent-local-head)
and [real CPU verification](cohere-spec-benchmark.md#real-cpu-verification)
perform this reference evaluation as part of their checks. They use the
original audio manifest and only eligible extracted test clips. For human
word error rates, follow the [reference preparation recipe](cohere-spec-benchmark.md#human-references).
