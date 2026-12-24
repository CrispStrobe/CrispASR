# Original Cohere speculative draft head (offline experiment)

The original draft head is a separate, F32 CTC model; it does not redistribute
any external checkpoint or modify the autoregressive (AR) teacher. It is bound
to the exact teacher GGUF bytes and ordered teacher decoder vocabulary. The
first experiment is **English, verbatim only**, on final-normalized encoder
features. A draft can be wrong: its held-out token accuracy is not a guarantee
of speculative acceptance, exact transcript parity, or improved throughput.

## Offline prerequisites and rights gate

- NumPy is needed for validation, export and synthetic fixtures. PyTorch is
  needed only for training; install an appropriate distribution separately.
  The scripts never fetch datasets, weights or dependencies.
- Obtain an authorized local teacher and a rights-reviewed audio/text corpus.
  Confirm rights to use the teacher and data for ML training and to use and
  distribute derivative model artifacts commercially, if intended. A manifest
  license string or flag is an operator attestation, not a legal determination.
  Maintain source/attribution and rights evidence outside the experiment too.
- Construct non-overlapping train and validation splits before extracting
  features. Split by speaker/session where known; the validator catches exact
  duplicate IDs, audio hashes, feature hashes and paths, as well as decoded PCM hashes and
  cross-split recording/speaker groups when supplied. It cannot detect an
  unrecorded speaker overlap or slightly altered duplicate recordings. Reserve a separate test/benchmark set for acceptance and timing.

## Dataset interface

The extractor yields a manifest JSON with `schema_version: 1`,
`teacher_sha256`, `tokenizer_sha256`, `input_dim`, `vocab_size`, a list of
`forbidden_ids` (teacher prompt, EOS and special IDs), `tap: "final_norm"`,
`language: "en"`, `mode: "verbatim"`, and `samples`. Each sample provides `id`,
`split` (`train`, `val`, or optional `test`), a relative `.npz` `path`, `audio_sha256`,
`feature_sha256`, `license`, `source`, `rights`, `language` and `mode`.
The NPZ contains only the C-order `features` F32 array `[T,D]` and the integer
`target_ids` vector `[L]`, with no CTC blank or teacher prompt/control/EOS IDs.
Repeated adjacent targets require a blank between them, hence
`L + repeat_count <= 2*T`. Empty, overlength or infeasible clips are excluded.
All SHA256 values are lowercase hex. The tokenizer fingerprint is SHA256 of
an ordered sequence: little-endian u32 vocabulary count, then for each token a
little-endian u32 length followed by its exact UTF-8 bytes.

The conservative data allowlist is `CC0-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `MIT`,
`Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `LicenseRef-Public-Domain`,
`LicenseRef-Commercial-Clearance`, `LicenseRef-Owner-Commercial`. Even these
require per-clip source and rights evidence. Neither arbitrary license strings
nor noncommercial licenses pass. The model license must be one of `MIT`,
`Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, only if the operator is actually
entitled to release the resulting checkpoint under that license.

## Validate, train, and export

From the repository root, against a local manifest produced by extraction:

```sh
python3 tools/cohere_spec_draft.py validate --manifest features/dataset.json

# Example experimental hyperparameters (not tuned results). CPU by default.
# Only supply the rights flag after verifying the teacher/data/derivative rights.
python3 tools/cohere_spec_draft.py train \
  --manifest features/dataset.json --output-dir trained-head \
  --license Apache-2.0 --attest-derivative-rights \
  --hidden-dim 768 --layers 4 --kernel-size 7 --epochs 10 \
  --device cpu --seed 20261223 --threads 4
```

The training command validates hashes, scope, rights fields and dimensions,
trains one unpadded utterance at a time with CTC loss and AdamW, records
held-out token error rate, exact-ID sequence rate, matching-prefix fraction,
train/validation loss, and exports the best validation epoch. Output files:
`head.gguf`, `weights.npz` (numeric arrays, no executable pickle),
`contract.json`, `training-report.json`. The report records seed, versions,
dimensions through the contract, hyperparameters, model/manifest hashes and
held-out metrics. Deterministic PyTorch algorithms are requested; unsupported
backends may fail, and determinism does not imply identical results across
hardware/PyTorch versions. The initial validation metrics are token-ID proxies,
not character/word error rates or the exact AR verifier's acceptance rates.

To regenerate the standalone GGUF from those numeric arrays:

```sh
python3 tools/cohere_spec_draft.py export \
  --weights trained-head/weights.npz --contract trained-head/contract.json \
  --output exported-head.gguf --attest-derivative-rights
```

The trainer/exporter refuses to overwrite output files. Bounds follow the v1
runtime (input dimension ≤4096, hidden ≤2048, layers ≤8, odd kernel ≤15,
AR vocabulary ≤65536, feature frames ≤1024, logit elements ≤32 Mi, F32 GGUF
≤512 MiB) with a conservative additional parameter-count limit.

## Original graph and fixtures

Input `[T,D]` → biased linear projection to `[T,2H]` → reshape to `[2T,H]`
(time-major, phase 0 then phase 1) → residual blocks. Each block performs RMS
normalization (`eps=1e-5`) and learned channel scale, symmetric zero-padded
per-channel depthwise cross-correlation with bias, SiLU, biased pointwise
linear, and residual addition. Final biased linear produces `[2T,V+1]` logits
with blank ID `V` (not in the AR vocabulary). CTC greedy collapse removes
blanks and merges adjacent repeated IDs (blanks separate repeats).

The exporter writes GGUF v3 `general.architecture=cohere-spec-draft` and
`cohere-spec-draft.*` metadata, strictly shaped little-endian F32 tensors
(ggml dimension order is the reverse of NumPy's dimension order). The Python
reference runs independently of PyTorch and tests nonzero convolution weights,
bias, phase ordering and CTC collapse against the same schema.

```sh
# Deterministic random tiny test fixture + logits and expected collapsed IDs.
python3 tools/cohere_spec_draft.py fixture --output-dir synthetic-fixture
python3 tests/test_cohere_spec_draft.py -v

# A distinct teacher-bound synthetic all-blank head, for native integration
# smoke only. The identity JSON may come from the extractor identity command;
# a dataset manifest with the same identity fields also works.
python3 tools/cohere_spec_draft.py synthetic-head \
  --manifest teacher-identity.json --output synthetic-blank.gguf
```

Both fixtures are visibly labeled synthetic in GGUF metadata. They are **not
trained weights** and cannot be used to support a draft-quality or speed claim.
Actual acceptance, AR transcript equality, language/scope fallback and timings
still need independent held-out runtime benchmarks with a rights-cleared,
trained head.

The v1 native arithmetic safety bound also rejects tensors or encoder
features with absolute magnitude above 1024. This prevents extreme
finite values from overflowing intermediate float32 operations. Normal
teacher final-norm features and trained head weights should be far below
that bound; failure should be investigated, not silently clipped.

## Exercising native correction without training

For a known public test clip, append `--correction-fixture correction.gguf`
to the extractor's `probe` command. This opt-in fixture encodes the first two
teacher IDs in its weights. Keep it private for private audio. It needs at
least three frames, three teacher tokens and a permitted token outside the
first three IDs. It uses no learned parameters. A fixed convolution emits
the prefill seed, a matching proposal and a deliberately wrong proposal,
with blanks separating the IDs. All subsequent rows predict blank.

Run the same clip and teacher with the benchmark's
`--draft head --head correction.gguf --widths 8` flags. The CI check requires
the entire shadow replay to match greedy, including EOS, and all four pairs
to show three draft IDs, two proposals, one acceptance and one correction.
The all-blank smoke runs separately. Neither run measures generalization.

## Independent test evaluation

Use the optional third split from the local corpus preparation guide or an
equivalent rights-reviewed manifest. For a three-way corpus, every row must
have a speaker/recording group and every extracted row a decoded-PCM hash.
All group and duplicate checks apply across the three splits. The trainer
checks test-file integrity, records the reserved count and binds the entire
manifest hash. It computes training and validation metrics only.

After training and selecting the checkpoint, run this once on the final
checkpoint. Keep held-out results private if they contain private data.

```sh
python3 tools/cohere_spec_draft.py evaluate-test \
  --manifest local-private-corpus/manifest.json --training-dir trained-head \
  > test-reference-report.json
```

This checks the training receipt, exact manifest, teacher and tokenizer pins,
all feature digests, numeric weight archive and native GGUF hash. It regenerates
the GGUF from the numeric arrays to ensure the actual head matches the one
evaluated by the independent reference. The result reports teacher-ID error,
matching prefix, exact sequence rate and empty/forbidden draft counts. Any
forbidden token makes the whole draft unusable, as in the native runtime.

For native testing use the existing benchmark runner with these switches
instead of individual `--audio` arguments:

```sh
python3 tools/benchmark_cohere_spec.py \
  --lib /path/to/libcohere-v2-spec-probe.so --model /path/to/teacher.gguf \
  --model-revision "$MODEL_REV" --build-revision "$BUILD_REV" \
  --build-label "$BUILD_LABEL" --quant q8_0 --device cpu --device-label "$CPU" \
  --language en --threads 4 --draft head --head trained-head/head.gguf \
  --training-dir trained-head --heldout-features local-private-corpus/manifest.json \
  --heldout-audio-manifest local-private-mini/audio.json \
  --widths 4 8 16 --runs 3 --warmups 1 --output test-native-results
```

This runs only successfully extracted test clips, with explicit counts of
excluded test clips. It validates their source WAV and decoded PCM hashes
against the original pinned audio manifest and extracted features. Every
native baseline must also match the extracted teacher target IDs, in addition
to the existing exact shadow/greedy/EOS gates. A different native decode or
chunking policy is visible as a failed pair, rather than combined with the
reference test metrics. The benchmark report includes the reference metrics
and actual shadow acceptance/timing. These are separate measures, and do not
establish human-reference WER or a production end-to-end speedup. The test
suite uses synthetic arrays, tiny local FLAC/WAV fixtures and mock C libraries
to exercise these gates; actual held-out speech evaluation remains required.
