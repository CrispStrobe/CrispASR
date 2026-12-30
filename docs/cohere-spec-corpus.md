# Local teacher corpus for the independent draft head

The extractor takes the final RMS-normalized encoder output `[T,D]` once and
decodes that same output with the frozen Cohere v2 GGUF. The teacher's native
greedy IDs supply the targets. Select **one explicit language** (`en` or `de`)
and verbatim mode for the entire corpus. Use a separate manifest, extraction
and training directory per teacher, quantization and language.

The [training and verification pilot](validation/cohere-spec-pilot-20261224.md)
records the evaluated combinations. For new runs, retain the exact teacher
revision, byte hash, library build and data provenance.

## Prepare a licensed local corpus

Review the teacher, audio and underlying works for the intended training and
distribution. Curate mono 16 kHz PCM16 WAV clips up to 35 seconds each. Keep
each speaker and recording group in one split. The extractor rejects duplicate
source-file and decoded-PCM hashes. A curator still needs to check alternate
cuts, overlaps and speaker identity.

Each entry must declare source and rights evidence. The allowlist is
`CC0-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`, `BSD-2-Clause`,
`BSD-3-Clause`, `LicenseRef-Public-Domain`,
`LicenseRef-Commercial-Clearance` and `LicenseRef-Owner-Commercial`.
Use LicenseRef values only with a documented grant or public-domain basis.
Retain attribution and review records. NC, SA and unknown licenses are
unsupported. Keep private data, numeric labels and raw logs out of public
archives and CI artifacts.

The following `audio.json` illustrates a two-way split. Replace all placeholder
fields. Add independent `test` rows before extraction for a held-out benchmark.
Use unique WAV filename stems across test rows for human references.

```json
{
  "schema_version": 1,
  "teacher_sha256": "<64 lowercase hex digits>",
  "language": "en",
  "samples": [
    {
      "id": "speaker-a-001",
      "split": "train",
      "group": "speaker-a",
      "path": "clips/a.wav",
      "audio_sha256": "<64 lowercase hex digits>",
      "license": "LicenseRef-Owner-Commercial",
      "source": "Original recording reference and recording date",
      "rights": "Documented training and commercial-distribution grant with review reference",
      "language": "en",
      "mode": "verbatim"
    },
    {
      "id": "speaker-b-001",
      "split": "val",
      "group": "speaker-b",
      "path": "clips/b.wav",
      "audio_sha256": "<64 lowercase hex digits>",
      "license": "LicenseRef-Owner-Commercial",
      "source": "Separate original recording reference and date",
      "rights": "Documented training and commercial-distribution grant with review reference",
      "language": "en",
      "mode": "verbatim"
    }
  ]
}
```

All paths must be relative to and contained by the manifest directory.
Sample IDs must be unique. Both `train` and `val` are required. If any row
uses `test`, every row must declare a `group`. Groups remain disjoint even
when optional in two-way manifests. Every row must match the CLI language.
A top-level `language`, when present, must also match. Optionally pin
`tokenizer_sha256` from the `identity` output.

## English and German preparation tools

For English, follow the [Mini LibriSpeech guide](cohere-spec-minilibrispeech.md)
including its separate test split. For German, the bounded MLS preparation
tool verifies pinned source lengths and SHA-256 values for the license,
README and audio shards. It checks unique reader and book IDs, converts
FLAC with a local ffmpeg and writes a three-way `audio.json`. Set `MLS_SOURCE`
to a separate local mirror of the pinned `data/mls_german` tree and
`RIGHTS_REVIEW` to the actual source and attribution review.

```sh
python3 tools/prepare_cohere_mls_de.py \
  --source-dir "$MLS_SOURCE" --teacher-sha256 "$TEACHER_SHA" \
  --rights-attestation "$RIGHTS_REVIEW" --ffmpeg "$FFMPEG" \
  --per-train-speaker 3 --output "$WORK/audio"
```

Only the preparation tool's explicit `--download` option fetches missing
pinned German files. It selects 1–8 clips per training reader and one per
development and test reader. Development maps to `val`. Supply `--language de`
during extraction. Pass `--shards tools/cohere_mls_de_shards.json` for the
larger pinned selection of 48 training, 11 development and 18 test readers.
It excludes the first pilot's test readers and shares no reader or book across
archives. It allows up to 100 clips per reader through `--per-train-speaker`
and `--per-heldout-speaker`, limited by the smallest archive. Rows alternate
between readers so that [nested subsets](cohere-spec-minilibrispeech.md#larger-training-corpus-and-learning-curves)
keep reader variety. `tools/cohere_mls_de_shards_large.json` adds 42 training
readers and keeps the development and test readers. Training readers may share a
book there, held-out books stay new to everyone. With `--min-train-speaker 5`,
readers with fewer clips than `--per-train-speaker` give all they have.
The preparation tools leave human text out of training.
Keep licensed human transcripts separately for [WER](cohere-spec-benchmark.md#human-references).

## Extract pinned features and targets

Use Linux or macOS with NumPy and a current shared build exposing the Cohere
stage APIs. Set `LIB`, `TEACHER`, the verified lowercase `TEACHER_SHA` and
a private `WORK` directory. Run from the repository root. Set `AUDIO_MANIFEST`
to the original input file and `DRAFT_LANGUAGE` to `en` or `de`.

```sh
AUDIO_MANIFEST="$WORK/audio/audio.json"
DRAFT_LANGUAGE=de  # Use en for English.
python3 tools/cohere_spec_extract.py identity \
  --lib "$LIB" --teacher "$TEACHER" --language "$DRAFT_LANGUAGE" \
  --teacher-sha256 "$TEACHER_SHA" > "$WORK/identity.json"

python3 tools/cohere_spec_extract.py extract \
  --lib "$LIB" --teacher "$TEACHER" --language "$DRAFT_LANGUAGE" \
  --teacher-sha256 "$TEACHER_SHA" --manifest "$AUDIO_MANIFEST" \
  --output "$WORK/features" --threads 4 --device cpu
```

`identity` validates the language prompt and reports teacher and ordered
vocabulary fingerprints, input dimension, vocabulary size, forbidden IDs,
tap and observed backend without using audio. `--language` defaults to
English for `identity`, `probe` and `extract`. The stage runner clears
inherited Cohere tuning and speculative settings. Explicit GPU requests
(`--device metal`, `cuda` or `vulkan`) require the requested backend.
`--max-new-tokens` defaults to 512 and accepts 1–1024, subject to the model's
own limit. Extraction uses single-clip scalar greedy decoding. Native
transcription can also apply chunking and repetition recovery, so held-out
benchmarks check returned IDs against these targets.

### Resumable extraction

For a long local run (including one interrupted by worker shutdown), use
`--resume` **from the first invocation** and keep the same output directory:

```sh
python3 tools/cohere_spec_extract.py extract \
  --lib "$LIB" --teacher "$TEACHER" --teacher-sha256 "$TEACHER_SHA" \
  --manifest "$AUDIO_MANIFEST" --output "$WORK/features" \
  --threads 4 --device cpu --language de --resume --max-new-rows 32
```

Repeat the exact extraction arguments to process another 32 audio rows
(including exclusions), or omit `--max-new-rows` to finish the remainder.
A progress-limited run returns successfully but does **not** create a
trainable manifest until all rows have been processed. The journal binds
the audio manifest, teacher, tokenizer, native library, extraction options,
extractor source, and platform/Python/NumPy identity. Retain the same native
build and runtime dependencies; do not copy this journal into another
extractor version or change its identity. All WAVs are revalidated on
entry, and existing records are checked against their original input row,
feature SHA-256, array shape and CTC constraints. An unsealed feature file
at the next row is recomputed, not adopted. An output lock prevents two
writers from sharing the same journal.

The feature file is atomically installed and synchronized before publishing
its row receipt. A killed worker can lose its in-flight row, but a sealed
row is retained. The final manifest is published only after the input pins
and required splits pass. Explicit hard failures are not skipped; fix the
cause and resume the same identity. Copy the completed extraction manifest
and assets only after its ordinary trainer validation. Older extraction
directories without an identity journal are never imported: use a new
directory. The resume path is local Linux/macOS tooling, not a production
runtime change.

The fresh output directory contains numeric NPZ archives with `features`
(F32 `[T,D]`) and `target_ids` (int32 `[L]`). Its `manifest.json` records
the teacher, library, tokenizer, original audio manifest, WAV, decoded PCM and
feature hashes alongside rights, split and backend information. Keep the
original audio manifest and all WAVs unchanged for the held-out checks.

The extractor verifies every ID against the native logit argmax and checks
the terminal EOS separately. The stored sequence excludes prompt and EOS.
Clips with no observed EOS, empty or forbidden targets, or insufficient
CTC frames (target length plus adjacent repeats exceeds `2*T`) appear in
`excluded` with reasons. Every requested split must retain eligible clips.
A hard failure during extraction leaves diagnostic `incomplete.json` in
place of a usable trainer manifest. Continue with
[offline training and parity](cohere-spec-draft-training.md).

For model-free checks of stage layout, embedded-NUL tokenizer bytes, target
IDs, EOS, license declarations and split validation, run the mock C ABI suite.

```sh
python3 -m unittest discover -s tests -p test_cohere_spec_extract.py
```
