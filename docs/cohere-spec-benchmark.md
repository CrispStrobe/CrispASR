# Cohere Transcribe 2 and Nano speculative decoding benchmarks

Greedy remains the default. Choose the runner according to the measurement.

| Question | Runner | What supplies the transcript? |
| --- | --- | --- |
| What is the verification ceiling? How many proposals are accepted? | `tools/benchmark_cohere_spec.py` | Greedy in both calls. The shadow call additionally replays an oracle, alignment CTC or independent draft. |
| Does real verification preserve output, and what does the complete call cost? | `tools/benchmark_cohere_spec_decode.py` | The second algorithm commits target-verified tokens and logprobs. It uses a trained independent head on CPU. |

For measured examples see the [independent-head pilot](validation/cohere-spec-pilot-20261224.md),
[alignment CTC comparison](validation/cohere-spec-alignment-20261224.md) and
[earlier CPU replay measurements](validation/cohere-v2-spec-cpu-20261223.md).

## Build the probes

From the repository root on Linux or macOS, build the exact revision under
test. Enable example target registration because some tests reference the CLI.
The explicit targets keep the build focused on the probes.

```sh
cmake -S . -B build -DCRISPASR_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=ON \
  -DCRISPASR_BUILD_SERVER=OFF -DCRISPASR_BUILD_EXAMPLES=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target test-spec-decode test-spec-ctc \
  test-cohere-spec-head test-cohere-spec-fingerprint cohere-v2-spec-probe -j 4
ctest --test-dir build --no-tests=error --output-on-failure \
  -R '^(spec-(decode|ctc)|cohere-spec-(head|fingerprint))$'
LIB=build/lib/libcohere-v2-spec-probe.so  # .dylib on macOS
BUILD_REV=$(git rev-parse HEAD)
```

A compatible complete native library also works. The standalone shadow
runner uses the Python standard library. The held-out and real verification
paths additionally need NumPy. Both runners keep the model resident and
measure native calls directly. They alternate the arm order and exclude
warmups from timing summaries. Use at least one warmup and three measured
pairs. Each run needs a fresh output directory.

Set `TEACHER` to an authorized local GGUF, `MODEL_REV` to its exact weight
revision and `WORK` to a private directory. Record the actual `QUANT`, compiler,
ggml revision and build settings in `BUILD_LABEL`, and the hardware and runtime
in `CPU`. Use a quiet host. Keep each teacher, quantization, language, device
and timestamp setting separate. Raw output and native logs can include
transcripts, paths or private identifiers.

## Run locally

For the oracle ceiling use mono 16 kHz PCM16 speech WAVs. Include a short
clip and speech longer than the model's chunk limit to test replay coverage.

```sh
python3 tools/benchmark_cohere_spec.py \
  --lib "$LIB" --model "$TEACHER" --model-revision "$MODEL_REV" --quant "$QUANT" \
  --build-revision "$BUILD_REV" --build-label "$BUILD_LABEL" \
  --device cpu --device-label "$CPU" --threads 4 --language en \
  --audio samples/jfk.wav --audio "$LONG_SPEECH_WAV" \
  --warmups 1 --runs 5 --output "$WORK/oracle"
```

Shadow accepts `--device cpu`, `metal`, `cuda` or `vulkan` with a matching
backend build. Record OS, GPU, driver and toolkit settings where relevant.
The observed backend must match. The default `--widths` are 2, 4, 8, 16, 32.
Each K includes one committed but uncached seed, leaving up to K−1 proposal
rows. Use `--widths 8` for one width. The runner forces batch 1, clears inherited
speculative flags including `SPEC_DECODE`, and retains other tuning knobs.
Use `--config-label` to describe explicit KSTEP or STEP_CACHE comparisons.
Keep boundary repair disabled for measurements.

## Native CTC experiment

Repeat the shadow command with `--draft ctc --widths 8` and a new output
directory. Run with and without `--timestamps` separately. Use explicit
`en` or `de` verbatim. Native callers can request this replay with
`CRISPASR_COHERE_V2_BATCH=1` and `CRISPASR_COHERE_V2_SPEC_CTC=8` or `sweep`.

The model's intermediate alignment projection runs even when word timestamps
are disabled. It collapses adjacent frame argmax labels before removing
blanks, decodes them to text and re-encodes with the teacher's BPE. Casing
and punctuation can differ. The runtime skips malformed or non-round-tripping
drafts. Inspect `draft_tokens` and `proposed` before interpreting acceptance.
Zero proposals provide no acceptance-rate estimate.

## Independent local head

The [independent CPU head](cohere-spec-draft.md) reads final-normalized
teacher features and emits teacher IDs directly. Supply `--draft head`,
`--head` and the matching explicit language. For ordinary shadow smoke tests,
use `--audio` as above. The synthetic all-blank head exercises fallback only.

For held-out speech, freeze the trained checkpoint first. Run the
[validation parity check](cohere-spec-draft-training.md#trained-head-parity)
and retain the original audio manifest. Set `DRAFT_LANGUAGE` to `en` or
`de`. The two held-out runners use these same local inputs.

```sh
AUDIO_MANIFEST="$WORK/audio/audio.json"
FEATURES="$WORK/features/manifest.json"
TRAINED="$WORK/trained"
python3 tools/benchmark_cohere_spec.py \
  --lib "$LIB" --model "$TEACHER" --model-revision "$MODEL_REV" --quant "$QUANT" \
  --build-revision "$BUILD_REV" --build-label "$BUILD_LABEL" \
  --device cpu --device-label "$CPU" --threads 4 --language "$DRAFT_LANGUAGE" \
  --draft head --head "$TRAINED/head.gguf" --training-dir "$TRAINED" \
  --heldout-features "$FEATURES" --heldout-audio-manifest "$AUDIO_MANIFEST" \
  --widths 4 8 16 --runs 3 --warmups 1 --output "$WORK/shadow"
```

Held-out mode requires the independent head and plain decoding without
timestamps. It replaces individual `--audio` flags. Both runners verify the
training receipt, teacher, tokenizer, language, exported arrays, GGUF, feature
manifest and original audio manifest. They check WAV and decoded PCM hashes
and account for all extracted or excluded test clips. Only eligible `test`
clips enter the pairs. Native greedy IDs must match their EOS-verified teacher
targets. The report separates NumPy draft metrics from native acceptance.

## Read the evidence

For **shadow** require both `complete` and `pass` in `report.json`. Every pair
needs nonempty timed speech, identical text and IDs, token logprobs within
1e-4, matching timestamps when requested, full chunk coverage and verifier
`exact=1 eos=1` at the requested width. A failed warmup or measured pair
suppresses that clip/width's timing summary. Skips, recovery, token caps and
real speculative traces invalidate the comparison. Inspect the per-arm logs.

- `loop_ratio` divides greedy-loop milliseconds by replay milliseconds plus
  draft construction. It omits encoding, prefill and verified confidence
  extraction. Shadow wall time also includes ordinary greedy decoding.
- `draft_ms` includes the CPU independent head or alignment CTC collapse
  and retokenization. Extra alignment projection and readback appear in
  `encoder_delta_ms` (shadow minus baseline). The CTC and head
  `*_loop_ratio_with_encoder_delta` estimates charge only positive encoder
  deltas because paired encoder times are noisy.
- Inspect `draft_exact_chunks`, `draft_tokens`, accepted and proposed tokens,
  corrections and forwards with absolute timings. The held-out report adds
  `heldout.by_width` across the full eligible set. A replay ratio alone
  cannot establish an end-to-end speedup.

## Human references

For optional human WER, provide a UTF-8 JSON object mapping every **eligible
test WAV stem** to its licensed human transcript. For example, the key for
`clips/reader-7.wav` is `reader-7`. Omit excluded rows, training and validation
clips. Duplicate keys, repeated stems, missing or extra keys and references
without words fail validation. Keep human text separate from the teacher IDs.

For the pinned LibriSpeech test-clean and German MLS test sources, use
the local source-aware preparation tool instead of a hand-built map. It
verifies the published source SHA-256, original test row provenance and
speaker partition, and the original selected FLAC digests from the
LibriSpeech archive. MLS text is pinned to the same dataset revision and
the test audio shard pins. No test references are supplied to training.
Before extraction finishes, leave out `--features` to prepare a private
reserve, which is intentionally **not** a usable benchmark reference map.
After the complete feature manifest is available, regenerate the eligible
references and receipt in a new private directory:

```sh
python3 tools/prepare_cohere_spec_references.py \
  --audio-manifest "$AUDIO_MANIFEST" --source "$PUBLISHED_TEST_SOURCE" \
  --language "$DRAFT_LANGUAGE" --features "$FEATURES" \
  --output "$WORK/wer"
```

For English the source is the publisher's `test-clean.tar.gz`; for German
it is the pinned MLS `test/transcripts.txt` (see the [reference preparation
receipt](validation/cohere-spec-human-references-20261230.md)). The
`references.json` contains exactly the eligible WAV stems; the receipt
records source attribution and digest, exact teacher and audio/feature
manifest hashes, eligible/excluded counts, and the reference digest.
Pass both `--references "$WORK/wer/references.json"` and
`--reference-receipt "$WORK/wer/receipt.json"` to the real CPU runner for
an explicit provenance check. Keep these private until rights review
permits distribution. The published audiobook reference is independent
of the teacher IDs but is evaluated with the benchmark's normalized word
metric, not punctuation/casing accuracy.

If your local `HUMAN_BY_ID` JSON maps original audio manifest sample IDs
to human text, this conversion selects eligible rows using the feature
manifest and looks up stems from the original WAV paths.

```sh
python3 - "$AUDIO_MANIFEST" "$FEATURES" "$HUMAN_BY_ID" "$WORK/references.json" <<'PY'
import json
from pathlib import Path
import sys

audio, features, human, output = map(Path, sys.argv[1:])
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

paths = {row["id"]: Path(row["path"]) for row in read(audio)["samples"] if row["split"] == "test"}
texts = read(human)
refs = {}
for row in read(features)["samples"]:
    if row["split"] == "test":
        stem = paths[row["id"]].stem
        if stem in refs:
            raise ValueError("duplicate eligible WAV stem")
        refs[stem] = texts[row["id"]]
if not refs:
    raise ValueError("no eligible test clips")
with output.open("x", encoding="utf-8") as f:
    json.dump(refs, f, ensure_ascii=False)
PY
```

## Real CPU verification

Use the following command for actual output and latency. It loads
`$TRAINED/head.gguf` automatically. Omit `--references` when human text is
unavailable. The report then contains no human WER.

```sh
python3 tools/benchmark_cohere_spec_decode.py \
  --lib "$LIB" --model "$TEACHER" --model-revision "$MODEL_REV" \
  --build-revision "$BUILD_REV" --device-label "$CPU" \
  --training-dir "$TRAINED" --heldout-features "$FEATURES" \
  --heldout-audio-manifest "$AUDIO_MANIFEST" --references "$WORK/references.json" \
  --language "$DRAFT_LANGUAGE" --threads 4 --width 8 \
  --warmups 1 --runs 3 --output "$WORK/verified"
```

The runner accepts one `--width` from 2, 3, 4, 6, 8, 16 or 32. It clears inherited
Cohere settings, loads the CPU model and local head once and alternates
ordinary greedy with `CRISPASR_COHERE_V2_SPEC_DECODE` set only for verified
calls. [Runtime guards](cohere-spec-draft.md#native-integration) require
single-chunk, batch-one, beam-one verbatim CPU decoding without word
timestamps, hotwords, penalties, decoder flash attention, BLAS, multistep
KSTEP, step/graph caches, boundary repair or shadow modes. The teacher decides
each token including EOS and supplies the returned logprobs.

For **real decoding** require both `complete` and `passed` in `report.json`.
Every warmup and measured pair must have one timed speech chunk, equal text,
the exact extracted teacher IDs, finite logprobs within 1e-4, verified EOS
and consistent verifier counts. Skips, invalid drafts, failed verification,
recovery, shadow instrumentation or changed inputs fail qualification. A
legitimate blank draft incurs the full draft and greedy cost. Inspect
`empty_fallback` and `pairs_with_proposals` even when all pairs pass.

- `summary.total_wall_ratio` divides total measured greedy call time by total
  verified call time, including drafting and fallback. Values above one mean
  faster verified calls against this plain CPU baseline. Loading is excluded.
- `paired_wall_ratio` and `paired_decode_ratio` report median and nearest-rank
  p95 across measured pairs. Include absolute `per_call_greedy_ms` and
  `per_call_spec_ms` and the hardware configuration. With few observations,
  p95 can be the maximum. Compare against tuned baselines separately.
- With references, `both_wer` divides total word edits by total reference
  words using the first measured pair per clip. The two arms have already
  passed exact text equality. Scoring uses Unicode NFKC, case folding, curly
  apostrophe normalization and alphanumeric words with internal apostrophes.

## Model-free check

```sh
python3 tests/test_cohere_spec_benchmark.py
python3 tests/test_cohere_spec_holdout.py
python3 tests/test_cohere_spec_decode.py
python3 tests/test_cohere_spec_live_benchmark.py
```

These fixtures exercise parsing, provenance, arm ordering, metrics and failure
paths. Compare real speech by model and language before extrapolating beyond
the [documented pilot](validation/cohere-spec-pilot-20261224.md). Long audio,
other decoder modes, timestamp output and accelerators need separate real
verification coverage.
