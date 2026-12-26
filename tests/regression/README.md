# Per-backend regression tests

These tests guard against silent behavioural regressions by running
each registered backend's GGUF under test against:

1. A **pinned expected transcript** — zero-WER normalized match by default
   against a known-good capture or a pinned independent model reference. Catches greedy-decode
   divergences (e.g. issue #88), tokenizer changes, sample-rate
   handling drift.
2. The **per-stage diff harness** — cosine similarity of every
   diff-tested stage (encoder output, mel, intermediate captures)
   against a pre-computed Python-reference dump. Catches numerical
   regressions even when the transcript happens to land on the same
   string.

For entries with `transcript_reference`, the driver first verifies the SHA256
of the frozen CTC logits, sample and pinned upstream vocabulary, then decodes
CTC with repeat collapse followed by blank removal. The expected transcript
must match that independent decode before native inference is checked.
`data2vec-base` uses this guard: its original Python model also inserts `A`
after `AND SO`. Its Q4 fixture allows at most one word error over the original
23-word reference (WER <= 1/23). Controlled same-host CPU-profile tests show Q4
retains this `A` on AVX2 and drops it on AVX-512; F16 retains it under both.
`require_exact_diff_transcript: true` requires the existing F16 `diff_gguf` to
pass a separate zero-WER transcript check against that same independent target,
in addition to the unchanged stage thresholds. Both normal and Kaggle drivers
apply these controls; F16 diagnostics have their own `transcript-f16` label.
Missing model/reference controls fail before downloads. The separate human
reference still reports 4.55% WER as an accuracy advisory. Weights and decoder
are unchanged. [Retained controls](../../docs/historical/data2vec-avx512-controls-2026-10-28.json).
The previous target was a native Q4 capture from July, not the Python reference.

## Forced aligners (`align_backends`)

Each aligner entry runs `crispasr --align-only -am <pinned GGUF> -f <sample> --ref-text <ref_text> --align-format json`. It then compares the word list with `expected_words`. The normalized words must be identical, and every start/end must fall within `tolerance_s`. `expected_source` records where the expected words came from. Prefer an upstream reference over a native capture.

| Entry | Expected words from | Tolerance |
|---|---|---|
| `qwen3-forced-aligner-0.6b-f16` | upstream `qwen-asr`, `Qwen/Qwen3-ForcedAligner-0.6B` F32 | 0.081 s (one 80 ms class) |
| `qwen3-forced-aligner-ultra-f16` | upstream `qwen-asr`, Ultra base `765dc1d7` F32 | 0.081 s |
| `canary-ctc-aligner-q4_k` | native capture (no NeMo reference yet) | 0.081 s |

Add an aligner by appending an entry, then listing its name in `nightly_matrix.json`. If its sources don't start with the backend id, map them in `ALIASES` in `tools/regression_select.py`. `test_driver_smoke.py` validates the schema, and `test_regression_select.py` checks that aligner sources select these entries.

## Why pin everything

Two failure modes the regression infra protects against:

1. **HF upstream re-quantise.** A maintainer re-runs the quantiser
   on the source weights and pushes a new GGUF to the same repo
   path. Users who download fresh suddenly get a different file;
   the regression test silently changes verdict. **Fix:** each
   GGUF entry pins an HF revision SHA in `manifest.json`. The CI
   downloads exactly that revision.
2. **Reference-dump drift.** Re-running `tools/dump_reference.py`
   on a newer NeMo / transformers / torch can produce slightly
   different numbers (FP order-of-summation, casting heuristics).
   **Fix:** reference dumps live in `cstr/crispasr-regression-fixtures`,
   pinned to a specific revision in `manifest.json`'s `fixtures`
   block.

This was prompted by the ggml-assertion-hardening incident
(see LEARNINGS.md / issue history) where a silent upstream behaviour
change cascaded into user-visible regressions.

## Layout

```
tests/regression/
├── manifest.json    # per-backend pins: GGUF revision + fixture path + expected transcript + cos thresholds
├── run_one.py       # driver: downloads pinned GGUF + ref, runs crispasr + crispasr-diff, asserts
└── README.md
```

Sample WAVs live in `samples/` (already in-repo).

Granite Speech5 uses a separate hosted CPU job in `regression.yml`, with release
and reference content pins in `granite5.json`. Its adapter,
`tools/ci-heavy/granite5_regression.py`, reuses the full acceptance checks:
frontend stages, teacher/pipeline logit cosine and magnitude, exact prompt and
both decoder token sequences, repeated renamed-file C ABI Sessions and CLI text
for the original punctuation/capitalization instruction. It also checks the
legacy raw-task words. Only the explicitly qualified published profiles run;
the initial release included F16, with a separately qualified mixed Q4_K recipe
added after full CPU and actual CUDA acceptance. Q8_0 remains excluded after
failing the CUDA magnitude gate.
The retained original F32 reference is verified by SHA-256; it is not rebaked.
The generic Granite frontend diff does not exercise these decoder gates.
Changes to the runtime, binding, quantizer, converter or Granite5 validators
select this job; scheduled/manual regression runs always include it. Its CPU
receipt does not establish CUDA acceptance. Real GPU validation remains a
separate Kaggle run using the prebuilt, source-matched validation capsule.

The reference-dump archives (`ref.gguf` containing encoder_output +
mel_spectrogram + per-layer captures) live in the HuggingFace repo
[`cstr/crispasr-regression-fixtures`](https://huggingface.co/cstr/crispasr-regression-fixtures)
under `<backend>/<sample-stem>/ref.gguf`.

## Running locally

Install the driver dependencies (`huggingface_hub`, `numpy`, `gguf`), then build:

```bash
cmake -S . -B build-ninja-compile \
    -DCMAKE_BUILD_TYPE=Release \
    -DCRISPASR_BUILD_EXAMPLES=ON
cmake --build build-ninja-compile --target crispasr-lib crispasr-diff
```

Run one backend:

```bash
BUILD_DIR=build-ninja-compile tests/regression/run_one.py parakeet-tdt-0.6b-ja
```

Run all backends:

```bash
BUILD_DIR=build-ninja-compile \
  jq -r '.backends[].name' tests/regression/manifest.json | \
  xargs -I{} tests/regression/run_one.py {}
```

Env knobs (see `run_one.py` docstring for the full list):

- `WORK_DIR` — staging directory for HF downloads. Default: a
  tempdir, cleaned on exit. Set to a persistent path on
  `/Volumes/backups/...` to avoid re-downloading between runs.
- `KEEP_WORK=1` — keep the staging dir for debugging.
- `CRISPASR_BIN` / `DIFF_BIN` — override binary paths entirely.

## CI

`.github/workflows/regression.yml` runs nightly at 04:00 UTC
(`workflow_dispatch` also available). A job builds the CLI + diff binary
once and tests up to six backends with it (`run_group.sh`): each downloads
its pinned artifacts from HF, asserts both transcript and diff thresholds,
and frees its disk space before the next one starts. A failed backend
doesn't stop the others; the end of the log names every backend that
passed or failed.

## Fast-track: transcript-only entry (`skip_diff`)

If you have a pinned GGUF and a known expected transcript but the Kaggle
rebake hasn't run yet, add the backend with `"skip_diff": true`:

```json
{
  "name": "my-backend",
  "backend_id": "my-backend",
  "skip_diff": true,
  "gguf": { "repo": "cstr/my-backend-GGUF", "revision": "<sha>", "file": "model.gguf", "approx_size_mb": 400 },
  "fixture_sample_path": "my-backend/sample/audio.wav",
  "expected_transcript": "The quick brown fox."
}
```

**Do not** include `fixture_ref_path` or `diff_thresholds` — the smoke
test enforces their absence. The nightly matrix will run the transcript
check immediately; once the Kaggle rebake produces a `ref.gguf`, remove
`skip_diff` and fill in the full fields.

## Gating every captured stage (`stage_threshold_default`)

`diff_thresholds` gates the stages it names; a declared stage missing from the
harness output fails the regression. Unlisted optional stages do not become
mandatory. crispasr-diff also captures
per-layer and conv-snapshot stages (`encoder_layer_*`, `pre_enc_c*`, …);
without a default these only print `INFO` and can drift arbitrarily.
Set `"stage_threshold_default": 0.998` to gate every captured stage that
has no explicit threshold, and `"advisory_stages": ["pre_enc_c"]` (name
prefixes) to keep specific stages ungated while they are being fixed.
Pick the default from measured nightly minima, with some margin, and
record them in `stage_threshold_note`.

## Which backends run when

`tests/regression/nightly_matrix.json` is the nightly/dispatch list.
Push to main and PRs run only the backends the changed files can affect
(`tools/regression_select.py`); shared code (src/core, ggml, CLI plumbing,
this directory) selects a small core set, and docs-only changes select none.
Manifest entry changes additionally select each affected nightly backend by
comparing its complete ASR/TTS entry at the Git diff base and head. If those
snapshots cannot be compared, all nightly entries run; changing the nightly
list itself also runs the full list. A transcript or fixture-hash correction
therefore exercises its own model even when no runtime source changed.

## Transcript tolerance (`transcript_tolerance`) — opt-in WER/CER

By default the transcript check is byte-for-byte exact — no tolerance.
Most backends have deterministic greedy decode and reproduce their
captured transcript bit-perfectly across runner upgrades.

A few backends (currently `glm-asr-nano`) have LLM-style decoders that
tie on score-boundary punctuation/case choices — `you. Ask` vs
`you, ask` is the same English with a 1e-7 softmax-score difference
underneath. The encoder + mel diff checks both stay at `cos=1.000`
(model weights identical) but the decoded transcript shifts a comma.

For such backends, add a `transcript_tolerance` block to opt into a
relaxed metric:

```json
{
  "name": "glm-asr-nano",
  ...
  "expected_transcript": "And so, my fellow Americans, ask not ...",
  "transcript_tolerance": {
    "cer_max": 0.02,
    "wer_max": 0.05
  }
}
```

Semantics:

* **Byte-equal fast path runs first.** If `actual == expected`, the
  check passes with no metric computation. No change in behaviour for
  backends without the field.
* **On byte-equal failure**, if `transcript_tolerance` is set, compute
  CER (Levenshtein over characters / `len(expected)`) and WER
  (Levenshtein over whitespace-split tokens, after lowercasing +
  stripping ASCII punctuation, / word count). Pass if BOTH are at or
  under their maxes.
* **`cer_max`** counts every character difference (case, punctuation,
  spacing). Sensitive to cosmetic drift.
* **`wer_max`** is the industry-standard ASR metric: ignores
  punctuation + case so it reflects semantic word substitution.
  Catches real regressions (missing/wrong words, language confusion)
  without firing on commas.
* **Per-backend opt-in.** Backends without the field keep the strict
  byte-equal bar.

Recommended starting values: `cer_max: 0.02`, `wer_max: 0.05`. Tune
downward as the backend matures.

If a model is undecided between two words, so that the CPU decides, list the
other transcript in `accepted_transcripts` instead. It must match in every
word; anything else still fails. Note the measured margin next to it. The
full-precision control (`require_exact_diff_transcript`) ignores the list.

## TTS->ASR roundtrip (`tts_backends`)

The standard manifest backends are ASR-only. Silent TTS regressions
(e.g. the voxcpm2 BF16 noise generation bug in `a2324c59`) wouldn't
trip the encoder/mel diff harness — the audio comes out *different*,
not corrupted. To catch them, the `tts_backends` section adds a
TTS→ASR roundtrip:

```json
"tts_backends": [
  {
    "name": "kokoro-82m-en",
    "backend_id": "kokoro",
    "gguf": {
      "repo": "cstr/kokoro-82m-GGUF",
      "revision": "<sha>",
      "file": "kokoro-82m-q8_0.gguf",
      "approx_size_mb": 90
    },
    "voice": {
      "repo": "cstr/kokoro-voices-GGUF",
      "revision": "<sha>",
      "file": "kokoro-voice-af_heart.gguf"
    },
    "tts_phrase": "The quick brown fox jumps over the lazy dog",
    "roundtrip_asr_backend": "parakeet-tdt-0.6b-en",
    "wer_max": 0.10
  }
]
```

What `run_one.py` does for a TTS entry:

1. Download the TTS GGUF + the voice GGUF at their pinned revisions.
2. Download the ASR ground-truth model — `roundtrip_asr_backend`
   references an existing entry in `manifest.backends` (typically
   `parakeet-tdt-0.6b-en` — high-accuracy English ASR with
   ~0% baseline error on clean read speech).
3. Synthesize `tts_phrase` via the TTS backend's `--tts` flow.
4. Transcribe the synthesised WAV with the ASR backend.
5. Compute WER (lowercase + strip ASCII punctuation), assert
   `wer ≤ wer_max`.

Voice-cloning entries can also set `"speaker_conditioning": {"min_delta": 0.02}`.
This requires a WAV `voice` and Resemblyzer in the isolated validation environment.
The driver synthesizes an unconditioned control with the same phrase and seed,
then requires cosine(clone, reference) - cosine(control, reference) > `min_delta`.
Missing dependencies and short/silent audio fail this requested gate. Set
`baseline_backend` inside this block when an explicit generic TTS alias is needed
for the unconditioned arm. Content WER remains a separate gate; speaker movement
alone does not establish intelligible speech.

`wer_max` recommendations (start tight, loosen if needed):

* `0.05` — high-quality English TTS on a clean pangram (kokoro, orpheus
  EN, qwen3-tts EN). Kokoro 82M Q8_0 routinely lands at WER 0.0.
* `0.10` — default headroom for prosody artefacts + parakeet's
  ~0% baseline drift across runner-image upgrades.
* `0.15-0.20` — heavier TTS backends, multilingual cases, or backends
  that emit additional cosmetic content (`.` insertions, prosody
  markers stripped post-ASR).

Why per-backend rather than a single global threshold? Voice quality
varies enormously across backends; a 5% bar that's strict for kokoro
would be impractical for vibevoice on long-form text.

Naming convention: `<tts-backend-id>-<voice-or-variant>`, e.g.
`kokoro-82m-en` (kokoro 82M + English voice), `orpheus-tara-en`.
`run_one.py` dispatches on the name across both lists, so TTS entries
must not collide with ASR entry names — `test_driver_smoke.py`
enforces this.

## Adding a new backend (full diff entry)

1. **Dump the reference** on a known-good commit:

   ```bash
   HF_HOME=/Volumes/backups/ai/huggingface-hub \
   TRANSFORMERS_OFFLINE=1 \
   python tools/dump_reference.py \
     --backend <name> \
     --model-dir <hf-id-or-local-path> \
     --audio samples/<sample>.wav \
     --output /Volumes/backups/ai/crispasr-regression/<backend>/<sample-stem>/ref.gguf
   ```

   `--backend <name>` must match an entry in
   `tools/dump_reference.py`'s `REGISTERED_BACKENDS`. The dump captures
   whatever stages the reference module declares (see
   `tools/reference_backends/<backend>.py`).

2. **Run crispasr** on the same `(GGUF, sample)` pair, manually
   sanity-check the transcript, and lock that string as the
   expected.

3. **Run crispasr-diff** and read the cos_min values for each
   stage. Set the per-stage threshold in `manifest.json` to the
   measured cos_min minus a small safety margin (`0.001` is
   reasonable for `cos_min ≥ 0.999`; looser for known-divergent
   stages like mel preprocessing).

4. **Upload the ref.gguf** to `cstr/crispasr-regression-fixtures`
   under `<backend>/<sample-stem>/ref.gguf`. Use
   `hf upload-large-folder` for resumable uploads (see
   `.claude/CLAUDE.md` for the playbook). Capture the resulting
   commit SHA and update `fixtures.revision` in `manifest.json`.

5. **Look up the GGUF revision SHA** for the model under test:

   ```bash
   curl -s "https://huggingface.co/api/models/<repo>" | \
     python -c "import json,sys; print(json.load(sys.stdin)['sha'])"
   ```

   Put it in the backend's `gguf.revision` field.

6. **Verify locally** with `tests/regression/run_one.py <name>` —
   should pass at the current commit. Commit `manifest.json` (and
   any new sample WAV in `samples/`) on the same branch.

## CI secrets

The nightly regression workflow needs one GitHub secret:

- **`HF_TOKEN`** — a HuggingFace read token (no write scope needed).
  Without it, 29 concurrent runners hit anonymous rate limits (HTTP 429).
  Set via: Settings → Secrets and variables → Actions → New repository secret.
  The token is passed as `HF_TOKEN` env var; `huggingface_hub` picks it up
  automatically. `run_one.py` also retries with exponential backoff on 429.


The extended workflow reports its coverage outcome in the run summary and a
separate coverage job. A queue-deferred schedule explicitly reports zero
backends tested; it is not a passing model regression. A selected matrix must
finish successfully, otherwise coverage fails. The selected backend count and
list are recorded in the summary; the coverage job also emits machine-readable
`outcome` and `selected_count` outputs.

### Local VibeVoice clone quality tests

`vibevoice-clone-1.5b-live` and `vibevoice-clone-7b-live` are serial, opt-in
CTest checks. Configure `CRISPASR_VIBEVOICE_CLONE_15B_MODEL` and/or
`CRISPASR_VIBEVOICE_CLONE_7B_MODEL`, plus `CRISPASR_VIBEVOICE_CLONE_REFERENCE`
(a local owned/synthetic PCM16 WAV; preferably 5–10 seconds), and
`CRISPASR_VIBEVOICE_CLONE_ASR_MODEL`. The recognizer backend defaults to
`parakeet`; override `CRISPASR_VIBEVOICE_CLONE_ASR_BACKEND` for another local
recognizer. Resemblyzer must be installed in the isolated Python environment.
No models or dependencies are downloaded by these tests.
Use only owned/synthetic fixtures. The test passes `--i-have-rights` for cloning
and, in requested-only mode, `--accept-marking-responsibility`; the operator is
responsible for those CLI attestations and external marking of those fixtures.

Run `ctest --test-dir BUILD -R '^vibevoice-clone-.*-live$' --output-on-failure`,
or `tests/test-vibevoice-base-clone.sh --size 7b --crispasr BUILD/bin/crispasr
--output-dir OUTPUT`. The existing `--keep-files` option remains supported;
without an explicit output directory it prints and retains a temporary directory.
`CRISPASR_BIN` also overrides the binary. Unset required
inputs skip with code 77; invalid explicitly configured inputs fail.

Each test runs two separate modes with the same new sentence and seed:

- `default`: unconditioned baseline expects the requested sentence; the clone
  expects the complete spoken disclosure (“This audio was generated by artificial
  intelligence.”) followed by the requested sentence. The CLI default is retained.
- `requested-only`: both arms explicitly use `--no-spoken-disclaimer` and
  `--accept-marking-responsibility`, and expect only the requested sentence.

Each mode transcribes both complete WAVs and requires WER ≤ 0.25 for both,
plus its own speaker cosine(clone, reference) − cosine(baseline, reference)
> 0.02. The default-mode speaker metric includes the full disclosure and gap;
the requested-only metric provides a separate same-text comparison. Both modes
must pass. No speech is stripped, cropped, or excused from the content score.
Override `CRISPASR_VIBEVOICE_CLONE_WER_MAX`,
`CRISPASR_VIBEVOICE_CLONE_MIN_SPEAKER_DELTA`, and
`CRISPASR_VIBEVOICE_CLONE_TEXT` for a measured local fixture. Use a sentence
different from the reference recording. `result.json` retains separate `modes`
results with expected and raw transcripts, WERs and speaker scores. Each mode's
subdirectory retains complete WAVs, ASR text and stdout/stderr logs. CTest retains
these in its binary directory. A skipped test establishes no model-quality result.
