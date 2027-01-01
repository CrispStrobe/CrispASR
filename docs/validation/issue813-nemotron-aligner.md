# Issue #813: Nemotron Ultra V2 reference and native CTC groundwork

This is the first implementation step of the PLAN entry for #813, not a
working native Nemotron aligner. The existing streaming RNN-T model is separate.
The capture tool consumes local artifacts; it never downloads audio or models.

## Reference provenance and preparation

Use the [V2 snapshot](https://huggingface.co/17slever17/Nemotron-3.5-ForcedAligner-Ultra-V2/tree/9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1)
including `hybrid_manifest.json`, the six files identified by that manifest,
and `companion/dist/nemotron_fa_ultra-0.7.0-py3-none-any.whl`. Review source and
license/notices before installing. The tool verifies the wheel and manifest Git
blob identities, checkpoint SHA256s, installed Python source bytes and package
version. To prepare the native converter, first capture the exact tensor
inventory and wheel member names/hashes without importing the wheel or
unpickling either `.pt` head:

```sh
python tools/benchmark_nemotron_aligner.py inventory --model /path/to/snapshot \
  --wheel /path/to/nemotron_fa_ultra-0.7.0-py3-none-any.whl --output inventory.json
```

The inventory is not a converter and deliberately does not infer a GGUF tensor
mapping or execute model code. The `.pt` heads require a separate source and
format audit. The next parity capture must retain real frontend, encoder,
timestamp-adapter and CTC outputs, followed by each refinement component.

## Paired corpus

Provide local, pre-cut mono 16 kHz PCM16 WAV groups. Reference times are in
seconds relative to each group, and each line has the words/units in speech
order. Use the same scene/line identities across grouping policies. The
following is an illustrative schema, not actual reporter data:

```json
{
  "schema": 1,
  "cases": [
    {
      "id": "scene1-2p5-group1", "scene": "scene1", "grouping": "2.5s",
      "language": "ja", "audio": "clips/group1.wav",
      "lines": [
        {"id": "line1", "units": ["日本", "語"], "start": 0.1, "end": 0.8}
      ]
    }
  ]
}
```

Reference text is explicitly segmented for upstream Nemotron. The native CLI
still applies its existing tokenizer. Scoring removes Unicode punctuation and
spacing and uses NFKC to project returned words/characters onto the same lines.
It requires the entire normalized content in order, rejects unmeasurable line
cuts, invalid or nonmonotone intervals, and omits zero-duration line predictions.
It does not invent timestamps for unmatched text. Report coverage with the
common-denominator statistics; an empty common cohort has null errors.

## Capture

In a reviewed environment with the pinned installed wheel:

```sh
python tools/benchmark_nemotron_aligner.py nemotron --manifest corpus.json \
  --model /path/to/snapshot --wheel /path/to/nemotron_fa_ultra-0.7.0-py3-none-any.whl \
  --device cuda:0 --mode v2 --output nemotron-v2.json
python tools/benchmark_nemotron_aligner.py nemotron --manifest corpus.json \
  --model /path/to/snapshot --wheel /path/to/nemotron_fa_ultra-0.7.0-py3-none-any.whl \
  --device cpu --mode original --output nemotron-original.json
```

The `v2` arm requires a BF16-capable CUDA device, requests hybrid refinement and
both heads, and records the request, **not an independently confirmed active
hybrid path**. Confirm runtime dtype, selection and repair before accepting a
full-V2 result. The `original` arm requests `hybrid=False` with both heads.

For native Qwen base and head arms, use the same binary and same F16 base:

```sh
python tools/benchmark_nemotron_aligner.py crispasr --manifest corpus.json \
  --binary build/bin/crispasr --model qwen3-forced-aligner-ultra-f16.gguf \
  --cpu --output qwen-base.json
python tools/benchmark_nemotron_aligner.py crispasr --manifest corpus.json \
  --binary build/bin/crispasr --model qwen3-forced-aligner-ultra-f16.gguf \
  --head ultra-local-head.gguf --cpu --output qwen-head.json
python tools/benchmark_nemotron_aligner.py score --manifest corpus.json \
  --arm qwen-base qwen-base.json --arm qwen-head qwen-head.json \
  --arm nemotron-v2 nemotron-v2.json --output paired.json
```

Use the same procedure with Q8_0 and the other original baselines, naming each
arm separately. Capture hashes all audio and input definitions; the scorer
rejects captures from different inputs. Failed captures retain error records
and return nonzero. The report retains per-line pairs, exact common counts,
individual coverage, MAE, p95, within-250-ms and over-500-ms counts for both
ends, per-scene results and failure reasons. It does not infer statistical
significance. Native capture also counts the collapse-warning string.

Wall times are recorded per clip, but native CLI includes subprocess/model
startup on each clip while upstream keeps its model resident and reports load
time separately. Linux/macOS process peak RSS and the native children's peak
RSS are recorded with their different scopes. Torch's peak allocated CUDA
bytes are recorded for that runtime only. These are not matched end-to-end speed/memory measurements. A
separate resident native measurement and comparable peak process/device
memory measurements remain necessary.

## Native label grouping

`ctc_forced_align_word_spans` in `src/align.{h,cpp}` reuses the established
label-based Viterbi implementation. It takes raw row-major scores and explicitly
tokenized word ID sequences, validates the matrix, finite scores, nonblank IDs,
nonempty words and minimum frame count (including repeated IDs across word
cuts), then groups the measured label spans into one half-open frame span per
word. No model-specific tokenizer, speaker handling or time interpolation is
introduced. This is a usable CPU component for the planned 40 ms timestamp
adapter, not confirmation of upstream Nemotron CTC parity.

## Local validation and outstanding gates

Seven model-free Python controls exercise Japanese word/character projection,
correct paired denominators, missing/zero intervals, malformed capture identity,
raw failure retention, audio provenance and Safetensors header inventory. A
standalone native test links the actual shared `src/align.cpp` and passes under
UBSan for grouped paths, repeated IDs, invalid/short inputs and nonfinite scores.
Both controls are registered in the existing CTest unit tier.

Source base: `cae8167d481a716913a4a0d4f1ab04f1c63b0dbc` (plan PR #819).
The model files, Japanese reporter corpus, CUDA reference, full CMake build and
upstream package execution were not available in this local check. Native
acoustic encoder/CTC model conversion, tokenizer parity, intermediate capture,
boundary refinement, dispatch, bindings, quantization and real-model acceptance
remain open. Do not register an unsupported model or claim #813 resolved.

## Intermediate reference capture

`tools/ci-heavy/issue813_reference.py` adds a separate model-parity fixture
capture. Run its `inventory` subcommand with the verified wheel to inspect
Python class/function names without importing the package. The
`issue813-reference.yml` workflow first verifies and inventories the exact
checkpoint without executing model code, then separately runs CPU Original on
the dedicated hosted job with read-only repository permissions and no checkout
credentials. A source-symbol inventory is not a full security or license audit;
review the companion before installing it on a persistent host.

On a reviewed installation and with a local speech fixture, provide a JSON
array of the exact presegmented transcript units:

```sh
python tools/ci-heavy/issue813_reference.py capture --model /path/to/snapshot \
  --wheel /path/to/nemotron_fa_ultra-0.7.0-py3-none-any.whl \
  --audio /path/to/speech.wav --units-json units.json \
  --device cuda:0 --mode v2 --output-dir v2-reference
```

For the Original CPU reference, set `--device cpu --mode original`. The output
contains module call names, output shapes, dtypes, devices, selected finite
activation arrays in NPZ, actual word intervals, exact artifact hashes, and
exceptions. `--stages` and `--max-mib` control capture selection and storage
budget; FP16/BF16 activations are widened to FP32 without changing their values.
Trace instrumentation affects runtime, so capture time is not a speed benchmark.
Only registered module outputs are automatically observed; functional steps,
lazy modules, semantic stage coverage, hybrid selection and repair activation
require source-specific audit. The enhanced capture observes entry into the
pinned Hybrid.align method and checks BF16 and both heads; complete semantic
stage coverage remains separate. A successful discovery capture does not
by itself certify the full V2 path. No reporter corpus accuracy can be inferred
from the repository's English speech fixture.

## First real inventory and reference conversion

[Hosted inventory run 52834783534](https://github.com/CrispStrobe/CrispASR/actions/runs/52834783534)
downloaded and verified all eight pinned files. The successful static inventory
found 893 main-checkpoint tensors, 35 Start Local Head tensors and 15 End Local
Head tensors. The encoder has 128-wide per-head Q/K norm weights, whereas
the timestamp adapter uses 80-wide, confirming these are distinct transformer
configurations. The 632,302-byte SentencePiece protobuf is embedded in the
checkpoint. The wheel's package metadata lists torch, numpy, scipy, safetensors,
sentencepiece, soundfile, huggingface-hub and numba; no separate package license
was declared in that metadata. The checkpoint card declares OpenMDW-1.1.

The experimental `models/convert-nemotron-fa-reference-to-gguf.py` converter
uses this actual inventory to validate the plain-text acoustic tensor shapes
and includes both local heads. It preserves tensor values (BF16 widened to
FP32, original F32 kept unchanged), stores the embedded tokenizer bytes intact,
and verifies every stored tensor on reading the GGUF back. It deliberately
uses the non-runtime architecture `nemotron-fa-reference`. It omits the
diarization branch and does not load either PyTorch Dense Boundary/Fusion file.
This is a lossless reference bundle, not a compatible product model; the
native graph, tokenizer semantics, head feature extraction and fusion/repair
are not implemented yet.

The first hosted run was inventory-only: no acoustic inference, activation
arrays or timestamp comparisons were performed on that run. The follow-up
workflow runs the converter check and Original CPU reference separately.
The CUDA BF16 full-V2 path and paired Japanese accuracy remain outstanding.

## Real Original CPU reference receipt

[Run 52835490949](https://github.com/CrispStrobe/CrispASR/actions/runs/52835490949)
successfully executed the pinned 0.7.0 companion on the repository's 11-second
JFK fixture. The 22-word transcript was preserved in order; the trace captured
11 finite activation arrays totaling 31,155,064 uncompressed bytes, including
the 128-by-1101 mel, 1280-by-138 encoder states, 1280-by-276 CTC adapter states,
276-by-23863 CTC scores and Start Local Head outputs. A second successful
reference/conversion job, [52835719002](https://github.com/CrispStrobe/CrispASR/actions/runs/52835719002),
retained the publicly released companion/configuration with the audit artifact.
The source was reviewed against the pinned wheel hash
`3ebb66bbd23bb3fbfb9cdaf132d153473a6e1fb895566f20d833718eb8121569`.

The converter's real GGUF round trip checked 582 tensors (532 acoustic/tokenizer
and 50 local-head tensors), 2,751,274,944 stored bytes, SHA256
`103a06c23f08f7ad3ff76965bed07fdb327ad780a507045b0477e2bc977c3941`.
This reference conversion intentionally excludes Dense/Fusion and does not
claim a usable product architecture.

Source audit of pinned `minimal_audio.py`, `minimal_encoder.py`,
`attn_patches.py`, `lite_model.py`, `minimal_ctc.py`, `ctc.py`, `runtime.py`
and `hybrid.py` established the precise plain-text contract: centered 512 FFT
and 400-sample checkpoint Hann, 160-sample hop, preemphasis 0.97, log-add guard
2^-24, separate unbiased per-feature normalization, valid length floor, stack
eight frames in 30-second independent encoder chunks. Encoder has ten heads
with 128-wide Q/K normalization and adapter has sixteen heads with 80-wide
Q/K normalization; both rotate half the head with split-half RoPE. The CTC
bridge upsamples by two via stride-two transposed convolution, applies two
transformer blocks and residual scale, operates on 500-frame core windows
with 50 left/right context, then crops log probabilities to the audio grid.
The standalone SentencePiece space token participates in Viterbi but is excluded
from each coarse word start. Source-derived implementation details are from
the pinned companion, including Apache-2.0 NVIDIA NeMo adaptations identified
by its SPDX notices.

`src/nemotron_fa_frontend.*` implements the checked native log-mel,
normalization and feature-stacking portion. `src/nemotron_fa_ctc.*` implements
bounded coarse word/label paths over supplied emissions and explicit source
word cuts, reusing native shared CTC DP. Model-free controls pass optimized and
UBSan builds. The enhanced capture records real functional stacked mel,
cropped log probabilities, tokenized IDs, first-content cuts and Original token
paths. Its hosted probe checks native stage errors against the captured
upstream arrays and exact token/word frame spans. Full encoder/adapter
inference and learned refinement remain unimplemented; this is not yet a
native model parity result. The full V2 CUDA BF16 and Japanese benchmark gates
remain open.

## Native parity receipt

[Run 52837245974](https://github.com/CrispStrobe/CrispASR/actions/runs/52837245974)
successfully captured 54 finite activation arrays (87,603,120 uncompressed
bytes), including all encoder/adapter transformer blocks and the End Local
Head, and executed the native stage probe. The numerical probe succeeded:

| Stage | MAE | Maximum absolute error |
| --- | ---: | ---: |
| Log mel | 1.505473e-6 | 2.384186e-4 |
| Normalized mel | 1.286992e-6 | 1.893342e-4 |
| Stacked mel | 1.283495e-6 | 1.893342e-4 |

The probe required MAE at most 5e-5 and maximum absolute error at most 2e-3.
Native CTC matched every upstream token span (35/35) and coarse word span
(22/22) exactly on the same captured CTC log probabilities. The reference
metadata, token/word paths, stage hashes and measured probe result are
preserved in [issue813-reference-jfk.json](issue813-reference-jfk.json).
Raw activations remain in the hosted artifact and can be regenerated by the
workflow (14-day artifact retention). This run failed only the subsequent
formatting check; its exact clang-format patch was applied and the optimized
local controls rerun. These are native frontend and emission-to-path results,
not full encoder/decoder or V2 runtime parity.

For independent Japanese implementation coverage, the hosted workflow also
selects a specific speech fixture from
[Google FLEURS Japanese development data](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)
(CC BY 4.0, pinned revision and exact TSV Git blob checked), with explicit
presegmented text verified against the dataset transcript. The source audio
hash and unit list accompany its separate capture. It is an implementation
parity fixture, not a reconstruction of the reporter's seven drama scenes,
and contains no independently annotated word or subtitle boundary times.

## Native acoustic base follow-up

The internal `nemotron-fa-core` now contains the Original F32 32-block
encoder, two-block timestamp adapter, stride-two transposed convolution,
residual CTC projection and audio-grid crop. `nemotron-fa-gguf` uses the
shared GGUF loader and GGML CPU matrix multiplication, validating the pinned
architecture/revision and tensor types/shapes. This is intentionally not
registered with product model dispatch. Local model-free controls passed
optimized and UBSan builds (independent NumPy small transformer, parallel
repeatability, convolution orientation, stable log-softmax, window geometry
and malformed inputs). Actual checkpoint parity is gated by
`issue813_acoustic_probe.py`: all 41 observed tensors, strict CTC numerical
checks and exact native coarse token/word paths for English and Japanese.
Reference token IDs are still supplied by the upstream tokenizer. The real-checkpoint results follow below.
Multi-window real speech, native tokenizer and all learned refinement,
CUDA BF16 Hybrid and production dispatch remain outstanding.

Additional local controls: the fixed-width synthetic end-to-end path checks all
41 stage callbacks, hidden/CTC shapes and normalized logits, including a failure
that must clear partial results. The expanded controls pass strict optimized
compilation and ASan/UBSan (LeakSanitizer disabled because this sandbox cannot
run it). The GGUF loader uses the shared CPU backend shim; both static and
`GGML_BACKEND_DL` translation units compile against the currently available
fork headers. This header check is not a substitute for the pinned hosted build.
See [PR #821](https://github.com/CrispStrobe/CrispASR/pull/821) for gate status.

## Real-checkpoint native acoustic parity (2026-12-30)

[Hosted run 52846394116](https://github.com/CrispStrobe/CrispASR/actions/runs/52846394116)
verified the exact public checkpoint revision (Original CPU F32), including
the GGUF converter and direct native PCM-to-log-probability path. All 41
stage comparisons passed on each of two fixtures (82 total), and all token
and word frame spans matched using the native CTC emissions. The test target
built and its control passed. The job failed only the subsequent formatting
check; the exact emitted clang-format patch was applied, and the optimized
local control passed again.

| Fixture | Stage checks | CTC log-prob MAE | Max absolute log-prob error | Frame argmax | Exact token spans | Exact word spans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English JFK | 41/41 | 4.223734e-6 | 4.816055e-5 | 276/276 | 35/35 | 22/22 |
| Japanese FLEURS | 41/41 | 5.584696e-6 | 6.103516e-5 | 240/240 | 46/46 | 14/14 |

Full measured receipts: [English](issue813-acoustic-jfk.json),
[Japanese](issue813-acoustic-ja.json), [Japanese fixture provenance](issue813-japanese-provenance.json).
The raw source and activation artifact SHA-256 is
`6116cde435227f611ab21034f189324930ff87a489931ecc1f76e243a4ab9b06`.
These are Original acoustic-base and coarse-alignment parity results with
**reference tokenizer IDs**, not full Ultra V2 or independent timing accuracy.

## Native tokenizer follow-up

The optional `CRISPASR_NEMOTRON_FA_TOKENIZER=ON` target loads only the exact
632302-byte SentencePiece protobuf from the reference GGUF with the shared
CPU backend/filtered loader. It uses native libsentencepiece for the model,
ICU NFKC and Unicode L/N/M categories, Python-compatible whitespace rejection,
curly apostrophe folding, boundary trimming and exact wordwise/full-transcript
ID agreement. The standalone spacing token stays in the coarse DP but not the
word start. Failure is transactional and preserves the original units. The
option is OFF by default and fails configure explicitly if its dependencies
are absent; no approximate fallback or runtime dispatch is enabled.

Local strict and ASan/UBSan controls pass for explicit-unit IDs/cuts and
Unicode cleaning (LeakSanitizer disabled in sandbox). Actual ICU 76 linked
against its matching public headers passes an exhaustive sweep of 149251
assigned non-private Unicode 15.0 Python scalars and 10000 seeded combined
units against the pinned companion's `clean_word`, with zero mismatches.
The tokenizer/GGUF translation unit also compiles against SentencePiece
0.1.99 and available ggml headers in static and dynamic-backend modes. Native
SentencePiece linkage/model parity still requires the hosted gate; the
local header check is not a real checkpoint result.

Hosted controls will record the reference Python Unicode and ICU versions,
compare every assigned non-private reference Unicode scalar and combined units,
compare multilingual, punctuation, whitespace, invalid UTF-8, repetition and
normalization cases against actual checkpoint SentencePiece, and then use
**native tokenizer IDs and cuts** with native acoustic log-probabilities for
English/Japanese coarse CTC parity. No claim is made for UCD additions absent
from the reference Unicode version, untested audio/window combinations, full
refinement, CUDA Hybrid, or production dispatch.
