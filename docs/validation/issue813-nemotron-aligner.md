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
still require source-specific audit. A successful discovery capture does not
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
