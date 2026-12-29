# Granite Speech 5 TurboCTC CPU qualification

This standalone library implements the multilingual IBM 470M TurboCTC encoder and greedy
CTC decoding on CrispASR's ggml submodule. It runs only in the SPEC-08 tests. It does
not change the product ABI, model registry, or the default greedy transcription path.

The graph consumes stacked log-mel and delta features, runs 16 Conformer blocks with
128-frame local Shaw attention, downsamples in the first two blocks and feeds back
the tied CTC posterior after block eight. The GGUF tokenizer supplies the special
token types and byte fallback alphabet. The CPU loader repacks eligible linear weights
when available. Relative position tables must stay in their ordinary layout for
`get_rows`. The model, backend and graph allocation arena remain resident.
A single handle processes one clip at a time. Use 16 kHz mono float PCM from
1,120 through 560,000 samples.

## Inputs and licences

- [IBM Granite Speech 5 TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/tree/1dd23f46f6d4e6eae2531982ba2e33220086dd97)
  and the [vladers multilingual conversion](https://huggingface.co/vladers/granite-speech-5.0-470m-turboctc-GGUF/tree/88845afaa7beadca4b9ec545df0dd7332349ab88)
  declare Apache-2.0. Only the exact Q8_0 file is tested. The Python entry points verify
  the checkpoint hash before handing its path to the test library.
- The [#754 probe](https://github.com/CrispStrobe/CrispASR/tree/ba9e624d5c69228d720cf6f4e3212377b2fdc1a4/tools/spec-granite-native)
  builds MIT transcribe.cpp separately. No third-party implementation or model weights
  are copied into this graph. The reference stays in its own process.
- See the [external draft receipt](../../docs/validation/spec-external-cpu-20261224.md)
  for Qwen, Cohere and the JFK and German test inputs. Additional speech comes from
  [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)
  under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The input conversion
  stores the float WAVs as PCM16. Reports record the original and converted identities.

## Running

Start from a recursive checkout on Linux. The [focused workflow](../../.github/workflows/spec-granite-ggml.yml)
has the complete acquisition, build, and verification commands. Model-free controls
only need the checked-out sources, C++17, CMake, Ninja, Python and NumPy.

```sh
PORT=tools/spec-granite-ggml
cmake -S "$PORT" -B native-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build native-build -j 4
ctest --test-dir native-build --output-on-failure --no-tests=error
python "$PORT/test_parity.py"
python "$PORT/test_benchmark.py"
```

With the models and audio from that workflow, run these checks separately.

1. `parity.py` requires a passing IBM comparison bound to the same reference
   executable. It replays the pinned English and German FLEURS clips, comparing
   the 320-channel features, input projection, every block output, intermediate
   logits and injection, and final logits. The temporary dumps are deleted.
   The feature limit is 0.0001 maximum absolute error. Later stages limit the
   relative RMS error of the median and 90th percentile frame, because quantized
   kernels differ between CPUs and a few frames amplify that. Blocks 0 to 6 also
   have a whole-clip limit. See the
   [calibration](../../docs/validation/spec-granite-parity-gate-20261224.md). Collapsed IDs must match exactly, and text must match both
   references after trimming outer whitespace. The report also counts frame argmax
   differences. Dumping never occurs during the timed comparison.
2. `benchmark.py` uses the pinned JFK and German WAVs and the #748 verification
   library. It checks every target token and termination against the greedy run,
   and rejects fallback-only runs, changing drafts, and missing measurements.
   It times the whole draft including features and decoding. The ratio is greedy
   stage time divided by speculative stage time, including both encoders and
   retokenization. A value above one favors speculation. The duplicate prefill
   used to reset Qwen for the comparison is excluded. No production path is timed.
3. For an optional broader diagnostic, download the two pinned FLEURS test Parquet
   shards under `parquet-data/{en_us,de_de}/test-00000-of-00001.parquet`, naming
   the local files `en_us.parquet` and `de_de.parquet`. Run `audit.py --help` for the
   local paths. It selects eight more distinct short recordings per language in
   file order, excluding the two qualification IDs. It compares all three draft
   transcripts, retaining mismatches for inspection. It measures agreement,
   independently of ground-truth accuracy. It never qualifies a target or changes a gate.
4. The workflow runs `check_targets.py` on those 16 clips once per target at K=16.
   The test requires actual proposals, matching IDs and EOS. A fallback-only
   replay fails even if the final tokens match. It also requires 96 Qwen
   verification rows, spanning 512 cache positions, to equal one-row greedy logits
   bit for bit. The script checks the hashes of
   both Parquet shards before reading them with PyArrow. There is no latency
   acceptance criterion for these single runs. See the
   [local measurements](../../docs/validation/spec-granite-cpu-20261224.md).

5. `attention_ab.py` uses the pinned JFK and German WAVs and compares the
   old padded graph to the ragged local-attention graph on one resident
   model (including deterministic boundary crops). It compares all 21
   retained stages, collapsed IDs and text, then alternates timed calls
   without dumps. The old layout is selectable per call via
   `CRISPASR_SPEC_GRANITE_PADDED_ATTENTION=1`; use `0` or unset for ragged.
   Timings are diagnostic, not a target speedup gate. See the
   [2026-12-29 receipt](../../docs/validation/spec-granite-attention-20261229.md).

For an optional model-free x86 diagnostic, build this standalone project with
`GGML_NATIVE=OFF`, AVX2 and dispatch variants (not a single native ISA), then
run `python "$PORT/isa_ab.py" --probe native-build/spec-granite-isa-probe
--levels 0 2 --output isa-ab.json` on an AVX512-VNNI host. Add level 1 only
when AVX-VNNI is available. The tool refuses silent fallback or missing
variant symbols. These fixed-input matrices are not a full-model gate.
The distinct Granite Speech 5.0 regression also supports `--isa-pair`, or
manual workflow input `granite5_only=true, granite5_isa_pair=true`, to retain
fixed-input results and compare both ISA paths without doubling build jobs.

For debugging only, `CRISPASR_GGUF_REPACK=0` disables the shared loader's packing.
It affects the target as well, so use the initial unpacked draft build with the
same target probe to isolate the effect of the draft loader.

## Experimental direct depthwise path (2026-12-29)

The optional `CRISPASR_SPEC_GRANITE_DIRECT_DW=1` uses the existing
channels-first direct F32 convolution; the default remains transpose/im2col.
It is not a qualified acceleration. The isolated model-free benchmark is
`native-build/test-granite-depthwise --benchmark`; CTest covers the
independent numerical reference, odd lengths and stride two.

For one local same-resident-model A/B (no extra CI job), use
`depthwise_ab.py --help` and the same pinned model/German inputs as
`attention_ab.py`. Supply the standalone ISA probe plus library paths and
one real ISA ceiling at a time; the two runs use otherwise identical build
and input pins. By default all eight clips include identical-shape EN/DE
crops, window-boundary crops, and full recordings. `--clips` deliberately
narrows coverage. `--unpacked` and `--timing-only` are explicitly diagnostic,
not packed stage qualification. No mode or timing ratio is accepted as
production parity. Results and blocked packed trials are recorded in the
[depthwise receipt](../../docs/validation/spec-granite-depthwise-20261229.md).

## Granite Speech 5.0 2B: small real first-layer ISA diagnostic

`granite5_first_layer_ab.py --help` uses the pinned regression fixture
and exact 8-MiB GGUF header prefix, verifies four tensor offsets and
SHA-256 hashes, and optionally acquires just the required byte ranges
with `--acquire`. With a dispatched baseline AVX2 build it exercises
the real first-layer prompt norm and Q/K/V projections at both dispatch
ceilings. Local tensor slices and fixtures must not be checked in.
The [receipt](../../docs/validation/granite5-real-first-layer-20261229.md)
is independent of TurboCTC and does not qualify the full 2B model.

## Granite Speech 5.0 2B: streamed decoder and full-vocabulary diagnostic

For a baseline AVX2 build with dispatched VNNI variants, build the two
manual targets (not built by default). These runners bypass the encoder
and compare the actual 129-row regression prompt over the pinned Q4_K
decoder weights. Only one block's weights and working graph are resident
at once; the separate head probe allocates the real, unsplit vocabulary
matrix. Retained activation arrays and model ranges are **local only**.

```sh
cmake --build native-build --target spec-granite-decoder-block-probe spec-granite-decoder-head-probe -j2
python "$PORT/granite5_decoder_ab.py" \
  --probe native-build/spec-granite-decoder-block-probe \
  --header "$SCRATCH/q4-header.bin" --reference "$SCRATCH/ref.gguf" \
  --output "$SCRATCH/decoder.json" --retain-final-state "$SCRATCH/decoder-states"
python "$PORT/granite5_head_ab.py" --prepare-only \
  --header "$SCRATCH/q4-header.bin" --weights "$SCRATCH/head"
python "$PORT/granite5_head_ab.py" \
  --probe native-build/spec-granite-decoder-head-probe \
  --header "$SCRATCH/q4-header.bin" --reference "$SCRATCH/ref.gguf" \
  --decoder-receipt "$SCRATCH/decoder.json" --states "$SCRATCH/decoder-states" \
  --weights "$SCRATCH/head" --output "$SCRATCH/head.json"
```

See the [streamed decoder receipt](../../docs/validation/granite5-streamed-decoder-20261229.md)
for provenance and restrictions. Streaming isolates the decoder's prompt
arithmetic; it does not qualify audio, greedy decode, the full model
loader/scheduler or another worker. No acceptance gate is relaxed.

### Reproduce the actual VNNI plain-Q8 discrepancy

See the [failure reproduction and opt-in policy receipt](../../docs/validation/granite5-vnni-q8-sgemm-20261229.md).
Use a dispatched baseline AVX2 Release build with **llamafile explicitly
enabled**; `GGML_NATIVE=OFF GGML_AVX2=ON GGML_AVX512=OFF
GGML_AVX512_VBMI=OFF GGML_AVX512_VNNI=OFF` are CMake options (pass
each with `-D`). Use the patched ggml gitlink, or an explicitly selected
committed alternate tree with `-DGGML_SOURCE=...`.

```sh
cmake -S "$PORT" -B policy-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF \
  -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_LLAMAFILE=ON
cmake --build policy-build --target spec-granite-decoder-block-probe \
  spec-granite-decoder-head-probe spec-granite-decoder-block-bench -j2
python "$PORT/granite5_decoder_ab.py" \
  --probe policy-build/spec-granite-decoder-block-probe \
  --header "$SCRATCH/q4-header.bin" --reference "$SCRATCH/ref.gguf" \
  --replay-baseline docs/validation/granite5-streamed-decoder-20261229.json \
  --allow-ggml-change --expect-llamafile on --policy-hint \
  --output "$SCRATCH/policy.json" --retain-final-state "$SCRATCH/policy-states"
python "$PORT/granite5_head_ab.py" \
  --probe policy-build/spec-granite-decoder-head-probe \
  --header "$SCRATCH/q4-header.bin" --reference "$SCRATCH/ref.gguf" \
  --decoder-receipt "$SCRATCH/policy.json" --states "$SCRATCH/policy-states" \
  --weights "$SCRATCH/head" --expect-llamafile on --output "$SCRATCH/policy-head.json"
python "$PORT/granite5_packed_ab.py" \
  --probe policy-build/spec-granite-decoder-block-bench \
  --header "$SCRATCH/q4-header.bin" --reference "$SCRATCH/ref.gguf" \
  --baseline "$SCRATCH/policy.json" --output "$SCRATCH/packed-timing.json"
```

Omit `--policy-hint` for the actual no-hint control. On Linux x86-64
with llamafile enabled the manual linker-wrapped target
`spec-granite-decoder-sgemm-q8-fallback-probe` independently tests the
same fallback without the hint. Only use it without `--policy-hint`.
The runner checks actual linked symbols and exact model/range identities.
For alternate ggml trees pass `--ggml-source` to the decoder runner.
The separate V/down arms require an identical pinned baseline and
`--split-precision BASELINE_RECEIPT` instead of `--replay-baseline`;
run with llamafile off to reproduce the split receipt. Optionally compare
the verified original failure archive using the head runner's
`--hosted-failure-zip` (local only). No acceptance gate is relaxed.

### Real product loader and strict native gate

The [full-loader result](../../docs/validation/granite5-vnni-loader-20261229.md)
supersedes the fixed-prompt conclusion for production. The opt-in
fallback is **not qualified**: forced-packed and default VNNI have
different arithmetic, and each opt-in arm fails an original gate.
Use the normal unforced layout as the starting point.

The existing full product build in `.github/workflows/regression.yml`
supplies `granite5-stage-probe`, `crispasr` and `libcrispasr.so`. With
the exact model, reference and model-info JSON from the existing pins,
run the new manual diagnostic as follows (omit `--stages-only` only
when CLI and C ABI also built):

```sh
python tools/ci-heavy/granite5_q8_policy_ab.py --build-root build-granite5 \
  --model "$SCRATCH/granite-speech-5.0-2b-q4_k.gguf" \
  --reference "$SCRATCH/ref.gguf" --card "$SCRATCH/card.json" \
  --out "$SCRATCH/default-pair" --arms avx2-off vnni-off \
  --require default-pair --stages-only
```

For the independent forced-layout diagnostic, select
`--layout cpu-repack --arms vnni-off vnni-on --require diagnostic`
and a fresh output directory. This retains failed gates as evidence;
exit success denotes diagnostic completeness only. `--require policy`
requires all four arms. Existing headroom and numerical gates are
unchanged. No additional CI workflow is necessary.

When the entire exact checkpoint is already local, pass
`--local-model /path/to/verified.gguf` to the streamed decoder or packed
benchmark runner, and to the head runner with `--prepare-only`.
The full size and SHA-256 are checked before reading any local range.
