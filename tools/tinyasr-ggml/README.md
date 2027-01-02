# TinyASR frontend diagnostic

This diagnostic starts from a **reference filterbank**, runs seven stages
through ggml on CPU and compares them with TinyASR's corresponding activations.
It ends at the language-conditioned input to the encoder. The GGUF packs are
diagnostic data. The provider adapter still uses upstream TZF files.

## Reproduce

Use the repository's pinned ggml submodule, a C++17 compiler, CMake, Ninja,
a Rust compiler with edition 2024 support, Python with NumPy and `gguf`
(tested with 0.18.0), and the Hugging Face CLI. Run from the repository root.
The source pin and model pin correspond to the [TinyASR Rust implementation](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84)
and [Telegram's model packs](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239).
The reference dumper verifies the Rust source digest before inserting capture
hooks into a temporary copy. It leaves the checkout unchanged.

```sh
set -eu
git submodule update --init ggml
export TINYASR_SOURCE="$PWD/build/tinyasr-upstream"
git clone https://github.com/dkaraush/tinyasr.git "$TINYASR_SOURCE"
git -C "$TINYASR_SOURCE" checkout --detach c2e03f26442ab2e4b9e14c3919a85eede2f86d84
hf download TelegramMessenger/TinyASR \
    --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239 \
    models/en-ru-uk.tzf.gz models/ko.tzf.gz --local-dir build/tinyasr
cmake -S tools/tinyasr-ggml -B build/tinyasr-graph -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_BLAS=OFF
cmake --build build/tinyasr-graph --target tinyasr-frontend-diff
python tests/test_tinyasr_reference.py -v

# Keep the basename used in the Korean archive metadata.
cp samples/ko-369.wav build/tinyasr/ko.wav
for pack in en-ru-uk ko; do
    case "$pack" in
        en-ru-uk) lang=en; wav=samples/jfk.wav ;;
        ko) lang=ko; wav=build/tinyasr/ko.wav ;;
    esac
    prefix="build/tinyasr/$pack"
    gzip -dc "build/tinyasr/models/$pack.tzf.gz" > "$prefix.tzf"
    python models/convert-tinyasr-to-gguf.py --model "$prefix.tzf" --output "$prefix.gguf"
    python models/convert-tinyasr-to-gguf.py --model "$prefix.tzf" --frontend-only \
        --output "$prefix-frontend.gguf"
    for arm in packed f32; do
        TINYASR_LANGUAGE="$lang" TINYASR_REFERENCE_FRONTEND="$arm" \
            python tools/dump_reference.py --backend tinyasr --model-dir "$prefix.tzf" \
                --audio "$wav" --output "$prefix-$arm-ref.gguf"
        build/tinyasr-graph/tinyasr-frontend-diff "$prefix-frontend.gguf" "$prefix-$arm-ref.gguf"
    done
done
```

## Interpretation

The converter expands the published signed INT8 and offset INT4 codes
with each group's recorded scale, removes row padding and preserves F32
weights. It keeps file layouts and turns rank-zero scalars into one-element
tensors. Stack names use `enc.N.l.M` and `.dw.` to fit ggml's name limit.
The full conversion also carries the token list and settings. The smaller
frontend pack contains `encoder_embed.*` and `lang_embed.weight`.

- **Packed** is the default and the upstream comparison target. The Rust
  kernels choose activation precision per operation and hardware.
- **F32** is a separate diagnostic. It expands only `encoder_embed.*`
  through upstream `Data::f32` before kernel selection. All encoder stacks
  and the search still use the published pack. Neither arm recovers
  pre-quantization weights. No additional quantization policy is qualified.

The dumper treats the WAV as one full-context segment. It records
`Model::encode_audio`, every layer in execution order and the transcript
from beam width four and `text::words`. It bypasses VAD, silence compression,
end-of-turn decisions and file-level text formatting. The transcript
describes the Rust run. Native decoding and streaming need separate checks.

The model and reference each record the uncompressed pack SHA-256. The
reference also records its source revision, language and precision arm.
In ggml order the fbank is `[80,T]`. The three post-activation convolutions
use `[frequency,time,channels]`, excluding the zero context around the final
convolution. ConvNeXt uses `[128,19,time]` after its residual. Projection,
embedding and encoder input use `[width,time]`. The projection precedes
BiasNorm for Zipformer or scaling by 0.15 for Zapformer. The embedding
precedes the language addition.

The probe reports per-row cosine with rows along ggml dimension zero,
maximum absolute error and the ratio of observed to reference RMS.
A successful process exit confirms the comparisons ran with finite,
shape-matched data. Inspect the measurements to judge agreement.

Run the same trace with `--wav <16-kHz-pcm16-wav>` to compare the shared
Kaldi filterbank and feed its output to the graph. Use `--conv-f16` in a
separate run to round only the three convolution kernels and the ConvNeXt
depthwise kernel to F16 before running their F32 operators. Keep the
reference filterbank, biases, pointwise and projection weights fixed in
that arm. It measures weight storage error without changing activation
precision or qualifying the speed of F16 operators.

For an individual kernel, use `--f16-kernel conv0`, `conv1`, `conv2` or
`convnext`. Pair each run with the F32-weight control and the same F32
reference filterbank.

## CPU measurements on 2027-01-01

Kaggle CPU version 1 used Rust 1.98.1. The [machine-readable receipt](cpu-20270101.json)
records source, input, model and trace archive hashes, both segment transcripts
and the seven comparisons per run. Different CPUs may select different Rust
kernels. The hashes identify these measurements.

The worker independently read each TZF tensor via Rust
`Tensors::take` and `Data::f32`, then compared shapes and SHA-256 of the
little-endian F32 bytes with the full GGUF readback. All 805 English-pack and
570 Korean-pack tensors matched. The two frontend packs and four reference
archives were downloaded and checked against the worker's tensor and file
digests. The English references contain 15 encoder layers each and the Korean
references contain 23. Both Rust precision modes produced the same segment
transcript per clip.

Minimum per-row cosine by stage, rounded to the precision printed by the
comparison harness, was as follows.

| Stage | English packed | English F32 | Korean packed | Korean F32 |
|---|---:|---:|---:|---:|
| `conv0` | 1.0 | 1.0 | 1.0 | 1.0 |
| `conv1` | 0.9999997 | 0.9999997 | 0.99999964 | 0.99999964 |
| `conv2` | 0.99209821 | 0.99999976 | 0.99999338 | 0.99999338 |
| `convnext` | 0.99836701 | 1.0 | 1.0 | 1.0 |
| `projection` | 0.9996835 | 1.0 | 1.0 | 1.0 |
| `embed` | 0.9996835 | 1.0 | 1.0 | 1.0 |
| `encoder_input` | 0.99970543 | 1.0 | 1.0 | 1.0 |

All 28 comparisons had matching shapes and finite output. The observed to
reference RMS ratios ranged from 0.99984753 to 1.0000119. **English packed
`conv2` and `convnext` fall below 0.999**. The first two Rust convolution
outputs were byte-identical between arms. They first diverged at `conv2`,
where the English pack's 288-column INT8 kernel can use quantized activations.
The maximum absolute difference between the two Rust arms there was 0.261495.
The ggml maximum absolute error at that stage was 0.261492 against packed
and 0.001305 against F32. The Korean pack stores the convolution weights as
F32 and both Rust arms produced the same activations on this host.

These results isolate a precision difference on two short samples. Both
clips use language slot zero. They do not establish full native recognition,
nonzero language selection, a shipping quantization policy or GPU parity.

### WAV input and convolution weight precision

Kaggle CPU version 2 reused the pinned two clips and checked 88 stage
comparisons. All stages were finite and shape-matched. The [receipt](cpu-frontends-20270101.json)
includes the packed and F32 reference arms, along with the exact weight and
tensor digests. The table compares each native arm with the F32 reference.

| Pack | Native WAV fbank min cosine | WAV arm encoder input | F16 weight arm weakest stage | F16 weight arm encoder input |
|---|---:|---:|---|---:|
| English | 0.99999946 | 0.99999982 | `conv1` 0.99981147 | 0.99999923 |
| Korean | 1.0 | 1.0 | `conv2` 0.99757695 | 0.99999976 |

The Korean F32-weight `conv2` control was 0.99999338. Kaggle CPU version 5
isolated the four kernels one at a time with the same input and F32 reference.
Rounding `encoder_embed.conv.0.weight` alone dropped downstream `conv2`
minimum cosine to 0.99878293. Retain the first kernel in F32. The `conv1`,
`conv2` and ConvNeXt depthwise arms reached minimum cosine 0.99991268,
0.99987543 and 0.99999338, respectively.
[Individual results](cpu-zapformer-20270101.json)

Version 6 rounded those three kernels together with `conv0` still in F32.
The seven stages passed the same 0.999 minimum cosine gate. The lowest value
was 0.99968189 at `conv2`, and the encoder-input cosine printed as 1.0.
This qualifies F16 weight rounding for those three kernels on the frozen
Korean clip. Keep `encoder_embed.conv.0.weight` in F32 for that recipe.
[Joint precision check](cpu-zapformer-encoder-20270101.json)

The first-layer Rust precision comparison independently held each input
byte-identical. Packed versus F32-layer output minimum cosine was 0.99992630
for English and 0.99996864 for Korean. These comparisons are references for
the native first-layer graph.

## Optional first-layer trace

Build `tinyasr-zipformer-layer0-diff` to compare the native full-context
first Zipformer layer. Give it the F32 GGUF weights for the first English
layer and a reference archive containing `l0_input`, the intermediate
stages below and `encoder_layer_0`. The input comes from the trace, so this
check isolates the layer from frontend drift. Compare with the packed and
the F32-layer arms using the same input. The attention and both depthwise
convolutions use standard ggml operations. This is a standalone diagnostic
for the pinned English pack, with a CPU runner and no streaming cache.

```sh
cmake --build build/tinyasr-graph --target tinyasr-zipformer-layer0-diff
build/tinyasr-graph/tinyasr-zipformer-layer0-diff en-ru-uk-encoder0.gguf en-ru-uk-layer0-f32-ref.gguf
```

Kaggle CPU version 3 built the graph at
`2594cc685088a32b6e3dc5840bc12dc922af974c`. Both runs used the same frozen
input and the same 50 dequantized weights from the published pack. All 30
comparisons were finite, shape-matched and above 0.999 minimum per-row cosine.
The packed arm's largest cosine difference was at `l0_attention`
(0.99971539). Its final stage reached 0.99992627 minimum cosine and 0.010364503
maximum absolute difference. In the F32-layer arm every minimum cosine
printed as 1.0, with final maximum absolute difference 0.000022679567.
[Source, input, and per-stage receipt](cpu-zipformer-20270101.json)

## Full Zipformer encoder comparison

The encoder diagnostic reads the complete converted weight file and the
same reference filterbank-conditioned encoder input used by upstream.
It builds every Zipformer stack, including the repeat-last downsampling,
channel resizing, stack bypasses and the final channel merge and pooling.
It compares each layer and `encoder_output` before the recognizer's decoder.
The GGUF source digest must match the reference pack digest.

```sh
cmake --build build/tinyasr-graph --target tinyasr-zipformer-encoder-diff
build/tinyasr-graph/tinyasr-zipformer-encoder-diff en-ru-uk.gguf en-ru-uk-packed-ref.gguf
```

Use the full converter output, rather than the frontend or first-layer
subset. This standalone CPU probe reserves a 1.5 GiB graph arena and
the English F32 weights add about 253 MB. Use the hosted CPU workflow
for this check.

Kaggle CPU version 4 built the graph at
`41ea80d808ffae4d344442284e4a9981f302ebaa` and compared all 15 layers and
the final output with the pinned packed Rust trace. Every stage was
finite and shape-matched. The lowest per-row cosine was 0.99975592 at
layer 14. The final `[512,273]` output reached 0.99979562 minimum cosine
with maximum absolute difference 0.011482574, RMS error 0.0012952748 and
norm ratio 0.99998635. The run did not need the conditional F32 encoder
reference. It consumed the recorded encoder input to isolate encoder
arithmetic from the frontend. [Per-stage receipt](cpu-encoder-20270101.json)

The default archive contains every layer's **output**. To diagnose a divergence
within layer zero, request `layer0` explicitly. The following commands reuse
the source checkout and English model from above. They hold the incoming
packed frontend fixed. The second pass expands the first layer's weights
with the upstream reader before kernel selection. All later layers retain
the original arithmetic.

```sh
for layer in packed f32; do
    TINYASR_LANGUAGE=en TINYASR_REFERENCE_FRONTEND=packed \
        TINYASR_REFERENCE_LAYER0="$layer" \
        python tools/dump_reference.py --backend tinyasr --stages layer0 \
            --model-dir build/tinyasr/en-ru-uk.tzf --audio samples/jfk.wav \
            --output "build/tinyasr/en-layer0-$layer.gguf"
done
```

For the Korean pack substitute `ko`, `ko.tzf` and `ko.wav`. Keep the original
packed trace as the comparison target. Before interpreting the first-layer
diagnostic compare `encoder_input` and `l0_input` across precision modes.
They should be identical when the frontend setting and platform are fixed.

The two models share the layout of projected query, key and relative position
channels in `l0_qkp`. Both use the relative lag index `T-1-query+key`.
`l0_pe` records the position basis, `l0_pos` the projected basis, and
`l0_attention` the full-context probabilities in ggml order
`[key,query,head]`. Each feed-forward, self-attention and convolution checkpoint
below includes its residual addition.

- **Zipformer** starts from `encoder_input` directly. The English clip has
  546 rows of 192 channels. `l0_qkp` contains 128 query, 128 key and 16
  position channels, with four heads. The positional projection maps 48
  channels to 16. The same attention probabilities serve the nonlinear
  branch (head zero only) and both value projections. Follow `l0_ff1`,
  `l0_nonlin`, `l0_sa1`, `l0_conv1`, `l0_ff2`, `l0_mid`, `l0_sa2`,
  `l0_conv2`, `l0_ff3`, then `encoder_layer_0` after BiasNorm and bypass.
  The two convolutions use zero causal history and whole-segment edges.
- **Zapformer** repeats the last frame to the maximum downsampling multiple
  and applies a stack projection and input scale before `l0_input` (160 rows
  of 256 channels for the Korean clip). `l0_qkp_input` is RMS-normalized
  before projection. Only content scores get the inverse square-root scale.
  Values and gates in `l0_vg` come from `l0_ff1`. Observe `l0_sa1`,
  `l0_conv1`, `l0_ff2`, and `l0_norm` before the final clamp. Its causal
  means, angular basis and sequence normalization require a separate graph.

The packed reference measures agreement with the published model's arithmetic.
The expanded F32 layer reference isolates the native graph's arithmetic.

## Full Zapformer encoder comparison

The Korean graph takes the recorded language-conditioned encoder input.
It repeats the final frame to fill the stack grouping, projects and scales
each group, accumulates the learned layer bypasses, and reuses the stack
projection transposed to return to the original frame layout. It groups
and trims the final output and applies the encoder RMS normalization.

```sh
cmake --build build/tinyasr-graph --target tinyasr-zapformer-encoder-diff
build/tinyasr-graph/tinyasr-zapformer-encoder-diff ko.gguf ko-packed-ref.gguf
```

Use the full converter output with a reference from the same pack.
The hosted CPU probe compares all 23 layer outputs and the final encoder
output. The graphs for the predictor and search are separate.

Kaggle CPU version 6 built the graph at
`4c1e05adf490058d98b3b01131a4f2535933dda8`. All 24 packed comparisons were
finite and shape-matched with minimum cosine above 0.999. The lowest
minimum cosine was 0.99910283 at layer 22, where maximum absolute error
was 0.2061913. The final `[512,80]` output reached 0.99927878 minimum
cosine, 0.011247858 maximum absolute error and a 1.0000432 norm ratio.
The conditional F32 control remained unrun. [Per-stage receipt](cpu-zapformer-encoder-20270101.json)

## English hybrid predictor and TDT comparison

The teacher-forced graph runs the two-token grouped convolution, the
512-channel recurrent predictor, the learned predictor gate, and the token
and duration joiner. It compares all intermediate stages across the six
fixed histories and three recorded encoder rows. It also reports exact
top-token and top-duration agreement at each row.

```sh
cmake --build build/tinyasr-graph --target tinyasr-tdt-diff
build/tinyasr-graph/tinyasr-tdt-diff decoder-weights.gguf decoder-reference.gguf
```

Run this with the packed reference for published-model arithmetic and the
decoder-only F32 trace for native arithmetic. Use the same frozen weights
and encoder frames in both runs. [Capture and model inputs](../../docs/validation/tinyasr-en-decoder-boundary.md)

Kaggle CPU version 8 built source `dca30fd7b84b4049a9c18342d9ea1bdd1573a215`.
All 55 stages in each precision arm were finite and shape-matched. Minimum
cosine was 0.99992061 against packed Rust and printed as 1.0 against F32.
The native graph agreed on 18/18 top token IDs and 18/18 top duration
classes in each arm. The fixture chose blank in 15 of its 18 rows and
global token ID 996 in the other three. Maximum absolute differences in
the packed arm were 0.23617744 for token logits and 0.12020588 for
duration logits. In the F32 arm they were 0.00039577484 and 0.00020599365.
Streaming, duration-aware search and complete recognition remain separate
validation boundaries. [Per-stage receipt](cpu-tdt-20270101.json)

### Decoder matrix precision comparison

Pass `f32`, `f16`, `q8_0` or `q4_k` as a third argument to
`tinyasr-tdt-diff`. Use the same decoded F32 weight archive and the same
F32 Rust reference for all four runs. The probe packs the three recurrent
predictor matrices and four joiner matrices with ggml. Embeddings, the
grouped convolution, biases, the predictor gate and all three frozen
encoder inputs stay fixed. The probe reports packed matrix bytes,
all 55 intermediate comparisons, and the IDs and runner-up margins for
every token and duration ranking.

To isolate a single matrix, append an exact tensor name and precision after
the default. For example, `q8_0 joiner.duration_linear.weight=q4_k` changes the
duration head alone. The probe prints the actual precision and byte count of
each of the seven matrices.

The four comparisons start from the published TinyASR pack after
dequantization. They measure decoder sensitivity to an additional
quantization step. The fixture uses forced histories and frozen frames.
Full-file accuracy, the best beam path, weight precision of the encoder,
and inference speed require independent checks.

The published English pack stores these seven matrices in TZF INT8.
Its full inventory contains 366 INT4, 16 INT8 and 423 F32 tensors. The
published Korean pack contains 159 INT4, 7 INT8 and 404 F32 tensors.
TZF's grouping and scales differ from GGML's Q8_0 and Q4_K layouts.

Kaggle CPU version 2 ran all four arms against the same Rust F32 logits.
The floor was 0.999 minimum per-row cosine with exact top token and
duration IDs. Matrix bytes exclude the rest of the model.

| Matrix precision | Matrix bytes | Minimum cosine | Token top-1 | Duration top-1 | Max absolute token / duration logit error |
|---|---:|---:|---:|---:|---:|
| F32 | 17,901,568 | 1.0 | 18/18 | 18/18 | 0.000396 / 0.000206 |
| F16 | 8,950,784 | 0.99999994 | 18/18 | 18/18 | 0.006506 / 0.003939 |
| Q8_0 | 4,755,104 | 0.99995369 | 18/18 | 18/18 | 0.170220 / 0.076271 |
| Q4_K | 2,517,408 | 0.98016816 | 18/18 | 16/18 | 1.969069 / 0.923022 |

With Q4_K, the encoder projection was the first stage below the floor
at 0.99883503. The two duration differences both chose class 0 instead of
2 on encoder frame 0, for the two teacher-forced histories that share
their last two tokens. A changed duration can alter the destination frame
even when the winning token stays the same.

Version 3 isolated the affected stages. All four mixed arms matched 18/18
token winners. The [precision receipt](cpu-decoder-quants-20270102.json)
keeps every stage and ranking and the initial worker configuration error.

| Default with one override | Matrix bytes | Minimum cosine | Duration top-1 |
|---|---:|---:|---:|
| Q8_0 with Q4_K duration head | 4,753,824 | 0.98721546 | 16/18 |
| Q4_K with Q8_0 duration head | 2,518,688 | 0.99448693 | 16/18 |
| Q8_0 with Q4_K encoder projection | 4,624,032 | 0.99788576 | 18/18 |
| Q8_0 with Q4_K token head | 3,960,480 | 0.99895364 | 18/18 |

Q4_K in the duration head alone reproduced the original two class changes.
Restoring Q8_0 for that head restored those rows and exposed two different
duration changes with the other matrices still in Q4_K. The encoder
projection alone accounted for nine stages below the floor. The token head
alone missed the floor on one logit stage. Q8_0 across the seven matrices is
the smallest recipe to pass this check. Connecting the predictor and joiner
to native search and measuring decoded accuracy and speed are still required
for an end-to-end choice.

## English duration-search replay

Replay full-context greedy search and beam-4 search over the same
273 English encoder frames used to select the teacher-forced rows. The trace
captures the pinned Rust runtime's ordered prefix IDs, token and duration
logits, candidate transitions and final tokens. The C++ replay consumes the
score rows in order and fails on a change in the requested frame or prefix,
chosen token, duration, destination or final emission frame. A frame is 40 ms.
The normalized token and accumulated search scores have separate tolerances.

```sh
python -m tools.reference_backends.tinyasr_search \
  --source "$TINYASR_SOURCE" --model build/tinyasr/en-ru-uk.tzf \
  --encoder-reference build/tinyasr/en-ru-uk-packed-ref.gguf \
  --output build/tinyasr/search-trace
cmake --build build/tinyasr-graph --target tinyasr-tdt-search-diff
build/tinyasr-graph/tinyasr-tdt-search-diff \
  build/tinyasr/search-trace/beam-1.tsv build/tinyasr/search-trace/beam-4.tsv
```

This replay qualifies the search algorithm using recorded Rust score inputs.
The native search probe below supplies scores from ggml. Context bias,
streaming carry and EOU still use the upstream provider in transcription.

### Native English predictor and joiner

The native probe scores each recorded Rust prefix on the same encoder frame.
It then runs search independently with native logits and reports the first
different transition and the final token IDs, frames and log probabilities.
The LSTM state is cached by token prefix, and the joiner projects the encoder
frames once. Exit 2 reports a decision mismatch even if the final tokens
match. Logit deltas and normalized score deltas are reported separately.

```sh
python -m tools.reference_backends.tinyasr_search \
  --source "$TINYASR_SOURCE" --model build/tinyasr/en-ru-uk.tzf \
  --encoder-reference build/tinyasr/en-ru-uk-packed-ref.gguf \
  --decoder-precision f32 --output build/tinyasr/search-f32
cmake --build build/tinyasr-graph --target tinyasr-tdt-diff
build/tinyasr-graph/tinyasr-tdt-diff --search \
  build/tinyasr/en-ru-uk-decoder-weights-f32.gguf \
  build/tinyasr/en-ru-uk-packed-ref.gguf \
  build/tinyasr/search-f32/beam-4.tsv f32
```

The F32 capture expands the published decoder and joiner values while keeping
the packed reference encoder frames fixed. Both F32 paths matched 4,540
beam-4 transitions and all 34 selected token IDs and frames on this fixture.
Q8_0 matched the final tokens but differed at transition 24 against that
reference. [Frozen CPU evidence](../../docs/validation/tinyasr-native-search-20270102.json).
The receipt covers a single decoder boundary. Full-file WER, CER,
real-time factor and peak memory are pending.

### WAV frontend and encoder

The encoder probe can build the frontend and encoder in one ggml graph from
a matching 16 kHz PCM16 WAV. Export its encoder output to feed the native
decoder while keeping the Rust search capture fixed.

```sh
cmake --build build/tinyasr-graph --target tinyasr-zipformer-encoder-diff
build/tinyasr-graph/tinyasr-zipformer-encoder-diff \
  build/tinyasr/tinyasr-en-ru-uk-diagnostic-f32.gguf \
  build/tinyasr/en-ru-uk-packed-ref.gguf --wav samples/jfk.wav \
  --export-output build/tinyasr/en-native-encoder.gguf
build/tinyasr-graph/tinyasr-tdt-diff --search \
  build/tinyasr/en-ru-uk-decoder-weights-f32.gguf \
  build/tinyasr/en-native-encoder.gguf \
  build/tinyasr/search-f32/beam-4.tsv f32
```

The WAV probe uses the reference language slot and evaluates one utterance
on its encoder clock. File-mode VAD, segmentation, text assembly and
timestamp remapping still require their own comparison.

To isolate decoder behavior on the exported frames, run
`tools.reference_backends.tinyasr_search` with `--native-encoder-output`
and `--native-encoder-sha256` in place of `--encoder-reference`. Use the
exported archive as the native decoder probe input as well. The Rust
capture verifies the archive digest, WAV marker, model pack and dimensions.

### Korean search on frozen encoder frames

Use the [Korean encoder fixture](cpu-zapformer-encoder-20270101.json) and
the [unmodified version 2 archive](cpu-zapformer-20270101.json).
`TINYASR_SOURCE` must point to the pinned Rust source tree. Put the
uncompressed `ko.tzf`, the complete diagnostic F32 GGUF and the packed
encoder reference under `build/tinyasr/`. The diagnostic GGUF exposes
the predictor tensors. The smaller provider bundle stores opaque model
bytes and cannot run this graph.

```sh
python -m tools.reference_backends.tinyasr_search \
  --language ko --decoder-precision f32 --source "$TINYASR_SOURCE" \
  --model build/tinyasr/ko.tzf \
  --encoder-reference build/tinyasr/ko-packed-ref.gguf \
  --output build/tinyasr/ko-search-f32
cmake -S tools/tinyasr-ggml -B build/tinyasr-graph -DGGML_NATIVE=OFF -DGGML_BLAS=OFF
cmake --build build/tinyasr-graph --target tinyasr-tdt-diff
for beam in 1 4; do
  build/tinyasr-graph/tinyasr-tdt-diff --search \
    build/tinyasr/tinyasr-ko-diagnostic-f32.gguf \
    build/tinyasr/ko-packed-ref.gguf \
    "build/tinyasr/ko-search-f32/beam-$beam.tsv" || exit 1
done
```

The [F32 search comparison](../../docs/validation/tinyasr-ko-native-search-20270102.json)
used the same 80 unprojected encoder frames in Rust and ggml. Korean uses
a [six-token convolutional predictor](../../docs/validation/tinyasr-ko-predictor.md)
and all 3,104 global IDs in order. The Rust capture verifies the exact
archive and pack hashes. The native probe checks the Korean preset,
language, pack, upstream revision and frame shape. A separate encoder
export marked `crispasr.ref.tinyasr_encoder_input=wav` can be compared
against these traces if it retains that lineage. Keep such comparisons
separate from this frozen-input result.

| Search | Matched token winners | Matched duration winners | Matched transitions | Matched final IDs and frames |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 21/21 | 21/21 | 21/21 | 12/12 |
| Beam 4 | 297/297 | 297/297 | 1,188/1,188 | 12/12 |

Both searches rendered `내일 오전에 회의 자료를 보내주세요.` from the saved
tokenizer pieces. The 12 tokens are distinct from the 15 timed character
units from the file API. Segmentation, pause compression, frame remapping,
packed decoder arithmetic and final file timings remain unverified here.

### Colab CPU result on 2027-01-01

The trace uses TinyASR `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, the
pinned English pack and the 273-frame encoder reference with SHA-256
`ae3f95bf7aea90df4edbe81f95d6cbbd02dade4f08f9fe0729a9a45fddce92e0`.
GCC 13.3 built the replay and its three synthetic controls with UBSan.

| Search | Scored frame/prefix pairs | Transitions | Blank | Zero-duration | Final tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 71 | 71 | 38 | 0 | 33 |
| Beam 4 | 1,134 | 4,536 | 1,485 | 75 | 34 |

Every transition and final token, including its 40 ms frame, matched.
Maximum differences in the recorded token log probabilities and cumulative
scores were both zero. The first replay rejected greedy transition 24 after
using a system exponential for normalization. Reusing the exact Rust traces
with the provider's polynomial score arithmetic passed the original tolerances.
The greedy and beam-4 trace SHA-256 digests are
`24d195de403ac09166d4fb48bf611d8c191a4f12173a9f244e95e96799216ed3` and
`1e390f8488e1b80e00671cb0de09e550eb45e48657`.
