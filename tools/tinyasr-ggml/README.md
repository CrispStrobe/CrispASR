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
