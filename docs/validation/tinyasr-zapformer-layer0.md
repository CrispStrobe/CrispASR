# TinyASR Korean Zapformer layer-zero reference

The upstream Rust implementation was inspected at
`c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, with the Korean TZF pack from
revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. The uncompressed pack
SHA-256 is `e35c44fd5da9f41daed7a7a2f18ef5cf3c00946a828de698258a28dce367dc4b`.
The retained Kaggle CPU version 2 captures use the same packed frontend in
both arms. The layer-zero precision switch changes how the reference reads
layer weights. The English v3 diagnostic runs Zipformer only.

## First-layer contract

The Korean fixture starts with 159 language-conditioned rows of 256 channels.
Stack factors are `1, 2, 4, 2`, so `encode` repeats the last row once to reach
160. Each stack groups adjacent frames along features by reshape. Its shared
projection maps `D0 * ds` to the stack width, without bias. The first residual
accumulator starts at `residual_scales[0] * projected`, and the layer input is
`input_scale * projected`. After each layer, the stack adds its corresponding
scaled output to the accumulator, projects the accumulator with the transpose
of the same weight, and adds it to the original grouped frames. The first-layer
fixture stops before that stack-level accumulator. See staged `zapformer.rs`
lines 686–730 and 830–865.

The first stack uses four heads, with 48 query/key, four position and 64
value channels per head. The two feed-forwards have width 1024. The causal
depthwise convolution has 31 taps.

| Capture | ggml dimensions | Meaning |
|---|---|---|
| `l0_input`, `l0_qkp_input` | `[256,160]` | Scaled stack projection, then RMS-normalized original layer input |
| `l0_qkp` | `[400,160]` | All Q heads, all K heads, all P heads, with starts `0,192,384` |
| `l0_pe` | `[128,319]` | 64 real then 64 imaginary channels for lags `-159` through `159` |
| `l0_pos` | `[16,319]` | Projected position basis, grouped by head |
| `l0_vg` | `[768,160]` | All V heads, all input gates, all output gates, with starts `0,256,512` |
| `l0_attention` | `[160,160,4]` | `[key,query,head]`, after softmax |
| `l0_ff1`, `l0_sa1`, `l0_conv1`, `l0_ff2` | `[256,160]` | Each sublayer result after residual addition |
| `l0_norm`, `encoder_layer_0` | `[256,160]` | Sequence norm result before clamp, then the clamped layer result |

1. Save `x0`. Apply `FF1 = Linear → SiLU → Linear` to `x0` and add it to
   `x0`. For QKP only, apply RMS normalization to `x0` with scalar
   `scale / sqrt(mean(x0²) + max(eps², 1e-12))`. Project values and gates from
   the FF1 residual result. The first and second gate slices both use sigmoid.
2. Multiply V by the input gate. For each value channel, compute its running
   mean through the current frame and multiply by the corresponding attention
   `weighted_mean.weights`. The input gate is applied before the mean.
3. Generate the 128-channel triangular angular-frequency basis in `f64`, then
   round the entries to `f32`. At zero lag the real part is all ones and the
   imaginary part is all zeros. Real rows are even and imaginary rows are odd.
   Flatten `rel_pos.weight` from `[128,4,4]` to `[128,16]`, keeping position
   channels contiguous within each head. Multiplication by the basis yields
   `l0_pos` in `[16,319]`. The Rust `rwb` capture is transposed before it is
   written as `l0_pos`.
4. For query `i`, key `j`, and head `h`, the score is `(Q[h,i] / sqrt(48)) ·
   K[h,j] + P[h,i] · POS[h, T-1-i+j]`. Apply the scale to the content term only.
   The full-context fixture attends to future keys and to the repeated last
   row. For streaming only, let `chunk = floor(i / chunk_s)`, with
   `chunk_s = floor(chunk_size/ds)` when `chunk_size >= ds` or zero otherwise.
   The permitted range starts at `max(0,chunk-left_chunks) * chunk_s` and ends
   before `min(T,(chunk+1)*chunk_s)`. Use `-1000` outside that range before
   softmax. `left_chunks = floor(left_frames/chunk_size)` comes from the
   unscaled chunk size. Keys later in the current chunk are visible.
5. Apply the attention probabilities to gated V. Concatenate the outputs by
   head, add the attention running mean, multiply by the output gate, project,
   and add the residual. See `zapformer.rs` lines 465–627.
6. When the kernel is nonzero, multiply the current residual by `3.0` before
   the biased convolution input projection. Split into U and a sigmoid gate.
   Compute bias-free causal depthwise convolution of U with 30 zero history
   frames. Tap `j` reads `i+j-30`. Add the channel-weighted running mean of U,
   multiply by the gate, apply SiLU, project with bias, and add the residual.
   Then apply `FF2 = Linear → SiLU → Linear` and add that residual. Both
   branches are omitted when the stack has no convolution. See lines 365–463
   and 639–683.
7. Interpolate with `x0 + 0.25 * (x - x0)`. For sequence norm, set
   `B = 100 * abs(ballast_frames_raw)` and initialize `run = B * ballast_rms²`.
   At each row, add its mean square to `run` and multiply the row by
   `scale * sqrt((B+i+1) / max(run, 1e-12)) + offset`. Clamp each element to
   `[-5,5]` afterward. The final encoder RMS norm after all stacks is a
   separate operation. See `zapformer.rs` lines 105–168 and 673–682.

## Existing graph code

`src/gigaam.cpp` has the same high-level FF1/attention/optional convolution and
FF2 residual skeleton. Its linear/bias and contiguous feature-slice helpers,
head layout, gates, `0.25` residual interpolation and stack reshape are useful
patterns. The TinyASR frontend is already isolated in `src/core/tinyasr_frontend.h`.

GigaAM uses RoPE in place of additive relative lag scores. It has no attention
prefix mean, uses padded-frame exclusion and a single global convolution mean,
and ends its layer with per-row RMS normalization. Its existing convolution
applies symmetric padding and a bias. Its Flash Attention call cannot be copied
for this first-layer comparison. The explicit `ggml_mul_mat`, lag alignment
and per-head value path in `src/core/tinyasr_zipformer.h` already express the
`T-1-i+j` index. For Zapformer, retain only that indexing/layout pattern and
apply the Zapformer content scale before adding the positional score. The
Zipformer positional basis and double-convolution block are different.
The pinned ggml CPU `ggml_cumsum` scans `ne[0]` on F32 tensors. A prefix over
time therefore needs a contiguous `[time,channels]` tensor when activations
start in `[channels,time]`.

## Reference-only validation

The version 2 archive directory contains `ko-encoder0.gguf`,
`ko-layer0-f32-ref.gguf` and `ko-packed-ref.gguf`. The following command checks
their exact file hashes, metadata, recorded shapes, attention-axis layout,
and the input invariants using only retained files:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python tools/tinyasr-ggml/check-zapformer-layer0-reference.py ARCHIVE_DIRECTORY
```

Both reference arms have bit-identical `encoder_input`, `l0_input` and `l0_pe`.
For 16 head/query pairs, selected reference log-probability ratios agree with
the captured QKP and projected lag scores:

| Reference arm | Correct max error | Reversed lag max error | Relative term scaled incorrectly |
|---|---:|---:|---:|
| F32 layer | `8.72131e-5` | `6.24667` | `24.0295` |
| Packed layer | `8.50840e-5` | `6.24481` | `24.0587` |

The fixture confirms full-context attention, including positive mass on the
last padded key. Its pre-clamp values are within the clamp limits, so
saturation still needs a separate synthetic test. Chunk masks remain a
streaming qualification task.

## Native first-layer comparison

The graph consumes the archived `l0_input` at the stack boundary. It
builds the angular basis, gated attention and convolution running means,
causal convolution, and causal sequence normalization with standard ggml
operations. The native basis matched all 40,832 recorded Korean values.

```sh
cmake --build build/tinyasr-graph --target tinyasr-zapformer-layer0-diff
build/tinyasr-graph/tinyasr-zapformer-layer0-diff ko-encoder0.gguf ko-packed-ref.gguf
build/tinyasr-graph/tinyasr-zapformer-layer0-diff ko-encoder0.gguf ko-layer0-f32-ref.gguf
```

Kaggle CPU version 5 ran both comparisons from graph commit
`6f09d0ad0061ea7b67300699a4829846acdf5077`. All 26 stages were finite and
shape-matched with minimum cosine above 0.999. The final output reached
0.99996865 minimum cosine and 0.011780918 maximum absolute difference in
the packed arm. In the F32-layer arm every minimum cosine printed as 1.0,
with final maximum absolute difference 0.000020742416.
[Per-stage evidence](../../tools/tinyasr-ggml/cpu-zapformer-20270101.json)

Use the Korean weights/reference pair with a separate native Zapformer
layer-zero diagnostic and feed the captured `l0_input` to isolate the layer.
Use the `crispasr-diff` stage comparator via `crispasr_diff::Ref`, as the
existing `tinyasr-zipformer-layer0-diff` runner does. Record absolute errors and
norms beside cosine. Add explicit intermediates inside the two prefix means
and convolution before debugging later residuals. Use an end-to-end comparison
only after the layer agrees against the exact upstream precision arm. Measure
F16 or quantized storage against that F32 baseline before choosing
tensor-specific quantization rules.
