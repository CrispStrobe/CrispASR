# Korean TinyASR predictor

The [graph](../../src/core/tinyasr_tdt_ko.h) handles one Korean prefix.
The [unit test](../../tests/test-tinyasr-ko-predictor.cpp) uses synthetic
weights and compares ten tensors to a scalar calculation for the initial
context, one emission and a history longer than six. It also checks invalid
IDs and rejection of the two-token English context. Run it in a test build
with `ctest --test-dir build -R '^tinyasr-ko-predictor$' --output-on-failure`.

The following Rust comparison is **pending**. This isolates prediction
from encoder drift, file segmentation and search.

## Inputs to freeze

- Use upstream revision `c2e03f26442ab2e4b9e14c3919a85eede2f86d84` and
  pack revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. Verify
  `ko.tzf` and the complete 570-tensor diagnostic GGUF against the
  [Korean encoder receipt](../../tools/tinyasr-ggml/cpu-zapformer-encoder-20270101.json).
  Expect TZF7, Zapformer, six context IDs, four depthwise taps, no LSTM,
  one language (Korean, slot zero) and five duration logits.
- For a subsequent joiner check reuse the [version 2 packed reference](../../tools/tinyasr-ggml/cpu-zapformer-20270101.json)
  named `ko-packed-ref.gguf` from `samples/ko-369.wav`. Keep its unprojected
  F32 `encoder_output` in ggml order `[512,80]`. Use rows 0, 40 and 79.
  The ordered allowed IDs from `joiner.out[0]` must be exactly 0 through
  3103. The blank is ID 0. Korean has no separate per-language block.

## Capture protocol

Work in a scratch copy of pinned Rust `src/model.rs`. Capture the results
of the original operations at the points below. Fail if an instrumentation
anchor is missing or ambiguous. As in the
[English capture](../../tools/reference_backends/tinyasr_decoder.py),
run separate packed and decoder-F32 arms. In the latter dequantize only
`decoder.*` and `joiner.*` when loading tensors. Record both sets of
measurements, including any disagreement.

Start every case with `Decoding::new(&model, 0)`. It supplies six blank IDs
whose embedding is learned. On each nonblank event call `model.advance`
once. On a blank preserve the previous predictor output. Save the last
invocation for each case, along with the final six context IDs.

| Events | Expected context |
|---|---|
| none, or blank only | 0 0 0 0 0 0 |
| 3103, or 3103 then blank | 0 0 0 0 0 3103 |
| 23 7 9 21 24 3103 | 23 7 9 21 24 3103 |
| 5 23 7 9 21 24 3103 | 23 7 9 21 24 3103 |

For each case, write these F32 tensors to a reference GGUF in ggml order.
Compare the context IDs exactly before comparing the stages.

| Stage | Shape | Rust observation |
|---|---|---|
| embedding | 512 × 6 | `decoder_conv2_pre` rows, oldest first |
| convolution | 512 × 4 | Four grouped three-tap ReLU outputs in `h1` |
| depthwise | 512 | `dw` after the biased four-tap reduction |
| value_gate | 512 | `decoder_y` output of `c2.lin_in.apply` |
| gated | 256 | `mid` after multiplying the first half by SiLU of the second |
| residual | 512 | `res` from the bias-free `c2.lin_out` |
| decoder_y | 512 | Last row of `h1` plus `c2.gate * res` |
| language | 512 | `lang_dec[0]` before the addition |
| mixed | 512 | `decoder_out` after adding the decoder language vector |
| projected | 512 | `dec.out` after `joiner.dec.apply` |

Require finite values and exact shapes. Use `crispasr_diff::Ref` with
`COS_FIRST_DIM` and report each minimum cosine, norm ratio and maximum
absolute error. Check repeated contexts for identical outputs within each
arm. Check the joiner on the frozen rows before attempting greedy and
beam-four search. Report top token and duration separately.

A complete recording needs the `file.rs` speech boundaries, the
`session.rs::compress` frame map and tail padding, and `text.rs` piece
assembly, character units, joins and spans. A frozen encoder comparison
alone cannot qualify file recognition or word times.
