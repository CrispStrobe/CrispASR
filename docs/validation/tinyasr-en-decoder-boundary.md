# TinyASR English decoder boundary

The retained English `en-ru-uk` TZF3 pack is a hybrid predictor with a two-token
grouped convolution, a 512-unit LSTM and a learned scalar that mixes the two.
It uses a five-class TDT duration head and includes the optional end-of-turn
head. The full inventory has no second convolution or per-language decoder
embedding. The predictor/joiner and EOU tensor names, shapes, hashes and forced
histories are in the [layout fixture](../../tests/fixtures/tinyasr-en-decoder-layout.json).

The pack revision is `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, with
uncompressed SHA-256 `78ab8bfdf294829dcc804ec9403283bb9ce4e69483ea59812c49ea5934b7ee69`.
The upstream Rust revision is `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
The version 1 receipt records all 805 Rust-verified expanded F32 tensors.
The version 2 `en-ru-uk-packed-ref.gguf` already has `encoder_output` of shape
`[512,273]` and `language_id = 0`. Its default beam-4 search retains the final
transcript but leaves per-step decoder tensors and EOU output unrecorded.

## Predictor and joiner

The grouped convolution starts with context `[0,0]`. Both IDs address the
learned blank embedding. The LSTM starts with zero hidden and cell states and
steps over blank once. Each emitted nonblank ID pushes one token into the
history and advances the LSTM once. A blank choice leaves both predictor
branches intact. Equal two-token suffixes allow sharing the convolution,
while LSTM state depends on the full prefix. See `model.rs` lines 1634–1674,
1755–1768, 2000–2007 and 2511–2533.

- **Convolution.** Get two `[512]` embedding rows, oldest first. The raw
  weight is `[out=512,in_group=4,tap=2]` in checkpoint order. For output `o`,
  read channels `4*floor(o/4)..4*floor(o/4)+4` in each row. There is no bias.
  Sum both taps and apply ReLU to produce `[512]`. The Rust loader repacks
  by `[group,tap,input,output-within-group]`. Treat the repack as a memory
  layout change and keep the tap order. See `model.rs:1657–1675,2060–2099`
  and `kernels.rs:773–835`.
- **LSTM.** Both input and recurrent matrices are `[2048,512]`. Sum the two
  checkpoint bias vectors once, form `W_ih e + combined_bias + W_hh h`, and
  split as `input, forget, candidate, output`. Apply sigmoid to the three
  gates and tanh to the candidate. Update `c = f*c + i*g` and `h = o*tanh(c)`.
  Apply the bias-free `[512,512]` LSTM projection and multiply by the stored
  gate scalar before adding to the convolution result. This combined
  predictor is the input to the biased decoder projection. See
  `model.rs:1219–1243,1755–1768,1871–1881`.
- **Joiner.** Project the unprojected encoder row `[512]` and the predictor
  `[512]` through separate biased `[512,512]` affine maps. Apply `tanh` to
  their sum and score it against separate biased token and duration heads.
  Raw checkpoint token weights are `[3104,512]`, and duration weights
  are `[5,512]`. Keep the row ordering of the compact language projection.
  English starts with global rows `0..1056` exclusive, from 32 shared and
  1024 English entries. Filter pieces containing `ґ` or `Ґ`, which are owned
  by Ukrainian in this pack. Use the actual vocabulary to record the
  ordered local-to-global ID map and retained count. The cropped frontend
  archive provides the language settings without the vocabulary strings.
  Normalize token probabilities over the retained language rows only. See
  `model.rs:1698–1754,1987–1998`.

## Search and optional EOU

- **Greedy TDT.** Choose the highest token logit first, resolving ties by
  the first retained row. For blank, choose the highest duration among
  `1..4` and keep the predictor. For a nonblank, choose among `0..4`, record
  the token at the current encoder frame with `token_logit - logsumexp`
  over the retained token logits, then advance the predictor. Five successive
  zero-duration token emissions force a one-frame advance. The returned
  token log probability excludes the duration probability. The frame
  clock is 40 ms. See `model.rs:2372–2409`.
- **Beam TDT.** Stock full-context search uses width 4. Keep separate token
  and duration log-softmax arrays. Rank the best token rows per hypothesis,
  then their valid token/duration pairs by cumulative score, optionally
  adding context bias for nonblank tokens. Reject blank with duration zero.
  Route zero-duration candidates to another round on the same frame and
  positive-duration candidates to their destination frame or terminal list.
  Merge equal token histories with log-add within the same destination list
  and retain the first representative. Advance a pending predictor only
  when its candidate survives pruning. The same-frame loop is inclusive
  (`0..=5`), followed by a forced one-frame advance for remaining candidates.
  The ordinary RNN-T branch uses a different, one-symbol-per-frame modified
  beam policy and cannot serve as this pack's oracle. See
  `model.rs:2144–2361,2436–2455`.
- **EOU.** Run it independently on a full-context greedy pass.
  Keep the last up to 50 valid encoder rows right-aligned in the position
  table. Apply a biased affine map to 192 channels, GELU, and the matching
  positional rows. Affine attention scores and softmax produce a 192-channel
  pooled row. Concatenate it with the last projected row and a 96-channel
  affine/GELU projection of the predictor. To construct that predictor,
  remove emitted ID 12, then replay `[blank] + filtered tokens` through
  the LSTM and take the filtered two-token convolution suffix. The EOU
  predictor excludes the decoder joiner projection. The concatenated 480
  channels go through biased `480 → 192`, GELU, and biased `192 → 1`, then
  sigmoid. The reference GELU uses an erf approximation. See
  `model.rs:1146–1216,2458–2499`.

## Reuse and the first independent trace

`src/xasr.cpp:711–792` demonstrates raw layout for grouped convolution, bias-free
ReLU, joiner projection, tanh and score batching across unchanged predictor
states. Its startup uses `[-1,blank]` and a zero sentinel. It suppresses unknown
tokens and allows only one emission per frame. Use the underlying operations
without that search policy. `src/core/rnnt_ggml.h:47–64` already contains an
`i,f,g,o` LSTM cell. Preserve the Rust bias-add ordering for the numerical
comparison. The existing RNNT CPU and ggml joint helpers use ReLU. The
TinyASR joiner uses tanh. The existing packed F16 optimization is a separate
precision arm.

Use the frozen encoder archive as input, then export independent Rust captures
for these boundaries:

| Boundary | Minimum reference values and weights |
|---|---|
| Teacher-forced predictor | Fixture histories, gathered embedding rows, convolution output, combined LSTM gates, `h`, `c`, LSTM projection, the gated sum and decoder projection. Eight predictor tensors and the decoder projection pair. IDs in the forced histories are embedding indices and do not claim acoustic emissions. |
| Fixed-row joiner | Frozen unprojected encoder rows and predictor output, both projections, tanh hidden, ordered permitted global IDs, all token and duration logits, log-softmax, argmax and runner-up margins. Encoder projection pair, output pair and duration pair. A handful of output rows can test matrix layout. Argmax and log probabilities require every retained row. |
| Search | Record source and destination frame, token index/ID, duration, predecessor, token and duration log probabilities, total score, and post-merge winners through greedy and beam-4. Score-only fixtures can check scheduling without weights. Include a possible duration-zero emission, forbidden blank/zero pair, and a duplicate-history merge. |
| Optional EOU | Capture greedy filtered IDs, valid count, right-aligned encoder position indices, unprojected reconstructed predictor, projected rows, attention scores and pooled row, last row, concatenation and final logit/probability. Test lengths below and above 50. Add the separate 11-tensor EOU subset only for this check. |

The full predictor/joiner subset is 16 tensors and 24,307,864 bytes when expanded
to F32. The EOU subset adds 11 tensors and 1,000,328 bytes, excluding metadata.
Keep compact English rows only after proving the upstream ID map. Run the
original packed and explicitly expanded decoder weight arms on the same saved
encoder rows. Expansion reconstructs values stored in the TZF and does not
recover its pre-quantization checkpoint. Compare each boundary with
`crispasr_diff::Ref`, including norms and absolute error, before judging the
decoded token sequence. Change storage precision only in a subsequent
controlled comparison.

The model-free check matched all 27 tensor shape/hash records against the
retained inventory, checked three archive hashes and the English encoder
dimensions and language slot, and verified the six forced context descriptions.
The numerical teacher-forced check follows below. Native parity and EOU
probabilities remain separate validation boundaries.

## Optional teacher-forced capture

The scratch-only capture uses the pinned Rust sources and the exact English
TZF and v2 encoder archive identified in the layout fixture. It reads stored
encoder frames 0, 136 and 272 without running the encoder. It covers the start
state, a forced blank with no predictor update, the first two updates, and two
histories that share the same last two tokens but have different LSTM prefixes.
The forced blank checks state reuse. It does not assert that a scored frame
chooses blank.

With the pinned source tree and both local inputs available:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m tools.reference_backends.tinyasr_decoder \
    --source TINYASR_SOURCE --model en-ru-uk.tzf \
    --encoder-reference en-ru-uk-packed-ref.gguf \
    --precision packed --output en-decoder-packed-ref.gguf
```

Use `--precision f32` with a different output path to expand only `decoder.*`
and `joiner.*` weights while keeping the encoder reference fixed. The GGUF keys
`decoder_encoder_row_ids`, `decoder_encoder_input`, `decoder_encoder_proj`
and `decoder_allowed_ids` identify the shared inputs and output rows. Each
`decoder_<case>_*` group records the context, grouped convolution output,
combined LSTM gate preactivations in `i,f,g,o` order, `h`, `c`, mixed predictor,
decoder projection, tanh joiner hidden rows, and pre-softmax token and duration
logits. ID tensors use exact integer-valued F32 entries, consistent with the
other reference dumps. The packed output path uses the upstream language row
map verbatim. Beam and EOU traces remain separate validation boundaries.

Both decoder precision overlays passed `rustc --emit=metadata` on the exact
pinned Rust tree. The three model-free decoder layout tests and seven existing
reference tests passed. The staged Rust files were byte-identical before and
after the change for default, frontend F32, layer-zero packed, layer-zero F32,
and encoder-wide F32 modes.

Kaggle CPU version 7 ran both teacher-forced arms from
`49a5fac23f4e4a10781bdfc5739d117a2564c338`. Each archive contains 64 tensors
and shares the exact three encoder rows and order of all 1,056 English
candidate IDs. The 16-tensor dequantized predictor and joiner subset matched
the independently verified v1 tensor inventory.

The packed and F32-decoder arms agreed on all 18 token argmaxes and all
18 duration argmaxes. Grouped convolution outputs were byte-identical.
Maximum absolute differences were 0.2362299 for token logits, 0.1202812 for
duration logits and 0.06211287 for the LSTM gates. This compares upstream
arithmetic from frozen encoder rows. It supplies the fixture for native
predictor and joiner work. [Exact inputs and results](../../tools/tinyasr-ggml/cpu-decoder-reference-20270101.json)
