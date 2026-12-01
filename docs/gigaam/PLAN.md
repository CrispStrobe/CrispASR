# GigaAM-v3 / GigaAM-v4 port — PLAN

Port of [`ai-sage/GigaAM-v3`](https://huggingface.co/ai-sage/GigaAM-v3) — Russian
ASR, 16-layer rotary Conformer (220 M) + CTC or RNN-T head — and of
[`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4) (offline, see
"GigaAM-v4" at the end).

## NOW — active work

**DONE.** Port landed and validated; nothing in flight.

- Runtime, converter, reference dumper, diff branch, CLI adapter, session C ABI,
  registry, quantizer rules, tests, docs — all on `feat/gigaam-v3`.
- GGUFs published to
  [`cstr/gigaam-v3-GGUF`](https://huggingface.co/cstr/gigaam-v3-GGUF)
  (4 variants × f16 / q8_0 / q4_k).
- Per-stage reference archives for `crispasr-diff` are in
  `cstr/crispasr-regression-fixtures` under `gigaam-<variant>/gigaam_example/`.

## Acceptance results

`crispasr-diff gigaam <model> <ref> example.wav` on GigaAM's own 11.29 s
`example.wav`, against a PyTorch reference dumped from the upstream
`modeling_gigaam.py` (`tools/reference_backends/gigaam.py`):

| variant | quant | mel | encoder cos_min | head | transcript vs PyTorch |
|---|---|---|---|---|---|
| all four | f16 | 1.000000 | **1.000000** | 1.000000 | **byte-identical** |
| all four | q8_0 | 1.000000 | 0.9974 – 0.9988 | 1.000000 | **byte-identical** |
| `ctc`, `rnnt` | q4_k | 1.000000 | 0.95 – 0.99 | 1.000000 | **byte-identical** |
| `e2e_ctc` | q4_k | 1.000000 | 0.982 | 1.000000 | one spurious trailing `,` |
| `e2e_rnnt` | q4_k | 1.000000 | 0.987 | 1.000000 | content identical; 4 words lose their capital |

The head stages (`ctc_log_probs`, `joint_enc_proj`, `pred_initial`,
`joint_logits_t0`) are unaffected by the encoder quant because the quantizer
keeps `joint.*` / `decoder.*` / `head.ctc.*` at source precision.

**Registry default is q8_0**, not q4_k: 249 MB is small enough that the exact
transcript is worth the extra 95 MB.

Perf on M1 Metal, 11.29 s clip: e2e_rnnt q8_0 **43.4× realtime**, ctc q8_0
**35.0× realtime** (both after the `sole_language()` fix below; before it, the
whisper-tiny LID pass halved the e2e number to 21.3×).

## What the blueprint actually does (the three easy-to-miss details)

Read off `modeling_gigaam.py`, not inferred from Conformer convention:

1. **RoPE lands on the block INPUT, before the Q/K/V projections.**
   `RotaryPositionMultiHeadAttention.forward` gets `x, x, x`, rotates
   `query`/`key` while they are still the raw hidden state viewed as
   `(T, B, n_heads, head_dim)`, and only then calls `forward_qkv`. So
   `Q = Wq·RoPE(x)`, `K = Wk·RoPE(x)`, `V = Wv·x` — **V is projected from the
   unrotated input.**
2. **The rotary base is 5000, not 10000.** `RotaryPositionalEmbedding` is
   constructed `(d_model // n_heads, pos_emb_max_len)` against
   `PositionalEncoding.__init__(self, dim, base)`, so `pos_emb_max_len` lands
   in the `base` slot. The converter writes it out as `gigaam.rope_base`
   instead of letting the runtime re-derive it.
3. **`conv.batch_norm` is a LayerNorm.** `conv_norm_type='layer_norm'` makes
   the conv module's `batch_norm` submodule an `nn.LayerNorm`; its weight/bias
   are LN affine parameters and there are no running stats to fold.

Getting any of these wrong is silent — the shapes all still line up.

## Two integration bugs that only showed up end-to-end

Per-stage parity was clean on the first run; both of these were invisible to
the diff harness (HARD RULE #3b — the harness ends at the logits):

- **FireRedPunc was injecting full-width CJK punctuation into Russian.** The
  charwise `ctc` / `rnnt` revisions emit unpunctuated lowercase Cyrillic, so
  `crispasr_should_auto_enable_punctuation` fired — and the auto-enabled
  restorer is a Chinese/English model. Output read
  `надеждой， сладкой ... зеленый。`. Fix: declare `CAP_PUNCTUATION_NATIVE` for
  every revision (for the `e2e_*` ones because they already punctuate, for the
  charwise ones because the available restorer is worse than nothing). An
  explicit `--punc-model` still applies — the cap only gates the *auto* path.
- **A whisper-tiny LID pass was running on a Russian-only model.** `-l auto` is
  the default and gigaam has no `CAP_LANGUAGE_DETECT`, so the CLI downloaded and
  ran `ggml-tiny.bin` to "detect" a language the model cannot change (#227).
  Fix: `sole_language() == "ru"`.

## Not done / follow-ups

- **No `tests/regression/manifest.json` entry.** The manifest pins the fixtures
  repo to one revision SHA, and adding an entry means a coordinated re-bake
  (`tools/kaggle-regression.py` MODE=rebake) that re-pins every other backend.
  That is its own change, not a rider on the port. The ref archives are already
  uploaded, so the entry is a small follow-up once a re-bake happens anyway.
- **Flash attention is opt-in** (`CRISPASR_GIGAAM_FLASH=1`). The manual
  QK^T + `soft_max_ext` + V path is what the per-stage diff was validated on;
  flash accumulates differently, so it needs its own A/B (both arms
  back-to-back under identical load) before the default can flip.
- **RNN-T / CTC decode runs on the CPU**, not `core_rnnt_ggml::Decoder` (that
  helper hardcodes a 2-layer LSTM; GigaAM's predictor has one). Until the
  decoder follow-up to #621 it was scalar loops everywhere but Apple — on
  Multilingual-v2's 4027-token joint ~17.7 s of a 10.7 min file at any
  thread count. Now `core/packed_linear.h` (SIMD, one output per lane, the
  scalar loop's rounding, threaded), the joint on 8-frame windows like the
  reference, one batched encoder projection; Accelerate keeps cblas. Output
  is byte-identical to the scalar decoder (full JSON incl. token p).
- **Long audio** relies on the CLI's VAD/chunking. Upstream's own recipe
  segments with pyannote at 22 s max / 30 s hard; the model has a ~25 s
  practical window (full attention, O(T²)). Worth checking whether a
  gigaam-specific `vad_slice_cap_seconds()` beats the flat default on a long
  Russian clip.
- **`ssl` revision not converted** — it is the bare HuBERT-CTC encoder with no
  head, so it produces no transcript.

## Env gates

| var | effect |
|---|---|
| `CRISPASR_GIGAAM_BENCH=1` | per-stage timings (mel / encoder / decode) |
| `CRISPASR_GIGAAM_DEBUG=1` | encoder output min/max/mean |
| `CRISPASR_GIGAAM_FLASH=1` | `ggml_flash_attn_ext` in the encoder (opt-in) |
| `CRISPASR_GIGAAM_FORCE_SCALAR=1` | scalar LSTM/joint/CTC kernels instead of SIMD (same bits) or cblas |
| `CRISPASR_GIGAAM_QUANT_ALL=1` | let `crispasr-quantize` quantize the heads too |

## Reproducing

```bash
python models/convert-gigaam-to-gguf.py --model ai-sage/GigaAM-v3 \
    --revision e2e_rnnt --output gigaam-v3-e2e-rnnt-f16.gguf
./build/bin/crispasr-quantize gigaam-v3-e2e-rnnt-f16.gguf \
    gigaam-v3-e2e-rnnt-q8_0.gguf q8_0

python tools/dump_reference.py --backend gigaam \
    --model-dir <snapshot>/e2e_rnnt --audio example.wav \
    --output gigaam-v3-e2e-rnnt-ref.gguf

./build/bin/crispasr-diff gigaam gigaam-v3-e2e-rnnt-q8_0.gguf \
    gigaam-v3-e2e-rnnt-ref.gguf example.wav
```

`example.wav` is
`https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/example.wav`.

## GigaAM-v4 (#618, offline)

Port of [`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4) —
Russian + English, Zapformer encoder, the v3 heads. Same runtime and backend
name; a GGUF with `gigaam.encoder_type = "zapformer"` takes the new encoder
path (architecture: `docs/architecture.md#gigaam`, "GigaAM-v4 (Zapformer)").

- **Converter** `models/convert-gigaam-v4-to-gguf.py` (safetensors + numpy,
  no torch). One head per GGUF, like v3's revisions: `--revision rnnt|ctc`,
  `--head e2e|raw`. Encoder matrices F16 (the checkpoint's own precision),
  `--quant q8_0`, or `--outtype f32`; frontend, norms, scalars, depthwise
  kernels, the RoPE table and the heads stay as stored. The per-stack
  settings, comma-separated strings in the HF config, become integer arrays
  (`gigaam.zap.*`). Unimplemented options (`language_conditioning`, a
  non-causal frontend, Swish activations, `embed_dim`) and unmapped tensors
  are errors.
- **Runtime**: Zapformer graph in `src/gigaam.cpp`; mel, decode, C ABI,
  sessions and the CLI adapter unchanged apart from the v4 log line.
- **Reference**: `tools/reference_backends/gigaam.py` handles v4 snapshots
  (`GIGAAM_HEAD=e2e|raw`); `encoder_layer_K` is stack K. Note that
  `from_pretrained` on a local v4 snapshot also wants `vad.safetensors` and
  `vad_config.json` from the repo.

### Acceptance

`crispasr-diff gigaam` against the dump of `modeling_gigaam.py`
(`ai-sage/GigaAM-v4@rnnt` 9fe3ebf5 / `@ctc` 5b81216a, fp32), CPU (x86-64,
AVX-512):

| GGUF | clip | encoder_output (vs PyTorch) | transcript |
|---|---|---|---|
| e2e RNN-T F16 | example.wav (11.3 s) | cos 1.000000, max_abs 7.6e-6, rms 9.4e-7 | byte-identical |
| e2e RNN-T F16 | 45 s Russian lecture (odd frame count, 1125) | cos 1.000000, max_abs 6.0e-5, rms 2.0e-6 | byte-identical |
| raw RNN-T F16 | example.wav | cos 1.000000, max_abs 7.6e-6 | byte-identical |
| e2e RNN-T F16 | LibriSpeech test-other (odd frame count, 63) | cos 1.000000, max_abs 6.4e-6 | byte-identical |
| e2e CTC F16 | example.wav | cos 1.000000, max_abs 2.4e-4 | byte-identical |
| e2e RNN-T Q8_0 | example.wav | cos_min 0.99938 | byte-identical |

CLI transcripts (`crispasr -ck 0`) against the PyTorch transcripts of the
same audio: example.wav, the 45 s lecture, `sample_16k.wav`, four LibriSpeech
test clips and a 5 min lecture cut into the reference's 14 chunks of ≤ 25 s
— RNN-T F16 e2e 21/21 and raw 21/21 byte-identical; CTC F16 e2e 3/3 and
raw 3/3; Q8_0 raw 21/21,
Q8_0 e2e 18/21 (three single-word differences: "forwarded" → "foaded",
"Cove" → "Covio", one dropped word). `crispasr-quantize … q8_0` on the
F16 GGUF gives the same transcripts as `--quant q8_0`. The CLI passes its
`-fa` default (on) as `use_flash`, so these runs use `ggml_flash_attn_ext`,
while `crispasr-diff` above runs the manual QK^T / softmax path: both
attention paths match the reference.

RoPE: `modeling_gigaam.py` rotates with a cos/sin table stored in F16 in the
checkpoint. The GGUF keeps that table (`encoder.rope.{cos,sin}`, 640 KB) and
the graph rotates with it; with exact `ggml_rope_ext` instead (the fallback
when the table is absent or a chunk exceeds its 10 000 positions = 400 s) the
encoder differs by ~1e-4 rms and the transcripts above were still identical.

### Not done / follow-ups

- **Streaming** (160 / 320 / 640 ms chunks, `GigaAMStreaming`), GigaAM's own
  long-form VAD (`vad.safetensors`) and the language-conditioned
  GigaAM-Multilingual-v2 are not ported.
- **`-l en`.** The adapter keeps `sole_language() == "ru"`, which the CLI
  checks before the model is loaded, so `-l en` is rejected for v4 too;
  English audio is transcribed under the default `-l auto` (or `-l ru`) —
  the model has no language input either way.
- **Registry / published GGUFs**: none yet; `-m auto` still resolves to v3.
- **Long audio** goes through the CLI's chunking (30 s default), which is
  also upstream's `transcribe` limit (`LONGFORM_THRESHOLD`).
