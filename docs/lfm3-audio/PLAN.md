# LFM3-Audio (#743) — port plan and interface contract

## NOW — active work

- Branch `feat/743-lfm3-audio`. Scope: **ASR first** (speech in → text out).
  Speech output (LiquidCodec 24 kHz FSQ 12-codebook detokenizer + MaskGIT depth
  decoder) is a later section.
- Native runtime `src/lfm3_audio.cpp` (c432a8314): **tiny-model parity
  passed** (2026-12-22). A seeded random-init LFM3-Audio (4-layer encoder with
  sliding window 4, 6-layer backbone conv/full/sliding with window 8, partial
  RoPE 0.5, GQA, sandwich norms) built from the upstream remote code, F32 GGUF
  via the converter, reference from the real HF forward on 3 s of jfk.wav:
  every stage mel → logits cos 1.000000 with equal norms (worst maxabs 1.1e-3
  on mel, ≤ 9e-5 elsewhere), prompt ids identical (58), all 8 greedy ids and
  the transcript identical. Covers prefill + 8 KV/conv-state decode steps
  across both window sizes.
- In flight: real 2B conversion + quants, hosted fp32 reference for the 2B
  model, integration wiring.

## LFM3-Omni-2B (#743 follow-up) — comparison with LFM3-Audio-2B

Branch `feat/lfm3-omni-743`. Revisions compared: Omni `481be81f08f3`, Audio
`58b8831d765f` (small `.py`/`.json` files plus the safetensors JSON header
fetched with an HTTP range; no weights downloaded).

**Same (weights differ, structure does not):**
- `text_config` (Omni) == `lfm` (Audio) value for value; the encoder LFM2
  config is identical as well (17 layers, window 32, 768/1792, θ 1e6).
- `modeling_lfm3.py`, `lfm3_conv.py`, `configuration_lfm3.py`, `tokenizer.json`
  and `LICENSE` are byte-identical.
- Per-function AST comparison of `modeling_lfm3_omni.py` against
  `modeling_lfm3_audio.py` (class prefix normalised): downsampler, encoder,
  projector (`nn.LayerNorm(768)` default eps 1e-5, erf GELU), RMSNorm, depth
  decoder, `generate` / `_generate` / `_sample` are identical. Only
  `_placeholder_token_ids`, `forward`, `Model.__init__` / `Model.forward`
  (vision inputs) differ, and the Omni-only `MultiModalProjector` /
  `get_{image,video}_features` are added.
- The feature extractor computes the same features (it only drops the legacy
  config loader and moves the streaming cache class).
- Checkpoint: the Omni keys are the HF (post-rename) names of the LFM3-Audio
  `register_checkpoint_conversion_mapping`. The converter's plan for the Omni
  header is identical to the Audio plan (527 tensors, same names, shapes and
  storage; all 61 shared metadata values equal). There are no
  `depth_embeddings.*.to_logits` copies (tied).
- Omni's `projector_layer_norm_eps 1e-6`, `projector_hidden_size 4096` and
  `downsample_factor 2` belong to the **vision** `multi_modal_projector` only.

**Extra tensors (skipped; 138 keys):** `model.vision_tower.*` (patchifier,
embedding_norm, 14 layers: 8 conv with `spatial_conv`, 6 attention) and
`model.multi_modal_projector.{layer_norm,linear_1,linear_2}.*`. The converter
skips exactly the set derived from `vision_config` (shapes checked) and still
fails on any other key.

**Different: the ASR prompt and the suppression set (runtime, not graph):**
- Audio placeholders are wrapped in the media span
  (`processing_lfm3_omni.py` `replace_audio_token` → `_wrap`, `audio_markers:
  true` in `processor_config.json`): `<|vision_start|>`(125009) `<|audio|>`×N
  `<|vision_end|>`(125010).
- The generation prompt ends with an empty think block (`chat_template.jinja`,
  `add_generation_prompt` branch): `<|im_start|>assistant\n<think></think>`
  (124901 124902, added non-special tokens).
- Rendered and tokenized: Omni = Audio ids + 125009 before the audio run +
  125010 after it + 124901 124902 at the end (+4 tokens).
- Card recipe: `generate(max_new_tokens=1024, generation_mode="text")`.
  Text mode suppresses `_placeholder_token_ids` + mixed_start + audio_start =
  {125031 audio, 125032 audio_out, **125030 image, 125029 video**, 125015,
  125012}. The runtime suppresses only the first, second, fifth and sixth of
  these. EOS {124900, 125014}, greedy (temperature 0), repetition penalty 1.0
  are unchanged.
- The Omni card documents only `Perform ASR in <language>.`; the
  language-free `Perform ASR.` (the runtime default without `-l`) appears only
  on the Audio card.

`src/lfm3_audio.cpp` hard-codes the Audio prompt (`build_prompt`) and the
four-id suppress list (`transcribe_impl`), so an Omni GGUF loads and runs but
does not follow the Omni recipe. **Held for a runtime decision by the
runtime owner.** Kaggle conversion, reference dumps, publish and registry
entries wait on that decision. The converter (runtime-neutral) already
accepts Omni and writes `lfm3audio.source_model_type = "lfm3_omni"` plus
`media_start_id, media_end_id, think_open_id, think_close_id, image_id,
video_id` for the runtime to use.

## Blueprint facts (read from the upstream `modeling_*.py`, revision as of 2026-12-22)

Source: `LiquidAI/LFM3-Audio-2B` (`trust_remote_code`, needs transformers ≥ 5.20.2).
Checkpoint keys are the *training* names; HF renames them at load
(`register_checkpoint_conversion_mapping` at the end of `modeling_lfm3_audio.py`).

Front end (`feature_extraction_lfm3_audio.py`):
- 16 kHz mono. Right-pad to `pad_length(n)` = `max(400, n + (-(n-400) % 160))`.
- `torch.stft(n_fft=400, hop=160, win=400, hann_window(400) periodic, center=False)`,
  power = |X|², `mel_filter_bank(201, 128, 0, 8000, 16000, norm="slaney", mel_scale="slaney")`,
  `log10`, clamp min −12, then `(x + 4) / 4`.
- T_mel = `1 + (padded − 400) // 160`; audio tokens = `ceil(T_mel / 8)`.

Encoder (`Lfm3AudioEncoder`):
- Downsampler on (1, 128 mel, T): `conv_in` Conv2d(1→256, k3 s2 p1) → SiLU →
  `conv_mid` depthwise Conv2d(k3 s2 p1) → `lin_mid` 1×1 → SiLU → `conv_end`
  depthwise (k3 s2 p1) → `lin_end` 1×1 → SiLU → flatten(channels, mel/8=16) to
  4096 (index = c·16 + f) → `lin_out` Conv1d(4096→768, k1).
- 17-layer **LFM2** model (`model_type lfm2`), hidden 768, FFN 1792 (SwiGLU
  w1/w3/w2), RMSNorm `weight * x`, eps 1e-5. Layer types:
  `conv conv attn conv conv attn …` (see GGUF `enc_layer_types`).
  Short conv: `in_proj` 768→3·768 split (B, C, x); `y = C * conv_k3_causal(B*x)`; `out_proj`.
  Attention: 8 heads × 96, 4 KV heads, per-head `q_layernorm`/`k_layernorm`
  RMSNorm before RoPE, NEOX RoPE over all 96 dims, θ = 1e6, `out_proj`, no gate.
  **Causal mask with sliding window 32** (key allowed iff `q-32 < k ≤ q`).
  Final `embedding_norm` RMSNorm.
- Projector: LayerNorm(768, affine, eps 1e-5) → Linear 768→2048 → GELU (erf) → Linear 2048→2048.

Backbone (`Lfm3Model`, 24 layers, hidden 2048, FFN 7680, vocab rows 128000, tied lm_head):
- Every layer: `h = x + post_op_norm(op(op_norm(x)))`; `h = h + post_ffn_norm(ffn(ffn_norm(h)))`
  (sandwich norm, all RMSNorm `weight * x`, eps 1e-5).
- Short conv: same gated scheme as LFM2, kernel **7**, no bias.
- Attention (full and sliding layers): 16 heads × 128, 4 KV heads; q/k
  per-head RMSNorm before RoPE; RoPE NEOX (`rotate_half`);
  `out = o_proj((attn · sigmoid(gate_proj(x_normed)))` — the gate is one scalar per head.
  - `full_attention`: θ = 1e6, **zero-tail partial RoPE**: inv_freq has
    32 entries `θ^(-2i/128)`, i < 32, followed by 32 zeros, rotate_half over the
    full 128 dims → pairs (i, i+64) rotate for i < 32, the rest are identity.
    (ggml: NEOX, n_dims = 128, freq_factors = [1]*32 + [inf]*32.)
  - `sliding_attention`: θ = 1e4, full rotation, window 256 (`q-256 < k ≤ q`).
- Final `embedding_norm` RMSNorm, logits = embed_tokens · h.

Prompt (chat template, ASR):
```
<|startoftext|><|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n<|audio|>×N_audio<|im_end|>\n<|im_start|>assistant\n
```
`SYSTEM` = `Perform ASR in <English language name>.` or `Perform ASR.`.
Decode: greedy, repetition_penalty 1.0, stop on 124900 `<|im_end|>` or 125014 `<|text_end|>`;
suppress (−inf) 125031 `<|audio|>`, 125032 `<|audio_out|>`, 125015 `<|mixed_start|>`, 125012 `<|audio_start|>`.
Decode with `skip_special_tokens=True`. Tokenizer: byte-level BPE (124893 base
tokens + 140 added), llama3-style split regex.

## GGUF contract (`general.architecture = "lfm3audio"`)

Metadata (`lfm3audio.*`, u32 unless noted):
`sample_rate, n_mels, n_fft, hop_length, win_length, log_floor(f32), norm_offset(f32), norm_divisor(f32), encoder_stride(=8)`,
`enc_conv_channels, enc_hidden, enc_ffn, enc_n_layers, enc_n_heads, enc_n_kv_heads, enc_head_dim, enc_conv_kernel, enc_sliding_window, enc_rope_theta(f32), enc_norm_eps(f32), enc_layer_types (u32 array: 0=conv 1=full_attention 2=sliding_attention)`,
`llm_hidden, llm_ffn, llm_n_layers, llm_n_heads, llm_n_kv_heads, llm_head_dim, llm_conv_kernel, llm_sliding_window, llm_vocab_rows, llm_norm_eps(f32), llm_layer_types (u32 array), llm_full_rope_theta(f32), llm_full_rope_partial(f32), llm_sliding_rope_theta(f32), llm_sliding_rope_partial(f32), llm_sandwich_norm`,
`proj_ln_eps(f32)`,
token ids: `bos_id, pad_id, eos_ids (u32 array), im_start_id, im_end_id, text_end_id, audio_id, audio_out_id, audio_start_id, mixed_start_id`,
TTS (carried for later): `codebooks, codebook_size, maskgit_steps, interleaved_n_text, interleaved_n_audio, depth_* (hidden, ffn, n_layers, n_heads, n_kv_heads, head_dim, rope_theta, norm_eps)`.
Tokenizer: `tokenizer.ggml.model = "gpt2"`, `tokenizer.ggml.tokens` (all ids 0..125032 incl. added), `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`, `tokenizer.ggml.pre = "lfm3"`.

Tensors (ggml dims are the reverse of the torch shape):
| GGUF name | source key | storage in f16 GGUF |
|---|---|---|
| `mel.filters` [201 × 128 torch (freq, mel)] | computed with `transformers.audio_utils.mel_filter_bank` | F32 |
| `mel.window` [400] | `torch.hann_window(400)` periodic | F32 |
| `enc.ds.conv_in.{weight,bias}` | `encoder.downsample.conv_in.*` | F32 |
| `enc.ds.conv_mid.*`, `enc.ds.lin_mid.*`, `enc.ds.conv_end.*`, `enc.ds.lin_end.*` | same | F32 |
| `enc.ds.lin_out.weight` (squeeze to [768, 4096]) / `.bias` | `encoder.downsample.lin_out.*` | F16 / F32 |
| `enc.blk.{i}.op_norm.weight`, `.ffn_norm.weight` | `encoder.lfm.lfm.layers.{i}.operator_norm/ffn_norm` | F32 |
| `enc.blk.{i}.conv.in_proj.weight`, `.conv.out_proj.weight` | `...conv.in_proj/out_proj` | F16 |
| `enc.blk.{i}.conv.kernel` (squeeze to [768, 3]) | `...conv.conv.weight` | F32 |
| `enc.blk.{i}.attn.{q,k,v,o}.weight` | `...self_attn.{q,k,v,out}_proj` | F16 |
| `enc.blk.{i}.attn.{q_norm,k_norm}.weight` | `...self_attn.{q,k}_layernorm` | F32 |
| `enc.blk.{i}.ffn.{w1,w2,w3}.weight` | `...feed_forward.w*` | F16 |
| `enc.out_norm.weight` | `encoder.lfm.lfm.embedding_norm` | F32 |
| `proj.ln.{weight,bias}`, `proj.fc1.{weight,bias}`, `proj.fc2.{weight,bias}` | `mlp.model.{0,1,3}.*` | F32 / F16 weights |
| `llm.tok_embd.weight` | `lfm.model.embed_tokens.weight` | F16 |
| `llm.blk.{i}.{op_norm,post_op_norm,ffn_norm,post_ffn_norm}.weight` | `lfm.model.layers.{i}.*` | F32 |
| `llm.blk.{i}.conv.{in_proj,out_proj}.weight`, `llm.blk.{i}.conv.kernel` ([2048, 7]) | `...conv.*` | F16 / F32 |
| `llm.blk.{i}.attn.{q,k,v,o,gate}.weight` | `...self_attn.{q,k,v,o,gate}_proj` | F16 |
| `llm.blk.{i}.attn.{q_norm,k_norm}.weight` | `...self_attn.{q,k}_norm` | F32 |
| `llm.blk.{i}.ffn.{w1,w2,w3}.weight` | `...feed_forward.w*` | F16 |
| `llm.out_norm.weight` | `lfm.model.embedding_norm` | F32 |
| `tts.codebook_embd.weight`, `tts.depth.linear.{weight,bias}`, `tts.depth.mask_embd`, `tts.depth.blk.{i}.*` (same sub-names as llm), `tts.depth.out_norm.weight`, `tts.depth.cb.{j}.{embd,norm}.weight` | `codebook_embedding`, `depth_linear`, `mask_embedding`, `depthformer.model.*`, `depth_embeddings.{j}.*` (`to_logits` is tied, skip) | F16 / F32 norms |

## Quantization policy (`crispasr-quantize`, arch `lfm3audio`)

Quantize only the big mat-mul weights. Keep at source precision (F32/F16):
all norms, biases, `*.conv.kernel`, `enc.ds.*` (incl. `lin_out`), `mel.*`,
`attn.gate` (tiny [2048→16] and feeds a sigmoid), `proj.*` (the
audio→LLM boundary; 4.7 M params), `attn.{q,k}_norm`, `tts.depth.mask_embd`.
`llm.tok_embd` is also the tied output head: never below Q6_K — in Q4_K/Q5_K
mixes write it as Q6_K, in Q8_0 as Q8_0.
Encoder matmuls (`enc.blk.*`, ~100 M params) are small and run once per
utterance: never below Q8_0.

## Reference stages (crispasr-diff)

See `src/lfm3_audio.h`. Reference produced by the **real** HF
`Lfm3AudioForConditionalGeneration` (float32, `attn_implementation="eager"`)
with forward hooks; prompt built by the HF processor's `apply_chat_template`.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `CRISPASR_LFM3_AUDIO_DEBUG=1` | off | stage timing summary + per-graph build/alloc/compute ms |
| `CRISPASR_LFM3_AUDIO_KV_F16=1` | off (F32 KV) | F16 KV cache |
| `CRISPASR_LFM3_AUDIO_REPACK=1` | off | CPU: matmul weights into ggml's repacked (interleaved) GEMM buffer type |
| `CRISPASR_LFM3_AUDIO_FRESH_ALLOC=1` | off | legacy: new gallocr per graph (default keeps one per graph shape) |
| `CRISPASR_LFM3_AUDIO_SPLIT_EMBED=1` | off | legacy: separate get_rows graph per decode token (default embeds in the step graph) |

## Performance (before any default flip)

Graph build + gallocr ≈ 1–3 ms per decode step against 450–770 ms of compute
(VPS, q4_k, 4 threads, loaded box), so a bucketed step-graph cache cannot pay
here (core/step_graph_cache.h header: the lever only pays when prep is a large
share of a step). Compute is the lever. First local look (noisy box, 1 run):
`REPACK=1` prefill 12.7 s → 5.7 s (158 tok), encoder 3.1 → 2.3 s, decode
inconclusive under load. Clean A/B: `tools/ci-heavy/lfm3_audio_bench.py`
(GH heavy-cpu, interleaved arms, median of 3, transcript-identity gate).

**Hosted run 51037602760** (AMD EPYC 7763, 4 threads, jfk 11 s, median of 3,
interleaved, identical transcripts in every arm):

| arm | q4_k enc / prefill ms / decode ms/tok | q8_0 enc / prefill / decode |
|---|---|---|
| legacy (`FRESH_ALLOC` + `SPLIT_EMBED`) | 420 / 2107 / 36.9 | 425 / 3292 / 53.6 |
| default | 426 / 2070 / 36.5 | 422 / 3240 / 51.8 |
| `REPACK=1` | 354 / 2596 / 35.2 | 352 / 2579 / 51.7 |
| `REPACK=1 KV_F16=1` | 350 / 2629 / 34.5 | 353 / 2594 / 52.3 |

Verdict: no default flips. The graph-hygiene defaults are neutral (expected:
prep is ~0.3% of a step). Repack wins the encoder (−17%) and q8_0 prefill
(−20%) but loses q4_k prefill (+25%), so it stays opt-in; an encoder-only
repack arm is the next candidate. F16 KV is noise.

Same run, parity: `crispasr-diff` F16 vs the fp32 blueprint **51/51 PASS** on
jfk and ko-369 (every stage ≥ 0.999 incl. all 24 backbone layers, identical
ids and transcript), so the q4_k per-layer drift (rows down to ~0.7, final
logits 0.9994, identical tokens) is quantization, not structure. Acceptance:
f16/q8_0/q4_k transcripts identical to the references on jfk (en), ko-369
(ko) and FLEURS de_de/1581 (de).
