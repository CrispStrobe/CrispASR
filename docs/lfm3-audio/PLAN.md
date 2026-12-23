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

**Runtime (e7b91c93d).** When `lfm3audio.source_model_type == "lfm3_omni"`,
`build_prompt` adds `media_start_id` before and `media_end_id` after the
`<|audio|>` run, with the audio embeddings still spliced at the `<|audio|>`
positions. It also appends `think_open_id think_close_id` after
`assistant\n`. `image_id`/`video_id` join the suppress set. Loading an Omni
file fails if the media/think ids are missing; LFM3-Audio files are
unchanged. The converter writes these keys (`source_model_type` plus
`media_start_id, media_end_id, think_open_id, think_close_id, image_id,
video_id`).

**Selecting the Omni model.** Same backend, a second set of registry rows,
chosen by file name as for lfm2-audio JP:
`crispasr --backend lfm3-audio -m lfm3-omni-2b-q4_k.gguf -l <lang>`
(auto-downloaded from `cstr/lfm3-omni-2b-GGUF`). `-m auto` stays
LFM3-Audio.

**No `-l`.** CrispASR then sends `Perform ASR.`, which only the LFM3-Audio
card documents. The Omni card documents only `Perform ASR in <Language>.`.
In the Omni blueprint (fp32), `Perform ASR.` gave the same transcript as the
language-pinned prompt on jfk (26 tokens) and on the FLEURS German clip
(21 tokens). Two clips do not prove the prompt is supported; pass `-l`.

**Results: Kaggle run ${KAGGLE_ACCOUNT}/crispasr-lfm3-omni-743 v1, branch fad564204.**
The log is saved privately. The kernel ended in ERROR because the publish
gate failed by design.
- References (Omni blueprint, fp32, eager, generation_mode="text";
  transformers 5.27.1, torch 2.11.0+cpu) are uploaded to
  `cstr/crispasr-regression-fixtures`, and each passed an anonymous
  readback sha256 check:
  - `lfm3-omni/jfk/ref.gguf` @ 195ca216ea90
  - `lfm3-omni/ko-369/ref.gguf` @ 50311e9a6025
  - `lfm3-omni/fleurs-de_de-1581/ref.gguf` @ 3bfe2928b66b
- Every reference passed the prompt-shape check (media span plus
  `<think></think>`).
- Blueprint transcripts:
  - jfk: "And so, my fellow Americans, ask not what your country can do for
    you. Ask what you can do for your country."
  - ko-369: "내일 오전에 회의 자료를 보내 주세요."
  - de: "Der Amazonas ist auch der breiteste Fluss der Erde, teilweise bis
    zu sechs Mal breit."
- Conversion: the converter skipped exactly 138 vision tensors and wrote
  `source_model_type` lfm3_omni. File sizes: F16 3965 MB, Q8_0 2120 MB,
  Q4_K 1257 MB.
- `crispasr-diff`, F16 vs blueprint: **51/51 PASS on all three clips**.
  `prompt_token_ids` were exact (162 / 65 / 137) and `generated_token_ids`
  exact (26 / 12 / 21).
- CLI transcripts: F16 and Q8_0 are identical to the blueprint on all three
  clips. Q4_K is identical on jfk and de. **On ko-369, Q4_K says
  "내일 오전의 회의 자료를 보내 주세요." (particle 에 → 의)**, a word change
  and not punctuation. Generated ids first differ at index 2 (108033 vs
  13362). Final prefill logits cos is 0.9925 with the same argmax, so this is
  a quantization near-tie flip. The gate held and nothing was published.
- The Q4_K mix is the one LFM3-Audio ships.
- **Decision (lead, 2026-12-22):** publish F16 + Q8_0, with Q8_0 as the
  Omni default. **Q4_K is withheld for Omni** because of the ko-369 particle
  flip above (generated index 2: 108033 instead of 13362), and the model
  card says so. `lfm3_omni_publish.py` now gates per quant and uploads
  only gated quants:
  - F16: every diff row passes, ids are exact, and the CLI text equals the
    reference.
  - Q8_0: the CLI text equals the reference on all three clips; Q8_0 must
    pass or nothing is published.
  - Q4_K is no longer built.
  Kernel v2 reuses the v1 references at their pinned dataset commits
  (sha256-checked) instead of re-dumping. Registry: `lfm3-omni-2b-q8_0.gguf`
  (default) and `lfm3-omni-2b-f16.gguf`.
- **Published (kernel v2 on 11cf93169):** `cstr/lfm3-omni-2b-GGUF`
  @ 097a9fa8ec7f.
  - F16 again passed 51/51 on all three clips.
  - F16 and Q8_0 transcripts are identical to the blueprint on all three
    clips.
  - Files:
    - `lfm3-omni-2b-q8_0.gguf` (2120 MB):
      `bed907f087c9061f76de91afbbbc40014a460cee4435ed8279e3fe11a4c53a33`
    - `lfm3-omni-2b-f16.gguf` (3965 MB):
      `569f39c5be2c71bd33a98decd7bc5eeebf45877ff69396abf0b6435cf8c67687`
  - Both files and Liquid's LICENSE passed an anonymous readback sha256
    check. The card reads license other / lfm1.0 / LICENSE, base_model
    LiquidAI/LFM3-Omni-2B.
  - Registry rows are on the lfm3-audio backend, selected by file name.
    The README has an Omni row.
- Weight-free tiny Omni parity (`tests/test-lfm3-omni-tiny-parity.py`):
  20/20 rows at cos 1.000000, prompt (62) and generated ids exact,
  27 vision tensors skipped.

**4/5-bit mix screen for Omni (branch `feat/lfm3-q4mix`, 2026-12-23): no mix ≤ 1.6 GB passes; nothing published.**
Kaggle CPU kernel `${KAGGLE_ACCOUNT}/crispasr-lfm3-q4mix` (`tools/kaggle/lfm3-q4mix` →
`tools/ci-heavy/lfm3_q4mix_screen.py`). Each candidate was quantized from the published F16 GGUFs
(sha256-checked against HF LFS) with the lfm3audio rules plus `--tensor-type` overrides. Gate: CLI
transcript equal to the pinned blueprint reference on jfk / ko-369 / FLEURS de for **both** Omni and
Audio. v1 ran at 1a96736c9 with the reference mel injected into the diff. v2 ran at 553c991a3 with
`CRISPASR_LFM3_AUDIO_DIFF_OWN_MEL=1`, so the probe sees what the CLI sees. Logs are saved privately.

| candidate | MB | Omni jfk / ko / de | Audio jfk / ko / de | Omni ko-369 step-2 margin (13362 vs 108033) |
|---|---:|---|---|---|
| F16 (reference precision) | 3965 | ids exact ×3 | ids exact ×3 | **+0.155** |
| q4_k (Audio's published mix) | 1257 | ✓ / ✗ / ✓ | ✓ / ✓ / ✓ | −1.056 |
| q4_k-edge2: llm.blk 0,1,22,23 projections Q6_K | 1321 | ✓ / ✗ / ✓ | ✓ / ✓ / ✓ | −0.655 |
| q4_k-head8: tied embedding/head Q8_0 | 1320 | ✓ / ✗ / ✓ | ✓ / ✓ / ✓ | −1.112 (own mel) |
| q4_k-vw2: attn.v + ffn.w2 Q6_K | 1357 | ✓ / ✗ / ✓ | ✓ / ✓ / ✓ | −0.584 |
| q4_k-vow2: attn.v/o + ffn.w2 Q6_K | 1369 | ✓ / ✗ / ✓ | ✓ / ✗ (보내 주세요) / ✓ | −0.496 |
| q5_k | 1457 | ✓ / ✗ / ✓ | ✓ / ✓ / ✓ | +0.122 (ref mel), −0.198 (own mel) |
| q5_k-vw2 | 1508 | ✓ / ✗ / ✓ | ✓ / ✓ / ✓ | −0.142 |
| q5_k-head8 | 1520 | ✓ / ✗ / ✓ | ✓ / ✓ / ✓ | −0.170 (own mel) |
| q6_k-w13q5: Q6_K body, ffn.w1/w3 Q5_K | 1569 | ✓ / ✗ / ✓ | ✓ / ✓ / ✓ | −0.287 (own mel) |
| q6_k (above the target) | 1669 | ✓ / ✗ / ✓ | ✓ / ✓ / ✓ | −0.055 (own mel) |

Every Omni ko-369 failure is the same: 내일 오전**의** instead of 오전**에**, generated index 2,
108033 instead of 13362.
- **Logit-rank probe** (`CRISPASR_LFM3_AUDIO_DIFF_RANK_PROBE=1`, teacher-forced on the reference ids).
  The reference token is the runner-up (rank 1) in every failing quant. Its margin to the
  winner is between −1.1 and −0.05.
- **This is a near-tie in the model, not a port bug.** Omni F16 keeps the reference token at
  that step by only +0.155 logits. Every other step of all three clips has a margin of at
  least +1.0 in F16; on ko-369 the next-smallest is +1.39 (step 3).
- For Audio the same step has margin +1.17 in F16 and +1.9 in q4_k.
- Steps 0, 1 and 3 keep large margins in every quant.
- **Own mel vs reference mel.** q5_k shows the probe can only be trusted on the CLI's own
  mel: it held under the injected reference mel and flipped on the model's own mel, as the
  CLI does.
- **Upper bound.** Even Q6_K, at 1669 MB, does not hold +0.155. Only Q8_0 (2120 MB) is known
  to keep this transcript.

**Decision:**
- Omni keeps F16 + Q8_0 only; no 4/5-bit file is published.
- Audio's published q4_k is not replaced. It passes with margins of at least +0.46, and no
  candidate improves it in both size and quality.
- Possible later, as a lead decision: an Omni Q4/Q5 file published under a documented
  "near-tie" gate, i.e. the ids differ only where F16's margin is below a threshold.

**Validation tooling.**
- `tools/reference_backends/lfm3_omni.py` (`dump_reference.py --backend
  lfm3-omni`).
- `tools/ci-heavy/lfm3_omni_refdump.py` writes fixtures
  `lfm3-omni/<stem>/ref.gguf`.
- `tools/ci-heavy/lfm3_omni_publish.py` is the gated publish.
- `tools/kaggle/lfm3-omni-743` is the CPU kernel that runs both.
- `tools/ci-heavy/lfm3_q4mix_screen.py` (+ `tools/kaggle/lfm3-q4mix`) screens quant mixes on
  both models: CLI transcripts plus the teacher-forced rank probe.
- `crispasr-diff lfm3-audio` with `CRISPASR_LFM3_AUDIO_DIFF_RANK_PROBE=1` prints `[RANK]` rows:
  where each reference token ranks and its margin to the best other token. The rows are
  informational. Combine with `CRISPASR_LFM3_AUDIO_DIFF_OWN_MEL=1` to match the CLI. The runtime
  entry point is `lfm3_audio_run_forced` (host-side decode loop; graphs unchanged).
- `tests/test-lfm3-omni-tiny-parity.py` is the weight-free tiny Omni
  dumper → converter → crispasr-diff check.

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

## Speech output (TTS) — contract (2026-12-23)

Blueprint: `modeling_lfm3_audio.py` (`_generate` AUDIO mode, `sample_audio_frame`,
`Lfm3AudioDepthDecoder`, `get_audio_out_embeds`), `modeling_liquid_codec.py`
(`LiquidCodecModel.decode`, `LiquidCodecQuantizer.decode`, `LiquidCodecDecoder`,
`LiquidCodecISTFT`), `configuration_liquid_codec.py` (`lfm_config`).

Generation (AUDIO mode): prompt `<|startoftext|><|im_start|>system\n{SYS}<|im_end|>\n<|im_start|>user\n{TEXT}<|im_end|>\n<|im_start|>assistant\n<|audio_start|>`,
SYS = `Perform TTS in <language> using a <female|male> voice.` Per step: backbone
post-norm hidden h → `sample_audio_frame(h)`: random permutation of the 12
codebooks split by `maskgit_schedule` [4,4,4]; each pass
`depth_in = depth_linear(h).view(12,1024) + where(masked, mask_embd, cb_j.embd[code_j])`,
3-layer bidirectional LFM3 trunk (no mask, all full attention, RoPE θ1e6 over
slot positions 0..11, no sandwich norm), final norm, logits_j =
`cb_j.embd · rmsnorm_j(out_j)` (norm in fp32, `x*w`), then per revealed codebook:
repetition penalty (HF `RepetitionPenaltyLogitsProcessor`, history = that
codebook's codes over the last `audio_repetition_window` frames), temperature,
top-k, multinomial (argmax when temperature 0). A frame with ANY code == 2016
(audio_eos_code) ends speech. Next backbone input =
`Σ_j codebook_embd[j*2017 + code_j]`.

Codec decode (non-streaming): FSQ levels [8,7,6,6] per codebook
(`latent = ((code // basis) % levels − levels//2) / (levels//2)`, basis = cumprod),
48 latents → `quantizer.project_out` (48→256) → `from_quantizer` (256→512) →
nearest-exact ×6 upsampling in time → 8-layer LFM3 (512, FFN 2304, 8 heads ×64,
2 KV heads, conv K=7 at layers 0,1,3,5,7, sliding_attention window 30 at 2,4,6,
RoPE θ1e6 full, sandwich norm, output gate) → final norm → `lin` 512→1282 →
(log|S|, ∠S) = chunk(2) → S = exp(log|S|)·e^{i∠S} → irfft(n_fft 1280) × hann(1280)
→ overlap-add hop 320 → ÷ Σwindow² envelope → trim 480 samples at both ends.
1920 samples (80 ms) per frame at 24 kHz.

Companion GGUF `lfm3-liquid-codec-f16.gguf` (`general.architecture = "liquidcodec"`):
metadata `liquidcodec.{sample_rate, n_q, codebook_size, audio_eos_code, fsq_levels (u32 array),
quantizer_dim, encoder_dim, frame_stack, n_fft, hop_length, win_length, decoder_window,
lfm_n_layers, lfm_ffn, lfm_n_heads, lfm_n_kv_heads, lfm_head_dim, lfm_conv_kernel,
lfm_rope_theta(f32), lfm_norm_eps(f32), lfm_layer_types (u32 array, 0 conv 1 full 2 sliding),
lfm_sandwich_norm}`; tensors (decode path; the encoder path is carried for future voice cloning):
`codec.q_out.{weight,bias}` (quantizer.project_out), `codec.from_q.{weight,bias}`,
`codec.dec.blk.{i}.*` (same sub-names as `llm.blk.{i}.*`), `codec.dec.out_norm.weight`,
`codec.dec.lin.{weight,bias}`, `codec.istft.window` (F32), and
`codec.enc.*` / `codec.frontend.*` / `codec.to_q.*` / `codec.q_in.*` for the encoder side.
Quantization: keep the codec at F16 (small, quality-critical).

### TTS tools (branch `feat/lfm3-tts-tools`)

- `models/convert-liquid-codec-to-gguf.py --input <LFM3-Audio or LFM3-Omni snapshot>` writes
  `lfm3-liquid-codec-f16.gguf` (203 tensors: 100 decode path, 103 encode path). Both upstream repos
  ship the same codec (identical LFS sha256 and safetensors header; config.json differs only in HF
  default fields), so the GGUF is identical from either. The codec's LFM3 hyper-parameters are the
  literals of `LiquidCodecConfig.lfm_config()` (not in config.json); the converter re-reads them from
  `configuration_liquid_codec.py` by AST and the rename table from `modeling_liquid_codec.py`, and
  refuses to convert if either changed. Two metadata keys beyond the list above:
  `liquidcodec.encoder_conv_dim` and `liquidcodec.enc_lfm_layer_types` (the encoder trunk is
  full attention at layers 2/4/6; `lfm_layer_types` is the decoder's, sliding window 30).
  `liquidcodec.audio_eos_code` = 2016 = prod(fsq_levels) (the depth decoder's EOS, outside the codec
  range). `--self-test` is weight-free (header + config + upstream sources).
- Main converter: `lfm3audio.maskgit_schedule` (u32 array) and `lfm3audio.audio_eos_code` are written,
  derived as `Lfm3AudioConfig.__post_init__` does (`[n // steps] * steps`, remainder on the last pass;
  EOS = `audio_vocab_size - 1` for the training export). Files converted earlier lack them and the
  runtime defaults them to the same `[4, 4, 4]` / 2016.
- Reference: `tools/dump_reference.py --backend lfm3-tts` (`tools/reference_backends/lfm3_tts.py`;
  text via `LFM3_TTS_TEXT` / `_LANGUAGE` / `_VOICE`, no input audio). The card's TTS recipe with greedy
  speech codes (`audio_temperature=0`, penalty 1.1 / window 4096). Beyond the stages in
  `src/lfm3_audio.h` it stores `tts_orders` (n_sampled x 12: the `torch.randperm` draw of EVERY sampled
  frame, the end-of-audio frame included, so `forced_orders` must cover n_frames + 1 rows),
  `tts_eos_frame`, and for bisecting `codec_fsq` (n, 48), `codec_q_out` (n, 256), `codec_upsampled`
  (6n, 512). Codec only from given codes: `tools/reference_backends/lfm3_tts.py codec --codes ...`.
- `crispasr-diff lfm3-tts <model.gguf> <ref.gguf> [codec.gguf]`: pass 1 generation (greedy, the ref's
  system prompt, forced reveal orders; codes compared frame by frame), pass 2 codec decode of the ref's
  codes. `crispasr-diff lfm3-tts-synth <model> <codec|-> <out.wav> <text> [language] [voice] [seed]`
  synthesizes with the card's sampling settings.
- Registry: every lfm3-audio row carries the codec as its companion (from its own GGUF repo); the
  name is precision-pinned, so `--model-quant` never rewrites it.
- Weight-free end-to-end check: `tests/test-lfm3-tts-tiny-parity.py`. Hosted run: `tools/kaggle/lfm3-tts-743`
  (`tools/ci-heavy/lfm3_tts_job.py`).
- Prompt note: the card's TTS example and locale list use "American English" / "British English";
  `tts_system_prompt()` maps `en` to "English".
- Hosted run 1 (Kaggle `crispasr-lfm3-tts-743` v1, branch c03a4bc9e, 2026-12-23): codec checkpoints
  byte-identical (LFS 45984a87...), the two converted GGUFs identical
  (`lfm3-liquid-codec-f16.gguf`, 149.2 MB, sha256 deebfadb...5dcc), published to
  cstr/lfm3-audio-2b-GGUF (12d372c2) and cstr/lfm3-omni-2b-GGUF (7acfc1f9), anonymous readback ok.
  References `lfm3-tts/fox-en-female/ref.gguf` (40 frames + EOS, sha256 c8adc53b..., fixtures commit
  f617b403) and `lfm3-tts/morgen-de-male/ref.gguf` (30 frames + EOS, sha256 6fe724c9..., 89befd34);
  whisper-large-v3-turbo reads both blueprint WAVs word for word. `crispasr-diff lfm3-tts` with the
  published F16 model (no maskgit_schedule keys: defaults work): 36/36 PASS on both sentences, every
  stage cos 1.000000, |mine|/|ref| 1.0000, tts_codes exact over all frames. Q8_0: every float stage
  passes (cos >= 0.9926), codes diverge from frame 0/1 (near-tie flips: depth_logits argmax 12/12,
  12/12, 12/12 en; 12/12, 10/12, 9/12 de), codec pass 2 exact. Sampled synthesis (card settings,
  seeds 1/2, F16 and Q8_0) and every greedy WAV are intelligible to whisper and to lfm3-audio ASR
  (worst WER 0.14: "Guten Morgen. Wie geht es Ihnen?" without "heute" on the Q8_0 greedy run).
