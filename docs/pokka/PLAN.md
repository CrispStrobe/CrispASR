# Pokka TTS port (bgub/pokka) — PLAN

## NOW — status (2026-12-25)

Shipped on main: Pokka Mini (91M) and the 421M Pokka, all 25 `<|lang|>` languages, voice cloning,
GGUFs `cstr/pokka-mini-GGUF` / `cstr/pokka-GGUF`, Japanese companions `cstr/pokka-ja-dict`.

| piece | state | evidence |
|---|---|---|
| runtime (backbone, flow head, Vocos, Mimi encoder, cached step graph) | done | stage parity 52/52 (Mini), 68/68 (421M), cloning 55/55 / 71/71 — "Runtime status", "Flagship" |
| frontend, 24 languages | done, token ids identical to `pokka._native` 1.0.5 | "Frontend (multilingual)" |
| Japanese (Open JTalk + Sudachi) | done, upstream-exact (5145/5145 sentences; Kaggle CER 0.000 on 60/60) | "Japanese" |
| C API / sessions / bindings | done; Japanese companions via `set_codec_path` | `src/crispasr_c_api.cpp` |
| Windows build of the Japanese code | CI fixed (MSVC flags, Go/Ruby archives, wasm budget); Windows mmap + UTF-8 paths awaiting the Windows CI run | HISTORY 2026-12-24/25 |

Streaming (2026-12-26): `pokka_tts_synthesize_stream` = upstream `stream_text` / `stream_until`: the same
emission cadence (first block after lookahead + 1 = 3 frames, one frame at a time until speech energy, then 4),
finality (F - lookahead) * 1920 samples, flush tail and StreamSilenceTrimmer. Each block is rendered by the
offline vocoder graph over a window from 12 frames before the first unemitted sample (receptive field ~8 frames);
live test: blocks == offline vocoder (< 1e-4), first block 1920 samples. Against pokka 1.0.5 `stream()` on two
sentences: 30 blocks each with the same structure (block edges differ only where the trimmer's energy decisions
differ: upstream Mini runs Q8 weights), 8.15 vs 8.16 s, both transcribed exactly by Canary-1B.

GPU (2026-12-26, Kaggle T4 sm_75, tools/ci-heavy/pokka_gpu_job.py, kernel pokka-gpu v1 on 9f9b00dd9; bench
sentence of 110-116 frames, RTF = generate + vocoder time / audio time):

| model | GPU generate ms/frame | CPU | GPU vocoder ms | CPU | RTF GPU | RTF CPU | VRAM |
|---|---|---|---|---|---|---|---|
| Mini F16 | 4.97 | 10.19 | 22 | 334 | 0.065 | 0.165 | ~460 MiB |
| Mini Q8_0 | 3.56 | 8.74 | 16 | 571 | 0.046 | 0.174 | ~390 MiB |
| 421M F16 | 8.77 | 49.34 | 22 | 349 | 0.112 | 0.654 | ~1.1 GiB |
| 421M Q8_0 | 7.15 | 40.09 | 16 | 568 | 0.091 | 0.562 | ~760 MiB |

Parity: crispasr-diff pokka 421M F16 68/68 on GPU (as on CPU; hidden max 5.2e-3 vs 1.8e-3), Q8_0 63/68 on GPU
and CPU alike (the known Q8 vocoder tail). GPU and CPU audio are not bit-identical (sampled generation amplifies
rounding; F16 correlation 0.55-0.9999, Q8_0 lower, frame counts +-3), but whisper gives the same transcript and
CER on both devices in 28 of 28 pairs (en de fr es ru zh). First GPU call of a process ~7 s (CUDA start-up).

Mini stage diff on GPU (2026-12-28, Colab T4, tools/colab/pokka_mini_stage_diff.py on c687bb0c9; dumper vocoder
self-check 1.29e-4 under a 1e-3 bound): F16 52/52 on GPU and CPU; Q8_0 46/52 on both (the known Q8 vocoder tail:
vocos_block_8/9, final norm, head, audio). Open: Vulkan / Metal timings.

### Integration (stage-1 scaffolding)

| point | file | note |
|---|---|---|
| runtime | `src/pokka_tts.h`, `src/pokka_tts_stub.cpp` | stub: init returns NULL with a message |
| libraries | `src/CMakeLists.txt` | `pokka-frontend` (no ggml), `pokka-tts` (runtime or stub), linked into `crispasr-lib` |
| CLI adapter | `examples/cli/crispasr_backend_pokka_tts.cpp` | caps TTS + AUTO_DOWNLOAD + TEMPERATURE (no cloning cap until it works); forwards use_gpu |
| factory / detect | `examples/cli/crispasr_backend.cpp`, `src/core/arch_backend_map.h` | names `pokka-tts` / `pokka` / `pokka-mini`; arch `pokka`; filename `*pokka*` |
| caps table | `src/core/backend_caps_table.h` | hand-mirrored generator output (73984) |
| long text | `examples/cli/crispasr_tts_chunking.cpp` | CLI/server sentence split bypassed: the library runs upstream's plan |
| session C-ABI | `src/crispasr_c_api.cpp` | open, rate, list, set_voice (preset / .wav), synthesize (target -> source language), temperature/seed, free |
| registry | `src/crispasr_model_registry.cpp` | `cstr/pokka-mini-GGUF/pokka-mini-q8_0.gguf` — **`tools/check-registry-urls.py` fails until that repo exists** (upload is gated on the lead's pass) |
| quantizer | `examples/crispasr-quantize/main.cpp` | arch `pokka` keep-list + Vocos Q8_0 floor |
| diff | `examples/cli/crispasr_diff_main.cpp` | `crispasr-diff pokka <model.gguf> <ref.gguf>` (frontend ids, teacher-forced stages, free-running) |
| tests | `tests/test-pokka-{rng,frontend,tts-params}.cpp`, `tests/test_pokka_tts_live.cpp`, `tests/pokka-frontend-dump.cpp` | live: `CRISPASR_MODEL_POKKA`, `POKKA_FRONTEND_GGUF` |
| bindings / docs | Go LDFLAGS (synced), Python/Go docstrings, README, `docs/tts.md`, `docs/architecture.md`, feature matrix | |

## Sources and pins

| what | pin |
|---|---|
| HF `bgub/pokka` | `b446ce463298e0b45565b8885c6ab5d74b5e141e` (2026-12-22) |
| GitHub `bgub/pokka` (Rust runtime, Python frontend/vocoder) | `cc510aed41cac4375d09ba1226493b75f26af56d` (= `pokka-tts` 1.0.5 on PyPI) |
| GitHub `bgub/pocket-tts` branch `pokka` (PyTorch model = training code) | `4f01b623583599d0575e4257b3b76f743edf4c76` |

Citations below: `R:` = `rust/pokka-core/src/…` in bgub/pokka, `P:` = `pokka/…` in bgub/pokka,
`F:` = `pocket_tts/…` in the fork. Line numbers at the pinned commits.

**Which code is the blueprint.** Production inference is the Rust runtime (`pokka._native`, PyO3);
`pokka/inference/*.py` only wraps it. The PyTorch modules the checkpoint was trained in live in the
fork (`FlowLMModel`, `StreamingTransformer`, `SimpleMLPAdaLN`); the vocoder's PyTorch module is
`P:vocoder/models.py`. The reference dumper runs the fork modules + `P:vocoder/models.py`, driven
exactly like `R:model.rs stream_until`, and cross-checks against the shipped Rust runtime at temp 0.
The text frontend has ONE implementation (Rust; `P:frontend/*.py` call `pokka._native`), so the
token-id oracle is `pokka._native.Frontend.encode` from the pokka-tts 1.0.5 wheel.

## Architecture — Pokka Mini

Hyper-parameters (`pokka-mini-pytorch/model_mini.yaml`, HF): d_model 640, 12 layers, 10 query heads,
2 KV heads, head_dim 64, SwiGLU ff 1920, RMSNorm eps 1e-6, full RoPE (rotary_dim 64, theta 10000),
four_norm, prefix_lm, qk_norm, gated_attn, value_residual, n_bins 12160 (embedding 12161 rows), latent
32, z_dim none, flow head dim 768 depth 6 (LSD, 2 time conditions). Flagship: d 1024, 28 L, 16/4 heads,
ff 3072, same everything else.

### 1. Prompt / prefix (R:model.rs:422-452, F:models/tts_model.py:467,1140-1146, F:models/flow_lm.py:206)

```
prefix = [ bos_before_voice (1 row, param [1,1,D])
         ; voice_latents[T_v,32] @ speaker_proj_weight^T   (raw Mimi latents, NO normalisation)
         ; conditioner.embed(token_ids) ]                  (plain nn.Embedding, id used as-is, no offset)
P = 1 + T_v + N
```
Token ids start with `<|lang:en|>` (11968), then `<|var:en-US|>` / `<|var:en-GB|>` only when a variety is
given. The `pokka` CLI / `PokkaTTS.generate()` pass `variety=None` by default (P:cli.py:151-157,
P:inference/tts.py:177-197) -> no var token and the en-US lexicon; only the Rust engine's
`synthesize_text` substitutes `en-US` (pokka-py `lib.rs:187`). CrispASR follows the CLI.

### 2. Backbone layer (F:modules/transformer.py:97-158, F:modules/attention.py:409-520, R:transformer.rs:334-780)

Gemma-3 style 4-norm sandwich, every norm `F.rms_norm(x, w, eps=1e-6)` = `x * rsqrt(mean(x²)+eps) * w`
(no `1+w`):
```
h   = norm1(x)
p   = in_proj(h)                       # [Q (640) | gate (640) | K (128) | V (128)], no bias
q   = p[0:640]  -> 10 heads x 64       # F:attention.py:424-431
g   = p[640:1280]
k,v = p[1280:1408], p[1408:1536] -> 2 heads x 64
v   = (1-λ_kh) v + λ_kh v0             # layers >= 1 only; λ = sigmoid(v_res_logit[kh]); v0 = layer 0's RAW v
                                       #   of the SAME position (F:attention.py:432-436, R:transformer.rs:423-439)
q,k = q_norm(q), k_norm(k)             # per-head RMSNorm over head_dim, weight [64], eps 1e-6
q,k = RoPE(q,k, pos)                   # INTERLEAVED pairs (2i, 2i+1) = ggml ROPE_TYPE_NORMAL; theta_i = pos *
                                       #   10000^(-2i/64); F:rope.py:61-74, R:ops.rs:1858-1877
o   = SDPA(q,k,v) GQA: query head h uses kv head h // 5 (interleave, not tile); scale 1/sqrt(64)
o   = o * sigmoid(g)                   # elementwise gate on the concatenated head outputs, BEFORE out_proj
u   = norm1_post(out_proj(o))
x   = x + u
f   = linear2( silu(a) * b ),  [a | b] = linear1(norm2(x))   # chunk(2): FIRST half is the gate (silu)
x   = x + norm2_post(f)
```
Order of the V operations is load-bearing: the residual mix happens on the raw projection, BEFORE any
norm/RoPE (V has none); the cached V is the mixed one; v0 is layer 0's unmixed V (layer 0 has no
`v_res_logit`). `layer_scale` is Identity (none in the checkpoint).

### 3. Prefix-LM attention mask (F:modules/attention.py:57-63, R:transformer.rs:520-527)

`allowed(q,k) = (k <= q) | (q < P & k < P)`: the P prefix rows attend bidirectionally among themselves
(and only themselves); every audio row (x_bos at position P, then generated frames) attends causally to
everything before it. **x_bos is ALWAYS in the causal region** (upstream AGENTS.md invariant 2).
RoPE positions are absolute: prefix 0..P-1, x_bos P, frame k's input P+k (R:transformer.rs:324-331,
632-638). With a KV cache: prefill the prefix bidirectionally in every layer (the last layer only needs
K/V — R:transformer.rs:351-373 skips Q there), then step causally.

### 4. Output, EOS, flow head (F:models/flow_lm.py:126-191, F:modules/mlp.py, R:flow.rs:176-213)

```
h   = out_norm(x[-1])                  # RMSNorm eps 1e-6
z   = h                                # Mini: no z_proj (z_dim null)
eos = out_eos(z)  (Linear 640->1 + bias); raw logit compared to eos_threshold -4.0 (no sigmoid)
noise ~ N(0, temp) [32]                # std = sqrt(temp); temp default 0.25 (PokkaTTS.generate / engine)
# LSD, 1 step, s=0, t=1 (F:flow_lm.py:20-41):
t_const = (TE_0(0) + TE_1(1)) / 2      # TE_j: [cos(t f), sin(t f)] (256) -> Linear -> SiLU -> Linear ->
                                       #   RMSNorm-with-VAR: x * alpha * rsqrt(var_unbiased(x) + 1e-5)
                                       #   (ddof=1, mean-subtracted; F:mlp.py:20-25)  -- constant, precomputed
y   = cond_embed(z) + t_const          # [768]
xf  = input_proj(noise)                # [768]
for b in 6 res blocks:
    shift, scale, gate = Linear(SiLU(y)).chunk(3)            # adaLN_modulation.1, out 2304
    xf = xf + gate * mlp2(SiLU(mlp0( LN(xf; in_ln w,b, eps 1e-6) * (1+scale) + shift )))
shift, scale = Linear(SiLU(y)).chunk(2)                       # final_layer.adaLN_modulation.1, out 1536
vel = final.linear( LN_noaffine(xf, eps 1e-6) * (1+scale) + shift )   # [32]
lat = noise + vel
```
All six AdaLN projections read the same `SiLU(y)` (Rust fuses them into one `[768 -> 15360]` matmul).
The converter ships `flow_lm.flow_net.t_const` (computed with torch from the TE weights).

### 5. Generation loop (R:model.rs:456-591; F:models/tts_model.py:953-1002)

```
prev = bos_emb [32]; eos_trigger = None
for step in 0..max_steps(300):
    if eos_trigger is not None and step >= eos_trigger + steps_after_eos(2): break
    noise = rng(seed).normal[32] * sqrt(temp)
    x = input_linear(prev) -> transformer step -> out_norm -> z
    eos = out_eos(z); lat = flow(z, noise)
    prev = lat                                   # NORMALISED latent fed back
    if eos_trigger is None and step >= min_steps_before_eos(6) and eos > -4: eos_trigger = step
    emit lat * emb_std + emb_mean  -> vocoder
```
Frames emitted = eos_trigger + 2 (the EOS frame and one more). RNG: Threefry2x32-20, MLX-keyed, one key
split per frame (R:sampling.rs, known-answer test at seed 470 there); default seed 470, chunk i of a
long text uses seed + i (pokka-py lib.rs:223-227).

Long text (P:inference/synthesis.py, pokka-py lib.rs:186-250): `split_text_for_tts(max_tokens=280,
min_tokens_per_chunk=25)` (R:chunking.rs), each chunk generated independently, then
`trim_chunk_silence` (10 ms RMS frames, thr max(0.005, 0.015*peak), keep 30 ms lead / 50 ms tail;
R:frontend.rs:1360-1398), `apply_edge_fade(120)` half-cosine both ends (R:frontend.rs:1323-1334), and
silence gaps 5280 samples (0.22 s) between sentences / 10800 (0.45 s) after a paragraph.

### 6. Pokka Vocos (P:vocoder/models.py:36-607, R:vocos.rs; config pokka-vocos/config.json)

Input: de-normalised latents `[F, 32]` at 12.5 Hz. dim 640, 10 blocks, mult 3.
```
h = pre_conv(z)         Conv1d 32->640 k3, pad (left 1, right 1) zeros   (1 frame lookahead)
h = pre_norm(h)         LayerNorm eps 1e-6 (affine)
h = up_proj(h)          Linear 640 -> 5120, reshaped [8F, 640] (frame f -> rows 8f..8f+7, contiguous 640 each)
h = up_norm(h)          LayerNorm eps 1e-6
block i (x10, 100 Hz):  r = h; h = dwconv(h) (depthwise k7, pad left 7-1-rp, right rp; rp = [1,1,1,1,1,1,0,0,0,0][i])
                        h = pwconv2(GELU_exact(pwconv1(LN(h, eps 1e-6))));   h = r + gamma * h
h = final_norm(h)       LayerNorm eps 1e-6
s = head(h)             Linear 640 -> 962 = [log_mag (481) | phase (481)]
spec = exp(clamp(log_mag, -12, 6)) * (cos(phase) + i sin(phase))
frame = irfft(spec, n=960) (norm "backward" = /960) * (hann_periodic(960) / 1.5)
OLA: frame j covers output hops j..j+3 (hop 240 = n_fft/4, quarters q0..q3); output hop s =
     q0(frame s) + q1(frame s-1) + q2(frame s-2) + q3(frame s-3); append 2 all-zero frames (lookahead
     flush), then drop the first 2 hops (480 samples)  ->  exactly F * 1920 samples
```
Offline `forward` == streaming `decode_step`+`flush` to <1e-5 (documented; re-checked by the dumper at
5.9e-8). A runtime may implement either; the contract is the offline result. The window is shipped as
`vocos.window_norm`. Total lookahead 2 latent frames (160 ms).

### 7. Mimi encoder (voice cloning)

Kyutai Mimi 32-dim-latent variant (SEANet encoder ratios [6,5,4] -> 200 Hz, 2-layer transformer
(context 250, layer scale), downsample Conv 512->32 k32 s16 **with replicate left padding of the first
frame and no bias** (R:mimi.rs:146-157), input zero-padded to a multiple of 1920 samples (R:mimi.rs:335)).
Output = raw voice latents (same space as the presets). Reference clip: first 5 s (`encode_voice`).

## Differences from Kyutai Pocket TTS (`src/pocket_tts.cpp`) and what can be reused

| | Pocket TTS | Pokka |
|---|---|---|
| backbone | 6 L, d 1024, 16 heads MHA, LayerNorm, GELU MLP, causal only | 12/28 L GQA, RMSNorm 4-norm, SwiGLU, QK-norm, gated attn, value residual, Prefix-LM bidirectional prefix |
| RoPE | interleaved, full | interleaved, full (same math; `apply_rope_inplace` reusable) |
| text | SentencePiece 4000 | own frontend (normalizer + IPA lexicon + POS + byte-level BPE 12160) — **nothing reused** |
| voice prompt | Mimi latents -> speaker_proj, BOS-before-voice | same construction (bos_before_voice; speaker_proj) |
| flow head | SimpleMLPAdaLN 512, 6 blocks, LSD | SimpleMLPAdaLN 768, 6 blocks, LSD, 1 step — **same module** |
| EOS | raw logit vs threshold | raw logit vs -4.0, min 6 frames, +2 frames |
| decoder | Mimi decoder (SEANet + transformer) | Pokka Vocos (ConvNeXt + iSTFT) — Mimi decoder dropped |
| noise | std::mt19937 normal | MLX Threefry (port in `src/pokka_rng.h`) |

Reusable from `src/pocket_tts.cpp` (as code to factor into `src/core/`, not by calling pocket internals):
- `compute_timestep_emb` / `flow_net_eval` / `flow_net_forward` (pocket_tts.cpp:1416-1590): identical
  SimpleMLPAdaLN + LSD; the centred `rms_norm` (ddof=1, :925-950) is exactly Pokka's TE norm. Pokka only
  changes dims (from metadata) and uses the precomputed `t_const`.
- Mimi ENCODER: `load_mimi_encoder_tensors` (:703-795) + `mimi_encode` (:2720-2930). The Pokka converter
  renames `mimi.downsample.conv.conv.weight -> mimi.downsample.conv.weight` and keeps every other encoder
  name, so pocket's loader names match; the `pokka.mimi.*` metadata keys mirror `pocket_tts.mimi.*`.
  Check (R:mimi.rs:146-157) that pocket's downsample also uses replicate padding before reusing.
- `apply_rope_inplace` (:1010), conv helpers. NOT reusable: tokenizer, backbone layer, Mimi decoder.

## GGUF contract (`general.architecture = "pokka"`)

One file per variant (`pokka-mini-{f32,f16,q8_0,q4_k}.gguf`). Rationale (also in the converter
docstring): upstream bundles embed their Vocos, the vocoder consumes latents de-normalised with the
backbone's own stats, two consumers only — a companion adds a pairing failure mode for ~30 MB.

Tensors (ggml ne = reverse of the torch shape below):

| name | torch shape | dtype (f16 file) |
|---|---|---|
| `flow_lm.conditioner.embed.weight` | [12161, D] | F16 |
| `flow_lm.bos_before_voice` | [D] (was [1,1,D]) | F32 |
| `flow_lm.speaker_proj.weight` | [D, 32] (was `speaker_proj_weight`) | F32 |
| `flow_lm.input_linear.weight` | [D, 32] | F32 |
| `flow_lm.bos_emb`, `flow_lm.emb_mean`, `flow_lm.emb_std` | [32] | F32 |
| `flow_lm.transformer.layers.{i}.self_attn.in_proj.weight` | [D+D+2·KV, D] (Q,gate,K,V) | F16 |
| `….self_attn.out_proj.weight` | [D, D] | F16 |
| `….self_attn.{q_norm,k_norm}.weight` | [64] | F32 |
| `….self_attn.v_res_logit` (i ≥ 1) | [n_kv_heads] (was [1,1,KV,1]) | F32 |
| `….{norm1,norm1_post,norm2,norm2_post}.weight` | [D] | F32 |
| `….linear1.weight` / `….linear2.weight` | [2·ff, D] / [D, ff] | F16 |
| `flow_lm.out_norm.weight` | [D] | F32 |
| `flow_lm.out_eos.{weight,bias}` | [1, D], [1] | F32 |
| `flow_lm.flow_net.t_const` (derived) | [C] | F32 |
| `flow_lm.flow_net.{cond_embed,input_proj}.{weight,bias}` | [C, D] / [C, 32] | F16 / F32 |
| `flow_lm.flow_net.res_blocks.{b}.{adaLN_modulation.1,mlp.0,mlp.2}.weight` | [3C,C] / [C,C] | F16 |
| `flow_lm.flow_net.res_blocks.{b}.in_ln.{weight,bias}`, all biases | | F32 |
| `flow_lm.flow_net.final_layer.adaLN_modulation.1.weight` / `.linear.weight` | [2C, C] / [32, C] | F16 / F32 |
| `flow_lm.flow_net.time_embed.{0,1}.{freqs, mlp.0, mlp.2, mlp.3.alpha}` | (kept for lsd_steps > 1) | F32 |
| `vocos.pre_conv.conv.{weight,bias}` | [Dv, 32, 3] | F32 |
| `vocos.{pre_norm,up_norm,final_norm}.{weight,bias}` | [Dv] | F32 |
| `vocos.up_proj.{weight,bias}` | [8·Dv, Dv] | F16 / F32 |
| `vocos.blocks.{i}.dwconv.conv.{weight,bias}` | [Dv, 1, 7] | F32 |
| `vocos.blocks.{i}.{norm.*, gamma, pwconv1.*, pwconv2.*}` | | F32 / F16 (2-D weights) |
| `vocos.head.{weight,bias}` | [962, Dv] | F16 / F32 |
| `vocos.window_norm` (derived) | [960] = hann_periodic / 1.5 | F32 |
| `mimi.encoder.*`, `mimi.encoder_transformer.*`, `mimi.downsample.conv.weight` | as checkpoint | F16 (≥512 elem) / F32 |
| `voice.<id>` | [T, 32] | F32 |
| `frontend.lex.en_us`, `frontend.lex.en_gb` | byte blob | I8 |
| `frontend.en_pos` | byte blob (PPOS v1, decompressed) | I8 |

Lexicon blob: records `key 0x1F value 0x1E`, sorted by key bytes (binary-searchable, like
R:frontend.rs `CompactStrMap`); a value starting with `{` is the heteronym JSON object
(`{"DEFAULT":"…","NOUN":null,…}`), else IPA. Multi-word keys (containing a space) also form the
idiom map (key lowercased).

Metadata (`pokka.*`): `variant`, `version`, `upstream`; `d_model n_layers n_heads n_kv_heads head_dim
ff_dim rotary_dim rope_theta rms_eps n_vocab latent_dim z_dim four_norm prefix_lm qk_norm gated_attn
value_residual insert_bos_before_voice`; `flow.{type,dim,depth,num_time_conds,freq_embed_size,
time_rms_eps,ln_eps,lsd_decode_steps}`; `gen.{temperature 0.25, eos_threshold -4, steps_after_eos 2,
min_steps_before_eos 6, max_steps 300, seed 470, max_tokens_per_chunk 280, min_tokens_per_chunk 25,
pause_samples 5280, paragraph_pause_samples 10800, edge_fade_samples 120}`; `vocos.{in_dim dim n_layers
mult pre_kernel_size pre_right_pad kernel_size block_right_pads upsample_factor n_fft hop_length
istft_lookahead_hops lookahead_frames log_mag_min log_mag_max ln_eps}`, `sample_rate`;
`has_voice_cloning`, `voice_clone_max_seconds`, `mimi.*` (pocket-compatible names);
`tokenizer.{model, tokens (12160, by id), merges (11027, "a b"), special_ids, sha256}`;
`frontend.{normalizer_version, languages, en_us.sha256_gz, en_gb.sha256_gz, en_pos.sha256,
licenses_md}`; `voices.{ids, names, langs, varieties, genders, licenses, sources, version,
default_by_lang ("en=en-us-f"), default_by_variety, attribution_md}`; `dtype`.
`--frontend-only` writes a weight-free GGUF with just the tokenizer/frontend part (tests, parity).

## Stage contract (crispasr-diff `pokka`)

`tools/reference_backends/pokka.py` dumps, `pokka_tts_run_staged` delivers, `crispasr-diff pokka`
compares (rows x cols, row-major):

| stage | shape | note |
|---|---|---|
| `prompt_token_ids` | (1, N) I32 | must be byte-identical (frontend gate) |
| `voice_latents` | (T_v, 32) | the preset |
| `text_embeds` / `voice_embeds` / `prefix_embeds` | (N,D) / (T_v,D) / (P,D) | structural gate: cos > 0.99999 |
| `step0_input` | (1, D) | input_linear(bos_emb) |
| `bb_layer_<i>` | (P+1, D) | step 0, rows 0..P-1 prefill (bidirectional), row P = x_bos |
| `bb_out_norm` | (P+1, D) | |
| `hidden` / `eos_logits` | (F, D) / (F, 1) | per generated frame (teacher-forced with `latents` for row-wise parity) |
| `noise` | (F, 32) | replayed by the runtime (`forced_noise`) |
| `latents` | (F, 32) | normalised flow output |
| `flow_t_const` | (1, C) | |
| `flow_x_in`, `flow_y`, `flow_res_<b>` | (K, C) | frames 0..K-1 (K = 4) |
| `flow_vel` | (K, 32) | latents = noise + vel |
| `latents_denorm` | (F, 32) | vocoder input |
| `vocos_pre_conv`, `vocos_pre_norm` | (F, Dv) | |
| `vocos_up`, `vocos_block_<i>`, `vocos_final_norm` | (8F, Dv) | |
| `vocos_head` | (8F, 962) | |
| `audio_raw` | (1, F·1920) | vocoder output |
| `audio` | (1, S) | trim + fade: final chunk output |

Metadata: `text normalized_text language variety voice seed temperature eos_threshold
min_steps_before_eos steps_after_eos max_steps n_frames eos_step stop_reason prefix_len variant
fork_commit upstream_commit hf_revision versions self_checks`. Fixtures:
`cstr/crispasr-regression-fixtures` `pokka-mini/<stem>/ref.gguf` (stems `fox-en-us-f`,
`readme-en-gb-m`, `heteronym-en-us-m`).

Diff procedure (HARD RULE 2): (a) ids identical; (b) prefix embeds cos > 0.99999 and |mine|≈|ref|;
(c) per-layer step 0; (d) teacher-forced `hidden`/`eos_logits` per frame with forced noise; (e) flow
internals frames 0..3; (f) Vocos stages fed the REFERENCE `latents_denorm` (isolates the vocoder from
AR drift); (g) free-running with forced noise — judge the decoded audio (TTS→ASR), not frame identity.

## What the harness cannot see (cover separately)

- Frontend text processing (normalizer, lexicon, POS, BPE): covered by the token-id parity corpus
  (`tests/data/pokka_en_corpus.txt` vs the pokka-tts wheel) and unit tests.
- Long-text chunking, pause lengths, trim/fade: unit tests vs `pokka._native.split_text_for_tts` /
  `trim_chunk_silence` / `fade`.
- RNG: Threefry known-answer test (`tests/test-pokka-rng.cpp`, seed 470 values from R:sampling.rs).
- Voice resolution (`en` → `en-us-f`, `en-GB` → `en-gb-m`), EOS bookkeeping (frames = trigger + 2).
- Final acceptance: TTS→ASR roundtrip of the CLI output (whisper / crispasr), and the voice-clone
  closed loop once cloning lands.

## Japanese (Open JTalk, 2026-12-24)

Upstream reads Japanese through pyopenjtalk-plus (pokka/frontend/cjk.py openjtalk_tokens: extract_fullcontext ->
fullcontext_tokens <ja:カナ> / <ja:↓> / <ja:/>, kana fallback). Port: third_party/open_jtalk = the Open JTalk 1.11
text-analysis sources exactly as pyopenjtalk-plus 0.4.1.post11 vendors them (sdist sha256 030f7749...); src/pokka_ja*
= openjtalk.pyx (MeCab / NJD glue, symbol and numeral handling, unknown-katakana restore, pre-chaining rules,
detailed lattice) + the Python layer (pre-normalizers, apply_postprocessing: 何 reading incl. its random-forest model
generated from the pinned ONNX files, context readings (62 rules), old provinces, loanword kana, Unihan readings,
accent retreat / chaining, iteration marks) and Sudachi (modify_kanji_yomi incl. its MeCab-candidate accent
recomputation; Sudachi word readings in read_unknown_kanji). Sudachi itself: src/pokka_ja_sudachi.* ports SudachiPy
0.7.0 / sudachi.rs mode C (block-format system.dic, double-array trie, input plugins with offset mapping, lattice,
MeCab + simple OOV, JoinNumeric, JoinKatakanaOov); its per-character NFKC/lowercase table is generated from
SudachiPy's own TextNormalizer (tools/gen_pokka_ja_sudachi_norm.py). Sudachi parity (tests/pokka-ja-sudachi-dump vs
SudachiPy, surface + reading_form + normalized input): 34881/34881 lines (Wikipedia sentences, spans, ー-stripped
sentences, 6026 random stress strings hitting every plugin). Parity target: pyopenjtalk.extract_fullcontext(span)
with upstream's defaults. Staged oracle (MeCab features, NJD, labels, tokens; tools/pokka_ja_parity.py): 18807/18807
Japanese Wikipedia spans (89 of them changed by Sudachi, 33 with the accent recomputation, 2 with Sudachi
unknown-kanji words) and 164/164 targeted spans (tests/data/pokka_ja/targeted_sentences.txt) identical;
end-to-end Frontend.encode("ja") 5145/5145 sentences identical to the unpatched upstream engine (87 differ without
the Sudachi companion). Companions: pokka-ja-dict.gguf + pokka-ja-sudachi.gguf (tools/make_pokka_ja_dict.py
--kind openjtalk|sudachi, per-file sha256 pins), extracted once and hash-checked by the runtime on the first
Japanese text.

## Frontend (multilingual, 2026-12-24)

All 25 `<|lang|>` languages except Japanese. Normalizers R:normalizer/{fr,es,pt,de,cs,zh}.rs in
src/pokka_normalize_<lang>.cpp; encoders R:frontend.rs encode_fr (fr_ipa), encode_ru (ru_stress), encode_ko,
R:readings.rs (zh / yue tables from rust/pokka-core/data + zh_phrases), literal BPE for the rest; "auto" =
R:language.rs detect. GGUF blobs frontend.{fr_ipa,ru_stress,zh_phrases} (frontend-pin.json sha256) and
frontend.readings.{zh,yue} (pinned crate data; pypinyin MIT / ToJyutping BSD-2 notice in
pokka.frontend.readings_licenses_txt); older GGUFs still load (English only).
Parity vs pokka._native 1.0.5: normalize() byte-identical on 16 850 lines over fr es pt de cs zh yue
(tests/data/pokka_norm: upstream test inputs, every short literal of each Rust normalizer next to numbers, 2000
random lines); encode() ids identical for all 23 non-English languages + auto on curated corpora + 1000 fuzz
lines each, every variety, 3000 dictionary-driven sentences each for fr / ru / zh / yue, and the normalizer
corpora; harness negative controls fail as expected. Japanese: R:readings.rs japanese() with the ported Open JTalk reader (section "Japanese").
Voices: with no explicit voice each synthesis uses ITS language / variety default (model.rs resolve_voice) and
fails, listing the preset languages, when the GGUF has none (Mini: 15 voice languages, flagship: 25).

Kaggle CPU (tools/ci-heavy/pokka_multilingual_job.py, kernel pokka-multilingual): Mini + flagship re-converted with
the multilingual frontend (F16 / Q8_0 / Q4_K): every checkpoint tensor byte-identical to v1 (t_const, derived with
torch, within 1e-6). One sentence per voice language, crispasr Q8_0 vs the upstream engine (pokka-tts 1.0.5,
PokkaTTS.generate, official q8 bundle) -> whisper-large-v3-turbo CER: equal on 13/14 Mini languages and 21/24
flagship languages, lower on flagship th (0.000 vs 0.023), higher on hi / bn in that single sample. Seed sweep
(5 seeds x 2 sentences, mean CER q8_0 / f16 / upstream): Mini hi 0.072 / 0.074 / 0.060 (one outlier seed; seeds
471-474 equal or better), flagship hi 0.089 / 0.074 / 0.076, flagship bn 0.266 / 0.259 / 0.263, Mini de 0 / 0 / 0
(control) -> no systematic gap. v2 GGUFs merged on cstr/pokka-mini-GGUF and cstr/pokka-GGUF (HF PR #1 each),
sha256 re-verified anonymously.

## Frontend (English) — C++ port

Port of R:normalizer/{mod,common,en}.rs + R:frontend.rs (EN path, BPE, lexicon, emit rules) +
R:pos_tagger.rs + R:chunking.rs; the shipped Rust is the reference, `pokka._native` the oracle.
- `src/pokka_regex.{h,cpp}`: small backtracking regex engine over UTF-32 for exactly the syntax the
  Rust patterns use (leftmost-first, Unicode `\b \d \s \w`, `(?i)`, `(?i:…)`, classes, counted
  repetition, `\p{Extended_Pictographic|Emoji_Modifier|Regional_Indicator}`) with Rust `captures_at`
  / `replace_all` / `find_iter` semantics (empty-match advance, haystack-context word boundaries).
- `src/pokka_unicode_data.h`: generated from UCD 16.0 (`tools/gen_pokka_unicode.py`): general
  category, Alphabetic/Lowercase/Uppercase/White_Space, emoji props, NFC, full lowercase, simple fold.
- `src/pokka_frontend.{h,cpp}`: `clean_text`, `normalize_text` (EN), BPE, lexicon/POS, encode, chunking,
  trim/fade helpers; loads from the model GGUF or a `--frontend-only` GGUF.
Not in stage 1: fr/es/pt/de/cs/zh/yue/ru/ko/ja paths, language auto-detection (an explicit language is
required), inline `[word](/ipa/)` overrides (upstream's frontend does not stash them either:
`preserve_overrides=false`, R:frontend.rs:1181-1187).

## Env vars

`CRISPASR_POKKA_DEBUG=1` (stage norms), `CRISPASR_POKKA_DUMP_DIR` (runtime stage dumps) — to be
implemented with the runtime.

## Risks / open questions

- `trim_chunk_silence` operates on the raw chunk; the streaming path uses a different trimmer
  (`StreamSilenceTrimmer`) — offline synthesis must use the former (as `generate_text` does).
- Reference noise is torch's, the shipped runtime's is Threefry: identical distributions, different
  draws — parity uses the recorded noise, the default CLI path uses Threefry (matches upstream seeds).
- Quantization: Q8_0 for transformer/flow mat-muls (upstream ships Q8_64 for everything incl. Vocos);
  keep the EOS head, flow input/final projections and all norms F32 (EOS margin and latent scale).

## Runtime status (2026-12-23)

`src/pokka_tts.cpp` implements §1–§6 (ggml graphs for prefix, backbone with KV cache + Prefix-LM mask,
EOS, 1-step LSD flow head, Vocos) and §7 voice cloning (Mimi encoder as one ggml graph: causal SEANet
via ggml_conv_1d with zero left pads, 2-layer encoder transformer with 250-frame causal window and NORMAL RoPE,
bias-free k32/s16 downsample with REPLICATE left pad of the first frame).
Cloning parity (`refs/clone-jfk`: samples/jfk.wav -> scipy resample_poly to 24 kHz -> first 5 s; the dumper's
POKKA_VOICE_WAV path runs the fork's MimiModel.encode_to_latent in fp32 and captures clone_pcm / clone_seanet /
clone_xfmr / voice_latents): crispasr-diff pokka **55/55** (clone_seanet max_abs 1.4e-7, clone_xfmr cos >= 0.999993,
voice_latents cos >= 0.999996, ratio 1.0002, 63 frames; free-running 57/57 frames). CLI clone (`--voice jfk.wav
--i-have-rights`) roundtrips exact at F32, Q8_0 and Q4_K. The same check found pocket_tts.cpp
padding that downsample with ZEROS (upstream ConvDownsample1d: pad_mode="replicate"): Pocket's cloned latent frame 0
was at cos 0.980 vs the fork's MimiModel loaded with Pocket's own GGUF weights; fixed, now 9.5e-7 on every frame,
and the voice-latent cache key carries an encoder version so stale cached latents are re-encoded.
Local smoke (Mini F32, CPU `-t 2`, seed 470, preset voices): TTS -> parakeet-tdt-0.6b-v2 roundtrip
exact on the fox sentence, a 3-chunk paragraph text (heteronyms read/read, wind/wind; date, money,
percent) and an en-GB sentence; fox generation 1.26 s for 2.7 s audio. Stage parity vs the reference
dump: `crispasr-diff pokka` (Mini F32, references dumped with tools/dump_reference.py at fork 4f01b623 /
HF b446ce46 / pokka-tts 1.0.5, torch 2.6 CPU) -> **52 pass / 0 fail** on `readme-en-gb-m` and
`heteronym-en-us-m`: ids exact; prefix, all 12 layers, out_norm, hidden, eos, latents, flow internals (K=4),
every Vocos stage and audio at cos 1.000000, ratio 1.0000, audio max_abs <= 1.6e-5; free-running with the
reference noise reproduces the reference frame count exactly (68/68, 61/61). `fox-en-us-f` could not be
dumped locally: the dumper's own Vocos streaming-vs-offline self-check measured 1.5e-4 against its 1e-4 bar
(3.7e-6 on the other two) in this torch build.
iSTFT runs in the Vocos graph as one GEMM against a precomputed windowed irfft basis (`CRISPASR_POKKA_ISTFT=cpu`
= legacy CPU DFT; identical to 1 int16 LSB, still 52/52; vocoder 4.2 s -> 2.4 s on a loaded host).
Quants (crispasr-diff on both refs + 4 TTS->ASR roundtrips each): F16 52/52 both, roundtrips 4/4. Q8_0 47-49/52:
backbone holds (hidden cos >= 0.999), late Vocos blocks fail the strict gate on one outlier row, audio cos 0.991;
roundtrips 4/4. Q4_K 25-29/52 on the strict gate, shipped (owner: 0.95 is acceptable for Q4_K): drift is uniform quantization
noise, no single bad layer (bb_layer_0 cos mean 0.997 -> bb_layer_11 0.985 mean / 0.91 min; hidden 0.97 mean /
0.95 min; EOS logit |d| <= 3.2, rms ratio 0.96); Vocos stages as Q8_0 (same floor); audio cos 0.991-0.999.
Free-running stops within +-1 frame of the reference (67/68, 62/61) and roundtrip durations are within 0.1 s
of F16; roundtrips 4/4.
"Dr. Chen" is heard as "Dr. Shin" in every quant AND in the upstream reference audio (model/ASR, not the port).
Decode-step graph: one cached graph per 32-position KV bucket (input_linear folded in, K/V via ggml_set_rows at a
runtime index), default since the Kaggle CPU bench (`CRISPASR_POKKA_STEP_GRAPH=0` = legacy per-frame rebuild):
4-8 % faster per frame on every model/quant; teacher-forced parity unchanged (52/52, 55/55); free-running differs
from the legacy path only by last-bit reduction-order noise (F16 audio within 4-13 LSB).

## Flagship (421M) — Kaggle CPU, tools/ci-heavy/pokka_flagship_job.py (kernel pokka-flagship v1)

Intel Xeon 2.20 GHz, 4 vCPU, crispasr 10dcb96a. References dumped there (fork + pokka-tts 1.0.5, Kaggle torch).
crispasr-diff pokka: F32 and F16 68/68 on fox / readme / heteronym and 71/71 on the cloned voice, free-running
frame counts exact. Q8_0: backbone/hidden/latents/flow >= 0.999 per frame; the late Vocos stages fail the strict
gate on outlier rows (audio cos 0.958-0.988 on teacher-forced latents) -- a log-mel check of the same Q8 Vocos on
Mini (same weights) gives 0.018 log10 units (~0.18 dB) mean difference, inaudible, and keeping vocos.head at F16
does NOT help (the error enters in blocks 7-9). Q4_K: worst backbone layer 0.976, latents >= 0.990, EOS logit
|d| <= 1.7. Free-running: quants stop within +-2 frames on presets, +6 frames on the cloned voice. Roundtrips
(parakeet-tdt-0.6b-v2): all correct at F16 / Q8_0 / Q4_K incl. the cloned voice.
Bench (BENCH_TEXT, 105-116 frames, 3 interleaved reps, median ms/frame legacy -> step graph; vocoder ~0.7 s):
mini f16 13.6 -> 12.7, q8_0 10.8 -> 9.9, q4_k 10.7 -> 9.8; flagship f16 58.6 -> 56.4, q8_0 46.1 -> 44.0,
q4_k 36.3 -> 34.8. Published: cstr/pokka-GGUF (F16 / Q8_0 / Q4_K, sha256 verified anonymously).
On a loaded 4-core host `-t 4` was 34x slower than `-t 2` (ggml spin-wait oversubscription).
