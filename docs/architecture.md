# Architecture

CrispASR is structured around three layers on top of whisper.cpp.
The split between `src/` (library) and `examples/cli/` (presentation)
is deliberate: **every algorithm** — VAD, diarization, LID, CTC
alignment, HF download/cache, model registry — lives in `src/` behind
a stable C-ABI (`src/crispasr_c_api.cpp`), and every consumer (CLI,
Dart, Python, Rust, Go, Java, Ruby) reaches it through the same
symbols. The CLI keeps only presentation + UX policy.

```
┌───────────────────────────────────────────────────────────────────┐
│ examples/cli/cli.cpp (the crispasr binary)                        │
│   Parses CLI args, dispatches to backend when --backend           │
│   is set or GGUF arch is non-whisper; otherwise runs whisper_full │
│   unchanged                                                        │
├───────────────────────────────────────────────────────────────────┤
│ examples/cli/crispasr_*_cli.{h,cpp}                               │
│   Thin CLI shims for policy only — auto-download, TTY prompts,    │
│   sherpa-ONNX subprocess fallbacks. Delegate the algorithmic      │
│   work to the shared library below.                                │
├───────────────────────────────────────────────────────────────────┤
│ src/crispasr_c_api.cpp — C-ABI (shared with Dart / Python / Rust) │
│   crispasr_vad.{h,cpp}           Silero VAD + whisper-style       │
│                                  stitching, timestamp remap       │
│   crispasr_diarize.{h,cpp}       energy / xcorr / vad-turns /     │
│                                  native pyannote diarization      │
│   crispasr_speaker_embedder.{h,cpp}                                │
│                                  pluggable speaker-embedding      │
│                                  interface; TitaNet + IndexTTS    │
│                                  adapters                          │
│   crispasr_speaker_cluster.{h,cpp}                                 │
│                                  agglomerative cosine clustering  │
│                                  for globally stable speaker IDs  │
│   crispasr_lid.{h,cpp}           whisper-tiny + silero-native LID │
│   crispasr_aligner.{h,cpp}       canary-CTC + qwen3-forced-aligner│
│   crispasr_cache.{h,cpp}         HF download + ~/.cache/crispasr  │
│   crispasr_model_registry.{h,cpp} backend → canonical GGUF URL    │
├───────────────────────────────────────────────────────────────────┤
│ src/{crispasr,parakeet,canary,canary_ctc,cohere,qwen3_asr,        │
│      voxtral,voxtral4b,granite_speech,silero_lid,pyannote_seg,    │
│      lid_fasttext,lid_cld3,text_lid_dispatch}.cpp + ~65 more      │
│   Per-model runtimes (public C APIs). `crispasr.cpp` is the       │
│   whisper runtime (public header `include/crispasr.h`).           │
├───────────────────────────────────────────────────────────────────┤
│ src/core/      — shared model primitives (crispasr-core)          │
│   ~118 headers; the four load-bearing ones:                       │
│   mel.{h,cpp}          log-mel spectrogram (NeMo + HF clusters)   │
│   ffn.h                SwiGLU + SiLU FFN helpers                  │
│   attention.h          Llama-style self-attention + flash-attn    │
│   gguf_loader.{h,cpp}  Unified GGUF open / weight mmap / lookup   │
├───────────────────────────────────────────────────────────────────┤
│ ggml                                                               │
└───────────────────────────────────────────────────────────────────┘
```

## `src/` — shared library surface

Every algorithm listed below is exposed as `extern "C"` functions
with a `crispasr_` prefix. The CLI, Python, Rust, and Dart bindings
all consume the same symbols.

| File | Role |
|---|---|
| `crispasr_c_api.cpp` | The C-ABI. Exports session open/close/transcribe, VAD, diarize, LID, alignment, cache, registry — everything a wrapper needs. |
| `crispasr_vad.{h,cpp}` | Silero VAD slicing + whisper-style stitching with timestamp remapping. Used by `crispasr_session_transcribe_vad`. |
| `crispasr_diarize.{h,cpp}` | Five diarizers (`CrispasrDiarizeMethod`): energy (stereo), xcorr (stereo, TDOA), vad-turns (mono, timing), pyannote (mono, GGUF; #107 added cross-slice cache + segment splitting + overlap-aware scoring), foxnose (WeSpeaker embeddings + spectral clustering, #324 — see below). Both pyannote and sherpa/ecapa now run once globally on the full audio (#110), producing consistent speaker IDs across VAD slices. |
| `crispasr_speaker_embedder.{h,cpp}` | Pluggable speaker-embedding interface (`CrispasrSpeakerEmbedder` base class + factory). Concrete adapters: TitaNet-Large (192-d, 16 kHz) and IndexTTS-BigVGAN ECAPA-TDNN (512-d, internally resamples 16→24 kHz). Add a third by subclassing and extending the factory dispatch. |
| `crispasr_speaker_cluster.{h,cpp}` | Agglomerative single-linkage cosine clustering on speaker embeddings, with both a similarity-threshold stop and a hard `max_speakers` cap. Drives `--diarize-embedder`'s remap of pyannote-local track IDs into globally stable speaker IDs. |
| `crispasr_lid.{h,cpp}` | whisper-tiny + silero-native **audio**-LID with process-wide whisper-context cache. |
| `lid_fasttext.{h,cpp}` | Text-LID runtime for fastText supervised models — GlotLID-V3 (flat softmax, 2102 ISO 639-3 + script labels) and Facebook LID-176 (hierarchical softmax, 176 ISO 639-1 codes). Pure manual F32/F16 + on-the-fly dequant; no ggml graph. |
| `lid_cld3.{h,cpp}` | Text-LID runtime for Google CLD3 — six feature extractors (4× cbog, RelevantScript, ScriptFeature) → 80-d concat → FC + ReLU → 208-d hidden → FC → softmax over 109 ISO 639-1 labels. Pure manual F32 forward. |
| `text_lid_dispatch.{h,cpp}` | Backend-agnostic façade over `lid_fasttext` and `lid_cld3`. Peeks `general.architecture` at load time and dispatches to the matching backend; one C ABI for any text-LID GGUF. Powers `crispasr-lid` and `--lid-on-transcript`. |
| `crispasr_aligner.{h,cpp}` | canary-CTC + Qwen3-ForcedAligner + wav2vec2 forced alignment behind one entry point; filename-based dispatch. Also the engine behind `--align-only` (standalone alignment without ASR, issue #217). |
| `crispasr_cache.{h,cpp}` | WinHTTP / curl / wget download into `~/.cache/crispasr/`; zombie-file detection. |
| `crispasr_model_registry.{h,cpp}` | Backend → canonical GGUF URL table; exact default-bundle enumeration (primary, companion, extras, licence policy); fuzzy filename lookup for "did you mean …?" hints. |

## `examples/cli/` — presentation + policy

| File | Role |
|---|---|
| `cli.cpp` | crispasr entry point, extended with `--backend` dispatch branch. |
| `crispasr_backend.{h,cpp}` | `CrispasrBackend` abstract class, capability bitmask, factory, GGUF auto-detect (`crispasr_detect_backend_from_gguf`). |
| `crispasr_backend_*.cpp` (75 files) | Per-backend thin wrapper over each model's C API — one file per backend, e.g. `crispasr_backend_parakeet.cpp`, `crispasr_backend_crispasr.cpp` (the whisper adapter). ASR backends emit `crispasr_segment`s; TTS backends (`vibevoice`, `qwen3_tts`, `orpheus`, `kokoro`, `chatterbox`, `moss_tts`, `miotts`, …) implement `synthesize(text)` instead and write mono WAV at the backend output rate via `--tts-output`; the translation backends (`m2m100` for facebook m2m100 + WMT21, `t5` for MADLAD-400 / future T5 translation) implement `translate_text(text, src, tgt)` and write UTF-8 to stdout; non-transcribe task backends (`htdemucs`, `mel_band_roformer`, `crepe`, `btc`, `tabcnn`, `beat_this`, `piano_transcription`) go through their own early CLI dispatchers (see below). `ls examples/cli/crispasr_backend_*.cpp` is the live list. |
| `whisper_params.h` | Shared params struct (extracted from cli.cpp, extended). |
| `crispasr_output.{h,cpp}` | TXT / SRT / VTT / CSV / JSON / LRC writers on `crispasr_segment`. |
| `crispasr_vad_cli.{h,cpp}` | Delegates to `src/crispasr_vad`; adds auto-download for the Silero GGUF. |
| `crispasr_lid_cli.{h,cpp}` | Delegates to `src/crispasr_lid`; adds auto-download + sherpa-ONNX subprocess fallback. |
| `crispasr_diarize_cli.{h,cpp}` | Delegates to `src/crispasr_diarize`; adds sherpa subprocess fallback + pyannote GGUF auto-download. `CrispasrSherpaCache` (#110) pre-computes the global sherpa timeline; `assign_speakers_from_global_sherpa()` assigns + splits segments at speaker turns. Diarization runs **after** external CTC alignment (#267) so word timestamps are available for speaker-turn splitting; without words it falls back to segment-level dominant-speaker assignment. |
| `crispasr_model_mgr_cli.{h,cpp}` | Delegates to `src/crispasr_model_registry`; adds "Download now? [Y/n]" prompt on TTY. |
| `crispasr_aligner_cli.{h,cpp}` | Adapter converting `CrispasrAlignedWord` → the CLI's `crispasr_word` shape. |
| `crispasr_server.cpp` | HTTP server for the persistent-model mode + OpenAI-compatible endpoints. |
| `crispasr_llm_pipeline.h` | Templated audio-LLM pipeline (mel → encoder → prompt → KV decode). |
| `crispasr_live_translate.h` | Live translation commit policy (`lt_committer`), pure and unit-tested: which part of a streaming hypothesis is settled. A sentence commits once the recogniser has moved past it and two partials agree, or a pause follows; it tracks where decoding may resume (word timestamp or estimate). No I/O, no model. |
| `crispasr_live_translate_sink.h` | Live translation output (`lt_sink`): groups committed pieces into whole-sentence translation units, runs the translator on its own thread (streamed output for LLM translators), draws the terminal view or emits `sentence` / `translation` JSON events. Driven from the streaming loop in `crispasr_run.cpp`. |
| `crispasr_run.cpp` | Top-level pipeline dispatch: resolve → detect → load → slice → transcribe → align → diarize → merge → cluster → Speaker DB → write (#267: align before diarize). |

## `src/core/` — the shared model primitives

Duplicated scaffolding is bundled in a single static library,
`crispasr-core`, linked into every model target (`crispasr-lib`, the
whisper runtime, links it too — but only for the non-numeric helpers;
it keeps its own mel / attention / GGUF code, see below).

Consumer counts below are direct `#include "core/<x>.h"` in `src/*.cpp`
as of v0.8.30; representative names are listed, not the full set.
`grep -rl '#include "core/mel.h"' src/*.cpp` is the live answer.

| Header | Replaces | Consumers |
|---|---|---|
| `core/mel.{h,cpp}` | 7× copy-pasted STFT + mel filterbank + log + norm | 30 — parakeet, canary, canary_ctc, cohere, voxtral, voxtral4b, qwen3_asr, granite_speech, granite_nle, gigaam, nemotron, ark_asr, higgs_stt, moss_*, glm_asr, lfm2_audio, … |
| `core/ffn.h` | 4× inline SwiGLU blocks | 36 — qwen3_asr, voxtral, voxtral4b, granite_speech, granite_nle, chatterbox, orpheus, vibevoice, moss_*, omniasr, mimo_asr, csm_tts, … |
| `core/attention.h` | Llama-style self-attention with NEOX RoPE + GQA + flash-attn | 42 — voxtral, voxtral4b, granite_speech (via `core_granite_llm`), canary, cohere, qwen3_asr, kokoro, moonshine, kyutai_stt, zonos_tts, … |
| `core/gguf_loader.{h,cpp}` | 8× identical two-pass GGUF load + mmap + tensor-map build | 99 — effectively every non-whisper model |
| `core/fft.h` | Radix-2 Cooley-Tukey FFT (4× duplicated) | 17 — granite_speech, granite_nle, gigaam, sidon, htdemucs, chatterbox_{ve,s3tok,campplus}, indextts, piano_transcription, beat_this, … (≈28 models still carry a local FFT) |
| `core/cpu_ops.h` | CPU LayerNorm + matmul fallbacks (when no GPU sched is available) | 17 — granite_speech, granite_nle, canary, cohere, parakeet, sidon, sensevoice, piper_tts, moonshine_streaming, … |
| `core/ctc.h` | `posterior_weighted_pool` + `greedy_decode_with_blank` | granite_nle, parakeet, sensevoice, wav2vec2-ggml |
| `core/fastconformer.h` | NeMo-style FastConformer block (conv subsampling + MHA RPE) | parakeet, canary, canary_ctc, canary_qwen, gigaam, nemotron, indextts, firered_asr, lfm2_audio |
| `core/conformer_ibm.h` | IBM Macaron Conformer block (FFN + Shaw RPE attn + conv module + FFN + Shaw lookup) — **sibling of `fastconformer.h`, intentionally not merged** | granite_speech, granite_nle |
| `core/granite_llm.h` | Granite-1B 40-block backbone (RMSNorm + GQA(16/4) flash-attn + RoPE + SwiGLU + µP residual scale); `is_causal` flag picks KV-cached prefill+decode (`core_attn::kv_self_attn`) vs non-causal flash (whole-sequence editing) | granite_speech, granite_nle |
| `core/qformer.h` | Windowed simplified Q-Former: pass A (LayerNorm + concat + linear + GELU) and per-window cross-attn + MLP cgraph builder | granite_nle (NAR-only — granite_speech uses a different full BLIP-2 Q-Former) |
| `core/bpe.h` | GPT-2 byte-level BPE encode + decode | 31 — granite_speech, granite_nle, voxtral, qwen3_asr, glm_asr, ark_asr, chatterbox, orpheus, moss_*, outetts, … |
| `core/greedy_decode.h` | Autoregressive greedy decode loop with EOS handling | gemma4_e2b (+ `crispasr_c_api.cpp`); the other audio-LLM backends still carry their own decode loops |
| `core/sanm.h` | FunASR SANM encoder block (MHA + FSMN depthwise conv) | funasr, sensevoice, paraformer |
| `core/asr_context_bias.h` | Aho-Corasick CTC-WS phrase-boost trie for `--hotwords` (#98). Per-beam state in TDT/RNNT beam search | parakeet (CTC + TDT greedy + TDT beam); extensible to any CTC/TDT backend |

`core_mel::Params` spans both algorithm clusters: the NeMo family
(`ln` + per-mel z-score + `(T, n_mels)` layout) and the HF/Whisper
family (`log10` + global clip normalization + `(n_mels, T)` layout),
with knobs for `LogGuard` (add-epsilon vs max-clip), `MatmulPrecision`
(`Float` vs `Double`), `FbLayout` (`MelsFreqs` vs `FreqsMels`),
`drop_last_frame` / `drop_first_frame_if_odd`, and `pad_to_T`.

`core_gguf::WeightLoad` owns the `ggml_context`, the
`ggml_backend_buffer_t`, and the `std::map<std::string, ggml_tensor*>`
in one struct that models `std::move()` into their own state. The
mmap path has a `pread` / `fseek` fallback for filesystems that don't
support mmap.

## Whisper is the reference implementation

`src/crispasr.cpp` is **intentionally not migrated** to `src/core/`
(yet) — it's (for the time being) the battle-tested reference and the
`crispasr -m ggml-base.en.bin …` code path is byte-identical to
upstream `whisper.cpp`. This guarantee is a test gate: every
CrispASR commit that touches the CLI is checked against it. It does
pull three *non-numeric* core headers (`core/gpu_backend_pref.h`,
`core/whisper_special_tokens.h`, `core/ggml_cpu_backend.h`) but none of
`core/mel.h`, `core/ffn.h`, `core/attention.h` or `core/gguf_loader.h`.

## Regression discipline

Every `src/core/` migration commit includes a `md5sum`-level
regression test against `samples/jfk.wav`:

- **mel extraction**: bit-identical transcript + SRT on parakeet,
  canary, canary_ctc, voxtral, voxtral4b, qwen3. Cohere transcript
  is bit-identical but a single SRT boundary shifts by 80 ms due to
  the CBLAS → manual-loop matmul accumulator reorder.
- **ffn extraction**: bit-identical on qwen3, voxtral, voxtral4b,
  granite.
- **gguf_loader extraction**: bit-identical on all 8 non-whisper
  models.
- **attention extraction**: bit-identical on voxtral (only consumer
  so far).

## Backend internals

> **Note:** the snapshot below was last hand-edited in early 2026 and
> is not regenerated from the registry — treat it as a sketch, not
> ground truth. The authoritative source for what's compiled in,
> per-backend GPU support, and current capability bits is
> `src/crispasr_model_registry.cpp` and the `capabilities()` returned
> by each adapter in `examples/cli/crispasr_backend_*.cpp`.

| Backend | Arch pattern | ggml graph | Flash attn | KV cache | GPU | Shared core modules |
|---|---|:-:|:-:|:-:|---|---|
| whisper | Enc-dec transformer | ✔ | ✔ | ✔ | CUDA / Metal / Vulkan | (upstream) |
| parakeet | FastConformer + TDT | ✔ | ✔ | partial | CPU | mel, fastconformer, gguf_loader, ctc, cpu_ops, asr_context_bias |
| canary | FastConformer + Transformer dec | ✔ | ✔ | ✔ | CUDA / Metal | mel, fastconformer, gguf_loader, attention, cpu_ops |
| canary-qwen | FastConformer + Qwen3-1.7B SALM | ✔ | ✔ | ✔ | CUDA | mel, fastconformer, gguf_loader, kv_self_attn, swiglu, bpe |
| cohere | Conformer + Transformer dec | ✔ | ✔ | ✔ | CUDA / Metal | mel, gguf_loader, attention, cpu_ops |
| granite | Conformer + Q-Former + LLM | ✔ | ✔ | ✔ | CPU | mel, gguf_loader, kv_self_attn, swiglu, bpe, conformer_ibm, granite_llm, cpu_ops, fft |
| voxtral | Whisper enc + Mistral LLM | ✔ | ✔ | ✔ | CUDA / Metal | mel, gguf_loader, kv_self_attn, encoder_self_attn, swiglu, bpe |
| voxtral4b | RoPE enc + 3.4 B LLM | ✔ | ✔ | ✔ | CUDA / Metal | mel, gguf_loader, kv_self_attn, encoder_self_attn, swiglu, bpe |
| qwen3 | Whisper enc + Qwen3 LLM | ✔ | ✔ | ✔ | CUDA / Metal | mel, gguf_loader, kv_self_attn, swiglu, bpe |
| fc-ctc | FastConformer + CTC | ✔ | ✔ | — | CPU | mel, fastconformer, gguf_loader |
| wav2vec2 | CNN + Transformer + CTC | ✔ | — | — | CUDA / Metal | gguf_loader, ctc |
| glm-asr | Whisper enc + Llama LLM | ✔ | ✔ | ✔ | CPU | mel, gguf_loader, kv_self_attn, swiglu, bpe, beam_decode |
| kyutai-stt | Mimi codec + causal LM (1B + 2.6B) | ✔ | ✔ | ✔ | CPU | gguf_loader, attention, rvq, beam_decode |
| firered-asr | Conformer + CTC + beam dec | ✔ | ✔ | ✔ | CPU | gguf_loader, fastconformer, cpu_attention, repeat_break (its own mel, not `core/mel.h`) |
| moonshine | Conv + 6L enc-dec | ✔ | ✔ | ✔ | CPU | gguf_loader, attention, beam_decode, repeat_break |
| moonshine-streaming | Sliding-window enc + dec | ✔ | ✔ | ✔ | CPU | gguf_loader, cpu_ops, beam_decode |
| omniasr | wav2vec2 enc + CTC / LLM | ✔ | ✔ | CTC: — / LLM: ✔ | CPU | gguf_loader, kv_self_attn, swiglu, cpu_ops, beam_decode |
| gemma4-e2b | Conformer enc + Gemma4 LLM | ✔ | ✔ | ✔ | CUDA / Metal | mel, gguf_loader, kv_self_attn, swiglu, bpe, greedy_decode, beam_decode |
| mimo-asr | wav2vec2 enc + Qwen2 LM | ✔ | ✔ | ✔ | CUDA / Metal | gguf_loader, kv_self_attn, swiglu, bpe |
| ark-asr ⚠️*exp/WIP* | Whisper enc (partial RoPE) + Qwen2.5-3B LM | ✔ | ✔ | ✔ | GPU default (Metal-validated; `CRISPASR_ARKASR_CPU=1` forces CPU) | mel, ffn, gguf_loader, kv_self_attn, swiglu, bpe |
| vibevoice | σ-VAE + Qwen2 (ASR) / TTS LM (synth) | ✔ | ✔ | ✔ | CUDA / Metal | gguf_loader, attention, ffn, bpe, conv |
| kokoro | StyleTTS2 BERT + ProsodyPredictor + iSTFTNet | ✔ | — | — | CPU | gguf_loader, attention, conv, lstm, dac_decoder, align |
| qwen3-tts | Qwen3 talker + 12 Hz codec + code-predictor | ✔ | ✔ | ✔ | CUDA / Metal | gguf_loader, kv_self_attn, swiglu |
| orpheus | Llama-3.2 talker + SNAC RVQ codec | ✔ | ✔ | ✔ | CUDA / Metal | gguf_loader, kv_self_attn, swiglu |
| chatterbox | T3 (Llama / GPT-2) + S3Gen (Conformer + UNet1D CFM + HiFTGen) | ✔ | ✔ | ✔ | CUDA / Metal | gguf_loader, kv_self_attn, swiglu, fft |
| zonos-tts | 26L GQA transformer + 9-codebook DAC @ 44.1 kHz; CFG; voice cloning from WAV | ✔ | ✔ | ✔ | CUDA / Metal | gguf_loader, kv_self_attn, dac_decoder (its GatedMLP is local, not `core_ffn`) |
| dots-tts | Qwen2.5-1.5B LLM + 24L VAESemanticEncoder + 18L DiT flow-matching head (CFG Euler) + BigVGAN @ 48 kHz; continuous-latent AR; CAM++ voice cloning; incremental streaming PatchEncoder | ✔ | mixed (DiT must stay F16; LLM+penc Q8) | ✔ | Metal | gguf_loader, kv_self_attn, swiglu, lstm, snake_beta (`core/activation.h`), adaln, conv, cpu_ops, audio_resample |
| fireredtts3 | Qwen3-1.7B LLM (QK-norm, NEOX RoPE 1e6) + 8L CLS PatchEncoder + 11L AdaLN DiT flow head (+Conv1d branch, 10-step cosine Euler, CFG 2.0, sigmoid stop head) over continuous 64-d 25 Hz RedAE latents; RedAE = 18L sliding-window-64 Qwen3 encoder + CLS 2x downsample + 18L Qwen3 decoder + Vocos ISTFT head (n_fft 1920/hop 480, shipped window) @ 24 kHz; CAM++ 512-d ICL voice cloning (`--voice ref.wav --ref-text`), default English prompt baked into the core GGUF | ✔ | mixed (DiT+penc+RedAE stay F16; LLM Q4_K/Q8) | ✔ | — | gguf_loader, bpe (qwen_pretokenize), istft, torch_rng, kaldi_fbank via chatterbox_campplus, audio_resample |
| m2m100 | facebook/m2m100 12L+12L transformer (text-to-text translation; WMT21 4.7B variant via `--backend m2m100-wmt21`) | ✔ | — | ✔ (cross-attn) | CUDA / Metal | gguf_loader, sentencepiece, beam_decode |
| marian | MarianMT / Opus-MT 6L+6L transformer (d=512, post-norm, swish; one translation direction per checkpoint). Shares the m2m100 runtime. | ✔ | — | ✔ (cross-attn) | CUDA / Metal | gguf_loader, marian_tokenizer, beam_decode |
| madlad / t5 | T5 encoder-decoder (MADLAD-400 12L+12L, gated-GELU, RMSNorm, bucketed rel-pos bias). Tokens match Python SP bit-by-bit; translation outputs match the HF reference. | ✔ | — | ✔ (cross-attn) | CUDA / Metal | gguf_loader, beam_decode, repeat_break |

### Architecture families

- **Feedforward CTC** (wav2vec2, omniasr-CTC, fc-ctc, firered-asr):
  No decoder, no KV cache. Fastest. No native punctuation.
- **Encoder-decoder** (whisper, canary, cohere, moonshine,
  moonshine-streaming): cross-attention KV cache, autoregressive
  text decoder.
- **Audio-LLM** (granite, voxtral, voxtral4b, qwen3, glm-asr,
  omniasr-LLM, gemma4-e2b, mimo-asr, vibevoice): audio features
  injected into LLM embedding space, KV-cached autoregressive
  decoding.
- **Transducer** (parakeet, reazonspeech): LSTM predictor + joint
  network, frame-synchronous TDT/RNNT decoding. Supports greedy
  (default), label-looping beam search (`-bs N`), and MAES (Modified
  Adaptive Expansion Search — `CRISPASR_PARAKEET_MAES=1 -bs N`), with
  per-beam LSTM state snapshots and per-beam hotword trie tracking.
  Models with `n_tdt_durations=0` auto-select the pure RNNT decode
  path; local attention (`att_context_size`) is supported for long-form
  models like ReazonSpeech.
- **Codec + LM** (kyutai-stt): neural audio codec (RVQ) →
  token-based LM. Supports stt-1b-en_fr (16L, en+fr) and stt-2.6b-en
  (48L, en-only). The 2.6B model has a 2.5 s `audio_delay` + 1.0 s
  `audio_silence_prefix` (3.5 s total lookahead); the runtime prepends
  the silence prefix before Mimi encode and the CLI appends a silence
  tail of equal length so the causal LM can flush all pending tokens.
- **TTS — codec / vocoder pipeline**:
  - **Discrete-token codec + vocoder** (qwen3-tts, orpheus): talker
    LM emits codec tokens; a separate decoder GGUF (12 Hz codec /
    SNAC RVQ) renders the audio. Two-GGUF runtime.
  - **Flow-matching mel + iSTFT vocoder** (chatterbox / chatterbox-
    turbo / kartoffelbox-turbo / lahgtna-chatterbox): T3 emits speech
    tokens; S3Gen runs an UpsampleConformerEncoder + UNet1D CFM
    (10-step Euler for base / 2-step meanflow for turbo) producing a
    mel-spectrogram, then HiFTGenerator (conv chains + Snake +
    iSTFT) renders 24 kHz audio. Two-GGUF runtime.
  - **Realtime σ-VAE** (vibevoice in TTS mode): 4L base LM + 20L TTS
    LM + DPM-Solver++ + σ-VAE decoder.
  - **StyleTTS2 / iSTFTNet** (kokoro): BERT + ProsodyPredictor
    + iSTFTNet decoder, single-shot (no AR).
  - **Continuous-latent Prefix-LM + LSD + Vocos** (pokka-tts, WIP):
    bgub/pokka. A 12L (Mini) / 28L transformer with RMSNorm 4-norm
    sandwich blocks, gated attention, value residual, QK-norm and GQA
    attends bidirectionally over `[bos, voice latents, text]` and
    causally over generated frames; a one-step LSD flow head turns each
    hidden state + noise into a 32-dim Mimi latent (12.5 Hz), and Pokka
    Vocos (ConvNeXt at 100 Hz + 4-quarter iSTFT, n_fft 960 / hop 240)
    renders 24 kHz. Single GGUF incl. voices and the English frontend
    (C++ port of upstream's Rust normalizer / lexicon / POS tagger).
    See [`docs/pokka/PLAN.md`](pokka/PLAN.md).
- **Text-to-text translation**:
  - **m2m100** (also runs WMT21 dense-24-wide-en-x via the same
    runtime — see `--backend m2m100-wmt21`): SentencePiece BPE
    + transformer encoder + transformer decoder (with cross-attn
    KV cache) + greedy decode. Source/target language codes prefix
    the encoder/decoder input streams.
  - **t5_translate / madlad** (MADLAD-400 3B-mt and any future
    T5-family translation model): T5 encoder-decoder with gated-GELU
    FFN, RMSNorm, bucketed relative-position bias, SentencePiece
    256K Viterbi-unigram tokenizer. Target language as `<2xx>` input
    prefix on MADLAD; encoder is otherwise language-agnostic. Tokens
    match Python SP bit-by-bit; translation outputs match the HF
    reference (validated end-to-end on flan-t5-small + MADLAD-3b).

  Both are driven by `--text "..." -sl <src> -tl <tgt>`.

### Non-transcribe task surfaces

Not every backend produces text or synthetic speech. A task whose result
is **not** `crispasr_segment`s does **not** get layered onto `transcribe()`
— it gets its own early CLI dispatcher, hit *before* the ASR backend is
constructed, and its own capability bit (used for detection and help text,
never for routing). `docs/source-separation-surface.md` settled this design;
everything below follows it.

- **Source separation** (`htdemucs`, `mel-band-roformer`, `mini-bs-roformer`, `scnet`,
  `voice-isolator`, `mtsidon`) — one mixed input
  → N named stems of the *user's own* audio. `CAP_SEPARATE` (bit 22),
  `--separate`, `src/core/separation_io.h`, `crispasr_separate_cli.{h,cpp}`.
  Output is one WAV per stem at the model's native rate, with **no
  AI-provenance INFO chunk** — the audio is not AI-generated.
- **Pitch / F0** (`crepe`) — one monophonic input → a per-frame fundamental
  frequency track. `CAP_PITCH` (bit 24), `--pitch`,
  `crispasr_pitch_cli.{h,cpp}` (mirroring `--separate`), C ABI
  `crispasr_session_pitch*`. Output is a `crepe_frame` series
  (`{time_ms, f0_hz, voiced_prob}`), laid out to match the CometBeat Dart
  `PitchFrame` record field-for-field so the FFI binding is a reinterpret
  rather than a marshal. See [crepe](#crepe) below and
  `docs/music-transcription/PLAN.md`.
- **Chords** (`btc`) — `CAP_CHORDS` (bit 25), `--chords`,
  `crispasr_chords_cli.{h,cpp}`.
- **Beats / downbeats** (`beat-this`) — `CAP_BEATS` (bit 26), `--beats`,
  `crispasr_beats_cli.{h,cpp}`.
- **Piano transcription** (`piano-transcription`, `basic-pitch`, `mt3`,
  `onsets-and-frames`, `hft-transformer`) — `CAP_PIANO` (bit 27), `--piano`,
  `crispasr_piano_cli.{h,cpp}`.
- **Guitar tablature** (`tabcnn`) — `CAP_TAB` (bit 28), `--tab`,
  `crispasr_tab_cli.{h,cpp}`. See [tabcnn](#tabcnn) below.

These are steps in the same music-transcription chain (separate → F0 →
chords/beats → notes/tab), which is why they share the "early dispatcher,
own result type" shape. Note that `CAP_SEPARATE` and `CAP_STREAMING` briefly
collided on bit 22; streaming now owns bit 23.

### Optimization opportunities

- **Beam search** for all encoder-decoder and Audio-LLM backends —
  PLAN #63 added it for several LLM backends; whisper + firered-asr
  always had it.
- **Fused QKV** (single matmul for Q / K / V projections) — used in
  CrispEmbed, applicable to all attention layers; landed for
  qwen3-tts talker (Q8_0/Q4_K-skipped) under env flag
  `CRISPASR_QWEN3_TTS_FUSED_QKV`.
- **Temperature sampling** for the few backends that don't have it
  (glm-asr, kyutai-stt, firered-asr, moonshine, omniasr-LLM) via
  `core_greedy_decode`.
- **GPU offload** for the still-CPU-only backends — needs
  `ggml_backend_sched` with GPU primary.

---

## Per-backend architecture details

Detailed architecture notes for backends whose design warrants more than
a one-line summary. The [README backend table](../README.md#asr-backends)
links here for each entry.

### moonshine-onnx

This optional CPU backend executes exported ONNX graphs through ONNX Runtime;
it uses ORT's graph execution and allocation rather than ggml's scheduler.
The German streaming Tiny/Small deployments split into frontend, encoder,
absolute-position adapter, cross-attention KV projection and cached decoder.
Canonical 40 ms frontend packets carry convolution state. Partial updates retain
stable encoder frames and revise the decoder's last eight draft tokens. Final
flush replays the whole-utterance frontend and encoder from retained original
PCM and decodes from BOS. Frontend window rounding on x86 and window-dependent
int8 activation scales otherwise can change punctuation relative to batch. The positional limit is 4096
encoder frames (about 82 seconds); callers should split longer utterances.

The int8 and F32 bundles have isolated companion paths. The legacy two-graph
Tiny export is batch-only. `crispasr_session_stream_kind` distinguishes the
loaded model's streaming mode, including that legacy case. Per-graph wall time
is available with `MOONSHINE_ONNX_BENCH=1`. An independent Python ORT driver
feeds `crispasr-diff` the same PCM and compares graph outputs, magnitudes and
text; this certifies wrapper execution of those exports, with exporter-to-source
checkpoint parity outside that check's scope. Build, licences and usage:
[German Moonshine deployment](german-moonshine.md).

### index-echo

Index-Echo S2TT 2B combines a 32-layer AuT encoder (`d=1280`, 20 heads,
FFN 5120, three stride-2 2D convolutions) and a residual 2048-dimensional
connector with a Qwen3.5 2B text decoder. The decoder has 24 blocks: three
gated delta-network blocks followed by one gated full-attention block,
repeated six times. The published package also contains vision weights;
the speech path does not use them. The upstream inference script documents
Chinese transcription with English, Japanese or Spanish translation.
English JFK transcription with English translation matches the released
Python model in CPU validation; broader source-language accuracy is unmeasured.

The 9B checkpoint uses the same AuT dimensions and a single 2048→4096
linear connector, followed by a 32-block Qwen3.5 decoder (24 gated delta
network and eight full-attention blocks). Its flat decoder has untied
248,320-token input/output matrices and no MTP weights. Connector dimensions
and architecture metadata choose the graph; filename detection is not required
by the shared C ABI. The primary and companion F16 GGUFs total 17.914 GiB.
The default auto-download remains the 2B Q8 pair; the 9B F16 filename selects
its own matching decoder and the same Silero companion.

The encoder uses `crisp_audio`; both connector forms are ggml graphs.
The decoder uses CrispASR's private llama core, including its hybrid KV and
recurrent-state cache. Prefix tokens, audio embeddings and suffix tokens are
prefilled into one sequence at consecutive positions. Each window clears the
decoder cache; up to five previous windows' transcript/translation pairs
become text context. Each new transcription call starts with empty history.

The primary `index_echo` GGUF contains the tower, frontend constants and
connector. `index_echo.decoder_file` names a sibling standard Qwen3.5 GGUF;
both files must be present. The 2B F16 and Q8_0 cohorts have matching companion names; its Q4 experiments
are rejected. The 9B publication contains F16 only: all three Q8 candidates
change exact output and remain private. A sibling `ggml-silero-v6.2.0.bin`, or an explicit `--vad-model`, enables
the released speech-window merge recipe (300 ms silence, 300/500 ms padding,
60 s maximum, short-tail merge). Without that companion, inference uses
bounded 60 s windows. The shared native Silero classifier feeds the released
300 ms silence / 30 ms padding timestamp rules, preserving previous-64-sample
waveform context and Python's rounding
to tenths of a second before window merging.

The prompt preserves the released empty-think template and repeated audio-pad
tokens. `--target-lang en|ja|es` chooses the translation language; `--prompt`
supplies glossary entries; `--ask` overrides the instruction. Custom asks
must retain the three-line subtitle format if parsed cues are desired.
The frontend pads before centered STFT and keeps the attention-mask frame
count, including partial final hops. The released Transformers 5.6.0 CPU
encoder does not apply its constructed window mask; the conversion explicitly
records full attention. The independent 9B GPU reference checks the released encoder behavior separately.

2B CPU validation against the pinned released inference class (F32 tower/connector,
BF16 decoder) reproduces
all decoded text and timestamps with F16 and Q8_0 on English JFK, Chinese,
and a partial-hop JFK clip. Plain Q4_K changes decoded output and is rejected.
The separately forced F32 source also passes every F16 full-file, stage and
cache gate (minimum cosine .999992, maximum relative L2 .239%). Q8 full-file
acceptance preserves complete independently generated source-variant text,
with at most 20ms timestamp drift. The original exact diagnostics remain
visible, including BF16/F32 synonym and timestamp differences. These fixtures
establish port parity, not a broad accuracy benchmark. `crispasr-diff
index-echo` checks frontend, convolution and encoder stages, connector,
prompt IDs, all decoder blocks, logits and a cached 16-token teacher-forced
trace. Gates use the actual GGUF tensor precision: unquantized stages require
cosine >= .999 (cached F16 logits >= .998) and relative L2 <= 2%; quantized
learned stages require cosine >= .99 and relative L2 <= 5%. Frontend stages
retain the strict gates. Exact prompt IDs, cached greedy IDs and complete
decoded cues are required separately. `INDEX_ECHO_BENCH=1` prints stage
timings; speed measurements follow correctness validation.

9B F16 independently passes CPU and real CUDA validation across JFK, Chinese
and a short tail: 225 numerical stage rows plus three prompt checks per device,
all 32 encoder and 32 decoder layers, 48 cached greedy predictions and complete
direct decoded cues. All five complete F32-source file cases match at the
existing 5.1 ms timestamp bound, including target selection and previous-window
context; three real Piper roundtrips produce WER 0 with CLI/C ABI agreement.
The [9B receipt](historical/index-echo-9b-acceptance-2026-10-02.json) preserves each stage
cosine/magnitude metric and the original failed BF16 timing diagnostics.
No mixed-source cue alternatives or wider timestamp bound are used. The released
source itself fails a separately retained repeated-English context stress;
focused parity does not establish broad language accuracy.

### cohere_v2

Cohere Transcribe 2 (2.15B) and Transcribe 2 Nano (0.45B), HF `cohere_asr_v2`; GGUF
arch `cohere-transcribe-v2` (`models/convert-cohere-asr-v2-to-gguf.py`), runtime
`src/cohere_v2.cpp`. Separate from the 03-2026 `cohere` runtime, whose GGUFs are unchanged.

```sh
crispasr --backend cohere_v2 -m auto --auto-download -f speech.wav
crispasr --backend cohere_v2 -m cohere-transcribe-2-nano --auto-download -f speech.wav
```

Both registry selections default to Q8_0 and support `f16`, `q8_0`, `q6_k`,
`q5_k`, `q5_0` and `q4_k` through `--model-quant`. The registry pins the
published bytes from the [parity manifest](../tools/cohere_v2_parity_manifest.json).

- **Front end:** NeMo-style log-mel (128 bins, n_fft 512, hop 160, pre-emphasis 0.97,
  per-feature z-score). Valid length is `n / hop` frames (the extractor's attention
  mask), not the `n / hop + 1` STFT frames.
- **Encoder:** 8x conv subsampling (SiLU), then FastConformer blocks (24 x 768 / 48 x
  1280): pre-RMSNorm macaron SwiGLU feed-forwards (x0.5, with biases), RoPE attention
  with per-head QK RMSNorm, conv module (GLU, depthwise k=9, BatchNorm folded at load,
  SiLU), no per-block output norm; final RMSNorm.
- **Decoder:** 4 / 8 layers, d=1024, GQA self-attention (8 query / 4 KV heads) with RoPE
  and QK-norm, cross-attention with QK-norm (K/V precomputed once per chunk), SwiGLU,
  RMSNorm, tied output head. Prompt `▁ <|startofcontext|> <|startoftranscript|> <|pnc|>
  <|verbatim|clean|> <|lang|unklang|>`; greedy by default, `-bs N` beam search.
- **Word timestamps:** the CTC head (encoder block 8, vocabulary derived from the
  tokenizer and stored in the GGUF) is force-aligned on 80 ms frames. If the labels
  and blanks between adjacent repeats need more frames, `ctc_forced_align_labels`
  scores each frame in two 40 ms steps. On the 80 ms grid, if a word contains
  one blank gap longer than twice the boundary window, the aligner tries the
  whole word on each side. The winning whole-word path must beat blank. If both
  paths do, only the higher-scoring path with unique support for all labels
  can win. Overlapping or touching refinement windows and inconclusive scores
  keep the original anchors.
  The word boundary head (block 18 / 24 + log-mel, dilated GroupNorm/GELU
  convs) refines the anchors on a 10 ms grid. Overlap stitching uses the
  original times to select tokens, then narrows the retained words' times.
  Infeasible refinement keeps valid CTC times and reports a warning in `align_error`.
  `CRISPASR_COHERE_V2_TIMESTAMPS=ctc` uses the CTC times directly.
- **Long audio:** split like the upstream feature extractor — no overlap, each chunk
  <= 35 s ends at the quietest 100 ms window of its last 5 s; chunk times are offset by
  the chunk's valid spectrogram length.
  Opt-in `CRISPASR_COHERE_V2_BOUNDARY_FIX=1` (#746) repairs the casing of the first word
  after a mid-sentence cut from a re-decode of ~4 s before to ~3 s after it
  (`src/core/boundary_casing.h`, unit test `tests/test-boundary-casing.cpp`).
- **Memory on constrained devices.** Set the environment before creating the
  session. Start with greedy decoding and `CRISPASR_COHERE_V2_BATCH=1` for long
  recordings. The encoder already runs one chunk at a time. On CUDA, try
  `CRISPASR_COHERE_V2_DIRECT_CONV=1` for the encoder workspace even for single
  chunks. `CRISPASR_COHERE_V2_CROSS_F16=1` halves cross-attention K/V storage.
  Check speed and transcripts before enabling these options in production.
  - `CRISPASR_COHERE_V2_CHUNK_SECONDS=N` lowers the model's maximum window.
    For example, 15 searches for a quiet cut between 10 and 15 seconds.
    The search covers at most half of a short window. Zero, invalid values
    and values above the model limit leave the default unchanged. Shorter
    windows can affect recognition and timestamps. Pair with batch size 1
    to avoid turning a single clip into several simultaneous decoder slots.
  - The decoder releases cross K/V and batch slots after each group.
    `CRISPASR_COHERE_V2_TRIM=1` also discards reusable scheduler arenas and
    single-sequence self K/V after each transcription, at the cost of fresh
    allocation on subsequent calls. Weights and backend memory pools can
    remain resident. These controls cannot guarantee a process VRAM ceiling.
- **Quantization:** `ctc.*` and `wb.*` stay at source precision (upstream keeps both
  heads in fp32).
- **Performance options:** on CPU the matmul-only weights go to a packed ggml buffer: AMX
  where the build and CPU have it, else `CPU_REPACK` (`CRISPASR_GGUF_REPACK=0` disables).
  The tied LM head multiplies by a packed copy of the embedding. On x86 the encoder
  convolutions run channels-first. [Timings](validation/cohere-spec-blocks-20261225.md).
  The timestamp
  heads run inside the encoder graph. GPU-oriented, off by default until measured on
  Metal/CUDA: `CRISPASR_COHERE_V2_GRAPH_CACHE=1` (decoder graph reuse per KV bucket),
  `CRISPASR_COHERE_V2_FLASH=1` (flash attention), `CRISPASR_COHERE_V2_CROSS_F16=1` (F16
  cross K/V); a converter `--fuse` layout (one QKV / gate-up matmul) is read too. All give
  identical transcripts on the parity clips; `CRISPASR_COHERE_V2_BENCH=1` prints stage times
  and where a decoder step goes. Measured on Metal (M1): FLASH makes decode 2–4x slower and
  CROSS_F16 gains nothing, so both stay off there. **Metal defaults** (the fastest measured
  combination; each env var overrides, `0` = off): `CRISPASR_COHERE_V2_DIRECT_CONV` (subsampling
  convs with the direct conv kernels instead of im2col: front end ~4x, encoder −25%),
  `CRISPASR_COHERE_V2_GQA_BROADCAST` (no per-step repeat of the K/V history;
  `core_attn::GQA_BROADCAST`; decode −10..15%), `CRISPASR_COHERE_V2_BATCH=8` (long audio: 8
  chunks decoded at once in lockstep, greedy; decode ~3.4x). On a quiet M1: 25 s −22%, 153 s
  −50% (Nano 28x -> 56x real time); parity identical for F16/Q8_0/Q6_K/Q5_K/Q5_0, Q4_K differs
  in near-ties only. **CPU defaults** (x86 AVX512 VPS, 2026-11-28): DIRECT_CONV,
  `CRISPASR_COHERE_V2_ENC_FLASH` and `CRISPASR_COHERE_V2_FUSED_GLU` together cut the Nano encoder
  ~25-30% (25 s clip: F16 3.69 -> 2.76 s, Q4_K 2.68 -> 2.18 s); parity set F16 identical (56/58,
  same word times), Q4_K 33/58 with CER 0.86 -> 0.48%. An F32 GGUF is no faster on CPU (encoder
  equal to F16, decode +40%, 2x RAM). x86 Q8_0 is repacked since ggml a9441f94 (AVX2 kernels for the
  q8_0_4x8 layout; single-thread encoder -13..15%, decode -10%; parity 56/58, CER 0.019%).
  GQA_BROADCAST and VIEW_KV are x86 defaults too (AVX-512, Nano Q8_0: decode -13..21%, tokens and
  log-probabilities bit-identical on Nano and 2B); Arm CPUs are unmeasured and keep them off.
  The CLI skips both timestamp heads when no output uses times. The OpenAI-compatible server
  also skips them for text and default JSON requests. With timestamps enabled at startup, it runs
  them for timestamped responses, diarization, and strict word-timestamp requirements. **CUDA** (T4, 2026-11-28): BATCH=8 and BATCH_BEAM are the default (-30% on 153 s audio, transcripts identical); DIRECT_CONV and KSTEP are slower there and stay opt-in. **Vulkan** (Radeon 780M, RADV, 2026-12-23): ENC_FLASH, FUSED_GLU, GQA_BROADCAST, VIEW_KV, GRAPH_CACHE, BATCH=8 and BATCH_BEAM are the default (2B Q8_0, 208 German clips identical). DIRECT_CONV is opt-in: it saves another 4–5% but changed 3 of the 208. With it, 183 s audio took −32% and beam-5 −65%. Other Vulkan GPUs are unmeasured. `CRISPASR_COHERE_V2_CPU_BLAS` sends the encoder's F16/F32-weight matmuls to ggml's BLAS backend: the default on Apple CPUs (Accelerate; M1 Nano 25 s F16 -66%, Q8_0 -7% more), opt-in elsewhere (x86 OpenBLAS: F16 +17%, Q8_0 -9% single-thread). On x86 with OpenBLAS (Skylake VPS, Nano 25 s, single thread) it is a loss for F16 (encoder +17%) and -9% for Q8_0; 4-thread runs were too noisy to judge, so it stays opt-in on x86. `CRISPASR_COHERE_V2_MATMUL_F32=1` (opt-in, all backends) tags the
  weight matmuls GGML_PREC_F32 (Cohere's precision notes: the 2B SwiGLU product into the FFN down
  projection peaks ~44k). It has no effect on CPU. On M1 Metal, the 2B F16 A/B produced identical
  transcripts, matched two fewer boundary timestamps exactly (920/942 vs 922/942), and increased
  median transcription latency by 5.9%. The option stays off by default.
  `cohere-transcribe-2-q4_k-down-q5_k.gguf` is a 2B Q4_K variant that stores the FFN down
  projections at Q5_K (about 5% larger). GRAPH_CACHE and the `--fuse` layout gain nothing on Metal.
  The C-ABI session leaves long audio to the backend's own chunking (`session_autochunk.h`), so
  bindings get the upstream chunk boundaries and the batched decode too.
  `CRISPASR_COHERE_V2_BATCH_BEAM` (Metal default) decodes all `-bs N` beams in one graph per
  step (beam KV in batch slots, reordered in-graph by a `get_rows` gather of `[0, n_past)`, one
  shared cross K/V; `core_beam_decode::run_hf_batched`): 3.4x faster beam decode, identical for
  F16/Q8_0. `CRISPASR_COHERE_V2_KSTEP=4` (Metal default; K greedy steps per persistent graph
  with an in-graph argmax; the host re-checks every token, so the output equals the per-step
  loop; 25 s −6..8%). `CRISPASR_COHERE_V2_KSTEP_PIPE` (Metal default) pipelines those blocks: the
  next block is queued on the GPU before the host reads the current one, starting from the argmax
  of the current block's last logits (kept on the device), so the host's Metal encoding overlaps
  the GPU; a block whose chain the host does not confirm is dropped. Nano on an M1: decode
  −15..21%, output byte-identical (15/15 JSON). `CRISPASR_COHERE_V2_VIEW_KV` (Metal default) drops
  the per-step copies in decoder attention: the strided K/V cache views feed the mat-muls directly
  (V transposed in one copy instead of two) and the single-query permutes become reshapes. Of
  ~28 copies per step these were the slow ones (strided F16, ~70 us each serialized); decode
  −3..11% on an M1 under load, 28/28 parity JSON byte-identical. Opt-in, kept for measurement
  (no gain on an M1): `CRISPASR_COHERE_V2_FUSED_QKV=1` / `CRISPASR_COHERE_V2_FUSED_GATE_UP=1`
  stack the decoder's Q/K/V and FFN gate/up weights at load time (550 → 495 Metal dispatches per
  4-step block; decode +3%/0% at low load, noise-level under load: the separate mat-vecs already
  overlap). FUSED_QKV is byte-identical (28/28 JSON); FUSED_GATE_UP changes token p / word times
  through the SwiGLU kernel (28/28 same text, 3/28 identical JSON).
  `CRISPASR_METAL_Q8_0_NSG={1,2,4,8}` (ggml-metal, all models) sets the simdgroups of the Q8_0
  mat-vec kernel (default 4): every value tried was slower in an isolated mat-vec benchmark (2:
  −10%, 8: −30% throughput) and it changes the summation order (same text, 2–4/28 identical JSON).
  The rows per simdgroup (`N_R0_Q8_0`) are a compile-time kernel parameter: 1, 4 and 8 were also
  slower; not a runtime knob. `CRISPASR_COHERE_V2_KSTEP_BATCH=8` (Metal default) does the same for the
  batched long-audio decode, byte-identical, decode ~−12%. Opt-in: `CRISPASR_COHERE_V2_STEP_CACHE=1` (persistent single-token graph
  per 16-key KV bucket, `core_step_cache`),
  `CRISPASR_COHERE_V2_FUSED_GLU=1` (one `ggml_siglu_swapped`; needs the ggml Metal SIGLU kernel),
  `CRISPASR_COHERE_V2_ENC_FLASH=1` (no gain on Metal).
  `CRISPASR_SCHED_PROFILE=sections` gives per-block GPU time (the per-node profile mostly
  measures forced syncs on Metal); `=shapes` lists every operation by its input shapes.
- **Parity:** `tools/cohere_v2_parity.py` (checkpoint parity set + extra clips),
  `crispasr-diff cohere_v2` against `tools/reference_backends/cohere_v2.py` (an
  independent torch reference). The contract is `tools/cohere_v2_parity_manifest.json`:
  per GGUF sha256, pinned parity set and backend, the gates and every transcript's hash
  (`--manifest ... --gguf-dir DIR` checks, `--record --reason` re-records).

### Canary

`canary` is one metadata-driven encoder-decoder backend, not a backend per
checkpoint. It continues to load the legacy CrispASR
[`canary-1b-v2`](https://huggingface.co/nvidia/canary-1b-v2) layout and now also
loads the published
[`handy-computer/canary-180m-flash-gguf`](https://huggingface.co/handy-computer/canary-180m-flash-gguf)
transcribe.cpp GGUF schema directly. Canary 180M Flash does not need a
CrispASR conversion or republished copy. The NVIDIA base model and its weights
are CC-BY-4.0; handy-computer is the canonical GGUF source.

For a transcribe.cpp-schema file, the runtime reads dimensions, frontend
parameters, languages, translation pairs, special-token IDs, and prompt format
from GGUF metadata instead of applying Canary 1B defaults. Canary 180M Flash
contains:

- a 17-layer FastConformer encoder (`d_model=512`, 8 heads, FFN 2048,
  8× subsampling);
- a trained 512→1024 encoder-to-decoder projection;
- a 4-layer pre-LN Transformer decoder (`d_model=1024`, 8 heads, FFN 4096);
- a flattened 5,248-token aggregate SentencePiece vocabulary;
- the metadata-defined `canary2` prompt, including explicit source/target
  language and PNC/no-PNC task tokens; and
- a 16 kHz, 128-mel frontend. Because the published GGUFs omit filterbank and
  window tensors, CrispASR generates them from the frontend metadata at load
  time.

The model supports ASR with optional punctuation/capitalization in English,
German, Spanish, and French. Translation is limited to the metadata-advertised
English-pivot pairs EN↔DE/ES/FR. The runtime rejects unadvertised languages and
pairs; there is no model-native language detection or streaming.

The `canary2` prompt selects no timestamps. NVIDIA's upstream experimental
word/segment timestamp feature depends on a separate auxiliary CTC aligner that
is not present in the handy-computer GGUFs. CrispASR may expose
cross-attention-DTW timing derived by its runtime and can optionally run an
external aligner with `-am`; neither should be described as native upstream
timestamp support for Canary 180M Flash.

The checkpoint remains an offline model. CrispASR sends inputs through 40
seconds directly and handles longer files with independent 20-second windows,
6-second overlap, and centered time-core stitching. Every window receives the
complete `canary2` prompt. This avoids both Q4 early-EOS gaps and token-LCS
collapse of legitimate repeated speech; a four-repeat 44-second JFK fixture
retains all 88 words with monotonic runtime-DTW estimates. That focused
regression validates the stitching contract, not native streaming or
corpus-level long-form accuracy.

The 180M checkpoint is especially attractive for mobile packaging because of
its model size. The Android arm64 APK path uses the same metadata-driven
runtime, and the APK has been exercised on a real Android device.

### granite / granite-4.1 / granite-4.1-plus / granite-4.1-nar

**granite** (`granite-speech-{3.2-8b, 3.3-2b, 3.3-8b}`, `granite-4.0-1b-speech`):
Conformer encoder + BLIP-2 Q-Former + Granite LLM (μP scaling).

**Granite Speech 5.0 2B** uses the same `granite` runtime with explicit YaRN
metadata: factor 4, original context 4096, NEOX pairing and the original
attention-magnitude correction. Conversion validates these fields instead of
silently dropping an unknown scaling scheme. Prefill, bucketed decode and
dynamic decode share the same rotary parameters; older models without YaRN
metadata retain their original parameters. The native context limit remains
4096. Component agreement through position 16383 does not qualify full 16k
inference.

F16 and the selected mixed Q4_K recipe pass the independent original F32
stage, magnitude, prompt-token, decoded-token, C ABI and CLI checks on CPU and
actual Tesla T4 CUDA. The Q4_K file is4.07 GB: encoder/projector, token embeddings,
output head, attention value and FFN down projections retain their source
precision; query/key/output and FFN gate/up matrices use Q4_K. Earlier Q4
recipes and Q6_K failed fixed magnitude gates. Q8_0 with F16 token embeddings
passes CPU but fails the CUDA pipeline-logit magnitude gate; retaining its
output head at F16 does not fix that failure.

The default Granite5 quantizer command reproduces the selected recipe:

```sh
crispasr-quantize granite-speech-5.0-2b-f16.gguf granite-speech-5.0-2b-q4_k.gguf q4_k
```

`CRISPASR_GRANITE_Q4_LEGACY=1` restores the previous Q4 recipe for diagnosis.
Explicit `--tensor-type` rules still override the precision policy. Older
Granite models without YaRN retain their existing quantizer behavior.
The original F16 qualification remains available. Use
`--ask "transcribe the speech with proper punctuation and capitalization."`
for the publisher's punctuated/capitalized task; the legacy default request
uses its raw transcription task. Both CLI and C ABI format the same prompt.
The dedicated Granite5 regression adapter repeats all frontend and decoder
checks, repeated renamed-model Session calls and the actual CLI; the generic
Granite frontend diff alone does not cover these requirements.

**granite-4.1** (`granite-speech-4.1-2b`): Same architecture as 4.0
(16-layer Conformer + Q-Former + Granite LLM); "2B" = full system.
Encoder runs as a single ggml graph by default with per-layer Shaw RPE
in attention (PLAN #16) — bit-near-identical to the per-op CPU loop,
~2.1× faster end-to-end on M1+Q4_K. `CRISPASR_GRANITE_DISABLE_ENCODER_GRAPH=1`
falls back to the CPU loop.

**granite-4.1-plus** (`granite-speech-4.1-2b-plus`): 4.1 + 2-layer
encoder hidden-state concatenation (1024+1024=2048 projector input);
emits punctuated / capitalised transcripts by default. `cat_hidden_layers`
post-norm tensors are captured inline in the graph and `ggml_concat`-ed
with the final encoder output, so PLUS rides the GPU path too (~2.5×
end-to-end on M1+Q4_K).

**granite-4.1-nar** (`granite-speech-4.1-2b-nar`): 4.1 with
non-autoregressive decoder — single LLM forward over [audio, text+slots]
+ slot argmax decode (`is_causal=False` everywhere); 4-layer encoder
hidden-state concatenation + posterior-pooled BPE auxiliary CTC head;
bit-exact end-to-end on JFK via `crispasr-diff granite-nle`. Wired into
the main CLI as `--backend granite-4.1-nar` (alias `granite-nar`).
Encoder also runs as a single ggml graph (sibling builder with self-cond
residual + snapshot concat + final CTC logits), ~3× faster end-to-end on
M1+Q4_K.

### kokoro

StyleTTS2 / iSTFTNet (BERT + ProsodyPredictor + iSTFTNet decoder, 82M
params); per-voice GGUF; in-process libespeak-ng phonemizer with LRU
cache; auto-routing for `-l de` swaps in the German-trained backbone +
cascading voice fallback.

Models: [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M)
+ [`dida-80b/kokoro-german-hui-multispeaker-base`](https://huggingface.co/dida-80b/kokoro-german-hui-multispeaker-base)
(German backbone) + [`kikiri-tts/kikiri-german-{victoria,martin}`](https://huggingface.co/kikiri-tts)
(German voicepacks).

### orpheus

Llama-3.2-3B-Instruct talker (28L, 3072 d) + SNAC RVQ codec (3
codebooks × 4096 @ 24 kHz); 8 baked English speakers
(`tara`/`leah`/`leo`/...). Pick the speaker with `--voice <name>` and
pass `--temperature 0.6` (engine_class.py default — greedy loops).

Drop-in DE checkpoint variants:
- `--backend kartoffel-orpheus-de-natural` — [`cstr/kartoffel-orpheus-3b-german-natural-GGUF`](https://huggingface.co/cstr/kartoffel-orpheus-3b-german-natural-GGUF), 19 speakers, ASR-roundtrip word-exact via parakeet-v3 -l de
- `--backend kartoffel-orpheus-de-synthetic` — [`cstr/kartoffel-orpheus-3b-german-synthetic-GGUF`](https://huggingface.co/cstr/kartoffel-orpheus-3b-german-synthetic-GGUF), 4 speakers + 12 emotions + 5 outbursts via `{Speaker} - {Emotion}: {text}` syntax
- `--backend lex-au-orpheus-de` — `lex-au/Orpheus-3b-German-FT-Q8_0.gguf`

### chatterbox / chatterbox-turbo / chatterbox-nano / chatterbox-finnish-nano / kartoffelbox-turbo / lahgtna-chatterbox

Two-GGUF runtime: T3 AR text→speech-tokens + S3Gen flow-matching
speech-tokens→24 kHz waveform.

**T3 (Text-to-Tokens)**: Llama-30L for base/lahgtna, GPT-2-24L for
turbo/kartoffelbox-turbo, and GPT-2-small for Nano and its Finnish fine-tune.

**S3Gen (Tokens-to-Speech)**: UpsampleConformerEncoder + UNet1D CFM +
HiFTGenerator vocoder. Turbo uses 2-step meanflow CFM (vs 10-step cosine
for base). Default voice baked into T3 (`conds.*`); voice cloning
goes through `models/bake-chatterbox-voice-from-wav.py`, which runs
upstream `prepare_conditionals(wav)` (VoiceEncoder LSTM →
256-d speaker emb, CAMPPlus TDNN → 192-d x-vector, S3Tokenizer →
prompt tokens, 24 kHz mel extractor → prompt mel) and writes a small
voice GGUF (~150-200 KB) using the same tensor names the runtime
already accepts for the built-in voice. `--voice <voice.gguf>` then
loads it via `chatterbox_load_voice_gguf` into a separate
`voice_ctx_w` / `voice_buf_w` and rebinds `ctx->conds.*` pointers,
leaving the original baked-in default-voice tensors allocated but
unreferenced. In-process WAV → cond extraction is fully ported across four
modules — VE (`src/chatterbox_ve.cpp`), S3Tokenizer V2
(`src/chatterbox_s3tok.cpp`), CAMPPlus + Kaldi fbank
(`src/chatterbox_campplus.cpp` + `src/core/kaldi_fbank.{h,cpp}`),
and 24 kHz Matcha mel (in `chatterbox_campplus.cpp`) — all verified
bit- or fp32-rounding-tight against PyTorch via `crispasr-diff
chatterbox`. A polyphase Kaiser-windowed sinc resampler
(`src/core/audio_resample.{h,cpp}`) handles the 16 ↔ 24 kHz
conversion. Both 16 and 24 kHz `.wav` references trigger atomic cloning:
all five conditionals are derived from one source, with the missing sample
rate generated by the shared resampler. This avoids the former 16 kHz
T3-only path, which silently rendered with S3Gen's default voice and therefore
did not actually clone the reference speaker.
Two known issues affect end-to-end output: F16 T3 + GPU produces
broken audio (pre-existing bug; use Q4_K + `--no-gpu` until fixed),
and T3 sampling can drift on long prompts. The python baker workflow
remains the recommended path for production-quality cloning.
S3Gen GGUF is auto-discovered next to T3 or passed via `--codec-model`.
See [`docs/tts.md`](tts.md#voice-cloning) for the workflow.

For multilingual base Chatterbox, `-l <code>` sets
`chatterbox_set_language()` in the CLI adapter. The runtime validates the
`[code]` token against the embedded tokenizer and prepends it to the text
token sequence before the `[STOP]`-wrapped T3 prompt is built. The
versioned `chatterbox-v3-*` artifacts use the paired
`grapheme_mtl_merged_expanded_v1.json` tokenizer (`2454` T3 text vocab
entries, `2454` tokenizer tokens, `265` merges); older mismatched GGUFs
are rejected at load time. They pin ResembleAI revision
`5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18` and the production V3 pair
(`t3_mtl23ls_v3` + original S3Gen). A Q4_K smoke check confirmed `-l fr` inserts
`[fr]` (id 634) and changes the generated speech tokens and waveform.

Variants:
- [`cstr/chatterbox-GGUF`](https://huggingface.co/cstr/chatterbox-GGUF) — base multilingual v3
- [`cstr/chatterbox-turbo-GGUF`](https://huggingface.co/cstr/chatterbox-turbo-GGUF) — 350M distilled, meanflow
- [`cstr/chatterbox-nano-GGUF`](https://huggingface.co/cstr/chatterbox-nano-GGUF) — GPT-2-small T3, reusing Turbo S3Gen
- [`JJarvinen/chatterbox-finnish-nano-GGUF`](https://huggingface.co/JJarvinen/chatterbox-finnish-nano-GGUF) — Finnish-only Nano v0.1.3 fine-tune, reusing Turbo S3Gen
- [`cstr/kartoffelbox-turbo-GGUF`](https://huggingface.co/cstr/kartoffelbox-turbo-GGUF) — German fine-tune of turbo
- [`cstr/lahgtna-chatterbox-v1-GGUF`](https://huggingface.co/cstr/lahgtna-chatterbox-v1-GGUF) — Arabic fine-tune of base

Conformer rel-pos parity gap closed in §80 — encoder_out now bit-exact
to Python reference.

### zonos-tts

Zyphra Zonos-v0.1-transformer: 26-layer GQA transformer (d=2048,
n_heads=16, n_kv=4, head_dim=128) conditioned on speaker embedding +
phoneme tokens → 9-codebook DAC codes @ 86 Hz → 44.1 kHz PCM via the
DAC decoder GGUF.

**Conditioning prefix**: speaker embedding (512-d float32 from a reference
WAV, encoded externally or via `--voice <ref.wav>`) is projected through
an MLP and prepended as prefix tokens before the phonemised text. CFG
(classifier-free guidance) runs a conditioned path and an unconditioned
path in parallel, blending with `cfg_scale=2.0`: `uncond + 2*(cond − uncond)`.

**Backbone**: standard pre-norm transformer with RMSNorm,
GatedMLP (`fc2(y * silu(gate))`, first chunk = y, second = gate),
and consecutive-pair RoPE (`GGML_ROPE_TYPE_NORMAL`) matching
x_transformers' `apply_rotary_emb` (reshape to (…, d/2, 2), rotate
paired elements). GQA with 4 KV heads shared across 16 query heads.

**AR decode**: 9-codebook delay pattern (codebook k shifted by k+1
positions). Each step samples one token per codebook via min-p=0.1 +
temperature=1.0 + repetition penalty (factor=3.0, window=2). EOS is
only predicted on codebook 0; other codebooks have EOS masked to −∞.

**Quantisation**: selective quantization is required. Uniform Q4_K
inflates the EOS logit at AR step 0 by ~0.9 units (−1.125 → +0.21),
making P(EOS) > 60 % and causing synthesis to fail on every seed.
The `crispasr-quantize` tool keeps `heads.*`, `embeddings.*`, and
`prefix_conditioner.*` at F16 while quantizing the 210 backbone
projections — reducing the model to 931 MB (vs 872 MB for full-Q4_K).
A 3-retry guard in the runtime handles residual step-0 failures
(~25 % of seeds, 100 % resolved within 2 retries). Default via
`-m auto` is **Q8_0** (1.6 GB); Q4_K (931 MB) is safe with the
above caveats; F16 (3.0 GB) is the reference.

**DAC codec**: the companion `dac-44khz-f16.gguf` (104 MB) is a purely
convolutional architecture — all weight tensors have kernel-size ≤ 16 as
ne[0], making block quantization impossible. F16 is the only usable quant.

**Voice cloning**: pass `--voice <ref.wav>` at the CLI or set
`CRISPASR_ZONOS_SPEAKER_EMB_PATH=/path/to/jfk_speaker_emb.bin` (raw float32,
512 floats). The runtime calls `zonos_tts_set_voice(ctx, path)` which
decodes the WAV via `src/core/audio_resample` and runs the VoiceEncoder
MLP to produce the speaker embedding.

GGUFs: [`cstr/zonos-v0.1-transformer-GGUF`](https://huggingface.co/cstr/zonos-v0.1-transformer-GGUF)
(AR transformer) + [`cstr/dac-44khz-GGUF`](https://huggingface.co/cstr/dac-44khz-GGUF)
(DAC decoder, auto-discovered as a sibling or via `--codec-model`).

### omniasr (CTC + LLM + Unlimited)

wav2vec2-style CNN frontend (7 layers, stride 5+2×6=320) + 24–48L
transformer encoder + either CTC head or 12L LLaMA decoder (SwiGLU,
RoPE, d=4096, 8 heads).

**CTC variant** (`omniasr`, `omniasr-300m`): greedy argmax with CTC blank
collapse (blank = token 0 for both v1/fairseq2 and v2/HF formats). Only
v2 (HF transformers) GGUFs work — the v1 fairseq2 `.pt` format produces
empty output because fairseq2's model loader applies weight transforms
we cannot replicate. Both models degrade on long input, as the original does,
so the runtime reads it in overlapping windows of at most 7 s and decodes the
joined logits once. The vocabulary holds the letters of many scripts and the model does not
know the language, so the decoder settles for one script per text, plus Latin
(`src/core/ctc_script.h`); `-l` helps where the audio leaves it open.

**LLM variant** (`omniasr-llm-300m-v2`): Encoder projection (1024→4096)
+ language conditioning (1693 languages, `src/core/omniasr_langs.h`) +
autoregressive decode. `-l` takes `de`, `deu` or `deu_Latn`; without a
language the model gets none and goes by the audio. Best quality for the
1600+ language family.

**Unlimited variant** (`omniasr-llm-unlimited-300m-v2`): Same architecture
but trained with a streaming segment-token protocol. Audio is split into
15-second segments; each segment is decoded independently with a segment
marker token that signals whether more audio follows. Three special tokens
above vocab_size in tok_emb: `streaming_lang` (lid marker),
`last_segment`, `regular_segment`. Auto-detected at load time from
tok_emb shape (vocab_size + 3). Supports arbitrarily long audio input.

### vibevoice

σ-VAE ConvNeXt encoders + Qwen2.5-7B decoder. Dual-mode: ASR (with
timestamps, diarization, hotwords) and TTS (DPM-Solver++ flow matching).

The `vibevoice-streaming` checkpoint uses the same encoder family with a
Qwen2.5-1.5B decoder and a different protocol. The prompt is prefixed once,
then each 2.93-second audio chunk is encoded with 0.53 seconds of right
lookahead. Speech features, generated text tokens, and a chunk-end token all
advance one persistent decoder KV cache. `vibevoice_stream_feed()` retains the
lookahead between calls and only pads the final partial chunk, so CLI and C ABI
streaming do not re-run a growing audio window.

**The ASR answer is JSON, and the adapter parses it.** The system prompt says
"transcribes audio input into text output in JSON format" and the user turn asks
for the keys `Start time, End time, Speaker ID, Content`, so the model replies
with an array of utterances:

```json
[{"Start":0.0,"End":10.99,"Speaker":0,"Content":"…"},
 {"Start":11.32,"End":15.65,"Speaker":1,"Content":"…"}]
```

`core_vibevoice::parse` (`src/core/vibevoice_transcript.h`) turns that into one
`crispasr_segment` per utterance — timings from Start/End offset into the chunk,
speaker as the structured `"(Speaker N) "` label — which is what makes the
diarization reachable in file output, `--stream`, `--stream-json` and the
bindings. Until v0.8.24 the whole blob was one segment's `text` (#300), so the
labels were literal JSON and `seg.speaker` was never set.

It is a deliberately tolerant scanner rather than a strict JSON reader: a decode
that hits the token cap ends mid-array, and a strict parse would discard every
complete utterance before the cut. Unparseable output falls back to the raw
string, and `CRISPASR_VIBEVOICE_RAW_TRANSCRIPT=1` restores the pre-v0.8.24
single-segment behaviour for callers that parse the blob themselves. Because the
model punctuates and sentence-cases its own Content, the adapter declares
`CAP_PUNCTUATION_NATIVE` so the CLI's FireRedPunc pass does not run over it.

**Drafting.** `core_vibevoice::AnswerDrafter` (`src/core/vibevoice_draft.h`)
guesses the parts of that JSON which follow from what is already written: keys
and punctuation, the leading digits of `End` from `Start`, and text that repeats
an earlier passage. The decoder runs the newest token and the guesses in one
pass and keeps guesses only while they equal its own greedy pick, so the answer
is unchanged. The cache entries of rejected guesses are overwritten next pass.

**Encoders on the CPU** use `src/core/cpu_convnext.h`: a depthwise convolution
that works on the `[C, T]` rows in place, and a vectorized `erf` GELU. GPU
backends keep the ggml ops.

### mimo-asr

6L input_local_transformer (1024d) + 36L Qwen2 LM (4096d, 32Q/8KV);
8-channel RVQ codes from separate MiMo-Audio-Tokenizer GGUF. Mandarin
(Wu/Cantonese/Hokkien/Sichuanese dialects) + English + code-switching.

**Tokenizer is a separate file.** `--auto-download` fetches both the LM
(`cstr/mimo-asr-GGUF`) and the tokenizer (`cstr/mimo-tokenizer-GGUF`)
into `~/.cache/crispasr/`; the runtime auto-discovers
`mimo-tokenizer-q4_k.gguf` next to the LM. Override with `--codec-model
PATH/mimo-tokenizer-q4_k.gguf` if you keep the tokenizer elsewhere.

MiMo uses its own language detection for `-l auto`, without an external
Whisper language detector. `-l en` and `-l zh` select the upstream English
and Chinese instructions and assistant tags. `--ask` replaces the instruction
while preserving an explicitly selected language bias. Native callers use
`mimo_asr_set_language()` and `mimo_asr_set_ask()` independently.

### ark-asr

> ⚠️ **Experimental / WIP.** Validated verbatim on English + German (Q8_0, on
> both GPU and CPU), but rough edges remain (see below). Single self-contained GGUF.

[`AutoArk-AI/ARK-ASR-3B`](https://huggingface.co/AutoArk-AI/ARK-ASR-3B) — 19-language
ASR = **Whisper-large-v3 encoder with partial interleaved RoPE** (rot_dim 32 of
head_dim 64, θ=10000, applied to Q+K only; `k_proj` has no bias; the encoder's own
final LayerNorm is dropped) + **MLP adapter** (LayerNorm → merge 4 consecutive
frames → Linear 5120→4096 → GELU → Linear 4096→2048) + stock **Qwen2.5-3B decoder**
(2048d, 36L, GQA 16Q/2KV, SwiGLU, RMSNorm, θ=1e6, tied embeddings). The
`<|audio|>` (151663) placeholder embeddings are overwritten by the first
N = `((mel_frames+1)//2)//4` adapter frames; mel is the stock WhisperFeatureExtractor
recipe (128-bin, n_fft 400, hop 160). Convert with
`models/convert-arkasr-to-gguf.py` (`--outtype f16|q8_0`); build Q4_K from the F16
with `crispasr-quantize` (the ark-asr rule keeps encoder/adapter/embeddings F16).

**Validated** against the original PyTorch model (`trust_remote_code`, bf16) via
`crispasr-diff arkasr` on jfk: log-mel cos 0.999993, first decoder logits (Q8_0)
cos 0.999646, audio-embeds mean cos 0.999445. Transcript verbatim (en + de).
GGUFs published at [`cstr/ark-asr-3b-GGUF`](https://huggingface.co/cstr/ark-asr-3b-GGUF)
(f16 / q8_0 / q4_k).

**Single-pass whole-audio** (matches the reference): the RoPE encoder has no
positional cap, so the whole clip is one encoder pass + one decode. Long audio
falls back to internal 30 s chunking only above `CRISPASR_ARKASR_MAX_SINGLE_PASS_S`
(default 300 s; 0 = never) to bound O(T²) encoder compute / decode length.
The transcript-opening `.` token the model emits (the reference shows it too) is
stripped in the output cleanup.

**Known limitations (WIP):**
- **Language steering is experimental.** ARK is promptless. Within the single-pass
  window language is stable (the earlier per-30 s-chunk *translate-to-English*
  drift was a chunking artifact, fixed by single-pass). Beyond the single-pass cap
  the internal-chunk fallback can re-introduce it — pass `--vad` or raise the cap.
  `-l <lang>` injects a best-effort "Transcribe the audio in <Language>."
  instruction, but the model was not instruction-trained, so it is not a hard
  guarantee. The default (no `-l`) is the validated promptless path.
- **GPU per-token decode is not faster on Apple unified memory.** GPU is the
  default and is verbatim-correct on Metal — prefill is ~5.6× faster, but the
  single-token decode steps are bandwidth/dispatch-bound and roughly neutral
  vs CPU (net ~1.7× overall on jfk). Force CPU with `CRISPASR_ARKASR_CPU=1`.
  Discrete GPUs (CUDA) are not yet validated.
- **GPU history:** an earlier port build emitted no tokens on GPU (suspected
  weight-less-first-op cross-backend sched copy, mimo-asr PLAN #115 class); the
  current flash-attn + KV path no longer reproduces it. Re-check with
  `GGML_SCHED_DEBUG=2` if a regression resurfaces.
- **No decode speedup from a step-graph cache.** Measured (gated
  `CRISPASR_ARKASR_TIMING=1`): per-step graph build+alloc is only 0.3–0.5% of each
  step (~0.45 ms vs ~120 ms compute) — decode is fully compute-bound on the 3B
  forward, so a step-graph cache would save noise. Real decode speedups must come
  from the matmuls (quant/threads/GPU), not graph reuse.
### higgs-stt

[`bosonai/higgs-audio-v3-stt`](https://huggingface.co/bosonai/higgs-audio-v3-stt):
Whisper-large-v3 audio encoder → depthwise-temporal-conv projector →
Qwen3-1.7B-Base decoder. A `<|AUDIO|>` placeholder in a ChatML prompt
(`Transcribe the speech. Output only the spoken words in lowercase with no
punctuation.`) is replaced by the projected audio embeddings; the LLM greedily
decodes the transcript, then a `<think>…</think>` strip + n-gram-loop collapse
(`ngram_loop_fix.py`) clean it up.

**Chunked encoder (the load-bearing detail).** The model does *not* encode the
clip as one padded 30 s Whisper window. It splits the waveform into
`chunk_size_seconds` (4 s = 64000-sample) chunks — at inference `vad_cut`
degenerates to a fixed `ceil(total / 64000)` split, last chunk = remainder —
and encodes **each chunk independently** (chunk-local `embed_positions[:T_enc]`,
within-chunk attention) through the Whisper tower + AvgPool + projector, then
**concatenates** the per-chunk audio embeds. Encoding one global window
corrupts the conditioning (every valid frame attends to ~1900 silence-pad
frames) and derails the decoder mid-sentence. Each chunk is encoded at its true
length — the per-chunk GlobalClipMax norm is dominated by speech, so this
matches the reference's zero-padded+masked chunk for the valid frames, and the
valid token count `(((L-1)/2+1 - 2)/2+1 - 1)/2+1` (conv2 s2 → avgpool s2 →
temporal-conv s2) falls out exactly. The backend declares `CAP_INTERNAL_CHUNKING`
so the whole clip decodes in a single AR pass (no CLI window-splitting); the
tied `token_embd`/`output` lm_head stays F16 in every quant. Validated verbatim
against `transcribe.py` (bf16) on jfk and a 45 s / 12-chunk clip.

### moss-audio

32-layer Whisper-style audio encoder (1280d, 20 heads, 128-mel,
sliding-window attention w=100) with **DeepStack** 3-tap cross-layer
injection + 36-layer Qwen3 LM (2560d, 32Q/8KV, SwiGLU, RoPE θ=1M).
Apache-2.0. First audio-understanding backend — supports transcription,
audio QA, scene description, and time-aware ASR via prompt.

**DeepStack architecture:** the encoder captures intermediate outputs at
layers 8, 16, and 24. Each tap is projected through an independent
GatedMLP (1280→8192→2560) into the LM embedding space. These projections
are injected as residual adds at LM blocks 0, 1, and 2, preserving
multi-resolution audio features (low-level prosody/transients alongside
high-level semantics) through the LM's early layers.

### hojo-asr

Multilingual conversational ASR (HojoAI/Hojo-ASR-Multi-V1, Apache-2.0,
~5.2B params) in the classic **Encoder → Adapter → LLM** layout. Every
weight — encoder, adapter and decoder — lives in the single
`merged_full_model.safetensors` (11.96 GB); the bare
`Qwen3-Omni-30B-A3B-Instruct/config.json` that ships beside it supplies
audio hyper-parameters only and **no 30B checkpoint is ever fetched**.

**Front end.** `WhisperFeatureExtractor(feature_size=128, n_fft=400,
hop=160)` called with `padding=False`, so the 128-bin log-mel is the
audio's natural length at 100 fps. The `chunk_length=40` in the reference
only moves the unused `padding="max_length"` cap — nothing is ever padded
to 30 s or 40 s, unlike most Whisper-derived front ends.

**Encoder.** The *stock* Qwen3-Omni "AuT" audio tower — the same one
[`moss-transcribe`](#moss-transcribe) runs — with `n_window=1500` and
`n_window_infer=3000` patched in at construction: 3×Conv2d(3×3, stride 2,
pad 1, 480 ch, GELU) → `conv_out` Linear(480·16=7680 → 1280, no bias) →
per-chunk sinusoidal positions → 32 pre-LN layers (1280d, 20 heads, FFN
5120, GELU) → `ln_post` → `proj1` → GELU → `proj2` (→2048). Mel is cut
into 3000-frame (30 s) chunks with **block-diagonal attention** over them,
so every chunk is mathematically independent; positions restart at 0 in
each. 8× time downsample → 12.5 encoder frames per second.

The conv stem is where the model card's "multi-frame acoustic fusion"
actually lives: `conv_out` flattens (channel, freq) with **freq fastest**,
fusing 8 mel frames × 128 mel bins into one 1280-d frame. That is the
only frame-stacking in the model, and getting its order wrong yields
fluent, confident, wrong transcripts.

**Adapter.** A **WeNet `ConformerEncoder`** — `(2048 → 2560,
linear_units=640, num_blocks=2, input_layer="linear")` with every other
argument at WeNet's defaults: 4 heads, `rel_pos`, macaron (ff_scale 0.5),
SiLU, cnn kernel 15, non-causal, BatchNorm, pre-LN, eps 1e-5. It is **1:1
in time** — `linear_units: 640` is the conformer FFN's inner width, not a
2:1 stack, and its input dim 2048 is simply the encoder's `output_dim`.

Two details are invisible in the tensor shapes and wrong by default:
`LinearNoSubsampling` feeds `RelPositionalEncoding`, whose forward applies
**`x = x * sqrt(2560)`** (a 50.6× scale on the residual stream) and returns
the position table *separately* — it is never added to `x`; and WeNet
**deletes `rel_shift`**, so the positional term is
`(q + pos_bias_v)·(W_pos·pe[0:T])ᵀ` with no shift, i.e. an absolute-position
bias rather than Transformer-XL relative. The per-block conv module's
`norm` is an eval-mode `BatchNorm1d`, folded to a per-channel (scale, shift)
by the converter. A final `ln_speech` LayerNorm(2560) follows the
bottleneck.

**Decoder.** Qwen3-4B-Instruct-2507 (36L, 2560d, 32Q/8KV, head_dim 128,
SwiGLU 9728, QK-norm, RoPE θ=5e6, RMS eps 1e-6), embeddings resized to
151670 (Qwen3's 151669 + an added `[PAD]`), tied `lm_head`.

**Conditioning.** `inputs_embeds = [embed(<|im_start|>)] ++ speech` —
there is **no text prompt, no chat template and no audio placeholder
token**. That is the entire conditioning, so `--ask` and `-l` have nowhere
to go and are explicitly reported as ignored. Decode follows the
checkpoint's `config.yaml` `generate:` block: beam 4, `do_sample=False`,
`repetition_penalty=2.0`, `length_penalty=1.0`, and
`max_new_tokens = max(10, min(200, T_enc·2 + 10))`. The repetition penalty
is applied per beam over that beam's own generated suffix, matching
transformers' `RepetitionPenaltyLogitsProcessor` — generating from
`inputs_embeds` means the speech frames and the BOS are not tokens and are
never penalised.

**Beam search (#438).** Beam 4 is the default, as upstream: greedy drops whole
phrases on these checkpoints (the #438 clip, and upstream's own greedy output
on jfk with Hojo-ASR-V1), so `-bs 1` is opt-in. `hojo_asr_beam_hf` reproduces
transformers 4.57 `_beam_search` as `HOJO_ASR.infer` calls it: `log_softmax`,
*then* the repetition penalty on those log-probs (logits processors run after
`log_softmax` in beam search), top-2B over beams x vocab, only the top-B
candidates may finish (score `sum / len^length_penalty`), the best B unfinished
keep running, the sticky early-stop heuristic, best finished wins. The decoder
prompt length is 0 (inputs_embeds), so `min_length: 1` bans nothing. Each beam
owns a KV slot: B forwards per step, a parent's slot passes to its first child
and extra children copy it. The penalty hits each *distinct* token once
(gather/scatter), not once per occurrence. Measured (Kaggle CPU, F16): beam
output identical to the package's beam-4 text on jfk / a 28 s English clip /
the demo German + French clips for both checkpoints; greedy identical on 7 of
8 (one near-tie word at F16); beam costs ~2-2.4x greedy wall time.

The default token cap scales with the audio (`max(200, 8 tokens/s * seconds +
10)`, `CRISPASR_HOJO_TOKENS_PER_SEC`, 0 = upstream's flat 200) and ending on
the cap prints a warning. Upstream additionally truncates input at 40 s (its
Whisper feature extractor runs with `chunk_length=40`); CrispASR does not.

**Hojo-ASR-V1** (`-m hojo-asr-v1`, [`cstr/Hojo-ASR-V1-GGUF`](https://huggingface.co/cstr/Hojo-ASR-V1-GGUF)),
the English-capable sibling, uses the same runtime. Its audio tower is more
sensitive to F16 than Multi-V1's: at F16 one encoder channel reaches only cos
0.997 against the fp32 reference (transcripts still identical), at F32 every
stage is cos 1.000000.

**Runtime notes.** Attention runs per chunk rather than over one flat
sequence with a block-diagonal mask (identical result; avoids a 112 MB mask
for ten minutes of audio), and the conv stem is tiled along time with an
8-frame halo (exact, since output frame `o` reads inputs `[8o-7, 8o+7]`;
`CRISPASR_HOJO_ASR_CONV_TILE=0` restores the untiled path for A/B).
Languages: de, fr, it, pt, es tagged; the card also claims ja, ar, ko, ru.

### raon-speech

Speech-to-text subset of KRAFTON/Raon-Speech-9B (CC-BY-NC-4.0, #455). The
full model is a speech-in/speech-out duplex model. Only the transcription path
is converted: the talker, code predictor, Mimi codec, output adaptor and
speaker encoder serve speech output only. It runs on the **qwen3-asr runtime**
as GGUF variant `qwen3asr.variant = raon-speech`.

**Front end** (mirrors `RaonPipeline.stt`, `modeling_raon.py`). The processor
resamples input to **24 kHz** and cuts it into **8 s chunks** (192000 samples),
right-padded to the longest chunk. Each chunk is then resampled 24k → 16k.
Both resamples use torchaudio's `sinc_interp_hann`, which
`src/core/torchaudio_resample.h` ports exactly (1 ULP vs torchaudio). The
16 kHz chunk is masked to its valid length (at least `n_fft`) and turned into
a Whisper log-mel whose max-clip is taken **per chunk**. The STFT
reflect-pads, like `torch.stft`; zero-padding here is what put a 0.32
log-mel error on the first frame of every chunk that starts mid-speech.

**Encoder.** The Qwen3-Omni audio tower (24 layers, d = 1024, `proj2` →
2048), run on each chunk separately via `crisp_audio`. Positions restart per
100-mel-frame conv chunk. The 13 Hz output is **truncated**, not resampled,
to `ceil(padded_24k / 1920)` frames (12.5 Hz). The frames covering at least
one valid 24 kHz sample are kept, and that count equals the number of
`<|audio_input_placeholder|>` (id 151676) tokens in the prompt.

**Adaptor.** `Linear(2048 → 4096) → GELU(erf) → Linear(4096 → 4096) →
RMSNorm(eps 1e-6)`, applied frame-wise (`adaptor.*` tensors).

**LLM.** Qwen3, 36 layers, hidden 4096, GQA 32/8, RoPE θ = 5e6, untied
`lm_head`, vocab 153723. The prompt has no system turn:
`<|im_start|>user\n<|audio_start|>…<|audio_end|>Transcribe the audio into
text<|im_end|>\n<|im_start|>assistant\n`. `--ask` replaces the instruction.
As in `generate()`, `<|audio_output_pad|>` is masked every step and
`<|im_end|>` on the first step. The model has no language control; `-l` and
`--translate` are ignored with a warning.

### rumble-2-flash

Reson8/Rumble-2-Flash (Apache-2.0, #602) is a 0.5B **Qwen3-ASR fine-tune** in
the native transformers layout (`Qwen3ASRForConditionalGeneration`). It runs
on the qwen3-asr runtime: the audio tower (18 layers, d = 896) and projector
are Qwen3-ASR-0.6B's. Transformers and vLLM always split encoder attention
into 8 s `n_window_infer` windows (104 frames). The model was trained that
way, so its GGUF sets `qwen3asr.audio.attn_window_mode = 1` (crisp_audio's
block-diagonal mask). Without it, every clip longer than 8 s drifts from
encoder block 0 on (jfk: `ln_post` cos_min 0.10). The Qwen release GGUFs
keep full attention. The
LLM is Qwen3 with **14** layers (d = 1024, GQA 16/8, tied `lm_head`).

Two things differ from the Qwen release, and neither shows up in the tensor
shapes:

- **Re-indexed vocabulary.** It has 99 630 tokens, so `<|im_end|>` = 99564,
  `<|audio_pad|>` = 99595 and so on. The converter takes `eos`/`pad` from the
  tokenizer instead of Qwen's fixed 151645/151643. The runtime already finds
  the chat markers by string.
- **Control tokens in the system turn.** `chat_template.jinja` always opens
  the system text with `<digits>|<nodigits>`, `<filler>|<nofiller>` and
  `<verbatim>|<noverbatim>`. The defaults are `<digits><nofiller><verbatim>`.
  The converter stores them as `qwen3asr.variant = rumble` and
  `qwen3asr.system_prefix`. The CLI, the C ABI and `crispasr-diff` prepend
  them through `core_qwen3_prompt::with_system_prefix`.
  `CRISPASR_QWEN3_SYSTEM_PREFIX` overrides them, for example
  `<nodigits><filler><noverbatim>`.

`-l` forces the language the way the template's `language` kwarg does: an
assistant prefill `language <Name><asr_text>`. The model card's
`apply_transcription_request(language=...)` instead appends the name to the
system text. The auxiliary CTC head (`ctc/ctc_head.safetensors`, 896 → 99 631
on `ln_post`) is not converted. Reference dumps:
`tools/dump_reference.py --backend rumble2`. Validation:
`tools/ci-heavy/rumble2_validate.py`.

### moss-transcribe

Dedicated ASR sibling of moss-audio (same author). Uses the **stock
Qwen3-Omni-MoE audio encoder**: 128-mel → 3×Conv2d(stride 2, 480ch) →
`conv_out`(7680→1280, no bias) → sinusoidal positions → 32 pre-LN
Whisper-style layers (1280d, 20 heads, FFN 5120) with **block-diagonal
windowed attention** (windows of `n_window_infer/(2·n_window)`=8 conv
chunks) → `ln_post` → `proj1`(1280→1280)+GELU → `proj2`(1280→2048). A
**GatedMLP adapter** (2048→8192→2048, SiLU gate) maps encoder frames into
the LM embedding space, where they are `masked_scatter`-spliced into the
prompt at audio-placeholder positions. The decoder is a **Qwen3-1.7B** LM
(28L, 2048d, 16Q/8KV, head_dim 128, QK-norm, SwiGLU 6144, RoPE θ=1M, tied
embeddings). No DeepStack. Apache-2.0, ~2.4B params. The prompt follows
`chat_template_default.py` (ChatML):
`<|im_start|>user\n<|audio_start|>`·audio·`<|audio_end|><|im_end|>\n<|im_start|>assistant\n`
→ transcript → `<|im_end|>`. The `user`/`assistant` framing is required —
without it the model emits garbage instead of transcribing. ASR-only;
output is lowercase, lightly punctuated.

**Audio front-end:** 128-bin log-mel → 3×Conv2d (stride 2 each, 8×
downsample total) → stem_proj Linear(7680, 1280) → sinusoidal position
embeddings → 32 encoder blocks. Slaney mel filterbank normalization.
Encoder output padded to 3000 frames (Whisper 30s convention).

**Prompt format:** Qwen3 chat template with time-marker tokens inserted
at fixed intervals between audio frame embeddings. Supports custom prompts
via `--prompt` / `set_ask()` for audio understanding tasks beyond ASR.

### dots-scribe

dots.scribe-mini (dots-studio/dots.scribe-mini, Apache-2.0): speaker-attributed,
timestamped transcription of Mandarin and English meetings, overlapping speech
included, in one pass. The network is Qwen3-ASR-1.7B (audio 24L d=1024, Qwen3
LLM 28L d=2048, own `lm_head`, 81 920-token context) and runs on
`src/qwen3_asr.cpp` with 8 s encoder attention windows. `src/dots_scribe.cpp`
and the weight-free `src/core/dots_scribe_format.h` add the rest:

- **Second markers.** Every 2 s a bare integer ("0", "2", "4", ...) stands
  between the audio placeholders, before slot `ceil(s / (duration / slots))`.
- **Fixed prompt.** A Chinese system and user turn, stored in the GGUF as token
  ids because the C++ pre-tokenizer splits Chinese punctuation differently from
  Qwen's. `--ask`, `--hotwords` and `-l` have no effect.
- **Constrained greedy decode.** A byte-level state machine admits only
  `{"speaker_count":N,"segments":[{"speaker":"speaker_K","start_s":..,"end_s":..,"text":".."},..]}`
  and upstream's loop suppressor lowers the logit of a token that would continue
  a repetition inside a text value, or a third identical segment.
- **Drafted scaffolding.** About half of an answer is JSON between two texts.
  `Drafter` guesses it and one pass checks several tokens, keeping those that
  are the greedy choice. That takes 313 passes for 737 tokens on the English
  test clip. F16 answers are byte-identical with and without it. Q8_0 can settle
  a near-tie differently, as it also can between thread counts: ggml sums
  single-query attention over 512 or more cached tokens per thread, and 8-bit
  activations amplify that rounding. `CRISPASR_DOTS_SCRIBE_DRAFT=0` turns it off.
- **Whole-clip input.** Speakers are numbered within one pass, so the CLI does
  not slice the audio. A pass takes up to 40 minutes (upstream recommends 20).
  Longer audio is split at quiet points into passes of at most 20 minutes, and
  each pass numbers its speakers on from the one before: one person gets a new
  number in each.

Convert with `models/convert-dots-scribe-to-gguf.py`; `crispasr-quantize`
applies the Qwen3-ASR recipe. Q8_0 is the one to use: Q4_K merged
overlapping turns and mislabelled a speaker on one of two test clips. Reference: `tools/dump_reference.py --backend
dots-scribe`, compared by `crispasr-diff dots-scribe`.
`CRISPASR_DOTS_SCRIBE_BENCH=1` prints stage times.

```bash
hf download dots-studio/dots.scribe-mini --local-dir dots.scribe-mini
python models/convert-dots-scribe-to-gguf.py --input dots.scribe-mini --output dots-scribe-mini-f16.gguf
crispasr-quantize dots-scribe-mini-f16.gguf dots-scribe-mini-q8_0.gguf q8_0
crispasr -m dots-scribe-mini-q8_0.gguf -f meeting.wav -osrt
```

### moss-diarize

Joint ASR + speaker diarization + timestamps in a single 0.9B model
(OpenMOSS-Team/MOSS-Transcribe-Diarize-0.9B, Apache-2.0). A **stock
Whisper encoder** (80-mel → Conv1d stem → 24L pre-LN transformer, 1024d,
16 heads, global attention → `ln_post`) feeds into a **4× temporal merge**
(reshape T/4 × 4096) followed by a **VQAdaptor** (Linear(4096→1024) + SiLU
+ Linear(1024→1024) + LayerNorm) that projects merged audio frames into the
LM embedding space. Time markers (digit tokens encoding the current
timestamp) are injected every 5 seconds into the `<|audio_pad|>` token
sequence. The decoder is a **Qwen3-0.6B** LM (28L, 1024d, 16Q/8KV,
head_dim 128, SwiGLU 3072, RoPE θ=1M, tied embeddings). ~0.9B params,
~500 MB at Q4_K.

**Output format:** `[start_time][Sxx]text[end_time]` — each segment has
a start/end timestamp in seconds and a speaker label (`[S01]`, `[S02]`,
etc.). The CLI adapter parses these into `crispasr_segment` entries with
native timestamps and speaker IDs.

**Long recordings:** up to 5 minutes are decoded in one pass, so speakers keep
their number and no sentence is cut at a 30 s mark. Longer ones are split at
quiet points, and the speaker numbers start again in each part. `--chunk-seconds 0`
forces one pass (the model takes 90 minutes; about 0.2 GB of memory per minute,
and it leaves out more sentences), `--chunk-seconds N` smaller pieces.

**Prompt format:** ChatML with a system instruction requesting timestamped,
speaker-labelled transcription. Hotwords are injected into the system prompt
via `热词提示：word1, word2`. The user turn wraps the audio pad sequence
between `<|audio_start|>` and `<|audio_end|>`.

### tiron ⚠️ *experimental* (#295)

Multi-speaker meeting ASR (`Trelis/tiron`, Apache-2.0). A **drop-in
`WhisperForConditionalGeneration`** — Whisper **large-v3** (128-mel, 32 enc +
32 dec, 1280d) with an **extended vocab** (51904): `<|speaker1|>`..`<|speaker8|>`
(ids 51866–51873, contiguous above the 1501-token timestamp block) + `<|nospeech|>`.
It runs on the **whisper backend** (alias `tiron`); the loader auto-detects the
speaker tokens (`whisper_has_speaker_tokens`) and switches the decode.

**Decode.** Not plain greedy — a port of the harness's constrained-decoding
grammar (`whisper_tiron_apply_grammar`, from `tiron/constraints.py`; plain greedy
loses ~5 cpWER): step 0 forces `<|speaker1|>`/`<|nospeech|>`; a speaker tag forces
an opening timestamp; text runs until a closing timestamp; a closing timestamp
allows EOS, another opening ts (same speaker continues), or the **next** speaker
slot (`speaker_blocks`); `no_repeat_ngram_size=15`. Per-speaker timelines are
**non-monotonic** (a later speaker opens earlier in the window), so the stock
whisper "timestamps must increase / don't go back in time" seek rules are
disabled for a speaker vocab. Driven exactly as `engine.py`: a 0.75 s onset pad,
**fixed non-overlapping 30 s windows** (the whisper adapter declares
`CAP_INTERNAL_CHUNKING` so the CLI passes the whole clip), and an RMS silent-
window gate. Validated byte-exact (f16 **and** q8_0 token stream) vs the Python
reference (`tools/reference_backends/tiron.py`).

**Speaker indices are window-LOCAL.** `crispasr_tiron_link_speakers`
(`src/tiron_link.{h,cpp}`) promotes them to meeting-level `SPEAKER_NN` by
clustering per-(window, local-speaker) group voiceprints (TitaNet/ECAPA +
agglomerative cosine), with a within-window must-link "spine". Hoisted into the
library (`crispasr_tiron_link_transcript`) so the CLI and server both apply it;
opt-in via `--diarize` / `--diarize-embedder`. GGUFs at
[`cstr/tiron-GGML`](https://huggingface.co/cstr/tiron-GGML) (f16 + q4_k, quantized
with `crispasr-legacy-quantize` — the whisper-bin quantizer).

### qwen3-tts

Qwen3 talker LM + 12 Hz RVQ speech tokenizer. Three variants:
- `qwen3-tts-0.6b-base` — 0.6B talker, baked voice pack or WAV + `--ref-text`
- `qwen3-tts-1.7b-base` — 1.7B talker, higher quality
- `qwen3-tts-1.7b-voicedesign` — natural-language voice description via `--instruct`

### mini-bs-roformer

`HiDolen/Mini-BS-RoFormer-V2.5-46.2M` (MIT) separates 44.1-kHz stereo into
`bass`, `drums`, `other`, and `vocals`. The GGUF architecture and backend name
are both `mini-bs-roformer`.

The graph projects 80 spectral bands, groups four time frames, and applies
six axial transformer layers with grouped-query attention, split-half RoPE,
DeltaRMSNorm and register tokens. Learned frequency and time attention pools
produce the stem conditioning for one shared complex-mask decoder. The
native runtime reuses the encoder and single-stem decoder graphs; neural
operations use ggml, while F32 FFT and weighted overlap/add preserve the
original eight-second chunk and four-second stride behavior.

The CLI `--separate` route, HTTP separation endpoint and Session C ABI use
the same runtime. F16 conversion, Q8_0/Q4_K precision policy, exact blueprint
layouts and numerical/performance qualification are documented in
[the model guide](mini-bs-roformer.md) and
[the qualification guide](mini-bs-roformer-validation.md).

### voice-isolator

Inworld Voice Isolator v1 (Apache-2.0, `inworld/voice-isolator`) isolates
the foreground voice of 48-kHz mono audio; the removed background is
`input - voice`. GGUF architecture and backend name are both
`voice-isolator`; the offline (`voice-isolator-v1`) and realtime
(`voice-isolator-v1-realtime`, causal, trained look-ahead 0/2/4 frames)
checkpoints share one runtime (`src/voice_isolator.{h,cpp}`).

A band-split dual-path network over the STFT (n_fft 2048, hop 480): 46
bands become 512-wide tokens; seven blocks alternate time attention
(split-half RoPE, exclusive self attention) + band attention with
bidirectional Mamba along time + Mamba across bands (ggml `ssm_conv` /
`ssm_scan`); per-band heads emit a bounded complex mask and residual added to
the input spectrum. STFT/iSTFT and the correction stay F32 on the host; each
block is its own ggml graph so peak memory is one block's activations.
Offline rendering follows upstream `enhance()` (8 s windows, 2 s linear
crossfade, last window reaching back). See [the model guide](voice-isolator.md).

### mtsidon

SaruLab MT-Sidon (weights CC-BY-NC-4.0) restores every speaker of a
conversation into a separate 24 kHz track. `src/mt_sidon.{h,cpp}` runs
`nemotron3-diar` for the speaker activities and then, per speaker, the graphs of
the [sidon](#sidon) runtime: the w2v-BERT encoder with 24 layers and two
activity-gated speaker kernels at its input, a readout to 32 standardized
latents per 20 ms, and the DAC decoder with four blocks (24 kHz, 480 samples per
frame). Speaker selection, the 30 s window plan and the latent join for long
recordings are model-free in `src/core/mt_sidon_plan.h`. Unlike Sidon's, the
filter bank sees the waveform in [-1, 1] and normalizes with 1e-5. See
[the model guide](mt-sidon.md).

### piano-transcription

`ByteDance/Kong piano_transcription_inference` (Apache-2.0) — CRNN-based piano
transcription producing MIDI note events (88 keys, 100fps).

- **Input:** 16 kHz mono → STFT(2048, hop=160) → LogMel(229 bins, 30–8000 Hz) → BN
- **4× AcousticModelCRnn8Dropout** (frame/onset/offset/velocity):
  4× ConvBlock(Conv2d 3×3 + BN2d + ReLU + AvgPool2d(1,2)) → FC(1792→768) + BN1d + ReLU → 2-layer BiGRU(768→256) → FC(512→88) → sigmoid
- **Onset refinement:** cat(onset, √onset·velocity) → 1-layer BiGRU(176→256) → FC → sigmoid
- **Frame refinement:** cat(frame, onset, offset) → 1-layer BiGRU(264→256) → FC → sigmoid
- **Post-processing:** regression binarization (monotonicity check) → note detection (onset/offset/frame thresholds) → MIDI events
- F16 GGUF: 77 MB, F32: 154 MB
- `--backend piano-transcription -m piano-transcription-f16.gguf -f piano.wav`

### onsets-and-frames

`Onsets and Frames` (Hawthorne et al., ISMIR 2018; MIT reimplementation) —
piano transcription, 26.49 M parameters, converted from the ONNX export (which
has already folded BatchNorm into the convolutions).

- **Input:** 16 kHz mono → STFT(2048, hop=512, **periodic** Hann, reflect pad)
  → **magnitude** (power 1.0, not power 2.0) → mel(229 bins, 30–8000 Hz, **HTK**
  scale, **slaney** filter norm) → `log(clamp(·, 1e-5))`. All four of those
  emphasised settings are non-default somewhere; the filterbank and the window
  are computed by the converter and **stored in the GGUF** so the question
  cannot be got wrong at runtime.
- **4× ConvStack** (onset / offset / frame / velocity, all reading the same mel):
  Conv2d(1→48,3×3)+ReLU, Conv2d(48→48,3×3)+ReLU, MaxPool(1,2),
  Conv2d(48→96,3×3)+ReLU, MaxPool(1,2), flatten to 96·57 = 5472 → Linear(5472→768)
- **onset / offset:** ConvStack → BiLSTM(768→384) → Linear(768→88)
- **frame_stack:** ConvStack → Linear(768→88) — this is the *activation*, not the
  frame head
- **combined_stack:** cat(onset, offset, activation) [264] → BiLSTM(264→384) →
  Linear(768→88) — **this** is the frame head
- Every head emits **logits**; the runtime applies the sigmoid, so
  `onset_threshold` / `frame_threshold` are probabilities.
- The ConvStacks and the linear layers run in a ggml graph (time-chunked with a
  3-frame halo, which is bit-identical and bounds the im2col working set); the
  BiLSTM is computed by hand outside it, as `piano_transcription.cpp` does for
  Kong's BiGRU. **ONNX LSTM gate order is `iofc`, not PyTorch's `ifgo`** — the
  GGUF records the order and the loader refuses a file that disagrees.
- ⚠ **The ONNX export's output names are shifted by one** (four `output_names`
  for a five-output forward), so the tensor called `frame` is the activation and
  the one called `velocity` is the frame head. The converter establishes the
  mapping structurally, by finding the Concat of three graph outputs and
  following it; it does not trust the names.
- F32 GGUF 107 MB, Q8_0 32 MB, Q4_0 20 MB
- `--piano -m onsets-and-frames-q4_0.gguf -f piano.wav`

### hft-transformer

`hFT-Transformer` (Toyama et al., ISMIR 2023; `sony/hFT-Transformer`, MIT) —
piano transcription, 5.48 M parameters, converted from the **pruned** ONNX
export. The most accurate solo-piano model here and much the smallest; also
much the most expensive to run. See
[docs/music-transcription/HFT_TRANSFORMER.md](music-transcription/HFT_TRANSFORMER.md).

- **Input:** 16 kHz mono → STFT(2048, hop=256, **periodic** Hann, **constant**
  (zero) pad) → **power 2.0** → mel(256 bins, 0–8000 Hz, **HTK** scale,
  **slaney** filter norm) → `log(mel + 1e-8)` — an *add*, not a clamp. The
  filterbank and the window are computed by the converter and **stored in the
  GGUF**. Unlike Onsets & Frames, hFT does **not** drop a sample before the
  STFT, so `T = n/hop + 1`.
- **Windowing:** the model answers 128 frames at a time from a 192-frame
  window — 32 margin frames of `log(1e-8)` each side, tail padded to a multiple
  of 128.
- **Encoder** (batch 128 frames × 256 frequency tokens): per (frame, bin) the
  65-frame window → Conv2d(1→4, (1,5)) → flatten 4·61 = 244 → Linear(244→256),
  × √256, + `pos_embedding_freq`; 3 × post-LN transformer layer.
- **Frequency decoder** (88 pitch queries cross-attending to those 256 tokens):
  `layer_zero` is cross-attention only; 2 further layers are self + cross + FF.
- **Time decoder** (batch 88 pitches × 128 time tokens): 3 layers, then
  `Linear(256→1)` for onset / offset / mpe and `Linear(256→128)` for velocity.
- Attention is 4 heads × 64, scale 1/8 everywhere. Every head emits **logits**;
  the runtime applies the sigmoid, and the velocity head is decoded by argmax
  over its 128 bins.
- ⚠ **Each layer has ONE LayerNorm applied two or three times** — the
  checkpoint has a single set of gains per layer, not one per application.
- The converter **fuses** the (1,5) convolution into `tok_embedding_freq` into
  one `Linear(65→256)`. Both are linear in the 65-tap window with nothing
  between them, so the collapse is exact (`--verify-fusion`: 7.1e-07 relative);
  the GGUF records `hft.front_end` and the loader refuses a file that declares
  a different one.
- ⚠ **The decoder's `mode_velocity='ignore_zero'` gate is the model's only
  working filter** — it drops any note whose velocity head reads zero at the
  onset frame, and it filters better than the onset threshold, which is flat
  across 0.2–0.7.
- The whole model runs in ggml graphs (no hand-rolled recurrence), with the
  encoder and frequency decoder evaluated in frame chunks that are
  bit-identical to the unchunked result.
- F32 GGUF 21.8 MiB, Q8_0 7.0 MiB, Q4_0 4.5 MiB
- `--piano -m hft-transformer-q8_0.gguf -f piano.wav`

### miotts

`Aratako/MioTTS-0.6B` (Apache-2.0) — **Qwen3** (28L, 1024d, GQA 16/8)
generating speech tokens decoded by **MioCodec** (25 Hz tokens, FSQ + transformer +
iSTFT → model-derived rate: 44.1 kHz for v2, 24 kHz for legacy codecs). Single GGUF, tokenizer.json loaded at runtime.

- Preset voices via 128-d global embedding (`--voice preset.emb.gguf`)
- 0.6B/1.7B variants (Apache-2.0 license on Qwen3-based models)
- Q8_0: 793 MB, Q4_K: 502 MB; tokenizer.json is a registry companion
- `--backend miotts -m miotts-0.6b-q4_k.gguf --no-gpu -t 4 --voice en_female.emb.gguf --temperature 0 --tts "The quick brown fox jumps over the lazy dog." --tts-output speech.wav`
- Keep the matching `tokenizer.json` beside the model; preset embeddings are available in the same [model repository](https://huggingface.co/cstr/miotts-0.6b-GGUF). This is preset-conditioned synthesis; save session PCM using its reported output rate.

### moss-tts

`OpenMOSS-Team/MOSS-TTS-v1.5` (MossTTSDelay, Apache-2.0) — a **Qwen3-8B**
backbone (36L, 4096d, 32Q/8KV, head_dim 128, QK-norm, SwiGLU, NEOX RoPE θ=1e6)
that autoregressively emits **32 RVQ audio codebooks under a delay pattern**,
decoded by a **1.6B pure-transformer codec** to 24 kHz mono.

- **Input embedding** per position = text-token embedding + Σ of the 32 audio
  codebook embeddings (`moss.audio_embed.{i}`); the backbone exposes the
  per-token last hidden state, projected by **33 heads** (1 text lm_head + 32
  audio codebook heads `moss.audio_head.{i}`).
- **Delay pattern** (`MossTTSDelay`): codebook *i* is delayed *i* steps, with a
  slot/flush state machine driving column 0 (delay-slot → audio-end) — the same
  family as dia's staggered emit.
- **Codec** (`OpenMOSS-Team/MOSS-Audio-Tokenizer`): RVQ (32×1024, dim 8) →
  weight-normed 1×1 projections → 4 ProjectedTransformer decoder stages
  (pre-LN, fused-QKV, adjacent-pair RoPE θ=1e4, **sliding-window** causal
  attention 125/250/500/1000 keys, GELU FFN, per-channel LayerScale) → patch
  upsamples (2/2/2/240) → waveform. Ships as a separate F16 GGUF
  (`--codec-model`).
- Two GGUFs: quantizable backbone (`moss-tts`) + F16 codec (`moss-tts-codec`).
  `--backend moss-tts -m <backbone> --codec-model <codec> --tts "..."`.
- Runtime clones CrispASR's in-house Qwen3 (`moss_audio.cpp`) — no libllama.
  Voice cloning is supported via `--voice ref.wav` — the codec **encoder** (mirror
  of the decoder: patch_downsample → 4 enc stages → quantizer iproj → 32-step
  residual LFQ with cosine-sim argmax) encodes the reference to codes, which are
  delay-pattern-spliced into the prompt's reference block. The 4B `MossTTSLocal`
  variant (48 kHz stereo, depth-transformer) is a follow-up.
- **MOSS-VoiceGenerator** is the same architecture with a Qwen3-1.7B backbone
  and 16 codebooks, prompted with a voice description. The runtime recognizes it
  by that shape and takes its authors' sampling (audio 1.5 / 0.6 / 50, repetition
  penalty 1.1), where the penalty counts codebooks 2 to 16 together.

### omnivoice

k2-fsa/OmniVoice (Apache-2.0) — masked iterative multi-codebook TTS.
Qwen3-0.6B LLM backbone with:
- `audio_embeddings`: Embedding(8×1025, 1024) with per-codebook offsets
- `audio_heads`: Linear(1024, 8×1025) — projects to 8 codebooks × 1025 vocab
- Generation: SoundStorm-style masked iterative (not autoregressive). 32
  steps, each unmasking top-k highest-confidence positions via Gumbel sampling.
- Audio tokenizer: HiggsAudioV2 (HuBERT semantic + DAC acoustic, 24 kHz, 75 Hz
  frame rate). Separate GGUF (`--codec-model`).
- 600+ languages, zero-shot voice cloning from reference audio.

Supports finetunes: `ModelsLab/omnivoice-singing` (same architecture).

### csm

Sesame CSM-1B (`sesame/csm-1b`, Apache-2.0), one GGUF, 24 kHz. Three
stages run per the original two-transformer + codec design:

- **Backbone** — Llama-3.2 1B (16L, 2048d, 32 heads / 8 KV, SwiGLU,
  RMSNorm, RoPE θ=500k). Text is Llama-3.2 BPE; each frame sums 32 audio
  codebook embeddings + 1 text embedding (masked per role). Autoregressive
  over frames; its head samples codebook 0.
- **Depth decoder** — Llama-3.2 100M (4L, 1024d), KV cache reset per frame.
  Given the backbone hidden state + codebook-0 embedding (projected
  2048→1024), it fills codebooks 1–31 with position-specific heads.
- **Mimi codec** — Kyutai Mimi: 32-codebook RVQ dequant → depthwise
  upsample → 8L transformer → SEANet decoder → 24 kHz PCM. The RVQ
  codebooks are `embed_sum / cluster_usage.clamp(min=1e-5)` — the converter
  must apply that normalization (a wrong `max(cu,1.0)` clamp left ~96 % of
  codes un-normalized and produced buzzing; §135). EOS when all 32
  codebooks of a frame are 0.

GGUF built from the HF-transformers checkpoint (rotate_half layout → NEOX
rope). Diff via `crispasr-diff csm` (backbone per-layer + depth + RVQ vs
the manual PyTorch reference).

### dia

Nari Labs Dia 1.6B (`nari-labs/Dia-1.6B`, Apache-2.0, ~1.6B params),
single GGUF, 44.1 kHz mono. Dialogue TTS with inline `[S1]`/`[S2]`
speaker tags. Architecture:

- **Text encoder** — 12L Llama-style transformer (byte-level tokenizer,
  1024-d, SwiGLU, RMSNorm, RoPE). Input is raw UTF-8 bytes + special tokens.
- **AR decoder** — 18L transformer with cross-attention (2048-d, GQA
  16q/4kv). Generates 9-codebook DAC tokens using a delay pattern
  `[0, 8, 9, 10, 11, 12, 13, 14, 15]` — channel k is delayed by
  `delay[k]` steps; after EOS on channel 0, generation continues for
  max\_delay (15) more steps to flush.
- **DAC codec** — 9-codebook RVQ → 44.1 kHz PCM. Shared with the Zonos
  port (#130); a separate DAC GGUF (`--codec-model`) or embedded weights
  both work.

Classifier-Free Guidance (CFG) runs batch=2 (conditional + unconditional);
`logits = cond + cfg_scale * (cond - uncond)`, default `cfg_scale=3.0`.
This is the pinned original Dia-1.6B checkpoint recipe.
Sampling: temperature (default 1.2), top-p (0.95), top-k (45), seedable.

### speecht5

Microsoft SpeechT5 (`microsoft/speecht5_tts`, MIT, ~80M params), single
GGUF (~300 MB F16), 16 kHz mono. Architecture:

- **Text encoder** — Embedding(81, 768) + ScaledPositionalEncoding +
  LayerNorm + 12L transformer with SpeechT5RelativePositionalEncoding
  (embedding-based, max_rel=160). Post-LN, GELU FFN.
- **Speech decoder** — AR over continuous mel frames (no codebook tokens).
  Prenet: 2× Linear(80→256)+ReLU + Linear(256→768) + ScaledPosEnc +
  speaker projection Linear(1280→768)+ReLU (512-d x-vector concatenated).
  6L decoder (self-attn KV-cached + cross-attn + FFN, post-LN).
  feat_out Linear(768→160) → reshape (reduction_factor=2, 80 mel bins).
  prob_out Linear(768→2) → sigmoid → stop token.
- **Postnet** — 5-layer Conv1d(k=5) + BatchNorm + Tanh stack, residual
  add to feat_out mel.
- **HiFi-GAN vocoder** — `microsoft/speecht5_hifigan`, 4× upsample
  (rates [4,4,4,4]) with MRF resblocks (kernels [3,7,11],
  dilations [[1,3,5]×3]) → 16 kHz PCM. Weight-norm fused at conversion.

Speaker conditioning requires a 512-d x-vector (e.g. from
`Matthijs/cmu-arctic-xvectors`), passed as raw float32 `.bin` via
`--voice`. The prenet uses "consistent dropout" at inference in the
original; the C++ port omits it (deterministic).

### fastpitch

NVIDIA FastPitch (`nvidia/tts_en_fastpitch`, CC-BY-4.0, ~60M params),
single GGUF (~230 MB including HiFi-GAN vocoder), 22 kHz mono.
**Non-autoregressive** — the entire mel spectrogram is generated in a
single parallel forward pass (no AR loop, no sampling, no KV cache).

- **Text encoder** — Embedding(115, 384) + sinusoidal PE (cat [sin, cos])
  + 6L FFTransformer (1-head, d_head=64, d_inner=1536, Conv1d(k=3) FFN,
  post-LN). Bidirectional (no causal mask).
- **Duration predictor** — 2-layer Conv1d(k=3, 256 filters) + LayerNorm
  + ReLU → Linear(256→1). Output: log-durations per token, converted via
  `round(exp(x) - 1)`.
- **Pitch predictor** — same architecture as duration predictor. Output:
  normalized pitch per token.
- **Length regulator** — repeat_interleave encoder features by rounded
  durations. Pitch expanded similarly, then embedded via Conv1d(1→384, k=3)
  and added to the expanded features.
- **Mel decoder** — 6L FFTransformer (same architecture as encoder), then
  Linear(384→80) → mel spectrogram.
- **HiFi-GAN vocoder** — `nvidia/tts_hifigan`, conv_pre(80→512) + 4×
  upsample (rates [8,8,2,2], kernels [16,16,4,4]) with MRF resblocks
  (kernels [3,7,11], dilations [[1,3,5]×3]) + conv_post → 22 kHz PCM.
  Weight-norm fused at conversion.

Deterministic output — same input always produces the same audio.
Tokenizer: ARPABET vocabulary (115 tokens: space + 24 consonants +
45 stressed vowels + 26 lowercase chars + apostrophe + 15 punct +
pad/blank/oov). Currently character-level; G2P not yet implemented.

### tiny-voca

Tiny-Voca v2 (`oddadmix/tiny-voca-arabic-code-switching`, Apache-2.0,
4.54M params), GGUF (184 tensors, PyTorch state_dict names, 22.24 MB F32
reference), 24 kHz mono, two voices (`arcs_male`, `arcs_female`). **Not VITS.**
Published at `cstr/tiny-voca-GGUF`: F16 13.22 MB (default of `-m auto`), guard
`q4_0` recipe 13.59 MB (44 block matmuls F16 + 8 small matrices F32), F32
22.24 MB. A
feed-forward transformer with a pitch-driven source-filter waveform head
(verified from the Hugging Face reference code `tiny_voca/model.py`):

- **Phoneme encoder** — Embedding(86, 192) + stress Embedding(3, 192) + voice
  Embedding(2, 192), 4 transformer blocks: pre-LN rotary self-attention (4
  heads × 48 dims, scale 1/√48), depthwise Conv1d(k=7, pad 3), GELU
  feed-forward 192→640→192, final LayerNorm (eps 1e-5). 86-symbol shared
  Arabic+English IPA inventory (ids 0–3 specials, 5–11 punctuation, 12+ phones,
  `<unk>` counts as a phone).
- **Duration predictor** — Conv1d(k=3, 192→128) + GELU + LN → Conv1d(k=3,
  128→128) + GELU + LN → Linear(128→2): `log(1+frames)` and a "has a pause"
  logit. `frames = round((exp(clamp(log_frames + calibration, 0, log 401)) − 1)
  / speed).clamp_min(1)`; calibration phone +0.008 / pause +0.0 (checkpoint
  metadata). A token is present if it is a phone or the pause logit > 0;
  absent tokens get 0 frames.
- **Frame expansion** — repeat token states by duration, add
  `frame_position(rel, 1−rel, log1p(owned)/4)` + voice embedding.
- **Prosody stack** — 2 blocks → Linear(192→3): log(F0/200), voiced logit,
  normalised log-energy. Vowel frames (by owning token) clamp their voicing
  logit to ≥ 2.0 and are gated voiced = 1. `pitch_range` widens the contour
  around the utterance's voiced mean; `pitch_shift` is added to log F0;
  F0 = clamp(200·exp(pitch), 50, 600).
- **Acoustic stack** — condition `[clamp(pitch,−2,1.5), voiced?, clamp(energy,
  −4.5,3)]` projected to 192 and added to the prosody hidden; 5 blocks.
- **Source-filter head** — two linear heads from the acoustic state:
  harmonic 192→98 (80 causal + 16 anti-causal cepstrum coefficients + 2
  sub-frame gains) and noise 192→36 (32 coefficients + 4 gains). Cepstra are
  interpolated over 2 (synth FFT 512, hop 128) and 4 (noise FFT 256, hop 64)
  sub-frames per frame, liftered, and turned into complex responses
  `exp(clamp(rfft(cepstrum), −14, 6))` (anti-causal coefficients mirrored to
  the end). The harmonic source is a unit-power band-limited pulse train
  (harmonics < 0.47·24 kHz, float64 phase) interpolated in log-F0, gated by
  `0.1 + 0.9·moving_average(voiced, 97 samples)`; the noise source is gaussian
  (seedable) with no pulsed-noise modulation (`pulsed_noise` off in this
  checkpoint). Both are filtered with a centred STFT, overlap-add / Hann
  (periodic, 4× overlap) and summed: hop 256 samples per frame, 24 kHz out.
- **Text front end** — `src/core/tiny_voca_text.cpp`: Arabic MSA rules on
  vowelled text (CATT-derived glossary stands in for the neural diacritizer),
  English via the bundled dizione lexicon (124,926 words) + digits as English
  cardinals + letter-name fallback, Arabic numbers via the upstream tables.
  See [docs/tts.md](tts.md#tiny-voca--arabic--english-code-switching).
- **Runtime** — `src/tiny_voca_tts.cpp`, hand-written CPU float loops with
  `core_cpu_linear` for the projections and `core_fft` radix-2 for the STFT;
  no ggml graph (so `use_gpu` is accepted and ignored). Numeric parity against
  the PyTorch reference: audio cos 0.99999999, max abs 4.77e-05.

### bananamind-tts

BananaMind-TTS-V2.1 (`Banaxi-Tech/BananaMind-TTS-V2.1-Preview`,
Apache-2.0, ~13M params), single GGUF (~50 MB F32) per locale, 22 kHz
mono. **Autoregressive** Tacotron-lite with HiFi-GAN vocoder. Supports
English (en-us, LJ Speech) and German (de-de, ThorstenVoice).
Character-based tokenizer (39 symbols en-us, 43 de-de with umlauts).

- **Text encoder** — Embedding(39/43, 256) → 3× Conv1d(256, 256, k=5)
  + BatchNorm + ReLU → BiLSTM(256→128+128). Output: (T, 256).
- **Decoder** — autoregressive GRU loop with reduction factor 4
  (produces 4 mel frames per step):
  - Prenet: Linear(80→256) + ReLU → Linear(256→128) + ReLU.
  - Attention GRU: GRUCell(128+256=384, 512).
  - Location-sensitive attention: Conv1d(2, 32, k=31) on stacked
    [prev_weights, cumulative_weights] + Linear projections →
    additive energy → softmax → context (256-d).
  - Decoder GRU: GRUCell(512+256=768, 512).
  - Mel projection: Linear(512+256=768, 80×4=320).
  - Stop projection: Linear(768, 4), sigmoid > 0.55 triggers stop.
- **Postnet** — 5× Conv1d(80/512, 512/80, k=5) + BatchNorm + Tanh
  (residual refinement of mel spectrogram).
- **Mel denormalization** — `mel × std + mean`, clamped to [min, max].
  Statistics differ per locale (from training data).
- **HiFi-GAN vocoder** — conv_pre(80→256) + 4× upsample (rates
  [8,8,2,2], kernels [16,16,4,4]) with MRF resblocks (kernels
  [3,7,11], dilations [[1,3,5]×3]) + conv_post → 22 kHz PCM.

Env vars: `CRISPASR_BANANAMIND_DEBUG=1` (per-step decoder diagnostics),
`CRISPASR_BANANAMIND_TTS_BENCH=1` (per-stage timing).

**Tacotron2 generalization note.** BananaMind is a "Tacotron-lite" variant
of the standard Tacotron2 architecture (NVIDIA, 1712.05884). The main
difference is the decoder RNN: BananaMind uses 2× GRU cells with
reduction_factor=4, while standard Tacotron2 uses 2-layer LSTM with
reduction_factor=1 and always-on prenet dropout. The encoder, attention
mechanism, postnet, and HiFi-GAN vocoder are architecturally identical.
~145 Tacotron2 models exist on HuggingFace (SpeechBrain, torchaudio,
ESPnet frameworks), but most are small single-speaker models with low
download counts and the architecture is largely superseded by VITS,
VALLE, and flow-matching TTS. Porting a specific standard Tacotron2 model
would require: (1) a per-framework converter (weight naming differs), (2)
an LSTM decoder branch in `run_decoder()` alongside the existing GRU path
(the gate math differs: 4 gates i/f/g/o vs 3 gates r/z/n), and (3)
always-on prenet dropout. The BananaMind runtime is designed to serve as
the template for this — all hyperparameters are already read from GGUF KV
metadata, so a standard Tacotron2 GGUF just needs a `decoder_rnn_type`
key to select the LSTM path.

### pocket-tts

Kyutai Pocket TTS (100M, CC-BY-4.0 plus gated-use conditions). Continuous-latent AR TTS —
architecturally unique: no codebook, no RVQ, no softmax.

Pipeline: SentencePiece (4000 vocab) → 4001×1024 embedding LUT →
6-layer causal transformer (24 layers for the French preview; 1024D, 16H,
RoPE, pre-norm LN, GELU FFN)
→ consistency head (SimpleMLPAdaLN: 6 ResBlocks + FinalLayer, 512D,
AdaLN conditioning from timestep embeddings + backbone output) →
one-step Lagrangian Self Distillation (LSD) decode → continuous 32-dim
float vectors at 12.5 Hz → Mimi VAE decoder (depthwise ConvTranspose1d
upsample ×16 + 2L causal transformer with RoPE and LayerScale +
SEANet CNN decoder with causal convolutions, ratios [6,5,4]) → 24 kHz
mono PCM. Voice cloning: ref audio → Mimi VAE encoder → linear project
→ prepend to transformer KV cache. Model:
`kyutai/pocket-tts-without-voice-cloning` (no encoder weights) or
`kyutai/pocket-tts` (full, with encoder for voice cloning).

The registry ships English plus the upstream German, Spanish, Italian,
Portuguese, and French checkpoints. `--backend pocket-tts -m auto -l <code>`
selects the matching GGUF before download; the runtime itself remains a single
metadata-driven implementation, including the checkpoint's layer count.

### parler-tts

Prompt-conditioned TTS from
[parler-tts/parler-tts-mini-v1.1](https://huggingface.co/parler-tts/parler-tts-mini-v1.1)
(Apache 2.0, ~900M params), single GGUF (~1.8 GB F16), 44.1 kHz mono.

| Component | Architecture | Details |
|---|---|---|
| T5 encoder | flan-t5-large encoder | d=1024, 16 heads, 24 layers, gated-GELU FFN, RMSNorm, relative position bias |
| MusicGen decoder | Causal transformer | d=1024, 16 heads, 24 layers, 9 codebooks, sinusoidal PE, LayerNorm, delay pattern |
| DAC codec | Descript Audio Codec 44 kHz | 9 codebooks × 1024, Snake activations, 4 upsample blocks (8×8×4×2 = 512×) |

Voice characteristics are controlled via `--instruct` (natural language
description). Temperature=1.0 required (greedy produces degenerate output;
the model is trained with stochastic sampling). `--seed` wired for
reproducibility (note: C++ `std::mt19937` differs from PyTorch RNG).

Tokenizer: LLaMA-2 sentencepiece BPE (90714 tokens). The GGUF stores the
original sentencepiece scores and a `parler.tokenizer.is_bpe=true` flag so
the runtime auto-selects `core_spm::tokenize_bpe` (iterative best-merge)
instead of the Viterbi unigram path. Quantized GGUFs preserve DAC codec
weights at F16 (audio codecs are precision-sensitive).

### m2m100 / wmt21

12L encoder + 12L decoder transformer (d=1024, 16 heads, FFN=4096, ReLU,
pre-norm) + SentencePiece BPE (128K vocab, 100 language codes) +
sinusoidal positional embeddings + cross-attention KV cache + greedy
decode. f16 == HF (`AutoModelForSeq2SeqLM`) exactly (token counts + output);
q8_0 (~502 MB) matches except rare quant-floor decode flips; m2m100-f16 is
registered for exact parity.

**Tokenizer (2026-07 fix).** M2M-100's SP model is **BPE**, not Unigram — its
`tokenizer.ggml.scores` are `-merge_rank`, and tokenization uses merge order via
`core_spm::tokenize_bpe` (merge the highest-score adjacent pair whose
concatenation is a vocab piece). The original backend used greedy longest-match
(always, since the initial commit — never a regression), which mis-split
multi-subword words and degraded translations. Two GGUF-side requirements make
the BPE faithful: (1) score pieces **by string** (`sp.piece_to_id`), because
`vocab.json` is not a constant-offset reorder of the SP model; (2) include SP
pieces that only ever appear as **intermediate merges** (m2m100_418M's vocab.json
omits ~390, e.g. "esterd" building "esterday") — the converter appends them at ids
≥ `vocab_size` with SP scores, and the engine maps any final token id ≥ vocab_size
to `<unk>` (matching HF `convert_token_to_id`). wmt21's vocab.json is already
complete (0 intermediates). See LEARNINGS "SentencePiece tokenizer taxonomy".

**WMT21** (`wmt21-dense-24-wide-en-x` + `wmt21-dense-24-wide-x-en`):
Same architecture scaled to 4.7B parameters (24L encoder, wider FFN).
Won the WMT21 News competition. Routes through the same m2m100
runtime. **Two separate checkpoints**: `en-x` for English-source
translation, `x-en` for English-target. Pick whichever matches your
direction (`-sl`/`-tl`) — the auto-download path picks `en-x` by
default; load `x-en` explicitly with `-m <path>` for X→English.

### hikari

[sbintuitions/hikari-medium](https://huggingface.co/sbintuitions/hikari-medium)
(MIT; [code](https://github.com/sbintuitions/hikari), arXiv 2603.11578):
**simultaneous** speech translation EN → DE / JA / RU and streaming English
ASR. A Whisper-medium encoder-decoder (24L + 24L, d=1024, 16 heads, 769M
parameters) retrained so it can run while the speaker is talking:

- **Causal encoder.** Self-attention is causal; the conv stem keeps Whisper's
  symmetric k=3 padding, so an encoder frame reads mel frames `[2e-2, 2e+2]`
  (30 ms of lookahead).
- **Time-aligned decoder.** Decoder position `i` cross-attends encoder frames
  `j < 4·i` only (`decoder_time_dilation = 4`): one decoder token per 80 ms of
  audio. Learned positions (no RoPE, despite the `rope_position_ids` plumbing
  in the upstream code — it is never applied).
- **Read/write policy** (upstream `server/model_wrapper.py`): every 80 ms the
  server takes the last `decoder_context` × 80 ms of audio (default 337 → 26.96 s),
  computes Whisper's log-mel of that window (clip at window-max − 8, zero-padded
  to 3000 frames), runs encoder + decoder and takes ONE token at the last
  position. Token 93 (`~`) is **WAIT**. A repetition penalty (40) hits the
  arg-max if it is among the last five ids; a wait penalty (baseline 0) is
  subtracted from the WAIT logit, boosted (+0.6) after ten WAITs in a row
  during speech (Silero VAD > 0.8 on the newest 512 samples) and decayed (×0.3)
  toward the baseline on every emitted token. Past the window the oldest
  emitted id is dropped (`ids.pop(4)`) and the audio window slides.
- **Prompt:** `<|startoftranscript|> <|de|> <|translate|> <|notimestamps|>`
  (or `<|en|> <|transcribe|>` for ASR).

**Runtime.** The server recomputes the whole window every 80 ms (CUDA graphs on
an A100). `src/hikari.cpp` computes the same function **incrementally and
exactly**: it caches the encoder self-KV, the cross-KV and the decoder self-KV,
and each step recomputes only from the first mel frame whose *normalised*
value changed (the window max moved, the right-edge reflect pad, a slide).
Usually that is ~5 encoder frames and 2 decoder positions per step. Once the
window slides (> 26.96 s of audio) every step is a full recompute, as upstream:
learned positions restart at the window start.

**Offline** (`crispasr --backend hikari -m … -l en --tr-tl de -f talk.wav`) is
the same policy replayed over the file, plus 2 s of trailing silence
(`HIKARI_TAIL_MS`) so the lagging decoder can finish: a live microphone keeps
delivering audio, a file ends. Segment and token times are **emission** times,
not speech times. **Streaming** (`--stream`, `--mic`) drives the session
directly and prints German as it is emitted; `--stream-session` with a
`--translate-model` behind it works as for nemotron. `--vad` slices the file
first, and each slice then starts a fresh stream.

### marian

MarianMT / Opus-MT (`Helsinki-NLP/opus-mt-de-en`, `opus-mt-en-de`): 6L encoder +
6L decoder, d=512, 8 heads, FFN=2048, ~75M parameters, one translation
direction per checkpoint. `--backend marian` (alias `opus-mt`); GGUF
architecture `marian`, written by `models/convert-marian-to-gguf.py`.

**It runs in the m2m100 runtime** (`src/m2m100.cpp`) rather than a sibling.
Marian is the same BART-style skeleton — shared embedding table tied to the
output layer, sinusoidal positions, cross-attention KV cache, the same decode
loops — and what differs is read from the GGUF and is off for an m2m100 file:

| | M2M-100 | Marian |
|---|---|---|
| LayerNorm | before each sublayer, plus one after each stack | after each residual, none after the stacks (`normalize_before: false`) |
| FFN activation | ReLU | `activation_function` (swish for Opus-MT; relu and gelu are wired) |
| Positions | row `i + 2` of a table with a padding row | row `i`; sin in the first half of the vector, cos in the second |
| Logits | `E · h` | `E · h + final_logits_bias` |
| Decoder prompt | `</s>`, target-language token | `<pad>` alone; `<pad>` is a bad word and never generated |
| Tokenizer | SentencePiece BPE, one table | SentencePiece unigram for the pieces, `vocab.json` for the ids |

**Tokenizer** (`src/core/marian_tokenizer.h`). Hugging Face's `MarianTokenizer`
segments with `source.spm` and then looks each piece **string** up in
`vocab.json`; the two id spaces are unrelated. A piece SentencePiece knows and
`vocab.json` lacks is `<unk>` (`▁peoples` in opus-mt-en-de), so the GGUF carries
both tables and the runtime keeps them apart. The SentencePiece side is
reproduced in full: the model's precompiled `nmt_nfkc` charsmap (a Darts
double-array trie, embedded as a byte array), its whitespace rules, and unigram
Viterbi the way `EncodeOptimized` runs it (an `<unk>` edge only where no
one-character piece exists, runs of unknowns merged). The converter exits on
anything the runtime does not implement — a non-unigram model, byte fallback,
untied embeddings, learned positions, multi-token bad words — and the loader
refuses a Marian GGUF with a table missing. Not reproduced: the literal strings
`</s>`, `<unk>`, `<pad>` in the input are ordinary text here, special tokens in
Hugging Face.

Multi-target checkpoints (`>>fra<<` prefixes) are not tested. The path exists:
a leading `>>xxx<<` is one vocabulary token, and `-tl xxx` adds it when the
vocabulary has that exact token.

**Parity and speed**: see the translator table in `docs/streaming.md`, and
`tools/marian_parity.py` to reproduce (token ids and greedy text against
`MarianMTModel.generate(num_beams=1)`).

### foxnose-diarize

Speaker diarization via `--diarize-method foxnose` (#324), an alternative to
the pyannote path. Ported from the recipe in
[FoxNoseTech/diarize](https://github.com/FoxNoseTech/diarize); the algorithms
are standard published methods and the implementation is independent, so the
tree stays MIT (see below).

```
speech regions (the caller's segments — no separate VAD)
  -> sliding windows: skip < 0.4 s, embed whole if <= 1.8 s, else 1.2 s / 0.6 s hop
  -> WeSpeaker ResNet34-LM  ->  256-d embedding per window
  -> speaker count: cosine-p10 veto -> PCA(8) -> full-covariance GMM BIC sweep
                    -> silhouette refinement (score = sil + 0.04*log k)
  -> spectral clustering on (cos+1)/2 affinity -> spherical centroid refinement
  -> temporal smoothing: Viterbi (0.18 switch penalty) -> restore sustained runs
                         -> collapse A-B-A islands <= 1.2 s
  -> merge adjacent same-speaker turns closer than 0.7 s
```

Components: `src/wespeaker.{h,cpp}` (embedder),
`src/core/spectral_diarize.{h,cpp}` (counting + clustering),
`src/core/diarize_smooth.{h,cpp}` (temporal), `src/core/foxnose_pipeline.{h,cpp}`
(orchestration), `src/core/der.h` (the metric).

The pipeline takes its embedder as a function pointer rather than linking one
in, which keeps `core/` model-free and — more usefully — makes the whole
orchestration testable with a synthetic embedder whose speakers are known by
construction. A model-driven test cannot separate "the pipeline is wrong" from
"the embedder is weak".

**Licensing.** The WeSpeaker *weights* are CC-BY-4.0 (not Apache-2.0 as some
downstream projects state), so redistributing the GGUF requires attribution —
see `THIRD_PARTY_NOTICES.txt`. The upstream *code* is Apache-2.0 and none of it
is incorporated: `clustering.py` is a sequence of scikit-learn calls rather
than implementations, so there was nothing to translate, and what was taken is
the recipe and its tuned constants — parameters and facts, not copyrightable
expression.

**Parity.** Bit-exact agreement with scikit-learn is unachievable: its
k-means++ seeding, GMM initialisation and ARPACK eigensolver all ride its own
RNG stream. The gates are therefore known-answer unit tests (375 assertions
over 57 hermetic cases) plus DER, not label equality. Output IS deterministic
across runs — everything is explicitly seeded.

**Speaker counting uses the upstream GMM/BIC + silhouette sweep by default.**
`CRISPASR_DIARIZE_COUNT=eigengap` selects an eigengap-of-the-Laplacian
estimator instead (with row-wise affinity thresholding, without which the
dense cosine affinity puts the largest gap at k=1 and it reports one speaker
for everything). Eigengap is better on well-separated synthetic data and
cheaper, but it UNDER-counts on real speech and scores materially worse:
pooled DER over 8 VoxConverse dev files against human labels is 5.3% for
`bic` and 11.4% for `eigengap`, against upstream Python's 3.1%.

**Benchmarked accuracy.** Over 8 VoxConverse dev files against human labels
(0.25 s collar, optimal 1:1 mapping), with Silero VAD supplying speech regions
to both sides: **this port 3.18 % DER, upstream Python 3.07 %** — 0.11 points
apart, with our speaker confusion actually lower (26.5 s vs 29.0 s). Feeding
whole files with no VAD instead costs 2 points of pure false alarm (5.27 %),
which is a property of the benchmark driver, not of the diarizer: the real CLI
path takes the caller's ASR/VAD segments. With the speaker count pinned equal
on both sides the two agree with ZERO speaker confusion.

Speaker identity is consistent across slices: on the unified `crispasr_run`
path FoxNose runs in ONE global pass after transcription
(`crispasr_apply_foxnose_global`), taking the final segment list as its speech
regions, and segments spanning several speakers are then split at word-aligned
turn boundaries. Diarizing per slice cannot work — each slice clusters
independently and restarts numbering at 0 — which is the same problem the
pyannote path solves with a pre-computed posterior cache (#107).

Env gates: `CRISPASR_DIARIZE_BIC_WINDOW=1` (restrict silhouette to a window
around the BIC anchor instead of the full speaker range, which is the default),
`CRISPASR_WESPEAKER_BENCH=1`, `CRISPASR_WESPEAKER_DEBUG=1`.

### nemotron3-diar (sortformer)

Speaker diarization via `--diarize-method sortformer` (#466): NVIDIA
[Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization),
a ~100M-parameter streaming Sortformer v3. Unlike foxnose and pyannote there is
no embedder and no clustering: one network maps audio straight to a probability
per speaker per 10 ms, up to 8 speakers numbered in order of first appearance,
overlapping speech included. Weights are OpenMDW-1.1 (commercial use allowed).

```
16 kHz PCM
  -> NeMo log-mel: preemph 0.97, n_fft 512, Hann(400) centred, 128 slaney mels,
     ln(x + 2^-24), no normalisation; frames >= floor(L/160) zeroed
  -> 8x frame stacking (80 ms) -> Linear 1024 -> 512
  -> offline chunk loop (340 frames + 40 right context), each chunk prefixed by
     the Arrival-Order Speaker Cache (264) + FIFO (40) of earlier frames:
       LayerNorm -> 31 pre-LN layers (fused qkv, NEOX RoPE, 8 heads x 64,
       GELU MLP 2048) -> LayerNorm -> Linear 512 -> 192
       -> sub-pixel Conv1d 192 -> 1536, reshaped to 8 x 10 ms frames
       -> relu -> dense -> relu -> Linear -> 8 logits
  -> speaker-cache update: per-speaker frame scores (log-prob ratio, boosts for
     the latest / strong / weak frames), speaker-major top-k compression
  -> sigmoid > 0.5 per speaker = turns; ASR segments take the speaker with the
     most probability mass inside them
```

- Files: `src/nemotron3_diar.{h,cpp}` (runtime), `src/crispasr_diarize.cpp`
  (`apply_sortformer`), `models/convert-nemotron3-diar-to-gguf.py`.
- GGUF layout: the `sortformer` layout NVIDIA's NeMo-Speech.cpp reads, so
  NVIDIA's own `Nemotron-3-Diarization.q8_0.gguf` (what `--diarize-model auto`
  downloads) loads unchanged; the converter writes F32/F16 in the same layout.
- The chunk loop and cache follow transformers'
  `Nemotron3DiarizationForAudioFrameClassification` offline mode (chunk 340,
  right context 40, FIFO 40, update period 300, cache 264). Chunk sizes come
  from `nemotron3diar.offline.*` metadata, defaulting to those values.
- The probability matrix has `floor(L/160) + 1` rows; the last is padding under
  transformers' attention mask, so turns stop at
  `nemotron3_diar_n_valid_frames()`.
- Parity (`crispasr-diff nemotron3-diar`, reference
  `tools/reference_backends/nemotron3_diar.py`, Kaggle CPU): F32 and F16 give
  cos 1.000000 on mel, embeddings, logits and probabilities, and 100 % of the
  p > 0.5 decisions and the segment list match transformers on
  `samples/multispeaker.wav` and NeMo-Speech.cpp's 60 s AMI clip. NVIDIA's q8_0
  agrees on 99.91-99.99 % of decisions. Frame DER on the AMI clip (10 ms, no
  collar, overlap scored) is 29.5 % for both C++ and transformers; most of it is
  missed speech (28.3 %).
- Bench: `CRISPASR_NEMOTRON3_DIAR_BENCH=1` prints mel and per-chunk encoder
  times.
- Streaming: `nemotron3_diar_stream_{begin,push,end,free}` is a live session
  in transformers' streaming mode — the first chunk uses centred windows, later
  ones the uncentred audio span the processor cuts
  (`chunk_start = frame * hop - n_fft / 2`), the last is scored whole, and the
  cache takes `streaming_config`'s sizes (FIFO 264, update period 222; NVIDIA's
  GGUF records a NeMo-side schedule instead, so those keys are ignored). Presets
  (chunk, look-ahead) in 80 ms frames: `low_latency` (9, 4), `very_low_latency`
  (6, 2), `ultra_low_latency` (3, 1). `--sortformer-mode` /
  `CRISPASR_SORTFORMER_MODE` run a whole file through one session.
- Streaming parity (Kaggle CPU, both clips, all three presets, F32 and F16):
  mel / embeddings / logits / probabilities cos 1.000000, 100 % of decisions
  and identical segment lists vs the model card's streaming driver, and 100 ms
  pushes through the live API reproduce the one-shot rows. Frame DER on the AMI
  clip, C++ = transformers in every mode: offline 29.5 %, `low_latency` 33.5 %,
  `very_low_latency` 32.7 %, `ultra_low_latency` 33.0 %.
- Streaming cost: every chunk re-encodes the whole speaker cache + FIFO
  (264 + 264 frames) to score 9 / 6 / 3 new ones, so compute per second of audio
  grows as the chunk shrinks. On a 4-vCPU Kaggle CPU (F32) the 60 s AMI clip
  takes 8 s offline but 138 s / 202 s / 406 s in the three presets (transformers
  fp32 / MKL on the same box: ~57 s for `low_latency`), i.e. slower than real
  time: live streaming wants a GPU or a much larger CPU. NVIDIA's q8_0 on the
  CPU: 6.6 s offline, 105 s `low_latency` (decisions 99.9 % vs transformers).
- Measured optimisations (Kaggle A/B, AMI clip, `low_latency`): flash attention
  is the CPU default (exact, 162 -> 137 s); the mel FFT caches its twiddles
  (bit-identical; it was 1.2 s of the T4's 4.2 s — 14 ms per chunk); contiguous
  Q/K and an OpenBLAS/ACCEL device gave nothing and were dropped. For a live
  session that cannot keep up, `nemotron3_diar_stream_set_catchup()` /
  `CRISPASR_SORTFORMER_CATCHUP` merges the chunks that backed up into one
  forward (~one chunk's compute; +1 DER point at 8 chunks per forward).
- GPU (Tesla T4, CUDA): the 60 s AMI clip takes 0.27 s offline and 3.8 s in
  `low_latency` (F32; 46 ms per chunk, ~16x faster than real time), with the same
  parity as on the CPU. The converter keeps `encoder.pre_encode.proj` in F32:
  in streaming it projects only 13 rows per chunk, and CUDA's small-batch F16
  path otherwise flips a few borderline decisions.

### gigaam

ai-sage/GigaAM-v3 — Russian ASR. A 16-layer **rotary** Conformer encoder
(220 M params, `d_model=768`, 16 heads) with either a CTC or an RNN-T head.
Four shipped revisions of one architecture:

| revision | head | vocabulary | output |
|---|---|---|---|
| `ctc` | CTC | 33 Cyrillic chars | lowercase, unpunctuated |
| `rnnt` | RNN-T | 33 Cyrillic chars | lowercase, unpunctuated |
| `e2e_ctc` | CTC | SentencePiece 256 | punctuation + casing + ITN |
| `e2e_rnnt` | RNN-T | SentencePiece 1024 | punctuation + casing + ITN (best WER) |

One GGUF carries the head type and tokenizer kind, so a single runtime
(`src/gigaam.cpp`) serves all four.

```
Audio → log-mel (64 bins, n_fft=win=320, hop=160, center=False, htk, power=2,
                 ln(clamp(x, 1e-9)) — NO z-norm, NO pre-emphasis)
      → conv1d striding subsample: 2 x [Conv1d(k=5, s=2, p=2) + ReLU]  (4x)
      → 16 x Conformer block:
            FFN1(x0.5) -> rotary MHA -> conv(dw k=5 + LayerNorm) -> FFN2(x0.5) -> LN
      → CTC head (Conv1d k=1 + log_softmax + greedy collapse)
        or RNN-T head (Embedding + 1-layer LSTM predictor, joint enc/pred
        -> ReLU -> Linear, greedy with max 10 symbols per frame)
```

Three details are easy to get wrong and are worth stating explicitly — all
three come from reading `modeling_gigaam.py`, not from Conformer convention:

- **RoPE is applied to the block INPUT, before the Q/K/V projections.**
  `RotaryPositionMultiHeadAttention.forward` receives `x, x, x`, rotates
  `query`/`key` (which are still the raw hidden state, reshaped to
  `(T, B, n_heads, head_dim)`), and only then calls `forward_qkv`. So
  `Q = Wq·RoPE(x)`, `K = Wk·RoPE(x)`, and `V = Wv·x` — **V is projected
  from the unrotated input.**
- **The rotary base is 5000, not 10000.** `RotaryPositionalEmbedding` is
  constructed as `(d_model // n_heads, pos_emb_max_len)` against
  `PositionalEncoding.__init__(self, dim, base)`, so `pos_emb_max_len`
  lands in the `base` slot. The converter writes it out as
  `gigaam.rope_base` rather than letting the runtime re-derive it.
- **`conv.batch_norm` is a LayerNorm.** `conv_norm_type='layer_norm'`
  makes the conv module's `batch_norm` submodule an `nn.LayerNorm`, so
  its weight/bias are LN affine parameters and there are no running
  statistics to fold.

`rtt_half` is the rotate-half (NEOX) pairing over `head_dim=48`, which maps
onto `ggml_rope_ext(..., GGML_ROPE_TYPE_NEOX)` exactly. The FFN / conv /
macaron halves are shape-identical to every other Conformer in the tree, so
the weight container is `core_conformer::BlockWeights`; only the attention
differs, which is why `gigaam.cpp` has its own block builder rather than
calling the rel-pos `core_conformer::build_block`.

Batch is always 1 in this runtime, and the blueprint only builds an
attention mask when `batch > 1` — so full unmasked attention is correct and
the conv module's `pad_mask` is a no-op.

Preprocessing note: the Hann window and the mel filterbank are copied out of
the checkpoint by `models/convert-gigaam-to-gguf.py` rather than rebuilt,
which removes a whole class of window-convention and mel-normalization
scale bugs. The mel is un-normalized log-mel in roughly `[-20.7, +5]`, so
`encoder.pre.*` stays at F32 in every quant (the same reasoning as
nemotron's pre-encode, #81), and the quantizer also keeps `joint.*`,
`decoder.*` and `head.ctc.*` at source precision.

The adapter declares `sole_language() == "ru"`, so `-l auto` resolves to
Russian without downloading and running a whisper-tiny LID pass (#227), and
`CAP_PUNCTUATION_NATIVE` for every revision — not only because the `e2e_*`
ones already punctuate, but because the auto-enabled restorer (FireRedPunc)
is a Chinese/English model that injects full-width CJK punctuation into
Russian. An explicit `--punc-model` still applies.

Env gates: `CRISPASR_GIGAAM_BENCH=1` (per-stage timings),
`CRISPASR_GIGAAM_DEBUG=1`, `CRISPASR_GIGAAM_FLASH=1` (flash attention in
the encoder — opt-in until it has its own A/B),
`CRISPASR_GIGAAM_FORCE_SCALAR=1` (scalar LSTM/joint/CTC kernels instead of
the SIMD ones or cblas — same bits as SIMD, an A/B switch),
`CRISPASR_GIGAAM_QUANT_ALL=1` (quantize the heads too).

#### GigaAM-v4 (Zapformer)

ai-sage/GigaAM-v4 — Russian + English ASR on the same runtime. The mel and
both head kinds are v3's; the encoder is new. A GGUF with
`gigaam.encoder_type = "zapformer"` takes the Zapformer path (no key = v3
Conformer). The HF checkpoints carry two heads, `e2e` (punctuation, casing,
ITN) and `raw` (lowercase, unpunctuated), each with its own tokenizer; the
converter (`models/convert-gigaam-v4-to-gguf.py`) writes one head per GGUF,
so decoding, the C ABI and the diff harness are unchanged.

| revision | head | vocabulary | output |
|---|---|---|---|
| `rnnt` | `e2e` RNN-T | SentencePiece 1024 | punctuation + casing + ITN |
| `rnnt` | `raw` RNN-T | SentencePiece 1024 | lowercase, unpunctuated |
| `ctc` | `e2e` CTC | 145 characters | punctuation + casing |
| `ctc` | `raw` CTC | 60 characters | lowercase, unpunctuated |

```
log-mel → causal Conv2d frontend (time = height, mel = width):
            pad(mel ±1, time 2 left) → Conv2d 1→16 → SiLU
            → Conv2d 16→32 s2 → SiLU → Conv2d 32→64 s2 → SiLU
            → ConvNeXt (causal dw 3x3 → 1x1 64→192 → SiLU → 1x1 → +x)
            → flatten (c·15 + f) → Linear 960→768               (4x, 40 ms)
        → 3 Zapformer stacks: 4 x 768 (12 heads), 11 x 1024 (16 heads) on
          frame PAIRS (1536-wide input), 4 x 768 (12 heads)
        → RmsNorm (no weight: x·scale/sqrt(mean(x²)+eps²))
        → v3's CTC / RNN-T heads
```

What differs from the v3 block, from `modeling_gigaam.py`:

- **Stacks with a bypass.** A stack projects its input with an
  `OrthogonalLinear` (no bias; the weight is used scaled by `in^-0.5 / 0.3`),
  sums `residual_scales[i]` × every layer output into a bypass, and returns
  `input + proj^T(bypass)` — the same matrix transposed. The transposed copy
  is its own tensor (`proj_t.weight`) so the quantizer treats it as any
  other matrix; the scale is applied at runtime, not baked into the
  weights. `input_scale`, `residual_scales` and the final norm's `scale` /
  `eps` are trained scalars read from the checkpoint.
- **Layer.** `x = x0 + FF1(x0)` (no pre-norm, no ½). Queries and keys come
  from `RMSNorm(x0)` — the layer INPUT — values and two sigmoid gates from
  the FF1 output: `v·σ(g_in)` is attended, the result is multiplied by
  `σ(g_out)`. RoPE is applied to q and k after the projection, with
  interleaved pairs (`GGML_ROPE_TYPE_NORMAL`, not v3's NEOX), base 10000,
  positions restarting at 0 on every stack. The outer stacks then run a
  convolution module (`u, gate = in(x)`; depthwise k=5 over `u` plus the
  mean of `u` over the chunk times a learned vector; `·σ(gate)`; SiLU;
  Linear) and FF2; the middle stack has neither. The layer output is
  `RMSNorm(x0 + 0.25·(x − x0))`.
- **Odd frame counts.** The middle stack needs an even number of frames, so
  an odd count gets one zero frame. That frame is not an attention key, is
  zeroed before the depthwise convolution and the mean (whose denominator is
  the number of real frames) and before the frame pairing, and is dropped at
  the end — the encoder output keeps it and the caller reads the first
  `T_enc` frames.

`gigaam_n_layers()` returns the number of stacks for v4, and
`gigaam_run_encoder_dump()` captures the frontend output and each stack's
output, so `crispasr-diff gigaam` compares v4 per stack.

#### GigaAM-Multilingual-v2

ai-sage/GigaAM-Multilingual-v2 — 21 languages (ru en kk ky uz be fr es ba ka
hy ro tk az tg de it nl pl pt tt), RNN-T `e2e` / `raw` heads (SentencePiece
4026 / 2026), converted by the same `models/convert-gigaam-v4-to-gguf.py`
(`--revision rnnt`). It is the v4 encoder grown (stacks 7 x 1024, 12 x 1280
on frame pairs, 6 x 1024; 64-wide heads; frontend channels 16/64/128; a
convolution module and FF2 in every stack, kernel 3 in the middle one) with
three additions, read off `modeling_gigaam.py` of that repo:

- **Shifted Swish.** The config has no `activation`, so the constructor
  default "swish" applies: `SwishL(x) = silu(0.6395·x − 2.0870) − 0.0210·x +
  0.2303` in the ConvNeXt block, `SwishR(x) = silu(0.6832·x − 0.3160) −
  0.0129·x + 0.1332` everywhere else. The GGUF says
  `gigaam.zap.activation = "swish"`; without the key it is SiLU, so v4 GGUFs
  are unchanged.
- **Language input.** A hint becomes a weight vector over 32 slots (slot 0 =
  `auto`, slot i + 1 = language i): one language gets weight 1, a mixture
  such as `ru-en` splits it equally. The embedding is that vector times a
  32 x 128 table, computed on the host per hint. It conditions the encoder
  twice: **FiLM** after layers 3, 7, 11, 15, 19, 23 (global index across the
  stacks, before the stack's bypass sum), `x·(1 + γ) + β` with
  `[γ; β] = W·emb + b`; and **late fusion** after the final RmsNorm,
  `enc + Linear(ReLU(Linear([enc ; emb])))` (1152 → 2048 → 1024), which is
  what the heads see. Tensors: `lang.embedding.weight`, `lang.film.<layer>.*`,
  `lang.fusion.{in,out}.*`, all F32; codes in `gigaam.lang.codes`.
- **Decoding** emits at most 3 symbols per frame (`max_symbols_per_step`,
  `gigaam.max_symbols`), against 10 for v3 / v4.

The hint is `-l` in the CLI (`auto` by default, which is the model's own
slot, so no external language ID runs), the per-call or sticky language of a
session, or the request's `language` on the server. Parts are
case-insensitive and `kz` is the checkpoint's alias of `kk`. A part after the
first that is not a language of the checkpoint but looks like a region
subtag (two letters or three digits) is dropped — `en-US` means `en`,
`pt-BR` means `pt`, `es-419` means `es` — where `modeling_gigaam.py` would
raise; a region that is also a language code (`fr-be`, `ru-kz`) stays a
mixture, as in the reference. Any other unknown code is an error.

### paraformer

FunASR Paraformer-zh — non-autoregressive (single-pass decode). 220M
params, character-level tokenizer (8404 vocab), primarily Mandarin
Chinese + English.

```
Audio → Kaldi fbank (80 mel) → LFR(7,6) → CMVN → 50 SANM encoder blocks
      → CIF predictor (Conv1d + sigmoid → fire-when-alpha≥1.0)
      → 16 NAR decoder blocks (FFN → FSMN → cross-attn)
      → decoders3 post block → after_norm → output_layer → argmax
```

Key architectural points:
- Encoder reuses `core_sanm::build_block()` (shared with funasr + sensevoice)
- Decoder block order is **FFN → FSMN → cross-attn** (not the typical self-attn → cross-attn → FFN)
- FSMN = depthwise conv (no Q/K/V self-attention in the decoder)
- CIF predictor is CPU-only (sequential accumulation loop)
- Output: character sequence with `@@` BPE continuation markers; space insertion between consecutive Latin-script word tokens

F16 (421 MB), Q4_K (123 MB), Q8_0 (227 MB) at `cstr/paraformer-zh-GGUF`.
All three produce byte-identical transcripts on Chinese + English test clips.

### funasr / fun-asr-mlt-nano

FunAudioLLM Fun-ASR-Nano-2512 — 70 SANM encoder blocks + 2-block
Transformer adaptor + Qwen3-0.6B LLM AR decoder. Uses the same SANM
encoder primitive as paraformer + sensevoice (`core_sanm::build_block`).
ChatML prompt template; audio embedded at `<|startofspeech|>` slot.

### sensevoice

FunAudioLLM SenseVoice-Small — encoder-only multi-task ASR. Same 70-block
SANM encoder as funasr, but paired with a CTC head (25K SentencePiece
vocab) instead of an LLM. One forward pass emits transcript + language
ID + audio-event tags. Non-autoregressive, 15× faster than
Whisper-Large.

Upstream also emits an emotion tag in the same annotation prefix. CrispASR
parses it only to strip it from the transcript and then discards it — see
[`eu-ai-act.md`](eu-ai-act.md#41-emotion-recognition--removed-not-gated).

### madlad

T5 encoder-decoder (12L+12L, d=2048, gated-GELU FFN, RMSNorm, bucketed
relative-position bias) + SentencePiece (256K vocab). Target language
specified as `<2xx>` input prefix. Tokens match Python SentencePiece
bit-by-bit; output matches HF reference.

### melotts

[myshell-ai/MeloTTS](https://github.com/myshell-ai/MeloTTS) VITS2
architecture (~52M params, MIT). Text encoder (6-layer relative-position
transformer with speaker conditioning at layer 2) → dual duration predictor
(SDP spline flows + deterministic DP, blended via sdp_ratio) →
TransformerCouplingBlock flow (4 blocks × 3 transformer layers) → HiFi-GAN
vocoder (5 upsample stages) @ 44.1 kHz. Built-in English G2P via embedded
CMU dictionary (129k entries) + rule-based LTS fallback for OOV words.
4 English speakers (US, BR, India, AU).

BERT conditioning loads a companion bert-base-uncased GGUF via
`melotts_load_bert()`. It runs the first 10 layers, matching the original full
BERT's `hidden_states[-3]`, then expands features using the original word/phone
alignment and projects 768→192 features into the text encoder. Managed Melo V2
downloads select the qualified F16 companion (238 MB) under the canonical
`bert-base-uncased.gguf` filename, pinned to the same immutable revision as the
Melo checkpoint. BERT is Apache-2.0 independently of Melo's MIT license; see
THIRD_PARTY_NOTICES.txt. Explicit companion paths remain supported.

The full current application passes the unchanged four-case speech/speaker
matrix on CPU and T4 CUDA with actual Session/C ABI and CLI companion discovery.
[CPU evidence](historical/openvoice-full-f16-cpu-accepted-2026-10-29.json) and
[CUDA evidence](historical/openvoice-full-f16-cuda-accepted-2026-10-29.json) retain exact model
hashes and scope. The older Q4 BERT profile fails the fixed content controls and
is not the managed default. This qualification does not cover Melo V3.

### piper

[rhasspy/piper](https://github.com/rhasspy/piper) VITS architecture (~60M
params, Apache-2.0). Text encoder (TextConv + Transformer) → flow-based
decoder → HiFi-GAN vocoder @ 22 kHz. Uses espeak-ng for phonemization.
Single speaker per model. Lightweight, fast inference.

### indextts

IndexTTS-1.5: GPT-2 AR (24L, 1280-d) mel-code generator + BigVGAN
vocoder. Designed for Chinese + English. Zero-shot voice cloning from
any reference WAV. Two GGUFs: GPT AR model + BigVGAN vocoder.

### outetts

OuteTTS: OLMo-0.5B LM backbone AR codec-token generator +
WavTokenizer codec (CC BY 4.0). Generates speech tokens
autoregressively, decoded to PCM by the WavTokenizer.

### voxcpm2-tts

VoxCPM2: Qwen2-2B backbone + flow matching + BigVGAN @ 48 kHz. Two-stage:
AR text-to-semantic-tokens via the Qwen2 LM, then flow matching
continuous diffusion + BigVGAN vocoder. Zero-shot voice cloning from
reference WAV. Output is 48 kHz, decimated to 24 kHz for the standard
CrispASR TTS pipeline.

### voxcpm2-vae

The standalone VoxCPM2 AudioVAE backend exposes the model's causal VAE as a
speech-to-speech upscaler. Its encoder consumes 16 kHz mono PCM with rates
`[2, 5, 8, 8]` (640x downsampling); its sample-rate-conditioned decoder uses
rates `[8, 6, 5, 2, 2, 2]` (1920x upsampling), producing 48 kHz mono PCM.
The output is cropped to exactly three times the 16 kHz input sample count.
One call is capped at 960,000 input samples (60 seconds) before graph or
activation allocation: the convolutional working set grows linearly but can
still reach several GiB. Split longer audio, or override the cap with
`CRISPASR_VOXCPM2_VAE_MAX_SAMPLES` when sufficient RAM/VRAM is available.

`voxcpm2-vae` has its own opaque context, backend handle, weight buffers,
allocators, and reconstructed-weight caches. It can therefore coexist with a
full `voxcpm2-tts` context without sharing live model state. Internally, both
contexts call the same VAE graph implementation so fixes to the codec math do
not need to be duplicated.

The selective loader accepts either a full VoxCPM2 GGUF or an AudioVAE-only
GGUF, but allocates only `vae.*` tensors. A VAE-only conversion is smaller and
auto-detects through `general.architecture = "voxcpm2-vae"`:

```bash
python models/convert-voxcpm2-to-gguf.py \
  --input openbmb/VoxCPM2 \
  --output voxcpm2-vae-f32.gguf \
  --vae-only
crispasr -m voxcpm2-vae-f32.gguf -f input.wav \
  --s2s --s2s-output upscaled.wav
```

When using a full VoxCPM2 GGUF, select the component explicitly with
`--backend voxcpm2-vae`; automatic detection of a full model intentionally
continues to choose `voxcpm2-tts`.

### cosyvoice3-tts

CosyVoice3 0.5B (FunAudioLLM, Apache-2.0): three-stage pipeline — Qwen2-0.5B
AR speech-token LM → DiT-based conditional flow matching (10-step Euler ODE) →
HiFT vocoder (NSF + iSTFT) @ 24 kHz. Supports 9 languages + 18 Chinese
dialects. Zero-shot voice cloning via baked voice packs. Three separate GGUFs:
LLM, flow, HiFT.

### kugelaudio

KugelAudio-0-Open (MIT, 23 languages): hybrid AR + diffusion TTS based on
VibeVoice. Qwen2.5-7B language model (28L, 3584d, GQA 28/4) generates
constrained tokens; on `speech_diffusion` token, a 4-layer DiT prediction
head (AdaLN + SwiGLU, v-prediction) runs 20-step SDE-DPMSolver++ with
cosine beta schedule to produce 64-dim acoustic latents. An acoustic VAE
decoder (6-stage ConvNeXt with depthwise conv mixer, transposed-conv
upsample ratios [8,5,5,4,2,2] = 3200×) converts latents to 24 kHz mono
PCM. Pre-encoded voice embeddings (acoustic connector: FC1→RMSNorm→FC2)
inject speaker identity into the LM input sequence.

### f5-tts

F5-TTS: DiT (Diffusion Transformer) for flow-matching text-to-speech.
Converts text + reference audio to mel spectrograms via ODE-based diffusion
(typically 32 Euler steps), then vocodes with a shared vocoder. Zero-shot
voice cloning.

### fireredtts3

FireRedTTS3 (FireRedTeam/FireRedTTS3, Apache-2.0): zero-shot in-context voice
cloning over CONTINUOUS speech representations rather than discrete codec
tokens. A Qwen3-1.7B backbone (28L, d=2048) runs over 64-d 25 Hz latents
produced by RedAE, with an 8-layer PatchEncoder on the prompt side and an
11-layer DiT flow head that denoises the next latent window. RedAE is a Qwen3
autoencoder (18L encoder + 4L CLS downsample, 18L decoder, d=896, sliding
window 64) whose Vocos-style ISTFT head reconstructs 24 kHz mono. Speaker
identity comes from a CAM++ 512-d x-vector projected separately into the LLM
(`spk_proj_llm`) and the DiT (`spk_proj_dit`).

Cloning is `--voice ref.wav --ref-text "<transcript>"`; the transcript is
auto-transcribed when `--ref-text` is absent. Without `--voice` a default
English prompt baked into the core GGUF is used.

**The DiT flow head must stay F16** — `crispasr-quantize` quantizes only the LLM
backbone, the same constraint dots-tts has.

Parity against the reference (kernel `${KAGGLE_ACCOUNT}/crispasr-fireredtts3-validate`):
`penc_prompt`, `prefill_embeds`, `llm_prefill_out`, `stop_scores`,
`latents_gen` and `dec_hidden` all at cos 1.000000, `gen_audio` 0.999999,
`spk_llm` 1.000000, `spk_dit` 0.999991, `spk_emb` 0.999452.

Two notes worth keeping, because both cost time:

- **The CAM++ speaker path was the last thing to converge, and the bug was not
  in this backend.** `spk_emb` sat at cos 0.268 with magnitude 1.67x until a
  shared `seg_pooling` defect was fixed (`src/core/campplus_segpool.h`): the
  partial tail window of `avg_pool1d(k=100, ceil_mode=True)` was divided by the
  kernel size instead of by its own width. Feeding the stage the REFERENCE
  fbank is what localised it — bad output from known-good input indicts the
  network, not its input.
- **`campp_fbank` sits at cos 0.997589 by design, gated at 0.995.** That
  residual is the resampler, not a fbank convention error: we reach 16 kHz with
  `core_audio::resample_polyphase`, the reference uses
  `torchaudio.functional.resample`, and one clip through both into the
  IDENTICAL kaldi fbank gives cos 0.998250. int16 scaling was tested and ruled
  out (it costs cos 0.952). The cost downstream is 0.0005 of embedding cosine.

### lfm2-audio

LiquidAI LFM2.5-Audio (LFM Open v1.0, 1.5B): end-to-end multimodal
ASR + TTS + speech-to-speech in a single model.

**ASR path:** 16 kHz mono PCM → 128-mel NeMo-style spectrogram (slaney
filterbank, ln + per-feature-z normalization) → 17L FastConformer encoder
(512-dim, 8 heads, rel-pos attention, dw-striding 8× subsampling) → audio
adapter MLP (LayerNorm → Linear(512→2048) → GELU → Linear(2048→2048)) →
16L LFM2 hybrid backbone (2048-dim, 10 ShortConv + 6 GQA attention layers,
SwiGLU FFN, RoPE θ=1M, QK layernorm) → greedy text decode via tied
embed_tokens weight.

The LFM2 backbone interleaves two layer types:
- **ShortConv** (10 of 16 layers): depthwise causal conv1d (kernel=3) with
  gated in/out projections. `BCx = in_proj(h)`, `Bx = B * x`, conv(Bx),
  `y = C * conv_out`, `out = out_proj(y)`. Conv state cache stores last
  K-1=2 Bx columns per layer for incremental decode.
- **GQA attention** (6 of 16 layers): 32 query heads, 8 KV heads, head_dim=64.
  Per-head QK RMSNorm before RoPE. Flash attention with explicit causal mask.
  Standard F16 KV cache for incremental decode.

Layer types follow the pattern `ccaccaccacacacac` (c=conv, a=attn).

**ASR prompt:** "Perform ASR." (English model) or "Perform ASR in japanese.",
then the audio as the user's turn and an opened assistant's turn.

**TTS path:** text tokenized via BPE (the published GGUFs have no merges; they
are recovered from the order of the vocabulary, `core_bpe::merges_from_vocab`)
→ sequential generation (text until `<|audio_start|>`, then audio until code
2048 in the first codebook; temperature 0.8, top-k 64) → depthformer (6L transformer,
1024-dim, fused QKV, 8-codebook Mimi code generation) → ISTFT detokenizer
(separate 8L LFM2 512-dim + Linear(512→1282) + ISTFT → 24 kHz PCM).
The detokenizer loads from a companion `*-detokenizer.gguf`.

**Speech-to-speech:** combines the ASR conformer encoder (audio input) with
interleaved generation (6 text tokens, then 12 audio frames; 9 in the Japanese
model; temperature 1.0, top-k 4 for the audio). System prompt:
"Respond with interleaved text and audio."

GGUF: single file for the main model (encoder + backbone + depthformer + Mimi
codec + audio embedding) + companion detokenizer. Quantization: Q5_K
recommended for EN, Q4_K for JP. crispasr-quantize keeps encoder, adapter,
embeddings, and Mimi codec at F16; only backbone + depthformer layers quantized.

Variants: English (`LiquidAI/LFM2.5-Audio-1.5B`) and Japanese
(`LiquidAI/LFM2.5-Audio-1.5B-JP`).

### lfm3-audio

LiquidAI LFM3-Audio-2B (#743; LFM Open License v1.0 — commercial use only
below US$10M annual revenue): speech in, text out. Port in progress; the
interface contract and blueprint facts are in
[`docs/lfm3-audio/PLAN.md`](lfm3-audio/PLAN.md).

**ASR path:** 16 kHz mono PCM → 128-mel log10 spectrogram (25 ms Hann /
10 ms hop, slaney filterbank, `(x + 4) / 4`) → 3× stride-2 Conv2d
downsampler (8 mel frames → 1 token) → 17L LFM2 hybrid encoder (768-dim,
short-conv + causal sliding-window-32 GQA) → LayerNorm/GELU projector →
24L LFM3 backbone (2048-dim, short-conv K=7 + full / sliding-256 GQA with
QK-RMSNorm, zero-tail partial RoPE, per-head sigmoid output gate, sandwich
norms) → tied lm_head, greedy decode. GGUF architecture `lfm3audio`.

**Prompting:** the model is steered only by its system prompt.
`-l <code|name>` becomes `Perform ASR in <English name>.`
(`lfm3_audio_asr_prompt()`: ar, da, de, el, en, fi, fr, he, it, ja, ko, nl,
pl, pt, es, sv, tr, zh); `-l auto` (the default) becomes `Perform ASR.` and
the model identifies the language itself, so the CLI runs no external LID
(`CAP_LANGUAGE_DETECT`). `--ask "<instruction>"` (session: `set_ask`)
replaces the system prompt outright. Output is punctuated and cased, so the
FireRedPunc auto pass is suppressed (`CAP_PUNCTUATION_NATIVE`). No
timestamps or diarization. Speech output (LiquidCodec + MaskGIT depth
decoder) is not implemented yet.

GGUF: [`cstr/lfm3-audio-2b-GGUF`](https://huggingface.co/cstr/lfm3-audio-2b-GGUF)
(`-m auto` downloads Q4_K; Q8_0 / F16 via `--model-quant`). Diff harness:
`crispasr-diff lfm3-audio model.gguf ref.gguf audio.wav` judges every stage
of `lfm3_audio_run_staged()`, token-id stages exactly.

### nemotron

NVIDIA Nemotron-3.5-ASR-Streaming (NVOML, 600M): cache-aware streaming
FastConformer + RNN-T. First truly streaming-native ASR backend — processes
audio in fixed-size chunks with per-layer state caching.

**Architecture:** 16 kHz mono PCM → 80-mel NeMo spectrogram (no normalization)
→ causal 4× conv subsampling (pre-encode, asymmetric padding) → 24L
Cache-Aware FastConformer (1024-dim, 8 heads, chunked_limited attention
with rel-pos bias, depthwise conv kernel=9) → language prompt kernel
(39 langs, one-hot conditioning) → 1L LSTM predictor → joint network →
RNN-T decode with greedy (default), beam search (`--beam-size N`), or
MAES (`CRISPASR_NEMOTRON_MAES=1 --beam-size N`).

**Streaming:** gated by `CRISPASR_NEMOTRON_STREAMING=1`. Per-layer caches:
- `cache_last_channel`: post-FFN1 output (up to L=56 frames), used as K/V
  context for asymmetric attention (Q from new frames only)
- `cache_last_time`: last K-1=8 frames of post-GLU signal before depthwise
  conv, prepended instead of zero-padding (NeMo's `CausalConv1D.update_cache`)

Four attention context presets (`CRISPASR_NEMOTRON_CONTEXT_PRESET=0..3`)
trade latency for accuracy: 160ms/7.67% WER to 1120ms/6.93% WER.

GGUF: `cstr/nemotron-3.5-asr-streaming-0.6b-GGUF`. F16 + Q4_K produce
identical text. Pre-encode weights kept at F32 in the GGUF (F16 causes
1.56 max accumulation error across the 4352-dim projection).
Auto-download: `-m auto --backend nemotron`.

### bark

Suno Bark (MIT, ~400M): three-stage GPT-2 pipeline — text → semantic tokens
(12L, 1024-d) → coarse acoustic tokens (12L, 1024-d) → fine acoustic tokens
(12L, 1024-d) → EnCodec decoder @ 24 kHz. All sub-models packed into one
GGUF with selective Q4_K quantization. Speaker conditioning via `.npz`
voice prompts.

### tada

HumeAI TADA-3B-ML (`HumeAI/tada-3b-ml`). Two GGUFs: backbone talker + codec.

- **Backbone**: Llama-3.2-3B (28L, 3072-d, 24 heads, 8 KV heads, RoPE, SwiGLU,
  RMSNorm). Token embeddings extended with `acoustic_proj`, `mask`, `time_start`,
  and `time_end` step-embedding tensors for per-token conditioning.
- **FM head**: 4-layer SwiGLU + AdaLN transformer with sinusoidal time embedding.
  Uses an Euler ODE solver (flow-matching) to diffuse a noise vector into a
  per-token acoustic vector conditioned on the backbone hidden state.
- **Codec**: 6-layer local-attention transformer + DAC-style upsampler → 24 kHz
  mono PCM.
- **Special**: 1:1 text-to-acoustic alignment — every text token maps to exactly
  one acoustic vector (no duration predictor, no length regulator). BPE tokenizer
  (tiktoken GPT-2 byte-level vocab).
- **Voice cloning**: reference audio is encoded via the codec and prepended as a
  prompt to the backbone KV cache.

Models: `HumeAI/tada-3b-ml` (backbone Q4_K ~2.2 GB) + companion codec GGUF
(~1 GB). Pass `--codec-model <codec.gguf>`.

#### tada-encoder (voice reference creation)

The encoder pipeline converts audio + transcript → aligned acoustic features
for voice cloning. Ported to C++ in `src/tada_encoder.{h,cpp}`:

- **Aligner**: wav2vec2-large (24L, 1024-d, 16 heads) fine-tuned with 128K-class
  CTC head (Llama-3.2 tokenizer vocab). Resamples 24kHz→16kHz internally. Outputs
  frame-level logits → DP alignment algorithm → `token_positions` + `token_masks`.
- **WavEncoder**: DAC-style strided conv encoder. Conv1d(1→64, k=7) → 4×
  EncoderBlock (strides [6,5,4,4], Snake1d activations, weight-normed convs,
  3× ResidualUnit per block with dilations 1,3,9) → Snake1d → Conv1d(1024→1024).
  Total 480× downsample: 24kHz → 50Hz.
- **LocalAttentionEncoder**: 6-layer transformer, 1024-d, 8 heads, head_dim=128,
  RoPE (θ=10000), GELU FFN (4096), v2 segment attention mask, post-norm. Input
  augmented with `pos_emb(token_masks)` (Embedding(2, 1024)).
- **hidden_linear**: Linear(1024→512).
- **Post-processing**: zero non-token frames, add Gaussian noise (std=0.5),
  gather at token positions, normalize by (mean=0, std=1.5).

GGUFs at [cstr/tada-encoder-GGUF](https://huggingface.co/cstr/tada-encoder-GGUF):
`tada-encoder-f16.gguf` (178 MB, shared encoder) + `tada-aligner-en.gguf`
(1.1 GB, wav2vec2-large + CTC head, loaded by `wav2vec2_load()`).

### mini-omni2

gpt-omni/mini-omni2 (`gpt-omni/mini-omni2`). Multimodal speech model
supporting ASR, TTS, and speech-to-speech.

- **Audio encoder**: Whisper-small (80 mel, 12 layers, 768-d, 12 heads,
  sinusoidal positional embedding, LayerNorm with bias, GELU FFN).
- **Adapter**: whisperMLP (SwiGLU gate: `fc_1(768,4864)`, `fc_2(768,4864)`
  → `silu(fc_1) * fc_2` → `proj(4864,896)`). No bias (config.bias=false).
- **LLM**: Qwen2-0.5B (896-d, 24 layers, 14 heads, 2 KV heads, GQA 7:1,
  RoPE theta=1M, SwiGLU, RMSNorm eps=1e-6, QKV bias, no O/FFN bias).
- **8-stream architecture**: 7 audio streams (SNAC codebooks, layershifted)
  + 1 text stream, all embedded and averaged. Audio features replace pad
  positions in streams 0-6 only (not text stream 7).
- **Audio streams**: stream i lags i steps behind the first; the first i + 1
  steps of stream i carry no code (`core/mini_omni2_codes.h`). The last stream
  ends the reply with id 4096, behind the codec's 4096 codes.
- **Modes**: ASR uses `_asr` token (151940) for pure transcription. S2S
  uses `_answer_a/_answer_t` for conversational audio response. TTS uses
  text-only input with `_answer_a/_answer_t`.
- **Audio output**: 7-stream SNAC tokens deinterleaved to 3 codebooks
  (c0: stream 0, c1: streams 1+4, c2: streams 2+3+5+6) → SNAC 24kHz
  decoder (separate GGUF, `hubertsiuzdak/snac_24khz`).
- **Vocab**: text 152000 + 7x audio 4160 = 181120 padded. Tied word
  embeddings (lm_head = token_embd).

Models: single GGUF (F16 ~1.6 GB) converted from `lit_model.pth` + `small.pt`.
For TTS/S2S, also needs SNAC codec GGUF (`--codec-model snac-24khz.gguf`).

### sidon

SaruLab Sidon v0.1 is a multilingual speech-restoration model exposed through
the existing speech-to-speech API. It removes noise and reverberation and
restores bandwidth while preserving speaker identity.

- **Frontend:** SeamlessM4T / w2v-BERT 2.0 log-mel extraction, stored with the
  exact window and mel-filter constants in the GGUF. Input is 16 kHz mono.
- **Predictor:** the first eight w2v-BERT 2.0 encoder layers with Sidon's LoRA
  deltas merged by `models/convert-sidon-to-gguf.py`. Relative position
  attention produces continuous 1024-d features.
- **Decoder:** a five-block DAC decoder with upsampling ratios `[8, 5, 4, 3,
  2]`; no RVQ lookup is needed because the predictor emits continuous DAC
  features directly. Output is 48 kHz mono PCM.
- **Execution:** CPU, CUDA, and Vulkan. The Vulkan graph decomposes affine
  normalization and relative-position gather operations into supported GGML
  primitives; both predictor and DAC execute fully on Vulkan.
- **Input padding:** inference prepends one predictor frame of context and
  appends 1.5 s of lookahead, then crops both back off. Without the lookahead
  the predictor's boundary response reaches the DAC directly and the last
  ~12 ms of every clip is a full-scale click (on `samples/jfk.wav` it is the
  peak sample of the whole file). The leading pad is a *whole* predictor frame
  because the front end decimates raw mel frames by 2 taking even indices — a
  half-frame pad would change which mel frames the predictor sees. Both pads
  are cropped; dropping only the tail leaves the result delayed and truncates
  the same amount of real audio. Set `CRISPASR_SIDON_LOOKAHEAD=0` to disable
  the padding (A/B, and for reproducing pre-padding reference dumps). The
  lookahead consumes ~75 frames of the input-duration cap.

- **Length behaviour (measured 2026-09-13, #431).** Parity with upstream is FLAT
  in input length — our predictor handoff scores 0.994 / 0.997 / 0.997 / 0.997
  against the reference at 11 / 30 / 50 / 62 s. But the model's own restoration
  quality is NOT flat: an ASR roundtrip over the 62 s output is markedly worse
  than over the 11 s one, on the faithful path. Since we match the reference at
  0.997 throughout, that degradation is SIDON'S behaviour, not a port defect —
  do not chase it as one.

  Corollary worth knowing before optimising: windowing the predictor makes ASR
  transcripts of long audio look better while moving AWAY from the reference
  (0.991 / 0.987 / 0.974 at 30 / 50 / 62 s, worsening with each added window).
  It was tried and removed. Unlike the DAC's chunking — exact because the
  decoder is fully convolutional with cores sized by `dac_receptive_frames()` —
  attention has no receptive field, so no amount of context makes a windowed
  core exact.

  The input cap is therefore a MEMORY bound only. It derives from
  `CRISPASR_SIDON_MEM_BUDGET_MB` (default 4096) via the measured anchor above,
  giving ~4000 frames (~78 s). Attention grows as O(T^2), so a 54-minute
  recording needs ~1.5 TiB for the relative index alone — splitting very long
  audio is inherent, not a limitation of this implementation.

- **Parity against upstream (measured 2026-09-12).** The predictor handoff
  matches the upstream TorchScript reference at **cos 0.994072** on
  `samples/jfk.wav`, at frame offset **1** (exactly the documented `lead_frames`
  lead-in) with magnitude ratio **1.0003**. Reproduce with
  `CRISPASR_SIDON_DUMP_HANDOFF=<path>` against `predictor_feats` in
  `sidon-ref.gguf` (built by `tools/reference_backends/sidon_ref_dump.py`);
  ours carries 625 frames to the reference's 549, the 76-frame difference being
  the lead + 1.5 s lookahead pad, so ALIGN BEFORE COMPARING or an offset reads
  as a divergence.

  Two cautions that cost time when they were not written down:
  - **Do not judge this port by waveform cosine.** The same run scores only
    **0.63** against `sidon-ref-48k.wav` at near-zero lag while the RMS ratio is
    0.979 — a 0.994 → 0.63 drop across a neural decoder is a phase difference,
    not an error. The reference dumper's own docstring reaches for "ASR
    round-trip / corr" for exactly this reason.
  - **No parity figure existed before this line.** The reference dumper and the
    reference GGUF were committed months earlier, but nothing recorded what the
    port scores against them, so there was no baseline a regression could fail
    against. If you change the predictor, re-measure and update this number.

- **Working memory:** two independent bounds, each measured at `T≈2825`
  (~55 s) with `sidon-v0.1-q8_0` on Metal. Use `CRISPASR_SIDON_DEBUG=1` to
  print the per-stage scheduler workspace; process RSS is *not* a usable proxy
  because Metal compute buffers are not attributed to the process footprint.

  - *Predictor* — relative-position logits are evaluated once per clipped
    distance bucket rather than expanding `distance_w` to `[head_dim, T, T]`:
    **3064 → 2042 MiB**. `CRISPASR_SIDON_RPE` selects the formulation:
    `bucket-direct` (default), `bucket` (same algebra, builds the gather
    index's head dimension with an in-graph `REPEAT`), or `expand` (the legacy
    expansion, which also retains the Vulkan-specific `mul_mat` batching
    branch). All three are algebraically identical and produce identical ASR
    transcripts; they differ only in float summation order.
  - *DAC* — decoded in bounded cores with the decoder's exact latent
    receptive field, then cropped: **4491 → 787 MiB**. The receptive field is
    derived from the decoder config (`dac_receptive_frames()`), not tuned.
    `CRISPASR_SIDON_DECODER_CHUNK_FRAMES` sets the maximum core size (default
    512); `0` decodes the whole utterance in one graph. Cores are spread
    evenly over the fewest chunks that fit the budget — with a fixed core size
    a `T` just past a multiple leaves a final window that is nearly all
    context (at `T=625`, core 256 decoded 840 frames for 625 frames of audio).
    Chunked output is **bit-exact** against the whole-utterance decode, which
    the live test asserts.

  The predictor remains global-attention and retains the existing
  input-duration safety cap.

The CLI auto-detects `general.architecture = "sidon"` and exposes `CAP_S2S`:

```bash
crispasr -m sidon-v0.1-f16.gguf -f input.wav --s2s --s2s-output restored.wav
```

The C/Python session API accepts non-16 kHz input after setting the PCM sample
rate; the unified S2S dispatch performs polyphase resampling before inference.

To reproduce the F16 GGUF from the upstream base model and released Sidon raw
weights:

```bash
huggingface-cli download facebook/w2v-bert-2.0 --local-dir models/w2v-bert-2.0
huggingface-cli download sarulab-speech/sidon_raw_weight --local-dir models/sidon_raw_weight
python models/convert-sidon-to-gguf.py \
  --base models/w2v-bert-2.0 \
  --sidon models/sidon_raw_weight \
  --output models/sidon-v0.1-f16.gguf \
  --dtype f16
```

### reazonspeech

ReazonSpeech NeMo v2 (reazon-research, Apache-2.0): 619M-param Japanese
FastConformer-RNNT ASR model trained on the ReazonSpeech v2.0 corpus.

```
Audio → 80 log-mel (n_fft=512, Hann, per-feature z-norm)
      → dw_striding 8× subsampling (5× Conv2d + Linear)
      → 24 FastConformer blocks (rel_pos_local_attn, window=[128,128], 1 global token)
      → RNNT joint network (enc→640, pred→640, ReLU, →3001)
      → 2-layer LSTM predictor (embed(3001,640) + LSTM(640,640)×2)
      → RNNT greedy decode (n_tdt_durations=0)
```

Key architectural points:
- Reuses the `parakeet` runtime entirely — same GGUF arch tag, same C runtime
- **Local attention** (`self_attention_model: rel_pos_local_attn`): each position
  attends only to [q-128, q+128] plus 1 global token at position 0. Implemented
  via an additive (T,T) mask in `core_conformer::build_block()`. For audio shorter
  than ~20s (T_enc < 257), the window covers the full sequence = full attention.
- **Pure RNNT** (no TDT duration head): `n_tdt_durations=0` triggers the dedicated
  `parakeet_rnnt_decode()` / `parakeet_rnnt_beam_decode()` paths.
- **Quantization**: RNNT joint network is structurally sensitive to quantization
  noise (blank/non-blank argmax can flip). `crispasr-quantize` keeps
  `joint.*` and `decoder.embed.*` at source precision for RNNT models by default
  (override with `CRISPASR_PARAKEET_QUANT_ALL=1`). Q8_0 (704 MB) is the recommended
  deployment quant; Q4_K (455 MB) works with the RNNT protection rule.
- 3000-token SentencePiece unigram vocabulary, Japanese only.
- **Parity**: transcript-identical to upstream NeMo Python / `reazonspeech`
  package on gTTS Japanese test audio (verified on Kaggle, 2026-06-28).

Models at `cstr/reazonspeech-nemo-v2-GGUF`: F16 (1240 MB), Q8_0 (704 MB), Q4_K (455 MB).

### phonon2

Fermion Research Phonon-2 is an English-only Parakeet TDT v3 derivative:
128-bin mel, 8× subsampling, 24 FastConformer layers (width 1024, 8 heads,
FFN 4096, convolution kernel 9), two 640-unit predictor LSTMs, and a
640-unit ReLU joint with blank 8192 and five duration classes.

Its five-value/int6 transport is independently expanded by the Parakeet
converter; the resulting GGUF keeps `general.architecture=parakeet`. Runtime,
CMake library linkage, quantizer rules, stage APIs and session setters are
shared with Parakeet. `--backend phonon2` and the C ABI's explicit `phonon2`
alias reach that same engine; automatic C ABI detection reports `parakeet`.
CLI model metadata supplies English as the sole language, avoiding redundant
Whisper LID even after renaming. Native punctuation is advertised.

See [conversion, validation and downloads](phonon2.md). Scheduler node traces
use `CRISPASR_SCHED_PROFILE=1`; `CRISPASR_PARAKEET_BENCH=1` gives pipeline-stage
measurements. Profile runs must be separated from uninstrumented benchmarks.

### parakeet-ultra / parakeet-redux

moondream's `parakeet-ultra` and `parakeet-redux` (CC-BY-4.0, #454) are the
stock parakeet-tdt-0.6b-v3 architecture, published in transformers'
`ParakeetForTDT` format instead of as a `.nemo`. They run on the unmodified
`parakeet` backend. All the work is in `models/convert-parakeet-to-gguf.py
--hf`:
- it maps HF tensor names onto the NeMo-derived GGUF layout;
- it synthesises NeMo's featurizer (librosa Slaney filterbank (1, 128, 257),
  symmetric Hann 400);
- it takes the vocabulary from `tokenizer.json`.

**Redux** stores its encoder projections as base-3 packed ternary codes: five codes per byte, least-significant digit first, with `w = scale · (code − 1)` per group. With `--quant q2_0`, the converter preserves those codes and FP16 scales in standard ggml `Q2_0` blocks. A 128-weight source group becomes two 64-weight blocks with the same scale. The remaining tensors use the converter's existing F16/F32 rules.

Use the original [`moondream/parakeet-redux`](https://huggingface.co/moondream/parakeet-redux) checkpoint (repository ID or a local snapshot with `ternary.json`). The converter needs a `gguf-py` build with `Q2_0` support; if your installed version lacks it, install from the following llama.cpp revision:

```sh
python -m pip install "gguf @ https://github.com/ggml-org/llama.cpp/archive/9b4a75c47316f83f3d14ab8ac1189d9f459b7c26.tar.gz#subdirectory=gguf-py"
python models/convert-parakeet-to-gguf.py --hf moondream/parakeet-redux --quant q2_0 --output parakeet-redux-q2_0.gguf
crispasr -m parakeet-redux-q2_0.gguf -f speech.wav
```

The resulting `parakeet` GGUF uses the normal model loading and inference path. The reference is transformers' `ParakeetForTDT` (`tools/reference_backends/parakeet_hf.py`), with Moondream's Photon runtime as an independent transcript check.


### fluid-speech-pro

FluidVoice's `fluid-speech-pro` (CC-BY-4.0, #595) is parakeet-tdt-0.6b-v3
plus one residual block on the subsampled frames, before the first Conformer
layer. Upstream (`fluid_speech.py`) registers it as a forward hook on
`encoder.pre_encode`:

    x + up(gelu(dwconv15(down(LayerNorm(x)))))   # 1024 -> 1024, depthwise K=15

Its transformers weights and its parakeet.cpp GGUF leave this block out.
We convert from the `.nemo`, which keeps the block as `encoder.fv_insert.*`.
The parakeet runtime runs the block whenever those tensors are present
(`parakeet_build_fv_insert`), and its output is what the `pre_encode_output`
diff stage compares.

The `.nemo` also has an optional rank-32 "clean mode" adapter (`clean_mode.*`).
It gives edited text without fillers or repeated words. `--clean-mode` folds
it into the weights like upstream: `W += alpha/rank * B @ A` on 264 encoder
linears, the decoder input vector goes into the LSTM layer-0 input bias, and
the joint vector goes into `joint.pred.bias`. This gives a separate GGUF
(`-m fluid-speech-pro-clean`) that needs no runtime code. The NeMo reference
(`tools/reference_backends/parakeet.py`) attaches the block, and folds clean
mode when `CRISPASR_REF_FLUID_CLEAN=1`. CI validation:
`tools/ci-heavy/fluid_speech_validate.py`.

### parakeet-ctc-1.1b-ja

Community Japanese fine-tune of nvidia/parakeet-ctc-1.1b (grider-transwithai,
Apache-2.0). 42-layer FastConformer-CTC, 1.1B params.

```
Audio → 80 log-mel (n_fft=512, Hann, per-feature z-norm)
      → dw_striding 8× subsampling (5× Conv2d + Linear)
      → 42 FastConformer blocks (rel_pos, full attention, xscaling)
      → CTC head (Conv1d(1024 → 4001, k=1))
      → CTC greedy decode
```

Key points:
- Same architecture and runtime as the English parakeet-ctc-{0.6b,1.1b} models.
  Uses the `canary-ctc` GGUF arch tag + `canary_ctc.cpp` runtime.
- **Checkpoint selection**: the HF repo has two `.nemo` files. `parakeet-ja.nemo`
  has **corrupt F32 weights** in layers 26-28 (NaN + values >1e38 in
  `attn.v.weight` and `ff1.linear1.weight`). Only `parakeet-ja-gal.nemo` works.
- **Quantization**: Q8_0 is the recommended deployment quant. Q4_K degrades on
  the 42-layer CTC encoder (same finding as English parakeet-ctc-1.1b and
  OmniASR-CTC — CTC argmax is structurally sensitive to accumulated
  quantization noise across many layers).
- 4000-token SentencePiece unigram vocabulary, Japanese only.
- **Parity**: transcript-identical to upstream NeMo Python on gTTS Japanese
  test audio (verified on Kaggle, 2026-06-28).

Models at `cstr/parakeet-ctc-1.1b-ja-GGUF`: F16 (2.0 GB), Q8_0 (1.2 GB), Q4_K (631 MB).

### tabcnn

Guitar tablature **emission scorer** (`--tab`). TabCNN (Wiggins & Kim, ISMIR
2019), 833,982 params — the smallest backend in the tree.

- **Front end:** CQT via `core/cqt.h` — sr 22050, hop 512, 192 bins,
  24/octave, **fmin C1 (32.70 Hz)** — then `amplitude_to_db(ref = max of the
  whole clip)` → `[-80, 0]` → `/80 + 1` → `[0, 1]`, framed into 9-frame centred
  context windows.
- **Graph:** `Conv2d(1,32,3) ReLU → Conv2d(32,64,3) ReLU → Conv2d(64,64,3) ReLU
  → MaxPool2d(2,2)` (192×9 → 93×1) → flatten 5952 → `Linear(5952,128) ReLU` →
  `Linear(128,126)` → reshape `[6, 21]` → per-string softmax.
- **Output:** `[T, 6, 21]` log-probabilities. **No decoder** — no inter-string
  coupling, no temporal model, no search.

**⚠️ `fmin` is C1, not the guitar's low E.** Assuming E2 is the obvious guess
and it is wrong. Every wrong value still *runs*, producing plausible tensors
that pass shape and cosine checks while the model emits garbage: measured on
EGSet12 track 01, fmin C1 → tablature F1 **0.771**, E1 → 0.040, E2 at 44.1 kHz
→ **0.001**. All front-end constants are stored as GGUF metadata and read back
at load, so the runtime cannot drift from the reference dumper.

**⚠️ Not a streaming surface.** `ref = max of the whole clip` is a per-clip
normalisation, so features cannot be computed chunked without changing them —
two-pass by construction. Chunking here would reproduce the BTC chunked-CQT bug.

**Validation.** `crispasr-diff tabcnn` runs the full pipeline **from the
waveform**, not replayed features: `model.frontend` is empty, the CQT lives
outside the network, and a feature-replaying diff would never test it. All
stages pass (`cqt_db` 0.9989 … `logits` 0.9997). End to end against EGSet12
JAMS ground truth: tablature F1 **0.7732** vs the torch reference's 0.7708
(Δ +0.0024, argmax agreement 98.57 %); the residual is the front end —
direct Brown-kernel CQT against librosa's recursive downsampling.

**Quantization.** Only two tensors are quantizable (`dense0.weight` 761 k and
`head.weight` 16 k); the conv stack is 3×3 so `ne0=3`. K-quants are impossible
— no tensor is 256-aligned, so `--q4_k` falls back to Q4_0.
`crispasr-quantize` preserves `head.weight`: quantizing it costs 5.8 F1 points
at Q4_0, while `dense0` costs nothing.

Weights are CC BY 4.0 (<https://zenodo.org/records/11406378>), attribution
required. See [docs/cli.md](cli.md#guitar-tablature---tab) and
[music-transcription/GUITAR_TAB_SPEC.md](music-transcription/GUITAR_TAB_SPEC.md).

### crepe

Monophonic **pitch / F0** estimation — CREPE (Kim et al. 2018, MIT), from the
`torchcrepe` weights. Neither ASR nor TTS: see
[Non-transcribe task surfaces](#non-transcribe-task-surfaces). Driven by
`--pitch`, capability bit `CAP_PITCH` (bit 24), C ABI `crispasr_session_pitch*`,
runtime `src/crepe.{h,cpp}`.

```
16 kHz mono PCM
  → 1024-sample frames, hop 10 ms, zero-padded 512 at both edges
    (torchcrepe pad=True), each frame mean-centred and divided by its
    UNBIASED (n-1) std
  → 6 × [pad → conv1d → RELU → batchnorm → maxpool(2)]
  → flatten channel-fastest → Linear → 360 bins → sigmoid
  → decode: cents = 20·bin + 1997.3794084376191, Hz = 10·2^(cents/1200)
```

| layer | K | stride | pad (l, r) | out ch (full / tiny) | T |
|---|---|---|---|---|---|
| conv1 | 512 | 4 | 254, 254 | 1024 / 128 | 1024 → 256 → 128 |
| conv2..4 | 64 | 1 | 31, **32** | 128 / 16 | halves each layer |
| conv5 | 64 | 1 | 31, **32** | 256 / 32 | 16 → 8 |
| conv6 | 64 | 1 | 31, **32** | 512 / 64 | 8 → 4 |

Three geometry decisions that are easy to get wrong:

- **The ReLU is BEFORE the BatchNorm.** So the usual conv+BN fold is
  *invalid* — BN ships as a standalone per-channel affine (`<conv>_BN.scale` /
  `.offset`, computed in f64 by the converter). Folding it produced plausible-
  looking numerics (cos 0.83 at ~2× the reference magnitude) rather than an
  obvious structural break, because least-squares fitting an affine through a
  rectified signal recovers about half the true scale.
- **conv2..6 padding is asymmetric (31, 32)**, and Metal rejects an asymmetric
  `GGML_OP_PAD`. The graph uses a symmetric `p=32` conv and drops output
  column 0, which is exactly equivalent.
- **`torchcrepe.convert.bins_to_cents` applies triangular dithering**, so the
  upstream decode is *non-deterministic*. CrispASR does not implement it, and
  the diff harness compares only the raw 360-bin activation. The decoder here
  is the original CREPE weighted local average over ±4 bins around the argmax
  (torchcrepe defaults to Viterbi instead; `crepe_compute_activation()` exposes
  the raw grid so a caller can run its own).

**Performance.** CREPE is genuinely expensive per frame: at the reference 10 ms
hop, `full` is 1409 MMAC/frame → 282 GFLOP per second of audio; `tiny` is
36.7 MMAC/frame → 7.3 GFLOP/s (38× cheaper). Measured on M1 over 10 s of audio:
`full` RTF 2.0 (Metal) / ~40 (CPU), `tiny` RTF 0.28 (Metal) / ~2.4 (CPU).
**`tiny` is the shipping default** and the GPU path is not optional. The graph
batches 64 frames per dispatch and keeps the channel-fastest `(OC, OL, N)`
layout throughout rather than letting `ggml_conv_1d` permute back every layer.
Gates: `CRISPASR_CREPE_NO_GPU`, `CRISPASR_CREPE_NO_BAKE_F32`,
`CRISPASR_CREPE_DEBUG`.

> Batching CREPE surfaced a latent `ggml_conv_1d` bug: for `N > 1` the final
> `ggml_reshape_3d` declares a shape that contradicts the data layout. Fixed in
> the fork (`CrispStrobe/ggml@662b05fb`); no other caller in either repo hits
> the `N > 1 && OC > 1` case. See `docs/music-transcription/PLAN.md`.

**Parity.** `tools/reference_backends/crepe.py` → `crispasr-diff crepe`
compares the 360-bin activation against `torchcrepe` per frame;
`tools/crepe_numpy_parity.py` is the executable numpy spec for the graph, and
`tests/test_crepe_parity.cpp` dumps activations for it to score. Measured on
`samples/jfk.wav` (1101 frames), per-frame `cos_min` / same-argmax rate:

| | f16 | q8_0 | q4_k |
|---|---|---|---|
| tiny | 0.999999 · 100 % | 0.999807 · 98.5 % | 0.961643 · 85.2 % |
| full | 1.000000 · 100 % | 0.999937 · 99.5 % | 0.992563 · 91.4 % |

So **q8_0 is the lowest safe quant**; q4_k shifts the argmax on low-confidence
frames, which for pitch means octave errors. Models at `cstr/crepe-GGUF`
(f16 / q8_0 / q4_k × tiny / full; tiny-f16 is 1.0 MB, full-f16 44.5 MB).

Live test: `tests/test_crepe_live.cpp`, gated on `CRISPASR_MODEL_CREPE`.
