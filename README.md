# CrispASR

**One C++ binary, 156 backends — 74 of them TTS engines — plus multilingual text translation, zero Python dependencies.**

CrispASR started as a fork of [whisper.cpp](https://github.com/ggml-org/whisper.cpp) and extends that base into a **unified speech engine** called `crispasr`, backed by full ggml C++ runtimes for major open-weights ASR *and* TTS architectures. One build, one binary, one consistent CLI — pick the backend at the command line or let CrispASR auto-detect it from your GGUF file. See [Text-to-Speech](#text-to-speech-models) for the TTS side.

```console
$ crispasr -m ggml-base.en.bin          -f samples/jfk.wav                    # OpenAI Whisper
$ crispasr -m parakeet-tdt-0.6b.gguf    -f samples/jfk.wav                    # NVIDIA Parakeet
$ crispasr -m canary-1b-v2.gguf         -f samples/jfk.wav                    # NVIDIA Canary
$ crispasr -m voxtral-mini-3b-2507.gguf -f samples/jfk.wav                    # Mistral Voxtral
$ crispasr --backend qwen3 -m auto      -f samples/jfk.wav                    # -m auto downloads
$ crispasr --backend kokoro -m auto --tts "Hello world" --tts-output out.wav  # TTS
```

Most models run directly from GGUF without Python or PyTorch. Some backends
use other formats. [Telegram TinyASR](#telegram-tinyasr) loads a CPU provider
and a TZF language pack. Run `crispasr --list-backends` to check your build.

**Browser**: Build the WebAssembly target via `build-wasm.sh`.
Multithreaded, runs entirely client-side with COOP/COEP headers.

**Demo**: [HuggingFace Space](https://huggingface.co/spaces/cstr/CrispASR) —
live transcription + TTS + language detection, auto-deployed from `hf-space/`.

### Ecosystem

| Project | What it does |
|---|---|
| **[CrispASR](https://github.com/CrispStrobe/CrispASR)** | This repo — C++ speech engine. 156 backends (74 TTS), CLI + HTTP server + C-ABI + Python/Rust/Dart/Go/Ruby/Java bindings. |
| **[CrisperWeaver](https://github.com/CrispStrobe/CrisperWeaver)** | Cross-platform Flutter transcription app built on CrispASR. Desktop + mobile,  model browser with download queue, mic capture, SRT/VTT/JSON export, diarization, batch processing. Fully offline. |
| **[CrispEmbed](https://github.com/CrispStrobe/CrispEmbed)** | Text-related engine via ggml — same philosophy as CrispASR but for embeddings, retrieval, OCR and OMR, Math and Music Notation. Numerous architectures (XLM-R, Qwen3-Embed, Gemma3, ModernBERT, ...), dense + sparse + ColBERT + reranking. PP-OCR, Tesseract, EasyOCR, InternVL2, etc. Python/Rust/Dart bindings. |
| **[Susurrus](https://github.com/CrispStrobe/Susurrus)** | Python ASR GUI with 9 backends (faster-whisper, mlx-whisper, voxtral, insanely-fast-whisper, ...). The Python counterpart to CrispASR's C++ approach. |

---

## Table of contents

- [**Start here**](#start-here) — new to CrispASR? Two commands to your first working audio, no repo clone needed
- [Supported backends](#supported-backends) — [ASR](#asr-backends) + [TTS](#text-to-speech-models) + [translation](#translation) + [post-processing](#post-processing-models) + [music & audio analysis](#music--audio-analysis)
- [Feature matrix](#feature-matrix)
- [Install & build](#install--build) — quick install (full guide in [docs/install.md](docs/install.md)); **[which prebuilt Linux tarball to download](docs/install.md#prebuilt-linux-tarballs--which-one-to-download-355)** — the `-vulkan` build requires the Vulkan driver and does **not** fall back to CPU (the `-cuda` tarballs do since v0.8.30, the `-hip` tarball since #586)
- [Quick start — ASR](#quick-start) · [Telegram TinyASR](#telegram-tinyasr)
- [Troubleshooting](docs/troubleshooting.md) — it printed the banner and stopped, reading the exit code, `--no-gpu` bisect, which Windows zip
- [**Text-to-Speech (TTS)**](docs/tts.md) — Kokoro, Qwen3-TTS, VibeVoice, dots.tts, Orpheus, Chatterbox, IndexTTS, Irodori, VoxCPM2, CosyVoice3, CSM, Dia, Zonos, Bark, Piper, MeloTTS, and more
- [Streaming & live transcription](docs/streaming.md)
- [Server mode (HTTP API)](docs/server.md)
- [Concurrency, parallelism & scaling](docs/concurrency.md) — how one transcription uses multiple cores, concurrent server requests (`--server-workers`), bulk offline transcription, replicas behind a load balancer
- [CLI reference](docs/cli.md) — flags, VAD, CTC alignment, output formats, auto-download, audio formats
- [Environment variables](docs/environment-variables.md) — the `CRISPASR_<BACKEND>_<FEATURE>` convention, global knobs, and every per-backend variable
- [Language bindings](docs/bindings.md) — Python / Rust / Dart / Go / Java / JavaScript / Ruby / mobile
- [Benchmarking CrispASR](docs/benchmarking.md) — how to measure transcribe time (not cold start): server/in-process reps, proof-of-work rules, phase-timing env vars
- [Architecture](docs/architecture.md) — layered layout, `src/core/` primitives, regression discipline
- [Contributing — adding a new backend](docs/contributing.md) — 5-file recipe, ground-truth diff workflow
- [Regression matrix](docs/regression-matrix.md) — `tools/test-all-backends.py` capability tiers
- [**EU AI Act**](docs/eu-ai-act.md) — synthetic-audio marking (watermark + C2PA + spoken disclaimer), what counts as a voice clone, the speaker-biometrics boundary, why there is no emotion recognition, and what stays your duty as deployer
- [Quantize models](docs/quantize.md) — `crispasr-quantize` for all backends
- [GPU backend selection](#gpu-backend-selection)
- [Debugging & profiling](#debugging--profiling)
- [Credits](#credits)

---

## Start here

Everything below this section is a catalogue — 100+ backends, browse it when you
need one. If you just want CrispASR *working*, this is the whole path. No repo
clone, no Python, no model hunting.

New to the project? **[docs/getting-started.md](docs/getting-started.md)** walks
the same path step by step, with the expected output and the three usual
first-run failures.

### 1. Get the binary

Download one file from [**Releases**](https://github.com/CrispStrobe/CrispASR/releases/latest)
and unzip it:

| Platform | Download | Notes |
|---|---|---|
| **Windows** | `crispasr-windows-x86_64-cpu.zip` | Needs AVX2 (2013+ Intel / 2015+ AMD). Older CPU → `…-cpu-legacy.zip` |
| **Windows + NVIDIA** | `crispasr-windows-x86_64-cuda.zip` | Self-contained; a CUDA Toolkit install is **not** required. CUDA 12.6 legacy build: `…-cuda126.zip` (Pascal/Volta and newer, through Hopper); CUDA-13-native build: `…-cuda13.zip` (Turing+) |
| **macOS, Apple Silicon** | `crispasr-macos-arm64.tar.gz` | Metal GPU + Accelerate; `crispasr-macos.tar.gz` is the arm64 compatibility alias |
| **macOS, Intel** | `crispasr-macos-x86_64.tar.gz` | CPU + Accelerate; requires AVX2/FMA/F16C (Haswell or newer). Older Intel Mac → `crispasr-macos-x86_64-cpu-legacy.tar.gz` |
| **Linux** | `crispasr-linux-x86_64.tar.gz` | `…-cuda.tar.gz` / `…-vulkan.tar.gz` for GPU. The CUDA tarballs need the CUDA runtime libraries (`libcudart` + `libcublas`, not the full toolkit) — see [install.md](docs/install.md#prebuilt-linux-tarballs--which-one-to-download-355) |

Prefer to build it yourself? See [Install & build](#install--build). The `-vulkan`
build requires the Vulkan driver and does **not** fall back to CPU; the Linux
`-cuda` and `-hip` tarballs do fall back.

Check it runs — this should print a version banner and exit:

```bash
crispasr --version          # Windows: .\crispasr.exe --version
```

CUDA builds also print `cuda toolkit` and `cuda runtime ABI`, so this command
distinguishes the CUDA 12 and CUDA 13 packages without inspecting DLLs.

Windows CUDA packages bundle the runtime they were built against. The CUDA 12.6
legacy CLI and library assets use the `-cuda126` suffix; their split packages
require `cuda126-runtime.zip` from the same release. Use the included SHA-256
manifest when reusing runtime DLLs. Do not mix CUDA 12.8 binaries with CUDA 12.6
DLLs. The standard `-cuda` build retains CUDA 12.8 and native Blackwell support.
CUDA 12.8 also supports Pascal and Volta in CrispASR; PyTorch's wheel architecture
selection is a separate policy ([NVIDIA architecture support](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/)).

### 2. Make it speak

`-m auto` downloads the model on first use (~135 MB here) and reuses it
afterwards — nothing to find or install. It lands in `~/.cache/crispasr/`
(`%USERPROFILE%\.cache\crispasr` on Windows).

```bash
crispasr --backend kokoro -m auto --tts "The quick brown fox jumps over the lazy dog." --tts-output hello.wav
# crispasr: TTS output written to 'hello.wav' (78000 samples @ 24000 Hz, 3.25 sec)
```

Play `hello.wav`. That is the TTS half working.

### 3. Transcribe it back

```bash
crispasr --backend parakeet -m auto -f hello.wav -l en
# crispasr: transcribed 3.2s audio in 0.32s (10.1x realtime)
# The quick brown fox jumps over the lazy dog.
```

(~467 MB on first run. `-l en` skips language auto-detection, which would
otherwise fetch a small extra model.) Both halves now work — swap in your own
`.wav` and you are running.

### Where to go next

| You want to… | Go to |
|---|---|
| Clone a voice from a recording | [docs/tts.md](docs/tts.md) — and read [the consent rules](docs/eu-ai-act.md) first; cloning requires `--i-have-rights` |
| Pick a better ASR model | [Which backend should I pick?](#which-backend-should-i-pick) |
| Transcribe Japanese with Haas-ja | [Haas-ja usage and models](docs/haas-ja.md) |
| Transcribe with word timestamps, SRT/VTT | [docs/cli.md](docs/cli.md) |
| Live mic / streaming | [docs/streaming.md](docs/streaming.md) |
| Run it as an HTTP server | [docs/server.md](docs/server.md) |
| See every backend this binary has | `crispasr --list-backends` |

### If nothing happened

Add `-v` to any command for verbose progress, and `--dry-run-resolve` to print
which model files it would open (and whether they're on disk) without loading
anything.

If a command printed its banner and then simply stopped — no error, no output
file — that is a crash, not a refusal, and the exit code identifies it in one
step. See **[docs/troubleshooting.md](docs/troubleshooting.md)**.

---

## Supported backends

CrispASR ships **156 backends** (see the [generated feature matrix](docs/feature-matrix.md) for the authoritative, auto-counted list) — the majority for transcription/translation, and
**74 TTS engines** for synthesis. It also ships audio-to-audio S2S backends,
including Sidon restoration and the VoxCPM2 AudioVAE speech upscaler; see the [feature matrix](docs/feature-matrix.md)
for the complete capability list.
Use `crispasr --list-backends-json` for
the capabilities of your binary. Pick a name with `--backend NAME` or let
CrispASR detect a supported file header. [See the synthesis models](#text-to-speech-models).

<details>
<summary>Additional CLI names by task and model family</summary>

| Family | Values for `--backend` |
|---|---|
| Persian transcription | `quds-fa` |
| Multilingual transcription | `omniasr-300m`, `omniasr-llm-1b` |
| German Moonshine | `moonshine-streaming-small-de-onnx`, `moonshine-streaming-tiny-de-onnx`, `moonshine-tiny-de-phreak87-onnx` |
| German Orpheus | `lex-au-orpheus-de`, `kartoffel-orpheus-de-natural`, `kartoffel-orpheus-de-synthetic` |
| Pocket TTS | `pocket-tts-de`, `pocket-tts-es`, `pocket-tts-it`, `pocket-tts-pt`, `pocket-tts-fr` |
| Speech synthesis | `tada-1b`, `bark-tts`, `dia-tts`, `supertonic-tts`, `csm-tts` |
| Singing and voice conversion | `omnivoice-singing`, `rvc-svc`, `meanvc2` |
| Chords and beats | `btc-chords`, `beat-this` |

</details>

### ASR backends

| Backend | Model | Architecture | Languages | License |
|---|---|---|---|---|
| [**tinyasr**](#telegram-tinyasr) | [Telegram TinyASR packs](https://huggingface.co/TelegramMessenger/TinyASR) | INT4 Zipformer or Zapformer, CPU provider, recorded and live decoding | Pack-specific, e.g. `en-ru-uk`, `hi-mr-ur`, `ar`, `ko` | Apache-2.0 |
| **whisper** | [`ggml-base.en.bin`](https://huggingface.co/ggerganov/whisper.cpp/) and all OpenAI Whisper variants | Encoder-decoder transformer | 99 | MIT |
| **whisper** | [`distil-whisper/distil-large-v3`](https://huggingface.co/cstr/distil-large-v3-GGUF) | Distilled Whisper: 32L encoder + 2L decoder (6.3x faster) | English | MIT |
| **thewhisper** | [`TheStageAI/thewhisper-large-v3-turbo`](https://huggingface.co/cstr/thewhisper-large-v3-turbo-GGML) | Whisper large-v3-turbo checkpoint (32L encoder + 4L decoder, 128 mels; standard whisper runtime, `--backend thewhisper -m auto`) | 99 | CC-BY-4.0 |
| **dolphin** | [`DataoceanAI1/dolphin-cn-dialect-small-streaming`](https://huggingface.co/cstr/dolphin-cn-dialect-small-streaming-GGUF) (`-m dolphin`) | E-Branchformer + Transformer decoder + CTC; CTC prefix beam + attention rescoring | Mandarin + Chinese dialects (lang/region predicted) | Apache-2.0 |
| **xasr** | [`GilgameshWind/X-ASR-zh-en`](https://huggingface.co/cstr/x-asr-zh-en-GGUF) (`-m xasr`) | Streaming Zipformer2 transducer (icefall); 160 / 480 / 960 / 1920 ms chunks, realtime WebSocket session | zh, en (punct + case) | Apache-2.0 |
| **parakeet** | [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | FastConformer + TDT | 25 EU (auto-detect) | CC-BY-4.0 |
| **parakeet** | [`oruk/orukeet`](https://huggingface.co/cstr/orukeet-GGUF) (`-m orukeet`) | parakeet-tdt-0.6b-v3 fine-tune, half the encoder's depthwise kernels replaced by fitted Gabor functions | 25 EU (auto-detect) | CC-BY-SA-4.0 |
| **parakeet** | [`moondream/parakeet-ultra`](https://huggingface.co/cstr/parakeet-ultra-GGUF) (`-m parakeet-ultra`) | parakeet-tdt-0.6b-v3 architecture shipped in transformers format; converted with `--hf` | 25 EU (auto-detect) | CC-BY-4.0 |
| **parakeet** | [`FluidVoice-Labs/fluid-speech-pro`](https://huggingface.co/cstr/fluid-speech-pro-GGUF) (`-m fluid-speech-pro`, `-m fluid-speech-pro-clean`) | parakeet-tdt-0.6b-v3 + one FrameCleaner block after subsampling; optional clean mode (no fillers/repetitions) folded in at conversion | 25 EU (auto-detect) | CC-BY-4.0 |
| **parakeet** | [`moondream/parakeet-redux`](https://huggingface.co/cstr/parakeet-redux-GGUF) (`-m parakeet-redux`) | parakeet-tdt-0.6b-v3 with a ternary (base-3 packed) encoder; the default 217 MB GGUF keeps it exactly as ggml Q2_0 (`--quant q2_0`, #624) | 25 EU (auto-detect) | CC-BY-4.0 |
| **phonon2** | [`FermionResearch/Phonon-2`](https://huggingface.co/cstr/phonon2-GGUF) (`-m phonon2`) | Parakeet TDT v3 with retrained five-value encoder weights; [conversion and validation](docs/phonon2.md), [architecture](docs/architecture.md#phonon2) | English | CC-BY-4.0 |
| **parakeet** | [`nvidia/parakeet-tdt-0.6b-v2`](https://huggingface.co/cstr/parakeet-tdt-0.6b-v2-GGUF) | FastConformer + TDT, original Open ASR Leaderboard topper | en (mixed-case + punct) | CC-BY-4.0 |
| **parakeet** | [`nvidia/parakeet-tdt-1.1b`](https://huggingface.co/cstr/parakeet-tdt-1.1b-GGUF) | 42L FastConformer + TDT, larger English variant | en (lowercase) | CC-BY-4.0 |
| **parakeet** | [`nvidia/parakeet-tdt_ctc-110m`](https://huggingface.co/cstr/parakeet-tdt_ctc-110m-GGUF) | 17L FastConformer + TDT+CTC hybrid; smallest variant, auto-CTC decode | en | CC-BY-4.0 |
| **parakeet** | [`nvidia/parakeet-tdt_ctc-1.1b`](https://huggingface.co/cstr/parakeet-tdt_ctc-1.1b-GGUF) | 42L FastConformer + TDT+CTC hybrid; largest, mixed-case + punct | en | CC-BY-4.0 |
| **parakeet** | [`nvidia/parakeet-tdt_ctc-0.6b-ja`](https://huggingface.co/cstr/parakeet-tdt-0.6b-ja-GGUF) | FastConformer-TDT-CTC, xscaling, 80 mels | Japanese | CC-BY-4.0 |
| **haas** | [`third-intelligence/Haas-ja-v1.0`](https://huggingface.co/cstr/Haas-ja-v1.0-GGUF) (`--backend haas -m auto`; [usage and model variants](docs/haas-ja.md)) | FastConformer + Kimi Delta Attention predictor + TDT | Japanese | Apache-2.0 |
| **reazonspeech** | [`reazon-research/reazonspeech-nemo-v2`](https://huggingface.co/cstr/reazonspeech-nemo-v2-GGUF) | FastConformer-RNNT, local attn (w=256), 80 mels, 619M params | Japanese | Apache-2.0 |
| **fastconformer-ctc** | [`nvidia/parakeet-ctc-0.6b`](https://huggingface.co/cstr/parakeet-ctc-0.6b-GGUF) | 24L FastConformer + CTC, 80 mels (same arch as fc-ctc-xlarge) | en | CC-BY-4.0 |
| **fastconformer-ctc** | [`nvidia/parakeet-ctc-1.1b`](https://huggingface.co/cstr/parakeet-ctc-1.1b-GGUF) | 42L FastConformer + CTC, 80 mels | en | CC-BY-4.0 |
| **fastconformer-ctc** | [`grider-transwithai/parakeet-ctc-1.1b-ja`](https://huggingface.co/cstr/parakeet-ctc-1.1b-ja-GGUF) | 42L FastConformer + CTC, 80 mels, Japanese fine-tune | Japanese | Apache-2.0 |
| **canary** | [`nvidia/canary-1b-v2`](https://huggingface.co/nvidia/canary-1b-v2) | FastConformer + Transformer decoder | 25 EU (explicit `-sl/-tl`) | CC-BY-4.0 |
| **canary** | [`handy-computer/canary-180m-flash-gguf`](https://huggingface.co/handy-computer/canary-180m-flash-gguf) (base [`nvidia/canary-180m-flash`](https://huggingface.co/nvidia/canary-180m-flash)) | 17L FastConformer (d=512) + trained 512→1024 projection + 4L Transformer decoder; existing transcribe.cpp GGUFs load directly ([more](docs/architecture.md#canary)) | en, de, es, fr (explicit); EN↔DE/ES/FR translation | CC-BY-4.0 |
| **canary-qwen** | [`nvidia/canary-qwen-2.5b`](https://huggingface.co/nvidia/canary-qwen-2.5b) | FastConformer + Qwen3-1.7B SALM | en | CC-BY-4.0 |
| **index-echo** | [`2B`](https://huggingface.co/IndexTeam/Index-Echo-S2TT-2B), [`9B`](https://huggingface.co/IndexTeam/Index-Echo-S2TT-9B) | AuT + Qwen3.5; bilingual timestamped subtitles ([details](docs/architecture.md#index-echo)); 2B F16/Q8 and 9B F16 CPU/CUDA validated; pairs 2.589 GiB (2B Q8), 17.914 GiB (9B F16) | upstream recipe: zh → en/ja/es | Apache-2.0 |
| **lfm2-audio** | [`LiquidAI/LFM2.5-Audio-1.5B`](https://huggingface.co/cstr/lfm2-audio-1.5b-GGUF) | FastConformer + LFM2 hybrid conv+attention backbone (ASR+TTS) | en | LFM Open v1.0 |
| **lfm2-audio** | [`LiquidAI/LFM2.5-Audio-1.5B-JP`](https://huggingface.co/cstr/lfm2-audio-1.5b-jp-GGUF) | FastConformer + LFM2 hybrid conv+attention backbone (ASR+TTS) | ja | LFM Open v1.0 |
| **lfm3-audio** ⚠️*WIP* | [`LiquidAI/LFM3-Audio-2B`](https://huggingface.co/cstr/lfm3-audio-2b-GGUF) | Conv2d downsampler + 17L LFM2 encoder + 24L LFM3 hybrid backbone; prompt-steered multilingual ASR ([more](docs/architecture.md#lfm3-audio)) | ar, da, de, el, en, fi, fr, he, it, ja, ko, nl, pl, pt, es, sv, tr, zh | LFM Open v1.0 |
| **lfm3-audio** | [`LiquidAI/LFM3-Omni-2B`](https://huggingface.co/cstr/lfm3-omni-2b-GGUF) | LFM3-Audio's speech path inside the omni model (speech → text only; vision tower and speech output not supported); `-m lfm3-omni-2b-q8_0.gguf` | ar, da, de, el, en, fi, fr, he, it, ja, ko, nl, pl, pt, es, sv, tr, zh | LFM Open v1.0 |
| **mini-omni2** | [`gpt-omni/mini-omni2`](https://huggingface.co/gpt-omni/mini-omni2) | Whisper-small + Qwen2-0.5B (ASR+TTS+S2S) | en | MIT |
| **cohere** | [`CohereLabs/cohere-transcribe-03-2026`](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026) | Conformer + Transformer | 13 | Apache-2.0 |
| **cohere_v2** | Cohere Transcribe 2 (2B) / Transcribe 2 Nano (0.45B) — [`cstr/cohere-transcribe-2.0-GGUF`](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF), [`cstr/cohere-transcribe-2.0-nano-GGUF`](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF) | FastConformer (RoPE, RMSNorm, SwiGLU) + GQA decoder; CTC + word boundary heads for 10 ms word timestamps ([details](docs/architecture.md#cohere_v2)) | 14 + auto | Apache-2.0 |
| **cohere** | [`efwkjn/cohere-asr-ja-v0.1`](https://huggingface.co/TransWithAI/cohere-transcribe-ja-v0.1-GGUF) | Japanese fine-tune of cohere-transcribe-03-2026 (TedX/JSUT-tuned) | Japanese | Apache-2.0 |
| **granite** | [`granite-speech-5.0-2b`](https://huggingface.co/ibm-granite/granite-speech-5.0-2b), [`3.2/3.3`](https://huggingface.co/ibm-granite/granite-speech-3.3-2b), [`4.0`](https://huggingface.co/ibm-granite/granite-4.0-1b-speech) | Conformer + Q-Former + Granite LLM (μP); 5.0 F16/Q4_K validated on CPU/CUDA, native context4096 ([more](docs/architecture.md#granite--granite-41--granite-41-plus--granite-41-nar)) | en fr de es pt ja | Apache-2.0 |
| **granite-4.1** | [`ibm-granite/granite-speech-4.1-2b`](https://huggingface.co/ibm-granite/granite-speech-4.1-2b) | 16L Conformer + Q-Former + Granite LLM; single ggml graph ([more](docs/architecture.md#granite--granite-41--granite-41-plus--granite-41-nar)) | en fr de es pt ja | Apache-2.0 |
| **granite-4.1-plus** | [`ibm-granite/granite-speech-4.1-2b-plus`](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus) | 4.1 + hidden-state concat; punctuated output ([more](docs/architecture.md#granite--granite-41--granite-41-plus--granite-41-nar)) | en fr de es pt | Apache-2.0 |
| **granite-4.1-nar** | [`ibm-granite/granite-speech-4.1-2b-nar`](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-nar) | Non-autoregressive: single LLM forward + slot argmax ([more](docs/architecture.md#granite--granite-41--granite-41-plus--granite-41-nar)) | en fr de es pt | Apache-2.0 |
| **fastconformer-ctc** | [`nvidia/stt_en_fastconformer_ctc_large`](https://huggingface.co/nvidia/stt_en_fastconformer_ctc_large) | FastConformer + CTC (NeMo family, all sizes) | en | CC-BY-4.0 |
| **voxtral** | [`mistralai/Voxtral-Mini-3B-2507`](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) | Whisper encoder + Mistral 3B LLM | 8 | Apache-2.0 |
| **voxtral4b** | [`mistralai/Voxtral-Mini-4B-Realtime-2602`](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | Causal encoder + 3.4B LLM, sliding window | 13, realtime streaming | Apache-2.0 |
| **qwen3** | [`Qwen/Qwen3-ASR-0.6B`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) | Whisper-style audio encoder + Qwen3 0.6B LLM | 30 + 22 Chinese dialects | Apache-2.0 |
| **qwen3-1.7b** | [`Qwen/Qwen3-ASR-1.7B`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Whisper-style audio encoder + Qwen3 1.7B LLM | 30 + 22 Chinese dialects | Apache-2.0 |
| **confucius4-r2t2** | [`netease-youdao/Confucius4-R2T2`](https://huggingface.co/cstr/confucius4-r2t2-GGUF) | Qwen3-ASR-1.7B streaming fine-tune; append-only realtime session (prefix rollback) | 30 langs | NetEase Youdao Model Use License |
| **raon-speech** | [`KRAFTON/Raon-Speech-9B`](https://huggingface.co/cstr/raon-speech-9b-GGUF) | Qwen3-Omni audio tower + adaptor + Qwen3 36L LLM (speech-to-text subset; 8 s chunks at 24 kHz) | en, ko | CC-BY-NC-4.0 (non-commercial) |
| **rumble-2-flash** | [`Reson8/Rumble-2-Flash`](https://huggingface.co/Reson8/Rumble-2-Flash) | Qwen3-ASR 0.5B fine-tune (audio 18L + Qwen3 14L LLM, 99.6k vocab, Reson8 control tokens) | 45 | Apache-2.0 |
| **oruk-fourier-2b** | [`oruk/oruk-fourier-2b`](https://huggingface.co/cstr/oruk-fourier-2b-GGUF) | Qwen3-ASR-1.7B English fine-tune (standard qwen3 runtime; `--backend oruk-fourier-2b -m auto --accept-license cc-by-nc-4.0`) | en | CC-BY-NC-4.0 (non-commercial) |
| **odesa-1-mini** | [`SperoAI/odesa-1-mini`](https://huggingface.co/cstr/odesa-1-mini-GGUF) | Qwen3-ASR-1.7B English fine-tune by PatientDesk AI / Spero Voice Lab (standard qwen3 runtime; `--backend odesa-1-mini -m auto -l en`) | en | Apache-2.0 |
| **audar-asr-v1-flash** | [`audarai/Audar-ASR-V1-Flash`](https://huggingface.co/cstr/audar-asr-v1-flash-GGUF) | Qwen3-ASR-0.6B fine-tune for Arabic and its dialects (standard qwen3 runtime; `--backend audar-asr-v1-flash -m auto -l ar`) | ar, en + 28 langs | AudarAI Open License 1.0 |
| **qwen3-ja-anime** | [`jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame-hf`](https://huggingface.co/jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame-hf) | Qwen3-ASR-1.7B fine-tuned for Japanese anime/galgame speech | ja + 30 langs | Apache-2.0 |
| **musci-asr** | [`Musci-research/Musci-ASR-qwen-1019`](https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF) | Qwen3-ASR-1.7B GRPO fine-tune (Open ASR Leaderboard data) | 30 langs | Apache-2.0 |
| **mega-asr** | [`zhifeixie/Mega-ASR`](https://huggingface.co/zhifeixie/Mega-ASR) | Qwen3-ASR-1.7B + merged robustness LoRA; always-on robust path | noisy / degraded speech | Apache-2.0 |
| **higgs-stt** | [`bosonai/higgs-audio-v3-stt`](https://huggingface.co/bosonai/higgs-audio-v3-stt) | Whisper-large-v3 encoder (4 s chunked) + Qwen3-1.7B LLM ([more](docs/architecture.md#higgs-stt)) | en | Apache-2.0 |
| **wav2vec2** | [`jonatasgrosman/wav2vec2-large-xlsr-53-english`](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-english) | CNN + 24L transformer + CTC head (any Wav2Vec2ForCTC) | per-model | Apache-2.0 |
| **wav2vec2** | [`facebook/data2vec-audio-base-960h`](https://huggingface.co/cstr/data2vec-audio-960h-GGUF) | Data2Vec Audio (79 MB Q4_K) | English | Apache-2.0 |
| **wav2vec2** | [`facebook/hubert-large-ls960-ft`](https://huggingface.co/cstr/hubert-large-ls960-ft-GGUF) | HuBERT Large (212 MB Q4_K) | English | Apache-2.0 |
| **glm-asr** | [`zai-org/GLM-ASR-Nano-2512`](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) | Whisper encoder + 4-frame projector + Llama 1.5B (GQA) | Mandarin (+ Chinese dialects), English, Cantonese | MIT |
| **hikari** | [`sbintuitions/hikari-medium`](https://huggingface.co/sbintuitions/hikari-medium) — hosted as [`cstr/hikari-medium-GGUF`](https://huggingface.co/cstr/hikari-medium-GGUF) (f16 + q8_0 + Silero; `-m auto`) | Whisper-medium enc-dec with a causal encoder; one token (or WAIT) per 80 ms — simultaneous translation, `--stream` emits while the speaker talks ([more](docs/architecture.md#hikari)) | English speech → DE / JA / RU text, or English ASR (`--tr-tl de`) | MIT |
| **kyutai-stt** | [`kyutai/stt-1b-en_fr`](https://huggingface.co/kyutai/stt-1b-en_fr) | Mimi codec (SEANet + RVQ) + 16L causal LM | en, fr | MIT |
| **kyutai-stt** | [`kyutai/stt-2.6b-en`](https://huggingface.co/kyutai/stt-2.6b-en) | Mimi codec + 48L causal LM (2.6B, English-only; 3.5 s lookahead) | en | MIT |
| **firered-asr** | [`FireRedTeam/FireRedASR2-AED`](https://huggingface.co/FireRedTeam/FireRedASR2-AED) | Conformer + CTC + beam search; also LID (120 langs) | Mandarin, English, 20+ Chinese dialects | Apache-2.0 |
| **moonshine** | [`UsefulSensors/moonshine-{tiny,base}`](https://huggingface.co/cstr/moonshine-base-GGUF) | Conv + 6L enc + 6L dec; multilingual variants | English + 6 langs | MIT |
| **moonshine&#8209;de** | [`fidoriel/moonshine-base-de`](https://huggingface.co/cstr/moonshine-base-de-fidoriel-GGUF) | German fine-tune of moonshine-base (6.9% WER CV22) | German | CC&#8209;BY&#8209;NC&#8209;SA&#8209;4.0 |
| **moonshine&#8209;tiny&#8209;de** | [`fidoriel/moonshine-tiny-de`](https://huggingface.co/cstr/moonshine-tiny-de-fidoriel-GGUF) | German fine-tune of moonshine-tiny (11.4% WER CV22) | German | CC&#8209;BY&#8209;NC&#8209;SA&#8209;4.0 |
| **moonshine-streaming** | [`UsefulSensors/moonshine-streaming-{tiny,small,medium}`](https://huggingface.co/cstr/moonshine-streaming-tiny-GGUF) | Streaming: sliding-window encoder + AR decoder (34–245M) | English | MIT |
| **moonshine-streaming-de-onnx** | [Official Tiny/Small exports](docs/architecture.md#moonshine-onnx) | Optional CPU ONNX Runtime; int8 or f32 five-graph streaming | German | MIT |
| **moonshine-tiny-de-dattazigzag** | [dattazigzag/moonshine-tiny-de](https://huggingface.co/dattazigzag/moonshine-tiny-de) | Tiny German checkpoint; GGUF or legacy two-graph ONNX export | German | MIT |
| **gemma4-e2b** | [`google/gemma-4-E2B-it`](https://huggingface.co/cstr/gemma4-e2b-it-GGUF) | USM Conformer 12L + Gemma4 LLM 35L (GQA, PLE) | 140+ langs | Apache-2.0 |
| **gemma4-e4b** | [`google/gemma-4-E4B-it`](https://huggingface.co/cstr/gemma4-e4b-it-GGUF) | Same USM Conformer 12L + larger Gemma4 LLM 42L (GQA, PLE); runs on `--backend gemma4-e2b` | 140+ langs | Apache-2.0 |
| **omniasr** | [`omniASR-CTC-1B-v2`](https://huggingface.co/cstr/omniASR-CTC-1B-v2-GGUF) | wav2vec2 CNN + 48L transformer + CTC ([more](docs/architecture.md#omniasr-ctc--llm--unlimited)) | **1600+** | Apache-2.0 |
| **omniasr&#8209;300m** | [`omniASR-CTC-300M-v2`](https://huggingface.co/cstr/omniASR-CTC-300M-v2-GGUF) | Same arch, 24L, ~194 MB Q4_K; auto-chunks >7 s ([more](docs/architecture.md#omniasr-ctc--llm--unlimited)) | **1600+** | Apache-2.0 |
| **omniasr-llm** | [`omniASR-LLM-300M-v2`](https://huggingface.co/cstr/omniasr-llm-300m-v2-GGUF) | Same encoder + 12L LLaMA decoder ([more](docs/architecture.md#omniasr-ctc--llm--unlimited)) | **1600+** | Apache-2.0 |
| **omniasr-llm** | [`omniASR-LLM-Unlimited-300M-v2`](https://huggingface.co/cstr/omniasr-llm-unlimited-300m-v2-GGUF) | Streaming: 15s segment protocol, unlimited audio ([more](docs/architecture.md#omniasr-ctc--llm--unlimited)) | **1600+** | Apache-2.0 |
| **vibevoice** | [`microsoft/VibeVoice-ASR`](https://huggingface.co/cstr/vibevoice-asr-GGUF) | σ-VAE ConvNeXt + Qwen2.5-7B ([more](docs/architecture.md#vibevoice)) | 50+ | MIT |
| **vibevoice-streaming** | [`microsoft/VibeVoice-ASR-Streaming-1.5B`](https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B) | σ-VAE ConvNeXt + Qwen2.5-1.5B; persistent-KV 2.93 s chunks with 0.53 s lookahead ([more](docs/architecture.md#vibevoice)) | multilingual | MIT |
| **vibevoice-bitnet** | [`VibeVoice-ASR-BitNet`](https://huggingface.co/cstr/vibevoice-asr-bitnet-GGUF) | Same arch, TQ2_0 ternary LM (1.6 GB) ([more](docs/architecture.md#vibevoice)) | 7+ | MIT |
| **mimo-asr** | [`XiaomiMiMo/MiMo-V2.5-ASR`](https://huggingface.co/cstr/mimo-asr-GGUF) | 6L transformer + 36L Qwen2 LM + RVQ codec ([more](docs/architecture.md#mimo-asr)) | Mandarin + dialects + English | MIT |
| **ark-asr** ⚠️*experimental/WIP* | [`cstr/ark-asr-3b-GGUF`](https://huggingface.co/cstr/ark-asr-3b-GGUF) (base [`AutoArk-AI/ARK-ASR-3B`](https://huggingface.co/AutoArk-AI/ARK-ASR-3B)) | Whisper-large-v3 enc (partial RoPE) + Qwen2.5-3B LM ([more](docs/architecture.md#ark-asr)) | 19 (zh, en, de, ja, fr, ko, es, pl, it, ro, hu, cs, nl, fi, hr, sk, sl, et, lt) | see base |
| **moss-audio** | [`OpenMOSS-Team/MOSS-Audio-4B-Instruct`](https://huggingface.co/cstr/MOSS-Audio-4B-Instruct-GGUF) | 32L Whisper encoder + DeepStack 3-tap + 36L Qwen3 LM; audio understanding + ASR ([more](docs/architecture.md#moss-audio)) | zh, en | Apache-2.0 |
| **hojo-asr** | [`HojoAI/Hojo-ASR-Multi-V1`](https://huggingface.co/cstr/Hojo-ASR-Multi-V1-GGUF) | Qwen3-Omni audio tower (32L) + 2-block WeNet Conformer adapter + Qwen3-4B LM; multilingual ASR, beam 4 by default as upstream ([more](docs/architecture.md#hojo-asr)) | de, fr, it, pt, es, ja, ar, ko, ru | Apache-2.0 |
| **hojo-asr** *(V1)* | [`HojoAI/Hojo-ASR-V1`](https://huggingface.co/cstr/Hojo-ASR-V1-GGUF) (`-m hojo-asr-v1`) | Same architecture; the Chinese + English checkpoint (works better than Multi-V1 on English) | zh, en | Apache-2.0 |
| **jais-asr** | [`IFM/Jais-ASR`](https://huggingface.co/cstr/jais-asr-GGUF) | Qwen3-Omni audio encoder + LN/GELU projector + K2-Horizon 3.7B LM; Arabic dialect-tagged ASR (`[EG]`, `[msa]`, …; `-l` prefills the tag) | ar, en | Apache-2.0 |
| **moss-transcribe** | [`OpenMOSS-Team/MOSS-Transcribe-preview-2B`](https://huggingface.co/cstr/MOSS-Transcribe-preview-2B-GGUF) | Qwen3-Omni audio encoder (32L, windowed attn) + GatedMLP adapter + Qwen3-1.7B LM; ASR ([more](docs/architecture.md#moss-transcribe)) | zh, en | Apache-2.0 |
| **dots-scribe** | [`dots-studio/dots.scribe-mini`](https://huggingface.co/dots-studio/dots.scribe-mini) | Qwen3-ASR-1.7B fine-tune (audio 24L + Qwen3 28L LLM); speaker-attributed, timestamped meeting transcription, up to 40 min per pass. Convert it yourself: no hosted GGUF yet | zh, en | Apache-2.0 |
| **moss-diarize** | [`OpenMOSS-Team/MOSS-Transcribe-Diarize-0.9B`](https://huggingface.co/cstr/MOSS-Transcribe-Diarize-0.9B-GGUF) | Stock Whisper encoder (24L, 80 mel) + 4x merge + VQAdaptor + Qwen3-0.6B LM; joint ASR + speaker diarization + timestamps | multi | Apache-2.0 |
| **moss-diarize-ja-nsfw** | [jaykwok v1.1](https://huggingface.co/cstr/MOSS-Transcribe-Diarize-JA-NSFW-GGUF) | [Japanese adult-dialogue fine-tune](docs/moss-diarize-ja.md) for the moss-diarize backend, Q8_0 (default) or F16 | ja | Apache-2.0 |
| **whisper** *(tiron)* ⚠️*experimental* | [`Trelis/tiron`](https://huggingface.co/cstr/tiron-GGML) (base [`Trelis/tiron`](https://huggingface.co/Trelis/tiron)) | Whisper large-v3 with an extended vocab: emits inline `<|speakerN|>` markers + 20 ms timestamps for joint transcription + per-window speaker attribution, via a constrained-decoding grammar; cross-window linking to stable speakers (#295) | multi (en focus) | Apache-2.0 |
| **funasr** | [`FunAudioLLM/Fun-ASR-Nano-2512`](https://huggingface.co/cstr/funasr-nano-GGUF) | 70-block SANM encoder + 2-block Transformer adaptor + Qwen3-0.6B LLM | zh, yue, en, ja, ko | FunASR Model License v1.1 (commercial OK w/ attribution) |
| **fun-asr-mlt-nano** | [`FunAudioLLM/Fun-ASR-MLT-Nano-2512`](https://huggingface.co/cstr/funasr-mlt-nano-GGUF) | Same architecture, multilingual decoder | 31 langs incl. de, fr, es, pt, ru, ar, hi, vi, th, ko | FunASR Model License v1.1 |
| **paraformer** | [`funasr/paraformer-zh`](https://huggingface.co/cstr/paraformer-zh-GGUF) | 50-block SANM encoder + CIF predictor + 16-block NAR decoder (single-pass, non-autoregressive); character-level vocab (8404); 220M params | zh, en | FunASR Model License (commercial OK w/ attribution) |
| **foxnose** *(speaker diarization)* | [`Wespeaker/wespeaker-voxceleb-resnet34-LM`](https://huggingface.co/cstr/wespeaker-resnet34-lm-GGUF) | Speaker diarization via `--diarize-method foxnose`: WeSpeaker ResNet34-LM 256-d embeddings + GMM/BIC speaker counting + spectral clustering + Viterbi temporal smoothing ([more](docs/architecture.md#foxnose-diarize)). 3.18 % DER on VoxConverse dev vs the upstream reference implementation's 3.07 % | any | weights CC-BY-4.0 |
| **gigaam** | [`ai-sage/GigaAM-v3`](https://huggingface.co/cstr/gigaam-v3-GGUF) (base [`ai-sage/GigaAM-v3`](https://huggingface.co/ai-sage/GigaAM-v3)) | 16-layer rotary Conformer (220M) + CTC or RNN-T head; four revisions — `e2e_rnnt` / `e2e_ctc` emit punctuation + casing + ITN from a SentencePiece vocab, `rnnt` / `ctc` emit bare lowercase Cyrillic. Also [`ai-sage/GigaAM-v4`](https://huggingface.co/ai-sage/GigaAM-v4) (Russian + English, Zapformer encoder, `e2e` / `raw` heads, RNN-T or CTC; convert with `models/convert-gigaam-v4-to-gguf.py`) and [`ai-sage/GigaAM-Multilingual-v2`](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) (21 languages, RNN-T `e2e` / `raw`, language hint via `-l auto` / `-l de` / `-l ru-en`; same converter; GGUFs at [`cstr/gigaam-multilingual-v2-GGUF`](https://huggingface.co/cstr/gigaam-multilingual-v2-GGUF), `--backend gigaam-mlv2 -m auto`) ([more](docs/architecture.md#gigaam)) | en ru (+19 with Multilingual-v2) | MIT |
| **sensevoice** | [`FunAudioLLM/SenseVoiceSmall`](https://huggingface.co/cstr/sensevoice-small-GGUF) | 70-block SANM encoder + CTC head; emits transcript + language ID + audio-event in one forward pass (non-AR, 15× faster than Whisper-Large); structured C ABI + `-oj` JSON expose the tags as separate fields. Upstream's emotion classifier is **not exposed** — see [EU AI Act](docs/eu-ai-act.md#41-emotion-recognition--removed-not-gated) | 50+ langs; native LID + audio-event tags | FunASR Model License v1.1 |

### Speech-to-speech audio upscaling and restoration

| Backend | Model | Architecture | Input / output | License |
|---|---|---|---|---|
| **sidon** | [`KevinAHM/Sidon-GGUF`](https://huggingface.co/KevinAHM/Sidon-GGUF) (base [`sarulab-speech/sidon-v0.1`](https://huggingface.co/sarulab-speech/sidon-v0.1)) | w2v-BERT 2.0 predictor + continuous DAC decoder ([more](docs/architecture.md#sidon)) | 16 kHz mono → restored 48 kHz mono | MIT |
| **voxcpm2-vae** | AudioVAE V2 from [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2), converted with `--vae-only` | Isolated causal AudioVAE encoder + decoder ([more](docs/architecture.md#voxcpm2-vae)) | 16 kHz mono → upscaled 48 kHz mono | Apache-2.0 |

```bash
huggingface-cli download KevinAHM/Sidon-GGUF sidon-v0.1-f16.gguf --local-dir models
crispasr -m models/sidon-v0.1-f16.gguf -f input.wav --s2s --s2s-output restored.wav

python models/convert-voxcpm2-to-gguf.py --input openbmb/VoxCPM2 \
  --output models/voxcpm2-vae-f32.gguf --vae-only
crispasr -m models/voxcpm2-vae-f32.gguf -f input.wav --s2s \
  --s2s-output upscaled.wav
```

### Text-to-Speech models

Synthesis backends, driven by the `--tts` flag and a `--tts-output PATH.wav`.
See [the TTS guide](docs/tts.md) for commands and engine selection.

**Ancient Greek** is an experimental desktop build option outside the default
matrix. [Prepare a verified local voice](examples/grc-voice/README.md) and
enable `-DCRISPASR_MMS_GRC=ON`. The converted voice retains the source
model’s noncommercial license. The [transcription tests](examples/grc-voice/README.md#repeat-the-transcription-check)
failed on both the original and the port.

```sh
build/bin/crispasr --backend mms-grc -m voices/grc.cfvoice \
  --tts 'Ἐν ἀρχῇ ἦν ὁ λόγος.' --tts-output greek.wav
```

| Backend | Models | Architecture | Languages | License |
|---------|--------|-------------|-----------|---------|
| **bt2-tts** | [`breeze-tts-2`](https://huggingface.co/cstr/breeze-tts-2-GGUF) | T5Gemma2 text encoder + Qwen3 backbone + 12L depth decoder over 16 codebooks @ 12.5 Hz; voice cloning, plus voice design / direction via `--tts-instruct` (strengthen with `--tts-cfg-scale 4`). Codec companion is the shipped qwen3-tts tokenizer. **NON-COMMERCIAL weights** — needs `--accept-license other`. Derived from Breeze TTS 2 by BreezeBlue and licensed for research and non-commercial use only. | en, zh | other (BreezeBlue Research & Non-Commercial) |
| **miotts** | [`MioTTS-0.6B`](https://huggingface.co/cstr/miotts-0.6b-GGUF) | Qwen3 LLM + MioCodec-v2 FSQ codec (25 Hz, 44.1 kHz output) | ja, en | Apache-2.0 |
| **zonos3** | [`ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini) (Zyphra GGUFs, used as published) | 9 Gated-DeltaNet + 2 global-attention hybrid, Full AttnRes, latent MoE (64 experts, top-2); 10x4096 codes @ 15 Hz + mossdual iSTFT codec (44.1 kHz); 192-d speaker-embedding voices | multilingual (en, de, fr, es, it, pt, hi, ko, zh, te voices) | Apache-2.0 weights, MIT runtime |
| **arktts** | [`Edge0/Audio8-TTS-Realistic-0.6b`](https://huggingface.co/Edge0/Audio8-TTS-Realistic-0.6b) | 24L AR backbone + 4L RAS fast code predictor + Snake 44.1 kHz vocoder | multilingual | Apache-2.0 |
| **vibevoice-tts** | [`VibeVoice-Realtime-0.5B`](https://huggingface.co/cstr/vibevoice-realtime-0.5b-GGUF), [`VibeVoice-1.5B`](https://huggingface.co/cstr/vibevoice-1.5b-GGUF) | DPM-Solver++ + σ-VAE decoder; voice presets or cloning | en, zh | MIT |
| **kugelaudio** | [`kugelaudio-0-open`](https://huggingface.co/cstr/kugelaudio-0-open-GGUF) | Qwen2.5-7B LM + 4L DiT diffusion + acoustic VAE decoder; voice cloning | multilingual | MIT |
| **qwen3-tts** | [`Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/cstr/qwen3-tts-0.6b-base-GGUF), [`1.7B-Base`](https://huggingface.co/cstr/qwen3-tts-1.7b-base-GGUF), [`1.7B-VoiceDesign`](https://huggingface.co/cstr/qwen3-tts-1.7b-voicedesign-GGUF) | Qwen3 talker LM + 12 Hz RVQ ([more](docs/architecture.md#qwen3-tts)) | multilingual | Apache-2.0 |
| **qwen3-tts-customvoice** | [`1.7B-CustomVoice`](https://huggingface.co/cstr/qwen3-tts-1.7b-customvoice-GGUF) | Same talker + 9 premium built-in speakers (`--voice <name>`); optional style via `--instruct` (e.g. "spoke very slowly") ([more](docs/architecture.md#qwen3-tts)) | multilingual | Apache-2.0 |
| **moss-tts** | [`OpenMOSS-Team/MOSS-TTS-v1.5`](https://huggingface.co/cstr/moss-tts-v1.5-GGUF) | Qwen3-8B backbone emitting 32 RVQ audio codebooks under a delay pattern, decoded by a 1.6B pure-transformer codec companion; voice cloning via `--voice ref.wav`; `--backend moss-tts -m <backbone> --codec-model <codec>` | multilingual | Apache-2.0 |
| **moss-tts-local** | [`OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5`](https://huggingface.co/cstr/moss-tts-local-v1.5-GGUF) | Qwen3-4B backbone; a 1-layer local/depth transformer autoregressively emits 12 RVQ codebooks per frame (RQ-Transformer, no delay), decoded to 48 kHz by MOSS-Audio-Tokenizer-v2 (downmixed to mono); `--backend moss-tts-local -m <backbone> --codec-model <codec>` | multilingual | Apache-2.0 |
| **omnivoice** | [`k2-fsa/OmniVoice`](https://huggingface.co/cstr/omnivoice-GGUF) | Qwen3-0.6B + masked iterative 8-codebook TTS (SoundStorm-style); voice cloning; 600+ languages ([more](docs/architecture.md#omnivoice)) | 600+ langs | CC-BY-NC weights + custom tokenizer terms; explicit bundle acceptance, review pending |
| **arktts** | [`Edge0/Audio8-TTS-Realistic-0.6b`](https://huggingface.co/cstr/Audio8-TTS-Realistic-0.6b-GGUF) | Dual transformer (24L Slow LM + 4L Fast Subnetwork) + 44.1 kHz Snake causal vocoder; 10 acoustic codebooks; 1.2 GB Q4_K | en, zh | Apache-2.0 |
| **melotts** | [`myshell-ai/MeloTTS`](https://github.com/myshell-ai/MeloTTS) EN_V2 | VITS2 (6L transformer + SDP/DP + transformer coupling flow + HiFi-GAN); 44.1 kHz, 102 MB + 238 MB F16 BERT companion (340 MB total); neural G2P; 4 EN speakers ([more](docs/architecture.md#melotts)) | en | MIT (Melo); Apache-2.0 (BERT) |
| **piper** | [`rhasspy/piper`](https://github.com/rhasspy/piper) community voices | VITS (6L transformer + SDP + 4-block coupling flow + HiFi-GAN); 22 kHz mono, 30 MB F16 per voice; built-in G2P for EN/DE/FR/ES/RU (`--g2p-dict`) | 30+ langs (built-in + espeak dlopen) | MIT |
| **kokoro** | [`hexgrad/Kokoro-82M`](https://huggingface.co/hexgrad/Kokoro-82M) + German backbones | StyleTTS2 / iSTFTNet (82M); per-voice GGUF ([more](docs/architecture.md#kokoro)) | en, es, fr, hi, it, ja, pt, zh, de | Apache-2.0 |
| **orpheus** | [`Orpheus-3B-FT`](https://huggingface.co/cstr/orpheus-3b-0.1-ft-GGUF) + [`SNAC 24 kHz`](https://huggingface.co/cstr/snac-24khz-GGUF) | Llama-3.2-3B + SNAC RVQ codec; 8 speakers ([more](docs/architecture.md#orpheus)) | en, de | Llama 3.2 Community License / MIT |
| **chatterbox** | [`cstr/chatterbox-GGUF`](https://huggingface.co/cstr/chatterbox-GGUF) + Nano/turbo/fine-tune variants | T3 AR + S3Gen flow-matching ([more](docs/architecture.md#chatterbox--chatterbox-turbo--chatterbox-nano--chatterbox-finnish-nano--kartoffelbox-turbo--lahgtna-chatterbox)) | 23 multilingual; separate Arabic, German, and Finnish (`chatterbox-finnish-nano`) fine-tunes | MIT |
| **indextts** | [`cstr/indextts-1.5-GGUF`](https://huggingface.co/cstr/indextts-1.5-GGUF) | GPT-2 AR (24L/1280d) + Conformer conditioning + BigVGAN vocoder; voice cloning via reference audio | zh, en | Apache-2.0 |
| **voxcpm2-tts** | [`cstr/voxcpm2-GGUF`](https://huggingface.co/cstr/voxcpm2-GGUF) | Tokenizer-free CFM diffusion AR (TSLM + RALM + LocDiT) at 48 kHz native; zero-shot + voice cloning via `--voice <wav>` | 30 languages | Apache-2.0 |
| **voxtral-tts** | [`mistralai/Voxtral-4B-TTS-2603`](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) | Ministral-3B AR (26L GQA) + 3L FM acoustic transformer (7-step Euler ODE) + Voxtral codec decoder at 24 kHz; 20 preset voices; SOTA French technical text | en, fr, de, es, it, pt, nl, ar, hi | CC&#8209;BY&#8209;NC&#8209;4.0 |
| **cosyvoice3-tts** | [`cstr/cosyvoice3-0.5b-2512-GGUF`](https://huggingface.co/cstr/cosyvoice3-0.5b-2512-GGUF) | Qwen2-0.5B AR speech-token LM + DiT-CFM (10-step Euler) + HiFT (NSF + iSTFT) at 24 kHz; baked-voice zero-shot cloning via `--voice <name>`, or any WAV via `--voice ref.wav --ref-text "<exact transcript>"`. `--backend cosyvoice3-tts-rl` selects upstream's RL-tuned talker (same companions) | 9 langs + 18 zh dialects | Apache-2.0 |
| **csm** | [`cstr/csm-1b-GGUF`](https://huggingface.co/cstr/csm-1b-GGUF) | Sesame CSM-1B conversational TTS: Llama-3.2 1B backbone + 100M depth decoder (32-codebook RVQ) + Kyutai Mimi codec at 24 kHz ([more](docs/architecture.md#csm)) | en | Apache-2.0 |
| **lfm2-audio** | [`cstr/lfm2-audio-1.5b-GGUF`](https://huggingface.co/cstr/lfm2-audio-1.5b-GGUF) + [`jp`](https://huggingface.co/cstr/lfm2-audio-1.5b-jp-GGUF) | LFM2.5-Audio ASR+TTS+S2S: FastConformer enc + LFM2 hybrid backbone + depthformer (8-codebook Mimi) + ISTFT detokenizer at 24 kHz; interleaved text+audio generation | en, ja | LFM Open v1.0 |
| **dia** | [`nari-labs/Dia-1.6B`](https://huggingface.co/cstr/dia-1.6b-GGUF) | Byte-level text encoder (12L) + AR audio decoder (18L GQA + CFG) → 9 delayed DAC codebooks + 44.1 kHz DAC codec; dialogue style with `[S1]`/`[S2]` tags (use >100-char prompts) | en | Apache-2.0 |
| **zonos-tts** | [`cstr/zonos-v0.1-transformer-GGUF`](https://huggingface.co/cstr/zonos-v0.1-transformer-GGUF) + [`cstr/dac-44khz-GGUF`](https://huggingface.co/cstr/dac-44khz-GGUF) | Zyphra Zonos-v0.1: 26L GQA AR transformer (2B) + 9-codebook DAC @ 44.1 kHz; CFG-guided; voice cloning via reference WAV ([more](docs/architecture.md#zonos-tts)) | en | Apache-2.0 |
| **bark** | [`cstr/bark-small-GGUF`](https://huggingface.co/cstr/bark-small-GGUF) | Suno Bark 3-stage GPT-2 TTS: text→semantic (12L) → coarse EnCodec (12L, 2 codebooks) → fine (12L, 8 codebooks) → EnCodec 24 kHz decoder; speaker conditioning via `.npz` prompts (`--voice <file.npz>`) | multilingual | MIT |
| **speecht5** | [`cstr/speecht5-tts-GGUF`](https://huggingface.co/cstr/speecht5-tts-GGUF) | SpeechT5 80M: char-level encoder (12L) + AR mel decoder (6L) + 5-layer conv postnet + HiFi-GAN at 16 kHz; speaker via 512-d x-vector (`--voice <xvector.bin>`) | en | MIT |
| **fastpitch** | [`cstr/fastpitch-en-GGUF`](https://huggingface.co/cstr/fastpitch-en-GGUF) | NVIDIA FastPitch 60M: non-autoregressive parallel TTS — 6L encoder + duration/pitch predictors + 6L decoder + HiFi-GAN at 22 kHz; deterministic, single forward pass ([more](docs/architecture.md#fastpitch)) | en | CC-BY-4.0 |
| **mms-grc** (opt-in) | [Local CFVOICE1 conversion](examples/grc-voice/README.md) | CPU, mono 24 kHz | Ancient Greek (`grc`) | CC BY-NC 4.0 |
| **tiny-voca** | [`cstr/tiny-voca-GGUF`](https://huggingface.co/cstr/tiny-voca-GGUF) (upstream [`oddadmix/tiny-voca-arabic-code-switching`](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching)) | Tiny-Voca v2 4.54M: feed-forward transformer + pitch-driven source-filter head at 24 kHz; Arabic + English code-switching, two voices (`arcs_male`, `arcs_female`); F16 default via `-m auto`, guard `q4_0` and F32 published too ([more](docs/architecture.md#tiny-voca)) | ar, en | Apache-2.0 |
| **bananamind-tts** | `Banaxi-Tech/BananaMind-TTS-V2.1-Preview` | BananaMind-TTS 13M: Tacotron-lite char-level encoder (Conv+BN+BiLSTM) + AR GRU decoder with location-sensitive attention + postnet + HiFi-GAN at 22 kHz; fixed voice per locale ([more](docs/architecture.md#bananamind-tts)) | en, de | Apache-2.0 |
| **parler-tts** | [`cstr/parler-tts-mini-v1.1-GGUF`](https://huggingface.co/cstr/parler-tts-mini-v1.1-GGUF) | Parler TTS Mini v1.1 (~900M): T5 encoder + MusicGen decoder + DAC 44.1 kHz; prompt-conditioned (describe voice in text via `--instruct`) | en | Apache-2.0 |
| **outetts** | [`cstr/outetts-0.3-1b-GGUF`](https://huggingface.co/cstr/outetts-0.3-1b-GGUF) | OLMo-1B talker + WavTokenizer single-codebook VQ-GAN at 24 kHz; voice cloning via speaker profile JSON (`--voice <speaker.json>`) | en | CC-BY-NC-SA-4.0 |
| **pocket-tts** | [`cstr/pocket-tts-GGUF`](https://huggingface.co/cstr/pocket-tts-GGUF) | Kyutai Pocket TTS 100M: continuous-latent AR at 12.5 Hz + one-step LSD flow + Mimi VAE 24 kHz; voice cloning via ref audio or official prepared `.safetensors` voices ([more](docs/architecture.md#pocket-tts)) | en, de, es, it, pt; fr (24L preview) | CC-BY-4.0 + gated-use conditions |
| **pokka-tts** | `cstr/pokka-mini-GGUF`, `cstr/pokka-GGUF` | bgub/pokka Pokka Mini 91M (and the 421M Pokka): Prefix-LM transformer over continuous 32-dim Mimi latents at 12.5 Hz + one-step LSD flow head + Pokka Vocos (ConvNeXt + iSTFT) at 24 kHz; 30 built-in studio voices; deterministic text frontend (normalizer, en-US/en-GB IPA lexicon, POS heteronyms) ported to C++ with token-id parity in all 25 languages (Japanese via Open JTalk); 52/52 stage parity vs PyTorch ([plan](docs/pokka/PLAN.md)) | 25 languages | Apache-2.0 (voices CC0 / CC-BY-4.0) |
| **tada** | [`cstr/tada-tts-1b-GGUF`](https://huggingface.co/cstr/tada-tts-1b-GGUF) + `HumeAI/tada-3b-ml` | Llama-3.2 1B/3B backbone + per-token FM diffusion head + TADA codec at 24 kHz; 1:1 text-to-acoustic alignment; default prompt via `tada-ref.gguf`, custom voices via `--voice <tada-ref.gguf>` built with `models/convert-tada-ref-to-gguf.py` ([more](docs/architecture.md#tada)) | en | Llama 3.2 Community License |

<details>
<summary><b>TTS feature matrix</b></summary>

| Backend | Voice cloning | Sampling | kHz | Auto-download | Flash attn |
|---------|:---:|:---:|:---:|:---:|:---:|
| vibevoice-tts | yes | temp | 24 | yes | yes |
| qwen3-tts | yes* | temp | 24 | yes | yes |
| omnivoice | yes | temp | 24 | — | — |
| kokoro | — | — | 24 | yes | — |
| orpheus | — | temp | 24 | yes | yes |
| chatterbox | yes | temp | 24 | yes | yes |
| outetts | yes (JSON) | temp | 24 | yes | yes |
| indextts | yes | temp | 24 | yes | yes |
| voxcpm2-tts | yes | — | 48 | yes | — |
| cosyvoice3-tts | yes | temp | 24 | yes | yes |
| f5-tts | yes | — | 24 | yes | — |
| irodori-tts | yes (WAV) | VoiceDesign: `--instruct` | 48 | yes | — |
| supertonic | presets F1-F5/M1-M5 | `--tts-speed`, `--tts-steps` | 44.1 | yes | — |
| csm | — | temp | 24 | yes | — |
| dia | — | temp | 44 | yes | — |
| bark | yes (.npz) | temp | 24 | yes | — |
| speecht5 | yes (xvec) | — | 16 | yes | — |
| parler-tts | — | temp | 44 | yes | — |
| fastpitch | — | — | 22 | — | — |
| mms-grc (opt-in) | — | fixed seed | 24 | — | — |
| tiny-voca | — | — (seed) | 24 | yes | — |
| piper | — | — | 22 | — | — |
| pocket-tts | yes | temp | 24 | yes | — |
| pokka-tts | yes (`--voice ref.wav`) + presets | temp | 24 | yes | — |
| tada | yes | temp | 24 | yes | — |
| dots-tts | yes (`--voice ref.wav`) | 16-step CFG Euler | 48 | yes | — |
| fireredtts3 | yes (`--voice ref.wav --ref-text "..."`) | 10-step CFG Euler | 24 | yes | — |
| confucius4-tts | yes (`--voice ref.wav`) | 25-step CFG Euler | 22.05 | yes | — |

\* CustomVoice variant only; Base uses baked speakers via `--voice <name>`.

**Output language.** `-tl <lang>` (or `-l`) selects the language to speak;
`cosyvoice3-tts`, `qwen3-tts` and `moss-tts` act on it natively. For
cross-lingual **cloning** — an English reference clip speaking German, the
subtitle-dubbing case — also pass `-sl <lang>` for the language the reference is
spoken in, so cosyvoice3 drops the reference transcript instead of carrying its
accent. Over HTTP: `"language"` + `"source_lang"` on `POST /v1/audio/speech`.
See [`docs/tts.md`](docs/tts.md#output-language-and-cross-lingual-cloning--tl---sl).

</details>

### Translation

Text-to-text translation, distinct from the audio-side `--translate`
flag (which routes audio → English text on whisper / canary / etc.).
Driven by `--text "..." -sl <src> -tl <tgt>`.

| Backend | Models | Architecture | Languages | License |
|---|---|---|---|---|
| **m2m100** | [`facebook/m2m100_418M`](https://huggingface.co/cstr/m2m100-418m-GGUF) | 12L enc + 12L dec transformer, SentencePiece 128K ([more](docs/architecture.md#m2m100--wmt21)) | 100 langs, any-to-any | MIT |
| **m2m100-wmt21** | [`facebook/wmt21-dense-24-wide-en-x`](https://huggingface.co/cstr/wmt21-dense-24-wide-en-x-GGUF) + [`facebook/wmt21-dense-24-wide-x-en`](https://huggingface.co/cstr/wmt21-dense-24-wide-x-en-GGUF) | Same as m2m100, scaled to 4.7B (24L enc) ([more](docs/architecture.md#m2m100--wmt21)) | English ↔ 7 langs (separate `en-x` / `x-en` checkpoints) | MIT |
| **marian** | [`Helsinki-NLP/opus-mt-de-en`](https://huggingface.co/Helsinki-NLP/opus-mt-de-en), [`opus-mt-en-de`](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) — hosted as `cstr/opus-mt-<src>-<tgt>-GGUF` (f16 + q8_0) for 24 directions: de↔en, fr↔de, fr↔en, ar↔de, ar↔en, it↔de, it↔en, es↔de, es↔en, he↔de, en→he, he→en, tr→en, en→tr (he→en and en→tr are the larger `tc-big` models); other pairs via `models/convert-marian-to-gguf.py` | MarianMT 6L enc + 6L dec transformer, d=512, ~75M parameters, SentencePiece unigram + 58K joint vocab ([more](docs/architecture.md#marian)) | one direction per checkpoint (de→en, en→de) | CC-BY-4.0 (OPUS-MT; attribution required) |
| **madlad** | [`google/madlad400-3b-mt`](https://huggingface.co/cstr/madlad400-3b-mt-GGUF) | T5 enc-dec (12L+12L, d=2048, gated-GELU, RMSNorm) ([more](docs/architecture.md#madlad)) | 419 languages | Apache-2.0 |
| **plamo-3-translate** (translation LLM, `--translate-model`) | [`pfnet/plamo-3-translate-0.8b`](https://huggingface.co/pfnet/plamo-3-translate-0.8b) — PFN's own [`pfnet/plamo-3-translate-0.8b-GGUF`](https://huggingface.co/pfnet/plamo-3-translate-0.8b-GGUF) (Q4_K_M, `-m auto`; the 2B/8B/31B GGUFs share the architecture but are not validated here) | PLaMo-3 decoder (sliding-window + YaRN full attention), prompted in its PFML3 format ([more](docs/streaming.md#plamo-3-translate)). **Built with PLaMo** | 53 languages, any-to-any | [PLaMo Community License](https://plamo.preferredai.jp/info/plamo-community-license-en) (commercial use needs registration with PFN; gated: `--accept-license plamo-community-license`) |

```bash
# m2m100 base (production-ready)
./build/bin/crispasr --backend m2m100 -m auto \
    --text "Hello world, how are you today?" \
    -sl en -tl de
# → Hallo Welt, wie bist du heute?

# WMT21 dense (English ↔ X, 4.7B — auto-downloads ~2.5 GB).
# Two separate checkpoints: en-x for English-source, x-en for
# English-target. Pick the one matching your `-sl`/`-tl` direction
# (or pass an explicit `-m <path>` to load the other manually).
./build/bin/crispasr --backend m2m100-wmt21 -m auto \
    --text "The president said he would not attend." \
    -sl en -tl de   # uses wmt21-dense-24-wide-en-x

./build/bin/crispasr --backend m2m100-wmt21 \
    -m models/wmt21-dense-24-wide-x-en-q4_k.gguf \
    --text "Le président a dit qu'il ne serait pas présent." \
    -sl fr -tl en   # uses wmt21-dense-24-wide-x-en

# Opus-MT / MarianMT (one small model per direction: `-m auto` is de→en,
# `-m opus-mt-en-de` the other way; ~84 MB, CC-BY-4.0)
./build/bin/crispasr --backend marian -m auto \
    --text "Die Konferenz findet am 3. Oktober in Berlin statt." \
    -sl de -tl en --beam-size 1
# → The conference will take place on 3 October in Berlin.

# MADLAD-400 3B (419 languages, bit-token-identical to Python SP)
./build/bin/crispasr --backend madlad -m auto \
    --text "Hello world." \
    -sl en -tl ta

# PLaMo 3 Translate 0.8B (translation LLM; also hy-mt2 / hy-mt3 / index-translate)
./build/bin/crispasr --translate-model plamo-3-translate --accept-license plamo-community-license \
    --text "会議は来週の月曜日に変更されました。" -sl ja -tl en
# → The meeting has been changed to next Monday.   (Q4_K_M; F32/BF16/Q8_0 and HF: "rescheduled for")
# ... with the model card's options: context, a glossary file, Japanese style
./build/bin/crispasr --translate-model plamo-3-translate --accept-license plamo-community-license \
    --text "オーナーでフィルタリングすることもできます。" -sl ja -tl en --translate-context "プロジェクト管理ツールのヘルプページです。"
./build/bin/crispasr --translate-model plamo-3-translate --accept-license plamo-community-license \
    --text "This system is convenient." -sl en -tl ja --translate-style polite \
    --translate-glossary terms.tsv   # one "term<TAB>translation" or "term = translation" per line
# ... with translation history: each line sees the previous lines (source + translation)
./build/bin/crispasr --translate-model plamo-3-translate --accept-license plamo-community-license \
    -sl ja -tl en --translate-history 2 --text "$(printf '昨日、母に電話しました。\n元気そうでした。')"
```

For 2-stage pipelines (e.g., ASR → m2m100), use the dedicated
`--tr-sl` / `--tr-tl` flags; they fall back to `-sl` / `-tl` when
unset, so single-stage standalone usage is just `-sl/-tl`.

### Post-processing models

Work with all backends.

| Model | Task | Architecture | Languages | License | HuggingFace |
|---|---|---|---|---|---|
| **FireRedPunc** | Punctuation restoration | BERT-base (12L, d=768), 5 classes | Chinese + English | Apache-2.0 | [`cstr/fireredpunc-GGUF`](https://huggingface.co/cstr/fireredpunc-GGUF) |
| **fullstop-punc** | Punctuation restoration | XLM-RoBERTa-large (24L, d=1024), 6 classes | EN, DE, FR, IT | MIT | [`cstr/fullstop-punc-multilang-GGUF`](https://huggingface.co/cstr/fullstop-punc-multilang-GGUF) |
| **punctuate-all** | Punctuation restoration | XLM-RoBERTa-base (12L, d=768), 6 classes | 12 languages | MIT | [`cstr/punctuate-all-GGUF`](https://huggingface.co/cstr/punctuate-all-GGUF) |
| **PCS** | Punc + truecase + SBD | XLM-RoBERTa-base (12L), 4 heads | 47 languages | Apache-2.0 | `--punc-model pcs` |
| **truecaser&#8209;lstm** | German truecasing (best) | BiLSTM char-level (2×150, 3.2 MB, 97.9% F1) | German | Apache-2.0 | `--truecase-model lstm` |
| **truecaser&#8209;crf** | German truecasing | CRF + context features (8.5 MB) | German | MIT | `--truecase-model crf` |
| **truecaser&#8209;de** | German truecasing (simple) | Statistical word-frequency (71K entries, 1.7 MB) | German | MIT | `--truecase-model auto` |
| **CLD3** | Text language ID | Embedding-bag → FC + ReLU → softmax (~1.5 MB F32) | 109 ISO 639-1 | Apache-2.0 | [`cstr/cld3-GGUF`](https://huggingface.co/cstr/cld3-GGUF) |
| **GlotLID-V3** | Text language ID | fastText supervised, flat softmax | 2102 ISO 639-3 + script | Apache-2.0 | [`cstr/glotlid-GGUF`](https://huggingface.co/cstr/glotlid-GGUF) |
| **LID-176** | Text language ID | fastText supervised, hierarchical softmax | 176 ISO 639-1 | CC-BY-NC-4.0 | [`cstr/fasttext-lid176-GGUF`](https://huggingface.co/cstr/fasttext-lid176-GGUF) |

### Audio codecs

Shared codec modules used by TTS backends. Also available standalone for encode/decode.

| Model | Architecture | Sample Rate | Token Rate | License | HuggingFace |
|---|---|---|---|---|---|
| **MioCodec v2** | WavLM encoder → FSQ(12800) → Transformer decoder + AdaLN-Zero + SnakeBeta upsampler + iSTFT | 44.1 kHz | 25 Hz (341 bps) | MIT | [`cstr/miocodec-v2-44k-GGUF`](https://huggingface.co/cstr/miocodec-v2-44k-GGUF) |
| **SNAC 24 kHz** | 3-codebook RVQ + decoder blocks (stride 8/8/4/2) | 24 kHz | 3×12.5 Hz | MIT | [`cstr/snac-24khz-GGUF`](https://huggingface.co/cstr/snac-24khz-GGUF) |

All runtimes share ggml-based inference. The speech-LLM backends (**qwen3**, **voxtral**, **voxtral4b**, **granite**, **glm-asr**, **kyutai-stt**) inject audio encoder frames directly into an autoregressive language model's input embeddings, instead of using a dedicated CTC/transducer/seq2seq decoder. The **fastconformer-ctc** backend hosts the NeMo FastConformer-CTC standalone ASR family — `stt_en_fastconformer_ctc_{large,xlarge,xxlarge}` and the architecturally-identical `parakeet-ctc-{0.6b,1.1b}` (different training data + tokenizer, same encoder + head shape) — with greedy CTC decoding. Same C++ runtime as the canary-ctc aligner.

### Music & audio analysis

Beyond speech, CrispASR runs several music/audio analysis tasks — each a small
GGUF with the architecture auto-detected, no Python. See [`docs/cli.md`](docs/cli.md)
for the per-task flags and output formats.

- **Source separation** (`--separate`) — split a mix into stems
  (`<input>_<stem>.wav`) via **mel-band-roformer** (vocal/instrumental, MIT),
  **htdemucs** (4-stem), or [**mini-bs-roformer**](docs/mini-bs-roformer.md)
  (HiDolen V2.5, 46.2M parameters, stereo bass/drums/other/vocals at 44.1 kHz).
  `--stems vocals,drums` selects a subset; `--sep-output-dir` sets the output
  location. Mini BS RoFormer uses an explicitly converted local GGUF.
  The [**SCNet / SCNet-large candidate backend**](docs/scnet.md) adds native
  four-stem separation with local F16/Q8_0/Q4_K GGUFs; original-checkpoint
  fidelity and paired performance remain qualification gates.
- **Voice isolation** (`--separate` with a [**voice-isolator**](docs/voice-isolator.md)
  GGUF) — Inworld Voice Isolator v1 (Apache-2.0, 48 kHz): cleans noisy speech
  into `<input>_voice.wav` plus the removed `<input>_background.wav`. Offline
  and realtime (causal, 20 ms look-ahead) checkpoints; also served by
  `--separate-model` on `/v1/audio/separation` and `Session.separate()`.
- **Speaker separation** (`--separate --backend mtsidon`) — SaruLab
  [**MT-Sidon**](docs/mt-sidon.md): one restored 24 kHz track per speaker of a
  conversation, up to four speakers found automatically (weights CC-BY-NC-4.0,
  non-commercial use only).
- **Piano transcription** (`--backend piano-transcription`) — piano audio →
  note events (88 keys @ 100 fps, ByteDance/Kong CRNN; F16 GGUF ≈ 77 MB).
- **Polyphonic note events** (`--backend basic-pitch`) — Spotify Basic Pitch,
  any instrument → note events (~110 KB model).
- **Multi-instrument transcription** (`--backend mt3`, alias
  `music-transcription`) — MT3's T5 encoder/decoder emits note events with
  per-instrument programs (F16 GGUF ≈ 96 MB).
- **Onsets & Frames** (`--backend onsets-and-frames`) — Hawthorne et al.'s
  piano transcriber (MIT), the best solo-piano model here per megabyte:
  **69.0% note F1 on MusicNet's piano pieces against Basic Pitch's 57.5%**,
  and F1-identical to its ONNX export at f32 and Q8_0. Q4_0 GGUF 18.6 MiB,
  Q8_0 30.8 MiB, F32 101.9 MiB. See
  [docs/music-transcription/ONSETS_AND_FRAMES.md](docs/music-transcription/ONSETS_AND_FRAMES.md).
- **hFT-Transformer** (`--backend hft-transformer`) — Toyama et al.'s
  hierarchical frequency-time transformer (MIT), the most accurate solo-piano
  model here and by far the smallest: **70.5% note F1 on MusicNet's piano
  pieces** from 5.5 M parameters, Q8_0 GGUF 7.0 MiB, Q4_0 4.5 MiB, F32
  21.8 MiB. It is also much the most expensive to run — 249 GFLOP of matrix
  multiply per 2 s of audio, and quantisation makes it *slower*, not faster, on
  a CPU without int8 dot-product instructions. Read
  [docs/music-transcription/HFT_TRANSFORMER.md](docs/music-transcription/HFT_TRANSFORMER.md)
  before choosing it over `onsets-and-frames`.
- All five take `--piano-format text|json|midi`; `midi` writes a Standard
  MIDI File.
- **Guitar tablature** (`--tab`) — per-frame fret-per-string grid via **TabCNN**
  (Wiggins & Kim, ISMIR 2019; CC BY 4.0 weights). The backend emits per-string
  emission scores, not a decided tablature — run your own constrained Viterbi via
  `crispasr_session_tab_emissions()` for playable output.
- **Beat / downbeat tracking** (`--beats`) — beat grid via **Beat This!** (CPJKU,
  ISMIR 2024; MIT for code *and* weights, no patent-encumbered DBN).
- **Chord recognition** (`--chords`) — chord timeline (`.lab`) via **BTC** (ISMIR
  2019). Weights are CC-BY-NC-SA, gated behind `--accept-license cc-by-nc-sa-4.0`.
- **Pitch / F0 estimation** (`--pitch`) — monophonic pitch track via **CREPE** (MIT).

## Feature matrix

Run `crispasr --list-backends` to see it live. Each backend declares capabilities at runtime; if you ask for a feature the selected backend does not support, CrispASR prints a warning and silently ignores the flag.

**Sortable / filterable view:** [`docs/feature-matrix.html`](docs/feature-matrix.html) — click any column header to sort, type to filter rows, click cap pills to require a capability. Generated from `crispasr --list-backends-json` (single source of truth — drift impossible). Regenerate via `python tools/gen-feature-matrix.py`. A Markdown twin lives at [`docs/feature-matrix.md`](docs/feature-matrix.md).

The static table below is a curated subset focusing on the ASR backends and the cross-cutting features that matter for ASR pipelines. The full 119-backend × 27-cap surface is in the generated views.

<!-- Generated from `crispasr --list-backends` + cross-cutting features. -->

| Feature | whisper | parakeet | canary | cohere | granite | granite&#8209;4.1 | voxtral | voxtral4b | qwen3 | fc&#8209;ctc | wav2vec2 | glm&#8209;asr | kyutai&#8209;stt | firered | moonshine | moon&#8209;stream | omniasr | omniasr&#8209;llm | vibevoice | gemma4&#8209;e2b | mimo&#8209;asr | funasr | paraformer | sensevoice |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Native timestamps | ✔ | ✔ | ✔ | ✔ | | | | | | | | | ✔ | | | | | | | | | | | |
| CTC timestamps | | | ✔ | | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| Word-level timing | ✔ | ✔ | ✔ | ✔ | `-am` | ✔† | `-am` | `-am` | `-am` | `-am` | `-am` | `-am` | ✔ | `-am` | `-am` | `-am` | `-am` | `-am` | | `-am` | `-am` | `-am` | | `-am` |
| Per-token confidence | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | | | ✔ | ✔ | | |
| Language auto-detect | ✔ | ✔ | LID | LID | LID | LID | LID | LID | ✔ | LID | LID | ✔ | LID | LID | LID | LID | LID | LID | LID | ✔ | ✔ | LID | LID | ✔ |
| Speech translation | ✔ | | ✔ | | ✔ | ✔ | ✔ | | ✔ | | | | | | | | | | | | | | | |
| Speaker diarization | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| Grammar (GBNF) | ✔ | | | | | | | | | | | | | | | | | | | | | | | |
| Temperature sampling | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | | | ✔ | ✔ | | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | | |
| Beam search | ✔ | | | | ✔ | ✔ | ✔ | | ✔ | | | ✔ | ✔ | ✔ | ✔ | | ✔ | ✔ | | | | | | |
| Flash attention | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | | | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| Punctuation toggle | | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | | | ✔ | ✔ | | ✔ | | ✔ | ✔ | | | | ✔ | | ✔ |
| Punc restoration | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp | pp |
| Source / target language | | | ✔ | | ✔ | ✔ | ✔ | | ✔ | | | | | | | | | | | | | | | |
| Audio Q&A (`--ask`) | | | | | * | * | ✔ | | * | | | * | | | | | | | | * | * | | | |
| Streaming | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| Auto-download (`-m auto`) | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| KV quant (`CRISPASR_KV_QUANT`, plus per-half `_K` / `_V`) | | | | | ✔ | ✔ | ✔ | ✔ | ✔ | | | ✔ | | | | | | ✔ | | ✔ | ✔ | ✔ | | |
| mmap weights (`CRISPASR_GGUF_MMAP`) | | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| TTS | | | | | | | | | | | | | | | | | | | ✔ | | | | | |

The matrix above covers 24 ASR backends. **Additional ASR backends** not shown: `nemotron` (39-lang streaming ASR with cache-aware FastConformer + RNN-T), `lfm2-audio` (ASR + TTS + S2S in one model), `lfm3-audio` (LFM3-Audio-2B, prompt-steered multilingual ASR; WIP), `moss-audio` (audio understanding + ASR), `moss-transcribe` (Qwen3-Omni encoder + Qwen3-1.7B ASR), `hojo-asr` (Qwen3-Omni encoder + Conformer adapter + Qwen3-4B multilingual ASR), `jais-asr` (Qwen3-Omni encoder + K2-Horizon 3.7B, Arabic dialects + English), `mini-omni2` (ASR + TTS + S2S), `kugelaudio` (7B audio understanding). See [`docs/feature-matrix.md`](docs/feature-matrix.md) for the full 109-backend matrix. **TTS-only backends** (`tiny-voca`, `kokoro`, `qwen3-tts` + variants, `vibevoice-tts`, `orpheus` + DE variants, `chatterbox` / `chatterbox-turbo` / `chatterbox-nano` / `kartoffelbox-turbo` / `lahgtna-chatterbox`, `dia`, `bark`, `outetts`, `zonos`, `csm`, `f5-tts`, `irodori-tts`, `supertonic`, `parler-tts`, `speecht5`, `piper`, `fastpitch`, `pocket-tts`, `melotts`, `cosyvoice3`, `voxcpm2`, `tada-tts`) all carry the TTS, AUTO_DOWNLOAD, TEMPERATURE, and FLASH_ATTN caps; per-backend cloning + voice-pack support is documented in the [Text-to-Speech models](#text-to-speech-models) table above and [`docs/tts.md`](docs/tts.md). The vibevoice and lfm2-audio columns mark dual-mode (ASR + TTS) backends.

Nemotron managed downloads use pinned F16 (~1.3 GB); the former Q4 default fails the fixed CPU/T4 original-reference controls. See the [default qualification and existing-release usage](docs/historical/nemotron-default-policy-2026-10-26.md).

**Key:** ✔ = native/built-in, `-am` = via CTC forced aligner (`-am canary-ctc-aligner.gguf` or `-am qwen3-forced-aligner.gguf`), **LID** = via external language identification pre-step (`-l auto`), **pp** = via `--punc-model` post-processor (FireRedPunc or fullstop-punc), * = experimental or partial support, † = PLUS variant only (native `[T:N]` word timestamps with `-owts`; base uses `-am`). granite-4.1 covers both the regular and `-plus` variants; granite-4.1-nar is a non-autoregressive variant with encoder+projector only (no LLM decode features). The **KV quant** row marks backends that honor `CRISPASR_KV_QUANT={f16,q8_0,q4_0}` — CTC-style backends without a KV cache (parakeet, fc-ctc, wav2vec2, kyutai-stt, firered, moonshine variants, omniasr-CTC) don't apply. The same backends also honor the per-half `CRISPASR_KV_QUANT_K` / `CRISPASR_KV_QUANT_V` overrides (llama.cpp `--cache-type-k` / `--cache-type-v` parity) for asymmetric K-vs-V precision; common recipe `K=q8_0 V=q4_0` saves ~40 % more KV memory than symmetric Q8_0. The **mmap weights** row marks backends consuming `core_gguf::load_weights()` and therefore honoring `CRISPASR_GGUF_MMAP=1`; whisper itself uses upstream's loader and is unaffected. See [`docs/cli.md`](docs/cli.md) Memory footprint for usage + recommended combos.

**Speaker diarization** as a post-processing step via `--diarize`:
- `energy` / `xcorr` — stereo-only, no extra deps
- `foxnose` — **best accuracy, no external deps**: WeSpeaker ResNet34-LM embeddings + GMM/BIC speaker counting + spectral clustering + Viterbi smoothing. Estimates the speaker count rather than needing it up front; `--diarize-embedder auto` fetches the GGUF (24 MB, CC-BY-4.0). 7.3 % DER on VoxConverse dev where `pyannote` + TitaNet scores 7.8 %, and 3.18 % vs the upstream reference's 3.07 % when scored on turns ([more](docs/architecture.md#foxnose-diarize))
- `sortformer` — NVIDIA [Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (streaming Sortformer v3, #466): one end-to-end network, up to 8 speakers in order of appearance, overlap-aware, no embedder or clustering. `--diarize-model auto` fetches NVIDIA's 107 MB q8_0 GGUF (OpenMDW-1.1, commercial use allowed). Matches transformers exactly on every p > 0.5 decision ([more](docs/architecture.md#nemotron3-diar-sortformer))
- `pyannote` — native GGUF (no Python, no sherpa-onnx); add `--diarize-embedder auto` (TitaNet) or `--diarize-embedder indextts` (ECAPA-TDNN) for globally stable speaker IDs across long files
- `sherpa` / `ecapa` — external [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) subprocess; runs once globally on full audio for consistent speaker IDs (#110)
- `vad-turns` — mono-friendly gap-based proxy

The server endpoint supports `response_format=diarized_json` for structured speaker-labelled output with normalised speaker letters (A, B, C …) — see [`docs/server.md`](docs/server.md#diarized-json-format-206).

Full reference + tuning knobs (cluster threshold, max speakers, pluggable embedder adapters): see [`docs/cli.md#diarization`](docs/cli.md#diarization).

**Language identification** for backends without native LID: `--lid-backend whisper` (default, 75 MB ggml-tiny.bin), `--lid-backend silero` (native GGUF, 16 MB, 95 languages), or `--lid-backend firered` (FireRedLID, 1.7 GB, 120 languages — Conformer encoder + Transformer decoder).

**Voice activity detection**: `--vad` uses the default Silero VAD (~885 KB, auto-downloaded). Each VAD segment is transcribed independently, producing separate SRT/VTT entries with correct timestamps. Use `--vad --split-on-punct` for best subtitle output. VAD backends: Silero (default), FireRedVAD (`-vm firered`, recommended), MarbleNet (`-vm marblenet`, 439 KB, 6 languages), Euphon VAD-R (`-vm euphon`, 6.8 MB, keeps more speech under loud music, but also more music; `-vm silero+euphon` averages both), WebRTC (`-vm webrtc`, no model file), Whisper-VAD-EncDec (`-vm whisper-vad`, experimental).

**Japanese/Chinese subtitles**: `--split-on-punct` preserves the decoder's original text and uses available word times as local anchors, with additional breaks for long passages and silence. These CJK rules apply per sentence, so in mixed-language audio (one segment with English, French and Japanese, as Cohere v2 returns) the other sentences split at sentence ends only ([#771](https://github.com/CrispStrobe/CrispASR/issues/771)). `--no-cjk-length-split` keeps the CJK rules without the 42-character target; `--no-split-cjk` turns them off. Cohere v2 retains byte-fallback kanji and punctuation in native alignment; repetition loops at low beam widths, exact or irregular, receive one beam-5 retry and, if that loops too, are decoded in shorter parts ([#672](docs/validation/issue672-irregular-loop.md), [#674](docs/validation/issue674-loops-beyond-beam5.md)). For Japanese recordings, `-bs 5 --vad -vm firered --split-on-punct` is a useful starting point, although VAD can change recognition. To override native timestamps with Qwen3, use `-am MODEL --force-aligner`; long input requires complete native text/audio anchors or matching short VAD clips. Failed or collapsed alignment retains the native result. [Issue #668 validation](docs/validation/issue668-japanese-subtitles.md) distinguishes verified repairs from remaining timing and platform limits.

**Punctuation restoration** (`--punc-model`): CTC-based backends output lowercase without punctuation. Named shortcuts: `auto`/`firered` (Chinese+English), `fullstop` (EN/DE/FR/IT, XLM-R-large), `punctuate-all` (12 languages, XLM-R-base), `pcs` (47 languages, punc + truecasing + sentence boundary detection in one model; a 167 MB mixed-precision 4-bit file with encoder layer 0 and the truecase head at Q8_0. The older all-4-bit files stay selectable as `pcs-q4k` and `pcs-q4k-imatrix`). Or pass a GGUF path directly. Also available via Python/Rust/Dart wrappers (`crispasr.PuncModel`).

The managed [`punctuate-all` checkpoint](https://huggingface.co/kredor/punctuate-all) has no documented Japanese, Chinese or Korean support. Its whitespace-based restoration cannot add internal punctuation within an unspaced word. The CLI warns for known CJK language names or codes and continues with the requested model. For Cohere's native punctuation, omit `--punc-model` or use `--punc-model none`; use `--split-on-punct` to split long subtitle passages. [Issue #667 song validation](docs/validation/issue667-japanese-songs.md) compares the old and repaired formatters using fresh native timestamps from the supplied audio.

**Truecasing** (`--truecase-model`): Restore German noun/name capitalization in lowercase ASR output. Three options in ascending quality: `auto` (statistical, 1.7 MB), `crf` (CRF with context, 8.5 MB), `lstm` (BiLSTM char-level, 3.2 MB, **recommended** — 97.9% F1, handles adjective/noun distinction and formal "Ihnen"). All auto-download from [`cstr/truecaser-de`](https://huggingface.co/cstr/truecaser-de). Or use `--punc-model pcs` for neural punc + truecasing in one pass (47 languages).

<details>
<summary>Which backends produce punctuation natively?</summary>

| Backend | Punctuation | Capitalization | Notes |
|---|:-:|:-:|---|
| whisper | ✔ | ✔ | Full punctuation and casing |
| parakeet | ✔ | ✔ | |
| canary | ✔ | ✔ | |
| cohere | ✔ | ✔ | Toggleable via `--no-punctuation` |
| cohere_v2 | ✔ | ✔ | `--transcript-mode clean` drops fillers and repetitions |
| granite | ✔ | ✔ | LLM output |
| voxtral | ✔ | ✔ | LLM output |
| voxtral4b | ✔ | ✔ | LLM output |
| qwen3 | ✔ | ✔ | LLM output |
| funasr | ✔ | ✔ | LLM output (Qwen3-0.6B decoder). Chinese chars carry full-width period; mlt-nano variant adds Latin-script casing + punctuation. |
| sensevoice | ✔ | ✔ | CTC output with native ITN — toggle off via `--no-punctuation`, which controls Arabic-digit vs spelled-out numerals + comma/period emission. |
| paraformer | **no** | **no** | NAR character-level output — add `--punc-model` |
| gigaam | ✔ (`e2e_*`, v4 / Multilingual-v2 `e2e`) | ✔ (`e2e_*`, v4 / Multilingual-v2 `e2e`) | The `e2e_*` revisions carry punctuation + casing + inverse text normalization in the SentencePiece vocabulary (GigaAM-v4 and Multilingual-v2: the `e2e` head; their `raw` head is lowercase and unpunctuated). The charwise `ctc` / `rnnt` revisions emit lowercase Cyrillic with no punctuation — but auto-restoration is still suppressed for them, because the auto-enabled FireRedPunc is a Chinese/English model and injects full-width CJK punctuation into Russian. Use an `e2e_*` revision for punctuated output, or pass an explicit `--punc-model`. |
| glm-asr | ✔ | ✔ | LLM output |
| kyutai-stt | ✔ | ✔ | LLM output |
| moonshine | ✔ | ✔ | Encoder-decoder output |
| **fastconformer-ctc** | **no** | **no** | CTC — add `--punc-model` |
| **wav2vec2** | **no** | **no** | CTC — add `--punc-model` |
| **firered-asr** | **no** | **no** | CTC — add `--punc-model` |
| **omniasr** (CTC) | **no** | **no** | CTC — add `--punc-model` |
| **omniasr** (LLM) | ✔ | ✔ | Autoregressive decoder |

Other freely-licensed alternatives that could be added: [felflare/bert-restore-punctuation](https://huggingface.co/felflare/bert-restore-punctuation) (MIT, English, includes truecasing), [xashru/punctuation-restoration](https://github.com/xashru/punctuation-restoration) (Apache-2.0, 40+ languages, BiLSTM-CRF).

</details>

**Progressive subtitle output** (`--flush-after`): By default, non-whisper backends buffer all segments and print output at the end. For real-time subtitle consumption (PotPlayer, custom media players), use `--flush-after 1` to print each SRT entry to stdout immediately after its VAD segment is transcribed:

```bash
crispasr --backend parakeet -m parakeet.gguf --vad --flush-after 1 -osrt -f long_audio.wav
# SRT entries appear progressively as each segment finishes
```

**JSON output with language detection**: When using `-l auto -oj`, the JSON output includes detected language info:
```json
{
  "crispasr": {
    "backend": "cohere",
    "language": "en",
    "language_detected": "en",
    "language_confidence": 0.977,
    "language_source": "ecapa"
  },
  "transcription": [...]
}
```

### Which backend should I pick?

| Need | Pick |
|---|---|
| Battle-tested, all features exposed | **whisper** |
| Lowest English WER | **cohere** |
| **Fastest** (16x realtime on CPU) | **moonshine** (tiny), **fc-ctc** (10x) |
| Multilingual + word timestamps + fast | **parakeet** (2.9x RT) |
| Multilingual with **explicit language control** | **canary** |
| **Speech translation** (X→en or en→X) | **canary**, **voxtral**, **qwen3** |
| **30 languages + Chinese dialects** | **qwen3** |
| **1600+ languages** | **omniasr** (CTC or LLM) |
| **Realtime streaming ASR** (native incremental encoder, ~2× RT feed; sub-second-token target deferred to phase 2) | **voxtral4b** |
| Highest-quality offline speech-LLM | **voxtral** |
| Apache-licensed speech-LLM | **granite**, **voxtral**, **qwen3**, **omniasr-llm** |
| **Lightweight CTC-only** (fast, no decoder) | **wav2vec2**, **fc-ctc**, **data2vec**, **omniasr** |
| **Russian** | **gigaam** (`e2e_rnnt` — 8.4 % avg WER, punctuation + ITN), **whisper**, **qwen3** |
| **Mandarin + Chinese dialects** | **firered-asr**, **qwen3**, **glm-asr**, **funasr**, **paraformer**, **sensevoice** |
| **Multilingual (31 langs) speech-LLM** | **fun-asr-mlt-nano**, **qwen3**, **omniasr-llm**, **gemma4-e2b** |
| **Multilingual (50+ langs) + LID + audio-event in one pass** | **sensevoice** (encoder-only CTC, non-AR, 15× faster than Whisper-Large) |

### CPU performance tips

Audio-LLM backends (`qwen3`, `voxtral`, `granite`, `glm-asr`, etc.) run full
transformer decoder stacks (28+ layers, 2048-dim) and are **dramatically slower
on CPU** than encoder-only backends. On older dual-core hardware they can drop
below 0.01× realtime. If you're on CPU-only hardware:

- Prefer **moonshine** (16× RT), **fc-ctc** (10× RT), **parakeet** (2.9× RT),
  or **whisper** for usable speeds.
- Use `--flush-after 1` to see results as each VAD slice completes instead of
  waiting for the entire file.
- Use `-pp` / `--print-progress` for per-slice progress indicators on all
  backends (unified backends show slice-level progress; whisper shows
  encoder-level progress).
- Quantize models to Q4_K or Q5_K to reduce memory and compute.

### Language detection for backends that don't do it natively

Cohere, canary, granite, voxtral and voxtral4b need an explicit
language code up front. If you don't know the language, pass
`-l auto` and crispasr runs an optional LID pre-step before the main
transcribe() call:

```bash
# Downloads ggml-tiny.bin (75 MB, 99 languages) on first use
crispasr --backend cohere -m $TC/cohere-transcribe-q5_0.gguf \
         -f unknown.wav -l auto
# crispasr[lid]: detected 'en' (p=0.977) via whisper-tiny
# crispasr: LID -> language = 'en' (whisper, p=0.977)
```

These LID providers are available:

- `--lid-backend whisper` (default) — uses a small multilingual ggml-*.bin model via the crispasr C API. Auto-downloads ~75 MB on first use. 99 languages.
- `--lid-backend silero` — native GGUF port of Silero's 95-language classifier. 16 MB F32. Runs as a ggml graph (multi-threaded SIMD on CPU, GPU offload on Metal/CUDA; on Vulkan the graph is routed to CPU pending an upstream kernel fix). Analyzes the first 30 s of audio (`CRISPASR_SILERO_LID_MAX_S` overrides); `CRISPASR_SILERO_LID_LEGACY=1` restores the old scalar path.
- `--lid-backend ecapa` — **recommended**: ECAPA-TDNN (Apache-2.0). Purpose-built for language ID. Very high accuracy on TTS benchmark. Two variants via `--lid-model`:
  - [`cstr/ecapa-lid-107-GGUF`](https://huggingface.co/cstr/ecapa-lid-107-GGUF) — VoxLingua107, 43 MB F16, 107 languages, ISO codes (en, de, ...). **Default.**
  - [`cstr/ecapa-lid-commonlanguage-GGUF`](https://huggingface.co/cstr/ecapa-lid-commonlanguage-GGUF) — CommonLanguage, 40 MB F16, 45 languages, full names (English, German, ...).
- `--lid-backend firered` — FireRedLID (Conformer encoder + Transformer decoder). Q4_K (544 MB), 120 languages including Chinese dialects. Slower but covers more languages.
- `--lid-backend probe` — no second model at all: ask the **ASR model itself**. Transcribes a 20 s clip once per language the model declares and keeps the best-scoring candidate (length × text-LID agreement × distinct-token ratio², the last term catching the repetitive output a wrong-language prompt produces). Currently implemented by **cohere**. The reason to prefer it is correctness, not just the saved download: an external detector knows 99 languages while Cohere Transcribe accepts 14 — and its Arabic finetune only `en`/`ar` — so external LID regularly returns a language the model was never trained on, and Cohere answers a wrong language *fluently* rather than failing. The probe cannot. Cost is one encode + one short decode per candidate, so it runs automatically only for a model with ≤ 4 languages (`CRISPASR_COHERE_PROBE_MAX_LANGS`); `CRISPASR_COHERE_PROBE_TEXTLID=0` drops the text-LID agreement term.

  **The ceiling is about cost, not accuracy.** Measured on the real models: the two-language Arabic finetune picks `ar` for an Arabic clip (p=0.675) and `en` for `samples/jfk.wav` (p=0.647); the 14-language base model, probed across all 14, also gets both right (`en` p=0.169, `ar` p=0.254) — it is simply slower than an external detector. The encoder output is language-independent, so the probe encodes **once** and decodes per candidate (encode is ~87 % of a pass); a 14-candidate probe measured **12 s → 4-5 s** against one-encode-per-candidate, byte-identical output. `CRISPASR_COHERE_PROBE_REUSE_ENC=0` restores the naive path.

  The one soft spot worth knowing: asking the model for a language it was *not* trained on can yield a clean translation rather than garbage, which a text LID then confirms — "fluent French out" is not evidence of French in. That is what makes a mismatched whitelist dangerous, and it is measurable: force a 14-language list onto the two-language Arabic finetune and its `fr` probe returns real French and wins. The real base model's `fr` probe instead code-switches ("Et so, my fellow Americans…", agreement 0.00) and loses, as it should.

These VAD providers are available:

- **Silero VAD** (default) — ~885 KB, auto-downloaded via `--vad`. Industry-standard, well-tested.
- **FireRedVAD** — DFSMN-based, 2.4 MB, F1=97.57%. Pass `--vad -vm firered` to auto-download. Recommended.
- **MarbleNet** — NVIDIA 1D separable CNN, 439 KB, 6 languages (EN/DE/FR/ES/RU/ZH). Pass `--vad -vm marblenet` to auto-download. Smallest model. ([`cstr/marblenet-vad-GGUF`](https://huggingface.co/cstr/marblenet-vad-GGUF))
- **Euphon VAD-R** — causal transformer, 6.5M parameters, 6.8 MB Q8_0, no look-ahead. Pass `--vad -vm euphon` to auto-download. It keeps more of the speech under loud music than Silero, but also takes more music for speech; `-vm silero+euphon` averages the two and avoids most of that: [measured here](docs/cli.md#euphon-vad-r-and-music). Slower than Silero: about 0.7 s per minute of audio on four x86 threads. `--stream` and the server's `/v1/realtime` keep its state between chunks. For voice agents, `crispasr_turns_*` in the C API and `TurnDetector` in every language binding also report [end of turn, interruptions and short responses](docs/bindings.md#turn-taking-for-voice-agents), as do `crispasr --turns` for a recording and `/v1/realtime` with [`semantic_vad`](docs/server.md#turns-decided-by-a-model-semantic_vad). ([`tetiai/euphon-vad-r-GGUF`](https://huggingface.co/tetiai/euphon-vad-r-GGUF), Apache-2.0)
- **Whisper-VAD-EncDec** *(experimental)* — Whisper-base encoder + TransformerDecoder head, 22 MB Q4_K. Trained on Japanese ASMR; may not generalise well to all domains. Pass `--vad -vm whisper-vad`. Slower than others (~1s vs ~50ms). ([`cstr/whisper-vad-encdec-asmr-GGUF`](https://huggingface.co/cstr/whisper-vad-encdec-asmr-GGUF))

Pass `--lid-backend off` to skip LID entirely.

By default, the external detector checks the first 15 seconds. Pass
`--lid-full-recording` with `--detect-language` to classify each 15-second
window and return one language for the recording. The same opt-in applies to
external or self-probe LID during `-l auto` transcription. The final language
is chosen by the duration of non-silent windows; ties keep the first language
seen. Near-silent windows are skipped. A final fragment under five seconds is
classified with preceding context but counted by its own duration. The reported
confidence is a support estimate, not a calibrated recording-wide posterior.
It takes longer on long recordings and reports one dominant language,
not language changes over time. For standalone detection, no ASR model is needed:

Native providers reuse a loaded detector across windows. The sherpa-ONNX
subprocess fallback launches and loads its model once per window, so this mode
can be substantially slower with that provider.

```bash
crispasr --detect-language --lid-full-recording -f recording.wav
```

### Text language identification (post-ASR / standalone)

Audio LID (above) tags **what was spoken**; text LID tags **what was
written**. Text LID runs on a transcript or any UTF-8 string and is
useful for routing post-ASR pipelines (translation, punctuation, sub
selection) without re-running an audio model. Three GGUF families,
one binary — the dispatcher picks by `general.architecture`:

| Backend | Labels | Size (F16) | License | HF repo |
|---|---:|---:|---|---|
| **CLD3** (Google compact language detector v3) | 109 ISO 639-1 | **440 KB** | Apache-2.0 | [`cstr/cld3-GGUF`](https://huggingface.co/cstr/cld3-GGUF) |
| **GlotLID-V3** (cis-lmu fastText) | 2102 ISO 639-3 + script | 250 MB | Apache-2.0 | [`cstr/glotlid-GGUF`](https://huggingface.co/cstr/glotlid-GGUF) |
| **LID-176** (Facebook fastText) | 176 ISO 639-1 | 63 MB | CC-BY-NC-4.0¹ | [`cstr/fasttext-lid176-GGUF`](https://huggingface.co/cstr/fasttext-lid176-GGUF) |

¹ LID-176 is **CC-BY-NC-4.0** — non-commercial use only. CLD3 +
GlotLID-V3 are Apache-2.0 with no such constraint. Pick CLD3 for the
smallest, fastest path; GlotLID for maximum coverage (low-resource
languages); LID-176 only if you need its specific 176-label space and
accept its non-commercial terms.

**Standalone CLI** — auto-routes by GGUF arch, with auto-download:

```bash
crispasr-lid -m auto --text "Bonjour le monde"        # → cstr/cld3-GGUF (default, ~440 KB)
crispasr-lid -m auto:glotlid --text "Bonjour le monde" -k 5
crispasr-lid -m auto:lid-fasttext176 --text "Hallo Welt"
# Or pass an explicit path / canonical filename (looked up in the registry):
crispasr-lid -m cld3-f16.gguf --text "你好世界"
# zh	0.997816
echo "Привет мир" | crispasr-lid -m auto --quiet
# ru	0.907322
```

**Post-ASR pipeline** — `--lid-on-transcript` runs the same dispatcher
on the assembled transcript (also accepts `auto[:variant]`):

```bash
crispasr -m ggml-tiny.bin -f speech.wav --lid-on-transcript auto
# (transcript on stdout)
# lang=de	conf=0.997123	backend=lid-cld3
```

The dispatcher (`src/text_lid_dispatch.{h,cpp}`) is a thin C ABI
façade — one integer compare per call; per-stage diff harness is
green at cos≥0.999 across 8 multilingual smoke samples.

---

## Install & build

**Don't want to build?** Prebuilt binaries for Windows, macOS and Linux are on
the [releases page](https://github.com/CrispStrobe/CrispASR/releases/latest) —
see [Start here](#start-here) for which file to take. The rest of this section
is for building from source.

```bash
git clone --recursive https://github.com/CrispStrobe/CrispASR
cd CrispASR
# already cloned without --recursive? initialize the bundled ggml submodule:
#   git submodule update --init --recursive
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

The `ggml/` submodule is required. If you cloned without `--recursive`, run
`git submodule update --init --recursive` first — otherwise CMake stops with a
message telling you to do exactly that.

Produces `build/bin/crispasr` (main CLI), `build/bin/crispasr-quantize`,
and `build/bin/crispasr-diff`. No Python, PyTorch, or pip required at
runtime — just a C++17 compiler and CMake 3.14+.

For GPU acceleration, add the matching ggml flag at configure time:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON     # NVIDIA
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON    # Apple Silicon
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON   # cross-vendor
```

**See [`docs/install.md`](docs/install.md)** for the full guide:
all GPU backends (CUDA / Metal / Vulkan / MUSA / SYCL), Windows
convenience scripts, ffmpeg ingestion, optional BLAS, glibc notes,
and the `scripts/dev-build.sh` wrapper.

If a build runs but the binary exits with no output, see
[`docs/troubleshooting.md`](docs/troubleshooting.md).

---

## Quick start

Deeper ASR examples below. If this is your first run, use
[Start here](#start-here) instead. For TTS, the runnable guide is
[docs/tts.md](docs/tts.md) ([Text-to-Speech](#text-to-speech-models) below is
the model catalogue).

### Telegram TinyASR

For recorded speech with word timestamps, [build the TinyASR C API v10
provider](docs/validation/tinyasr-cpu.md#build-the-provider-and-run-a-pack).
Set `CRISPASR_TINYASR_LIBRARY` to its absolute path. This example uses Linux.
On macOS use `libtinyasr.dylib` and on Windows use `tinyasr.dll`.

```sh
export CRISPASR_TINYASR_LIBRARY=/absolute/path/to/libtinyasr.so
hf download TelegramMessenger/TinyASR --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239 \
  models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz --local-dir tinyasr-assets
gzip -dk tinyasr-assets/models/en-ru-uk.tzf.gz tinyasr-assets/models/silero_vad.onnx.gz
crispasr --backend tinyasr -m tinyasr-assets/models/en-ru-uk.tzf -l en -f samples/jfk.wav -ojf
```

Choose one language from a multilingual pack with `-l`. A single-language
pack accepts `-l auto`. Keep `silero_vad.onnx` beside the uncompressed
`.tzf` or point `CRISPASR_TINYASR_VAD` at it.

[Live decoding](docs/streaming.md#tinyasr-live-decoding) returns partials.
The [Hindi and English checks](docs/validation/tinyasr-cpu.md#matched-beam-english-and-hindi-subtitle-check)
matched recorded word timings. English live runs differed by one word.
The [ggml diagnostics](tools/tinyasr-ggml/README.md) test individual stages
separately from this provider.

### Whisper (historical path, byte-identical to upstream whisper.cpp)

```bash
# Download a whisper model (same as upstream whisper.cpp)
./models/download-ggml-model.sh base.en

./build/bin/crispasr -m models/ggml-base.en.bin -f samples/jfk.wav
# [00:00:00.000 --> 00:00:07.940]   And so my fellow Americans ask not what your country can do for you
# [00:00:07.940 --> 00:00:10.760]   ask what you can do for your country.
```

### Parakeet (multilingual, free word timestamps, fastest)

```bash
# Grab the quantized model (~467 MB)
curl -L -o parakeet.gguf \
    https://huggingface.co/cstr/parakeet-tdt-0.6b-v3-GGUF/resolve/main/parakeet-tdt-0.6b-v3-q4_k.gguf

./build/bin/crispasr -m parakeet.gguf -f samples/jfk.wav
# Auto-detected backend 'parakeet' from GGUF metadata.
# And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.

# Word-level timestamps (one line per word)
./build/bin/crispasr -m parakeet.gguf -f samples/jfk.wav -ml 1
```

### Canary (explicit language, speech translation)

```bash
# Canary 180M Flash: use the existing handy-computer transcribe.cpp GGUF directly.
# Q5_K_M is the smallest quant locally validated for both ASR and translation.
huggingface-cli download handy-computer/canary-180m-flash-gguf \
    canary-180m-flash-Q5_K_M.gguf --local-dir .

# English ASR with punctuation and capitalization
./build/bin/crispasr --backend canary \
    -m canary-180m-flash-Q5_K_M.gguf -f samples/jfk.wav -sl en -tl en

# English ASR without punctuation/capitalization
./build/bin/crispasr --backend canary \
    -m canary-180m-flash-Q5_K_M.gguf -f samples/jfk.wav \
    -sl en -tl en --no-punctuation

# English speech → German text (use Q5_K_M or higher)
./build/bin/crispasr --backend canary \
    -m canary-180m-flash-Q5_K_M.gguf -f samples/jfk.wav -sl en -tl de

# Legacy Canary 1B v2 remains supported and is the canary registry default.
# Transcription (source == target)
./build/bin/crispasr --backend canary -m canary-1b-v2-q5_0.gguf -f audio.de.wav -sl de -tl de

# Translation (German speech → English text)
./build/bin/crispasr --backend canary -m canary-1b-v2-q5_0.gguf -f audio.de.wav -sl de -tl en

# ...or use the familiar crispasr flag:
./build/bin/crispasr --backend canary -m canary-1b-v2-q5_0.gguf -f audio.de.wav -l de --translate
```

Canary 180M Flash supports ASR in `en`, `de`, `es`, and `fr`, plus only the
English-pivot translation pairs EN↔DE/ES/FR. It requires an explicit source
language and does not provide language detection or native streaming. Its small
GGUFs are especially suitable for mobile packaging. Inputs through 40 seconds
run directly; longer files use checkpoint-specific offline 20-second windows
with 6-second overlap and centered stitching. That path preserves four repeated
JFK utterances and monotonic runtime timings in the current regression fixture,
but is not native model streaming or a broad long-audio quality benchmark. See
the [CLI guide](docs/cli.md#canary-180m-flash) for quantization, long-form, and
timestamp caveats.

### Voxtral (speech-LLM with auto-download)

```bash
# First run downloads ~2.5 GB to ~/.cache/crispasr/ via curl, then runs
./build/bin/crispasr --backend voxtral -m auto -f samples/jfk.wav

# Subsequent runs use the cached file
./build/bin/crispasr --backend voxtral -m auto -f samples/jfk.wav -l en
```

### Qwen3-ASR (30 languages + Chinese dialects)

```bash
# 0.6B (default, ~500 MB)
./build/bin/crispasr --backend qwen3 -m auto -f audio.zh.wav

# 1.7B (higher quality, ~1.3 GB) — supports both -hf and non-hf source models
./build/bin/crispasr --backend qwen3 -m qwen3-1.7b --auto-download -f audio.wav

# Japanese anime/galgame fine-tune (~1.3 GB)
./build/bin/crispasr --backend qwen3 -m qwen3-ja-anime --auto-download -f anime.wav
```

**Long audio:** the default is safe 30 s chunking. `--chunk-seconds 0` decodes
the whole file in ONE pass (matches the reference model verbatim on multi-minute
clips, #218) — but the encoder's full attention is O(N²) in audio length, so
keep single-pass clips under ~10 minutes on 16 GB machines. For long-form use
prefer the plain `-q4_k`/`-q8_0` GGUFs over the `-imatrix` variants (see the
model card).

### GLM-ASR-Nano (Mandarin + dialects + Cantonese + English, 1.5B)

```bash
./build/bin/crispasr --backend glm-asr -m auto -f audio.wav

# Long audio in one pass (up to 655 s — 30 s encoder windows, one LLM prompt,
# same layout as the HF/zai reference; matches it verbatim on the #218 clip):
./build/bin/crispasr --backend glm-asr -m auto --chunk-seconds 0 -f long.wav
```

Note: in single-pass mode the model (like the reference) skips leading
non-speech audio; the default 30 s-chunked mode transcribes more of such
clips. Custom `--ask` / non-English `--language` instructions need a GGUF
with baked BPE merges (re-published 2026-07; older GGUFs fall back to the
default transcription prompt with a warning).

### MiMo-V2.5-ASR (Mandarin + dialects + English, 7.5B Qwen2 LM)

```bash
# Download the LM + audio tokenizer (the tokenizer is a separate model)
huggingface-cli download cstr/mimo-asr-GGUF mimo-asr-q4_k.gguf \
    --local-dir ~/.cache/crispasr
huggingface-cli download cstr/mimo-tokenizer-GGUF mimo-tokenizer-q4_k.gguf \
    --local-dir ~/.cache/crispasr

# Transcribe (auto-discovers tokenizer if it sits next to the LM)
./build/bin/crispasr \
    --backend mimo-asr \
    -m ~/.cache/crispasr/mimo-asr-q4_k.gguf \
    --codec-model ~/.cache/crispasr/mimo-tokenizer-q4_k.gguf \
    -f samples/jfk.wav
# Output: And so, my fellow Americans, ask not what your country can do
# for you. Ask what you can do for your country.
```

The 4.5 GB Q4_K is the recommended quant; F16 (14.9 GB) needs ~16 GB
RAM during inference. JFK matches the upstream Python
`MimoAudio.asr_sft` reference verbatim; performance on M1+Metal is
~0.3× realtime (Q4_K dequant per step is the bottleneck — F16 +
KV-reuse follow-ups are queued under PLAN #51a/b/c).

### Wav2Vec2 (lightweight CTC, any HF Wav2Vec2ForCTC model)

```bash
# English (Q4_K quantized, 212 MB — 6x smaller than F16)
curl -L -o wav2vec2-en-q4k.gguf \
    https://huggingface.co/cstr/wav2vec2-large-xlsr-53-english-GGUF/resolve/main/wav2vec2-xlsr-en-q4_k.gguf

./build/bin/crispasr -m wav2vec2-en-q4k.gguf -f samples/jfk.wav
# and so my fellow americans ask not what your country can do for you ask what you can do for your country

# German
curl -L -o wav2vec2-de-q4k.gguf \
    https://huggingface.co/cstr/wav2vec2-large-xlsr-53-german-GGUF/resolve/main/wav2vec2-xlsr-de-q4_k.gguf

./build/bin/crispasr -m wav2vec2-de-q4k.gguf -f audio.de.wav

# Convert any HuggingFace Wav2Vec2ForCTC model:
python models/convert-wav2vec2-to-gguf.py \
    --model-dir jonatasgrosman/wav2vec2-large-xlsr-53-german \
    --output wav2vec2-de.gguf --dtype f32
# Then optionally quantize:
./build/bin/crispasr-quantize wav2vec2-de.gguf wav2vec2-de-q4k.gguf q4_k
```

---

## Streaming, TTS, and HTTP server

CrispASR has three feature areas that warrant their own docs pages:

- **[Streaming & live transcription](docs/streaming.md)** — `--stream`,
  `--mic`, `--live`, sliding-window chunking, per-token confidence, and
  **live translation** (`--live-translate`: transcript plus its translation,
  sentence by sentence, with m2m100 or a translation LLM such as Hy-MT3 or
  PLaMo 3 Translate).
- **[Text-to-Speech (TTS)](docs/tts.md)** — Kokoro (multilingual,
  smallest), Qwen3-TTS (highest fidelity, voice cloning), VibeVoice
  (lowest-latency streaming), Orpheus (3 B Llama + SNAC), Chatterbox
  (flow-matching + HiFT vocoder, German via Kartoffelbox), IndexTTS,
  VoxCPM2, and CosyVoice3 (9 langs + 18 zh dialects; baked-voice bank +
  arbitrary-WAV cloning). Voice packs, language routing, and qwen3-tts
  environment switches. All TTS output is watermarked; post-embed
  verification warns if confidence is low. Use
  `--detect-watermark file.wav` to check any WAV for AI watermarks.
- **[Server mode (HTTP API)](docs/server.md)** — persistent model,
  OpenAI-compatible `/v1/audio/transcriptions` (ASR) and
  `/v1/audio/speech` + `/v1/voices` (TTS, automatic on any loaded
  CAP_TTS backend), per-request voice + speed + instructions, CORS,
  long-form sentence chunking, API keys, Docker Compose, prebuilt
  CUDA images.
- **[Concurrency, parallelism & scaling](docs/concurrency.md)** — one
  transcription already uses multiple cores; the server accepts requests
  concurrently but serializes inference on one model by default;
  `--server-workers N` runs N model instances so pure-ASR requests run
  concurrently; and for bulk/throughput workloads, process-level fan-out
  (`xargs -P` / GNU `parallel`) or N replicas behind a load balancer. Also
  covers what is *not* supported (batched multi-stream inference,
  PagedAttention) and why.

Quickest taste of each:

```bash
# Streaming from microphone
crispasr --mic -m model.gguf

# Microphone, transcribed and translated live (German -> English)
crispasr --live-translate -l de --tr-tl en -m auto --backend parakeet --translate-model hy-mt2

# TTS via auto-downloaded VibeVoice (~894 MB on first run)
crispasr --backend vibevoice-tts -m auto --tts "Hello world" --tts-output hello.wav

# CosyVoice3 on GPU; companions auto-download beside the LLM
crispasr --backend cosyvoice3-tts -m auto --tts "Hello world" --tts-output cosy.wav

# CosyVoice3 fast mode: 5 flow steps instead of the quality-default 10
COSYVOICE3_FLOW_STEPS=5 crispasr --backend cosyvoice3-tts -m auto \
  --tts "Hello world" --tts-output cosy-fast.wav

# Persistent HTTP server, OpenAI-compatible
crispasr --server -m model.gguf --port 8080
curl -F "file=@audio.wav" http://localhost:8080/v1/audio/transcriptions

# TTS over HTTP — load a TTS backend, hit /v1/audio/speech
crispasr --server --backend qwen3-tts-customvoice -m auto --voice-dir ./voices --port 8080
curl http://localhost:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello world","voice":"vivian"}' -o out.wav
```

CosyVoice3 uses batched classifier-free guidance and request-sized KV
caching by default. Baked voices load only the LLM, flow, HiFT, and voice
bank; the larger S3 tokenizer and CAMPPlus companions load lazily when a
`.wav` cloning voice is first requested.

---

## CLI reference

Common flags:

```bash
crispasr -m auto --backend parakeet -f audio.wav --vad -osrt --split-on-punct
```

| Flag | Meaning |
|---|---|
| `-m FNAME` / `--backend NAME` | Model path (or `auto`) and forced backend |
| `-f FNAME` | Input audio (repeatable; positional accepted) |
| `--vad` | Silero VAD chunking — strongly recommended for multi-minute audio |
| `-osrt` / `-ovtt` / `-otxt` / `-oj` / `-ojf` | Output formats (also `-ocsv`, `-olrc`) |
| `-am FNAME` | CTC aligner GGUF for word-level timestamps on LLM backends |
| `--align-only` | Standalone forced alignment: text/`.srt` + audio → timestamped SRT/JSON (no ASR needed); `.srt` input keeps its cues and gets re-timed (`--align-granularity auto\|word\|segment`) |
| `-tp F` / `-bs N` | Sampling temperature / beam search width |
| `-n N` / `--frequency-penalty F` | Generated-token cap / opt-in repeated-token penalty for supported autoregressive ASR backends |
| `-l auto` / `--detect-language` | LID pre-step for backends without native lang detect |
| `--hotwords "A,B,C"` | Contextual biasing — boost named terms during CTC/TDT decode or LLM prompt |
| `-ck N` | Fallback chunk size when VAD is off (default 30 s) |
| `--list-backends` | Print the capability matrix and exit |

**See [`docs/cli.md`](docs/cli.md)** for the full reference: every
flag, VAD details, CTC alignment workflow, output JSON layout, the
auto-download registry, and supported audio formats. **See
[`docs/bindings.md`](docs/bindings.md)** for Python / Rust / Dart /
Go / Java / JavaScript / Ruby / mobile.

---

## Architecture, contributing, regression matrix

CrispASR is structured as a stable C-ABI in `src/` (every algorithm:
VAD, diarize, LID, alignment, cache, registry) consumed by all
language wrappers, with thin presentation layers in `examples/cli/`.
Per-model runtimes live in `src/{whisper,parakeet,canary,...}.cpp`,
sharing primitives from `src/core/` (mel, ffn, attention, GGUF
loader, FastConformer / Conformer / Granite-LLM blocks, etc.).

- **[`docs/architecture.md`](docs/architecture.md)** — full layered
  layout, file-by-file tour of `src/` and `examples/cli/`,
  per-backend internals table, regression discipline.
- **[`docs/contributing.md`](docs/contributing.md)** — adding a new
  backend in five files, clang-format-18 setup, the
  `crispasr-diff` PyTorch-ground-truth workflow, and the
  TTS audio-cosine-vs-reference regression target.
- **[`docs/regression-matrix.md`](docs/regression-matrix.md)** —
  `tools/test-all-backends.py` capability tiers, cache modes
  (`keep` / `ephemeral`), `--skip-missing` for CI.
- **[`PLAN.md`](PLAN.md)** — current work and ordered follow-ups. Completed
  investigations are removed from this file rather than left as stale tasks.
- **[`HISTORY.md`](HISTORY.md)** — shipped work and the archived reasoning
  behind earlier roadmap decisions.

**Shared libraries** (cross-repo with CrispEmbed):
- `crisp_audio/` — Whisper-shape audio encoder (Conv-stem + Transformer)
- `crisp_punc/` — punctuation restoration (FireRedPunc + PCS)
- `crisp_lid/` — text-based language identification (fastText + CLD3)
- `crisp_truecase/` — truecasing (statistical + CRF + BiLSTM)

Both are self-contained static libraries with CMakeLists.txt. CrispEmbed
links them via `add_subdirectory(../CrispASR/crisp_*/)`; CrispASR uses
them directly. If the shared dir is absent, both repos fall back to local
copies of the source files.

For benchmarks see [`PERFORMANCE.md`](PERFORMANCE.md); for the
session-by-session port log and the bug-class lessons, see
[`LEARNINGS.md`](LEARNINGS.md).

---

## Quantize models

`build/bin/crispasr-quantize` is a single, model-agnostic GGUF
re-quantization tool that works across all supported model families
(Whisper, Parakeet, Canary, Cohere, Voxtral, Qwen3, Granite, Wav2Vec2,
MiMo-ASR, GLM-ASR, Moonshine, VibeVoice, Kokoro, Qwen3-TTS, …):

```bash
./build/bin/crispasr-quantize input.gguf output.gguf q4_k
```

**See [`docs/quantize.md`](docs/quantize.md)** for the full guide:
supported quant types, K-quant alignment fallback, recommended quant
per backend, and worked examples for each architecture.

---

## GPU backend selection

Whisper defaults to the first visible GPU, which can be integrated. Engines using
ggml's automatic selection can prefer a discrete GPU. Use `--gpu-backend` to
restrict selection to a backend and `--device` to choose a GPU within it.

```bash
# Force Vulkan even when CUDA is available
crispasr --gpu-backend vulkan -m model.gguf -f audio.wav

# Pin a specific GPU (useful on Vulkan systems with iGPU + dGPU)
crispasr --gpu-backend vulkan -dev 1 -m model.gguf -f audio.wav

# Force CPU (useful for benchmarking)
crispasr -ng -m model.gguf -f audio.wav

# CUDA unified memory (swap to RAM when VRAM exhausted)
GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 crispasr -m model.gguf -f audio.wav
```

Build flags: `-DGGML_CUDA=ON`, `-DGGML_METAL=ON`, `-DGGML_VULKAN=ON`, `-DGGML_CANN=ON`.

Notes:
- `--gpu-backend vulkan -dev 1` selects the second visible Vulkan GPU.
  The CLI respects existing `GGML_VK_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`
  filters. If only one GPU is visible, its index is zero.
- On some Windows laptops, Vulkan device `0` is the Intel iGPU and the NVIDIA GPU is `1`. If Vulkan looks unexpectedly slow, rerun with `-dev 1`.
- The Windows convenience script `build-vulkan.bat` creates a separate Vulkan-capable binary at `build-vulkan\bin\crispasr.exe`.

---

## Debugging & profiling

For most backends, `-v` / `--verbose` surfaces per-stage timings and
device picks. For headless / library use (where the CLI flag isn't
plumbed through), set `CRISPASR_VERBOSE=1` instead.

```bash
# Per-stage timing breakdown (mel / encoder / prefill / decode):
crispasr -v --backend gemma4-e2b -m model.gguf -f audio.wav
# gemma4_e2b: mel 128x1099 (17.2 ms)
# gemma4_e2b: encoder done: 1536x275 (719.0 ms)
# gemma4_e2b: prefill done, first_token=3133 (1464.0 ms)
# gemma4_e2b: decoded 25 tokens (7748.3 ms total)
# crispasr: transcribed 11.0s audio in 7.75s (1.4x realtime)

# Hugging Face access for gated models (Voxtral, Gemma4-E2B, …):
HF_TOKEN=hf_xxx crispasr -m auto --backend gemma4-e2b -f audio.wav
```

The server has its own auth env: `CRISPASR_API_KEYS` (see
[Server mode](docs/server.md)).

<details>
<summary><b>Per-backend debug / bench / dump-dir env vars (developer)</b></summary>

These are useful when porting a new backend or chasing a regression.
The `*_BENCH=1` toggles emit per-stage timings even without `-v`; the
`*_DEBUG=1` toggles emit per-step diagnostic prints; the `*_DUMP_DIR=`
paths write per-stage F32 tensors for diff-testing against a PyTorch
reference (see [Debug a new backend against PyTorch ground truth](docs/contributing.md#debug-a-new-backend-against-pytorch-ground-truth)).

| Env var | Purpose |
| --- | --- |
| `CRISPASR_VERBOSE=1` | Forces verbose mode for any backend (parallel to the `-v` flag). |
| `CRISPASR_SCHED_PROFILE=1` | Forces per-node scheduler splits and reports wall time by op, source dtype and shape for Canary CTC, Cohere, FireRed-ASR, Granite Speech, Moonshine, Moonshine Streaming and Paraformer. Use relative shares; the forced splits add dispatch overhead. |
| `CRISPASR_DUMP_DIR=path/` | Generic per-stage F32 tensor dump for the `crispasr-diff` harness. |
| `GEMMA4_E2B_BENCH=1` | Per-stage timings for the Gemma-4-E2B backend. |
| `COHERE_BENCH=1` / `COHERE_DEBUG=1` | Cohere transcribe per-stage timings / per-step diagnostics. |
| `COHERE_PROF=1` | Cohere graph-level profiling (per-op timings). |
| `COHERE_THREADS=N` | Override thread count for the Cohere backend. |
| `COHERE_DEVICE=cpu\|cuda\|metal\|vulkan` | Force the Cohere backend onto a specific device. |
| `COHERE_DUMP_ATTN=path/` | Dump attention activations for Cohere (used by the diff harness). |
| `FIRERED_BENCH=1` | Per-stage timings for the FireRedASR backend. |
| `FIREREDPUNC_DEBUG=1` | Per-step diagnostics for the FireRed punctuation post-step. |
| `MOONSHINE_STREAMING_BENCH=1` | Per-stage timings for moonshine-streaming. |
| `MOONSHINE_ONNX_BENCH=1` | Per-graph CPU wall time for Moonshine ONNX frontend, encoder, adapter, cross-KV and decoder. |
| `OMNIASR_BENCH=1` / `OMNIASR_DEBUG=1` / `OMNIASR_DUMP_DIR=` | OmniASR per-stage timings, diagnostics, and stage dumps. |
| `PARAKEET_DEBUG=1` | Parakeet TDT per-step diagnostics (joint network, blank-id sanity). |
| `QWEN3_TTS_BENCH=1` / `QWEN3_TTS_DEBUG=1` / `QWEN3_TTS_DUMP_DIR=` | Qwen3-TTS per-stage timings, diagnostics, and stage dumps. |
| `VIBEVOICE_BENCH=1` / `VIBEVOICE_DEBUG=1` / `VIBEVOICE_DUMP_DIR=` | VibeVoice ASR per-stage timings, diagnostics, and stage dumps. |
| `VIBEVOICE_REF_FEATURES=path` | Replace the live encoder with a saved feature tensor (regression harness). |
| `VIBEVOICE_TTS_DUMP=path/` | VibeVoice TTS per-stage dumps (token IDs, base/TTS hidden, neg condition, frame-0 noise/v_cfg/latent/acoustic_embed) for the diff harness. |
| `VIBEVOICE_TTS_DUMP_PERFRAME=1` | Per-frame VibeVoice TTS dumps written as `perframe_<stage>_f<NNN>.bin`. Pair with `VIBEVOICE_TTS_DUMP=path/` and `VIBEVOICE_TTS_NOISE=path` for stage-by-stage AR diff against `tools/run_official_vibevoice.py`. |
| `VIBEVOICE_TTS_TRACE=1` | Extra one-line traces (negative-condition prefill rms, scaling/bias factors loaded). Same effect as library verbosity ≥ 2; there is no CLI flag for it (`-v` caps verbosity at 1). |
| `VIBEVOICE_VOICE_AUDIO=path.wav` | Reference voice WAV for 1.5B-base TTS without a `.gguf` voice cache. |
| `VIBEVOICE_TTS_NOISE=path` | Override the per-frame Gaussian init noise. Flat little-endian float32 `[N_frames, vae_dim]` — typically the `noise.bin` written by `tools/run_official_vibevoice.py`. |
| `VIBEVOICE_VAE_BACKEND=cpu\|metal\|cuda\|vulkan` | Pin the VAE decoder onto a specific backend. |
| `WAV2VEC2_BENCH=1` / `WAV2VEC2_VERBOSE=1` / `WAV2VEC2_DUMP_DIR=` | wav2vec2 per-stage timings, verbose graph traces, and stage dumps. |
| `CRISPASR_VOXTRAL4B_STREAM_TIMING=1` | Per-stage timings for the voxtral4b streaming path (encoder drain / prefill / first-text-token / decode-step p50/p95). |
| `CRISPASR_VOXTRAL4B_STREAM_CHUNK_MS=N` | Override the internal encoder chunk size (default 240 ms). Must be a multiple of 80 ms. Larger = faster feed (kernel-launch amortisation), longer live-caption latency floor. |
| `CRISPASR_VOXTRAL4B_STREAM_BATCH_ENCODER=1` | Regression-debug: ignore the streaming encoder's audio_embeds and re-run the whole batch encoder at flush. |
| `CRISPASR_VOXTRAL4B_STREAM_DEBUG=1` / `CRISPASR_VOXTRAL4B_STREAM_DIFF=1` | Per-step decode prints / side-by-side encoder cosine vs the batch encoder. |
| `CRISPASR_VOXTRAL4B_STREAM_LIVE=1` | Live-captions decode-during-feed (PLAN #7 phase 3). `get_text()` polled during feed returns progressive transcript. Default OFF (PTT semantics). Wrappers: Python `Session.stream_open(live=True)`, Rust `stream_open_ex(.., live: true)`. |
| `CRISPASR_VOXTRAL4B_STREAM_DECODER_THREAD=1` | Decoder worker thread (PLAN #7 phase 4, implies live mode). Lets `feed()` return between encoder chunks without waiting for the decode loop — useful for mic-driven workloads. On M1 the Metal queue serializes encoder and decoder so total wall-clock is unchanged; faster GPUs with kernel-level parallelism see real overlap. |
| `CRISPASR_VOXTRAL4B_FUSED_QKV=0` | Opt out of the runtime fused-QKV LLM path (default-on, ~7-8 % decode speedup on M1 Q4_K, ~500 MB extra memory). |
| `CRISPASR_QWEN3_ASR_FUSED_QKV=0` | Opt out of the runtime fused-QKV LLM path for qwen3-asr (default-on; works on F16/F32/Q4_K/Q8_0/...). |
| `CRISPASR_VOXTRAL_FUSED_QKV=1` | Opt **in** to the runtime fused-QKV LLM path for voxtral 3B. Off by default (no measurable speedup on JFK-shape decodes; useful for long-form workloads where decode dominates). |
| `QWEN3_TTS_FUSED_QKV=1` | Opt in to the runtime fused-QKV talker path. |
| `CRISPASR_GRANITE_Q4_LEGACY=1` | In `crispasr-quantize`, restore the earlier Granite5 Q4_K recipe for diagnosis. The qualified default retains head/value/down projections at source precision. |
| `GRANITE_DISABLE_ENCODER_GRAPH=1` | Force the granite-speech / -plus / -nar encoder back to the per-layer CPU loop (slower but kept around for debugging). The single ggml-graph encoder with per-layer Shaw RPE is the default and is bit-near-identical to the CPU loop while being ~2× faster end-to-end across all three variants. |
| `CRISPASR_NO_REL_POS=1` | Ablate the relative-position bias in the Gemma-4 audio encoder (development only). |
| `ECAPA_REF_FBANK=path` | Reference filterbank tensor for the ECAPA-TDNN LID model (regression harness). |
| `CRISPASR_SHERPA_LID_BIN=path` | Override the auto-detected sherpa-onnx LID binary. |
| `CRISPASR_ARG_DEVICE=N` | Default GPU device index when `-dev` isn't passed. |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` | Let CUDA swap to RAM when VRAM is exhausted. |
| `GGML_VK_VISIBLE_DEVICES` / `CUDA_VISIBLE_DEVICES` | Standard ggml/CUDA device-visibility filters. |

`HF_TOKEN` and `HUGGING_FACE_HUB_TOKEN` are both honoured for gated-model
downloads (in that order).

</details>

---

## Credits

- **[whisper.cpp](https://github.com/ggml-org/whisper.cpp)** — the original ggml inference engine and Whisper runtime this fork is built on
- **[ggml](https://github.com/ggml-org/ggml)** — the tensor library everything runs on
- **NVIDIA NeMo** — parakeet-tdt-{0.6b-v2,0.6b-v3,1.1b}, parakeet-tdt_ctc-{110m,1.1b,0.6b-ja}, parakeet-ctc-{0.6b,1.1b}, canary-{1b-v2,180m-flash}, canary-ctc aligner, and the FastConformer-CTC family (stt_en_fastconformer_ctc_{large,xlarge,xxlarge} plus CTC branches of the stt_*_fastconformer_hybrid_large[_pc] fleet: en-pc, de, es, fr, it, nl, pl, ru, ua, hr, be, ar, fa, ka, hy, uz, kk-ru — all usable both as ASR backends and as compact ~82 MB `-am` forced aligners)
- **Cohere** — cohere-transcribe-03-2026
- **Qwen team (Alibaba)** — Qwen3-ASR-0.6B, Qwen3-ASR-1.7B, Qwen3-ForcedAligner-0.6B
- **Mistral AI** — Voxtral Mini 3B and 4B Realtime
- **IBM Granite team** — Granite Speech 3.2-8b, 3.3-2b, 3.3-8b, 4.0-1b
- **Meta / wav2vec2** — wav2vec2 CTC models (XLSR-53 English, German, multilingual via any Wav2Vec2ForCTC checkpoint)
- **[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)** — optional diarization via subprocess (ONNX models)
- **Preferred Networks** — PLaMo 3 Translate (`plamo-3-translate`, [PLaMo Community License](https://plamo.preferredai.jp/info/plamo-community-license-en)). Built with PLaMo
- **[Silero](https://github.com/snakers4/silero-vad)** — VAD (native GGUF) and language identification (native GGUF, 95 languages)
- **[pyannote](https://github.com/pyannote/pyannote-audio)** — speaker diarization segmentation (native GGUF port)
- **[miniaudio](https://miniaud.io/)** + **[stb_vorbis](https://github.com/nothings/stb)** + **[libopus/opusfile](https://opus-codec.org/)** — embedded/linked audio decoders (WAV/MP3/FLAC/AIFF/OGG/Opus, no ffmpeg; AAC/M4A/ALAC via Apple AudioToolbox)
- **[glint](https://github.com/CrispStrobe/glint)** (MIT) — in-tree clean-room codec suite: MP3/AAC-LC/Ogg-Opus output encoders (TTS `.mp3`/`.aac`/`.opus`) and cross-platform ADTS AAC-LC + Ogg Opus input decoders (no libopus needed)
- **[Claude Code](https://claude.ai/claude-code)** (Anthropic) — significant portions of the crispasr integration layer, all model converters, and the FastConformer/attention/mel/FFN/BPE core helpers were co-authored with Claude

---

## License

Same as upstream whisper.cpp: **MIT**. [Impressum](https://crispstrobe.github.io/impressum.html)

Per-model weights are covered by their respective HuggingFace model licenses (see [Supported backends](#supported-backends)). The `crispasr` binary itself links model runtimes that are mostly permissively licensed (MIT / Apache-2.0 / CC-BY-4.0 for weights).
