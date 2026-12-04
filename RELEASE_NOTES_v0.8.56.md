# v0.8.56 — new ASR models and reliability fixes

## New ASR models

- **Jais-ASR** (`--backend jais-asr`, aliases `jais_asr` and `jais`): Arabic
  dialect and English recognition using the checkpoint's own decision/prompt
  conventions. `-m auto` selects the pinned Q4_K model; F16 and Q8_0 are also
  published. The CLI handles the model's dialect decision tags and empty
  `[IFM-NoTranscript]` responses. See [#614](https://github.com/CrispStrobe/CrispASR/issues/614).
- **GigaAM-v4 offline:** Zapformer encoder with RNN-T and CTC heads, including
  e2e and raw variants. The managed `gigaam-v4` entry selects pinned e2e RNN-T
  Q8_0. The existing `gigaam` entry continues to select v3.
- **GigaAM-Multilingual-v2 offline:** language-conditioned Zapformer support
  with explicit/automatic language hints across CLI, session and server paths.
  The managed `gigaam-multilingual-v2` entry selects pinned e2e RNN-T Q8_0.
  GigaAM streaming and its own long-form VAD remain outside these offline ports.
  See [#618](https://github.com/CrispStrobe/CrispASR/issues/618) and
  [GigaAM implementation/acceptance scope](docs/gigaam/PLAN.md).

The GigaAM decoder now uses SIMD and threaded CPU execution while preserving
the scalar loop's rounding. Reference-stage and transcript results are scoped
to the documented checkpoints, languages, clips and precisions; these additions
do not establish universal multilingual or device accuracy.

- **Parakeet-Redux in lossless Q2_0** ([#624](https://github.com/CrispStrobe/CrispASR/pull/624),
  thanks @lrq3000): `convert-parakeet-to-gguf.py --quant q2_0` keeps the
  ternary encoder codes and FP16 scales as stock ggml `Q2_0`. Every one of
  the 264 matrices dequantizes bit-identically to the F16 conversion, and
  CPU transcripts equal F16 on the checked clips. `-m parakeet-redux` now
  selects the pinned 217 MB Q2_0 file instead of the 402 MB Q4_K; Q4_K and
  Q8_0 stay available. GPU Q2_0 kernels are ggml's own; the contributor
  reports matching CUDA transcripts, but no other device was checked here.
- **Fourier-2B** (`--backend oruk-fourier-2b`, aliases `oruk-fourier` and
  `oruk`): an English fine-tune of Qwen3-ASR-1.7B on the existing qwen3
  runtime. `-m auto` selects the pinned Q4_K file; F16 and Q8_0 are also
  published. The model is **CC-BY-NC-4.0 (non-commercial)**, so `-m auto`
  downloads it only with `--accept-license cc-by-nc-4.0` or
  `CRISPASR_ACCEPT_LICENSE=cc-by-nc-4.0`. F16 matches the original `qwen_asr`
  package stage by stage on the checked clips. See
  [#623](https://github.com/CrispStrobe/CrispASR/issues/623).

## Transcription, subtitles and server behavior

- **Confucius4-R2T2:** the managed download is pinned to the tested repository
  revision. The alias selects the compact Q4_K file, which showed higher word
  error rates than F16 on the tested German, French, and Spanish clips.
  F16 also showed language-dependent errors with automatic language
  selection. [Pinned CPU offline comparison](https://github.com/CrispStrobe/CrispASR/actions/runs/47308287497).

- **Whisper no longer attends to padded audio-cache rows.** Encoder and
  cross-attention K/V views now cover only the real audio frames, while the
  padded storage stays allocated, so flash attention ignores the padding. CPU and Apple M1 Metal
  logits, CLI and Session checks pass on the two reference clips. CUDA
  qualification is still pending. [#625](https://github.com/CrispStrobe/CrispASR/pull/625).
- **Cancel work after a transcription client disconnects.** The server checks
  the connection before processing, between long-form slices and before
  diarization. Workers can stop abandoned requests at those boundaries;
  arbitrary backend operations are not interrupted instantaneously.
  [#615](https://github.com/CrispStrobe/CrispASR/issues/615).
- **Keep speaker labels out of subtitle/plain text:** `--no-speaker-labels`
  suppresses the `(speaker N)` prefix in TXT/SRT/VTT/LRC/console rendering while
  retaining diarization. Structured output can continue to carry speaker data.
  [#617](https://github.com/CrispStrobe/CrispASR/issues/617).
- **Silero VAD v6.3 is the `--vad` default.** The old model remains selectable.
  Forced maximum-duration cuts keep speech at the boundary; source-context
  behavior remains explicitly gated. The evaluation/raw-segment tools separate
  VAD exports from transcription work.
- **Haas subtitle segmentation** splits long transcription chunks into
  subtitle-sized segments. **CTC prefix beam search** fixes the two repeat
  transition rules.
- **FireRed VAD on Linux/Windows** uses the shared CPU BLAS linear path. The
  actual speedup depends on the CPU/BLAS and workload; these notes make no
  blanket performance claim.

## TTS and session fixes

- **bt2-tts runaway control:** a text-length budget can resample an overlong
  generation before the hard token cap. Long sentences crossing the server's
  chunk limit now prefer balanced clause boundaries instead of cutting a
  phrase at an arbitrary space. Existing opt-out gates preserve the old paths.
- **bt2 per-request controls now reach generation:** `max_new_tokens`,
  temperature, top-k, top-p and repetition penalty are honored per request;
  absent fields retain model/default behavior.
- **VibeVoice-ASR** keeps readable content when a transcript JSON object is
  cut off at the token limit, marks truncation and collapses repetition loops
  instead of exposing incomplete raw JSON as the transcript.
- **VibeVoice session GPU settings:** per-session `n_gpu_layers` reaches the
  layer-offload code. Encoder allocation failure can retry with smaller windows
  unless the user fixed a window size explicitly. Real GPU OOM/retry acceptance
  remains a separate requirement; see the limitations below.
- **Voice-reference handling:** VibeVoice handles additional supported WAV
  sample formats and preserves reference samples through synthesis. The
  library no longer removes a temporary voice-reference WAV too early.
- **VoxCPM2** loads supported transformer blocks directly to a discrete GPU to
  reduce unnecessary intermediate host residency. This is a scoped memory-path
  change, not a universal model-memory or throughput guarantee.

The bt2 investigation separates the fixed chunk-boundary defect from checkpoint
pronunciation, ambiguous text and sampling behavior. Names, rare words, elided
years and occasional short insertions remain possible. The documented CPU
measurements do not certify every GPU sample or voice. See
[#609's latest analysis](https://github.com/CrispStrobe/CrispASR/issues/609#issuecomment-7223504230).

## Portability, packaging and dependencies

- **Whisper conversion preserves requested precision.** F32 output and
  F32-designated tensors in default F16 output retain source F32 values instead
  of being rounded to half first. Intentional F16 matrix output remains F16.
  The precision-only attempt did not fix the Korean runtime failure. The later
  padding repair above passes both original-reference clips with flash
  attention enabled on CPU and Apple M1 Metal. See [CPU evidence and retained
  failures](docs/validation/whisper-audio-padding-20261203.md).

- **ARM64 Linux releases** select among portable CPU backend variants instead
  of assuming the build runner's SVE-capable CPU. Packaged transcript checks
  cover emulated Pi-class CPUs; feedback from physical boards remains useful.
  [#607](https://github.com/CrispStrobe/CrispASR/issues/607).
- **CUDA plugin diagnostics** report why a GPU module did not load instead of
  silently falling back to CPU. `--diag` and installation/troubleshooting docs
  explain matching cudart/cuBLAS requirements for Linux CUDA tarballs.
  A driver shown by `nvidia-smi` does not supply those runtime libraries.
  [#606](https://github.com/CrispStrobe/CrispASR/issues/606).
- **Windows builds** avoid the `near` macro collision in Hikari VAD lookup and
  include other scoped MinGW/CUDA dependency fixes.
- **ggml/llama API synchronization** updates the shared dependency and adapts
  removed APIs; subsequent changes retain CPU BF16 SiGLU support, selected CUDA
  flash-attention fixes and the expected gitlink. Glint is synchronized to its
  upstream gapless/MSVC update.
- **Correctness/test infrastructure:** bit-identical tiled iSTFT behavior,
  Zonos3 Accelerate linkage, portable environment controls, workflow linting,
  and regression disclaimer alignment receive targeted repairs.

## Validation and release limits

The [CPU server acceptance](https://github.com/CrispStrobe/CrispASR/actions/runs/47345251383)
passed five model-backed HTTP cases covering disconnect handling and worker
reuse, plus the speaker-label CTest. The [Whisper CPU checks](docs/validation/whisper-audio-padding-20261203.md)
cover both original-reference clips through the CLI and Session. On a
physical Apple M1, the release candidate matched both pinned F16 logit and
transcript references with Metal and flash attention enabled. The packaged
CLI also matched both transcripts using a local Q4_K conversion, and the
packaged macOS server passed the five disconnect and worker-reuse cases.

- VibeVoice session layer placement and genuine GPU allocation-failure retry
  need actual target-device evidence; CPU transcript/parser acceptance does not
  prove these paths. [#610](https://github.com/CrispStrobe/CrispASR/issues/610).
- CUDA qualification for the Whisper padding fix (#625) remains pending.
- The corrected Nemotron Q4_K recipe has CPU/reference evidence and published
  exact bytes; the reporter's CUDA/session-stream confirmation remains distinct.
  Remaining Thai characters also occur in the upstream model on the documented
  Mandarin clips. [#613](https://github.com/CrispStrobe/CrispASR/issues/613).
- Stock Q2_0 is the Parakeet Redux default. The original packed format has
  a smaller footprint, and its performance on physical mobile devices
  remains open. [Contributor comparison and follow-up](https://github.com/CrispStrobe/CrispASR/pull/616).
- The reported private Canary allocation failure still needs its exact
  reproducer; Nyra remains deferred for the stated rights/policy review. Ultra
  local-head and RE-USE broader device/audio qualification remain experimental
  follow-up work.
