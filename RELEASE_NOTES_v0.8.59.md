## Faster decoding for LLM-based recognizers

Fourteen ASR backends no longer copy every layer's whole key/value history on
each decoder step: the decoder reads its cache in place and lets flash
attention handle grouped-query heads. Transcripts are byte-identical with and
without it (checked on x86 CPU in CI and on an NVIDIA L4); the gain grows with
the length of the transcript.

- **On by default for CUDA, Metal and the CPU on Apple** (#647, #653, #654,
  #656). Vulkan and x86 CPUs stay opt-in until measured. `CRISPASR_VIEW_KV=0`
  turns it off everywhere, `=1` turns it on; `CRISPASR_VOXTRAL_VIEW_KV` and
  `CRISPASR_QWEN3_VIEW_KV` still override per backend.
- **Backends:** Voxtral Mini 3B, Voxtral Realtime 4B, Qwen3-ASR and its
  fine-tunes, Canary-Qwen, GLM-ASR, MiMo-ASR, Fun-ASR Nano, Higgs STT,
  Hojo-ASR, Ark-ASR, MOSS-Transcribe, MOSS-Transcribe-Diarize, MOSS-Audio and
  Mini-Omni2.
- **NVIDIA L4, 121 s of speech, wall time:** Voxtral Mini 3B 30.8 → 17.4 s,
  Higgs STT 18.0 → 12.8 s, MOSS-Transcribe-Diarize 17.9 → 14.1 s, Hojo-ASR
  29.7 → 25.7 s, MOSS-Audio 10.0 → 8.6 s; most others 3–7 % faster. Apple M4
  Metal, Voxtral, 120 s: 318–373 → 54–57 s. Thanks to happyarts for the
  original Voxtral change (#647).

## Fixes

- **Windows paths with Chinese (or any non-ASCII) characters** (#651, #655):
  `crispasr -f 中文名.wav` reported "input file not found", and output files
  named after such an input could not be written. The CLI now runs with UTF-8
  as its code page on Windows 10 1903+, and a Windows CI test covers
  non-ASCII input, model and output paths. Thanks to felix-ciomp.
- **`HF_ENDPOINT` mirrors** (#648, #650): automatic model downloads honour
  `HF_ENDPOINT`. The Hugging Face token is only sent to huggingface.co, or to
  the mirror with `CRISPASR_HF_ENDPOINT_SEND_TOKEN=1`.
- **Qwen3-ASR with `-l auto`** (#649): when the model's own language guess
  makes the decode run away to the token limit, the CLI retries once with the
  language forced (from LID when available, else the model's header).

## Models

- **musci-asr** now downloads a Q4_K quantized with a 10-language importance
  matrix: on the 42-clip gate it matches the F16 accuracy (mean 0.128 vs 0.156
  for the plain Q4_K) and fixes an empty Russian transcript.
