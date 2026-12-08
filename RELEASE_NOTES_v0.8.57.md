## Cohere Transcribe 2 and Transcribe 2 Nano

CrispASR now runs Cohere Transcribe 2 and Transcribe 2 Nano through the CLI,
HTTP server, and session bindings. Both models support automatic language
selection, verbatim and clean transcripts, and native word timestamps.

Validated on Apple Metal, NVIDIA CUDA, and CPU. The server skips timestamp
computation for text and default JSON responses.

- [Transcribe 2 GGUFs](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF)
- [Transcribe 2 Nano GGUFs](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF)
- [Backend documentation](https://github.com/CrispStrobe/CrispASR/blob/main/docs/architecture.md#cohere_v2)

Thanks to Cohere and TypeWhisper for preview access, integration feedback,
and testing.
