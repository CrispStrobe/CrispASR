## New models

- **MT-Sidon multi-speaker separation** (#675, #685, #694): `crispasr --separate --backend mtsidon` splits a multi-speaker recording into one restored 24 kHz WAV per speaker, using `sarulab-speech/MT-Sidon` natively in ggml with `nemotron3-diar` speaker activities. Includes opt-in `--mtsidon-batch-speakers` (`CRISPASR_MTSIDON_BATCH_SPEAKERS=1`), pre-permuted decomposed DAC `ConvTranspose1d` decode, and optional input-level matching (#702).
- **TheWhisper Large v3 Turbo** (#623, #703): `TheStageAI/thewhisper-large-v3-turbo` (CC-BY-4.0) on the Whisper runtime (`crispasr --backend thewhisper -m auto`, ~474 MB Q4_K).
- **Odesa-1 Mini** (#686): `SperoAI/odesa-1-mini` (Apache-2.0) English Qwen3-ASR-1.7B fine-tune (`crispasr --backend odesa-1-mini -m auto -l en`).

## Server & security

- **WebSocket host binding and API keys** (#699, #700): both `--ws-port` and `/v1/realtime` now bind `--host` (default `127.0.0.1`) instead of `0.0.0.0`, and enforce `--api-keys` / `CRISPASR_API_KEYS` (accepting `Authorization: Bearer`, `X-API-Key`, `?api_key=`, or `Sec-WebSocket-Protocol: openai-insecure-api-key.<key>`, returning HTTP `401 Unauthorized` before upgrading otherwise).
- **Cohere Transcribe 2** (#689, #706): server mode now applies each request's `hotwords` and `hotwords_boost` fields per request, and automatic CPU fallback honors the requested `-t` thread count.

## Voxtral, TTS & runtime fixes

- **Voxtral TTS long-text GPU memory and error reporting** (#683, #687, #688, #692, #696): decodes the codec in 256-frame overlap-save pieces, replaces dense per-head ALiBi bias tensors with a single `(T, T)` window mask via `ggml_soft_max_ext`, and reports GPU failures explicitly via `voxtral_tts_last_error()` instead of blaming the GGUF.
- **Voxtral long audio & loop recovery** (#678, #680, #681, #693): 120 s single-context session pieces, growing KV cache (also for `voxtral_tts` and `higgs_stt`), early decoder-loop splitting, and opt-in `CRISPASR_VOXTRAL_MEL_CLIP_PERCENTILE`.
- **FastPitch pitch shift** (#690): added `--tts-pitch-shift HZ` and fixed pitch shifting in Hz.
- **Build & CI hardening** (#684, #691, #695, #698): reject undefined plugin symbols (`-z,defs`) in Linux `GGML_BACKEND_DL` shared builds; macOS Intel release toolchain fix; pin `tokenizers==0.23.3` in the Moonshine ONNX acceptance workflow.
