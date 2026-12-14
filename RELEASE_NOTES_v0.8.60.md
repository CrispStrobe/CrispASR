## Cohere Transcribe: fewer loops, and the same input as transformers

- **Repetition loops** (#668, #672, #674): Cohere Transcribe 2 could get stuck
  repeating a phrase until the token limit. The decoder now also recognises
  loops that never become strictly periodic, retries them with beam search, and
  decodes the chunk in parts when beam search loops as well.
- **Exact audio front end** (#677): the published checkpoints store the window
  and mel filterbank rounded to bf16, and the GGUFs copied them. Both are now
  restored at load, for Cohere Transcribe 1 and 2. Cohere Transcribe 1 also no
  longer receives one padding frame too many: on 24 French meeting clips it now
  gives the same text as transformers on all 24 (F16 and Q8_0; 15 and 16
  before). Accuracy itself was not measured. **Existing GGUFs need no new
  download.**
- **`--frequency-penalty` / `set_frequency_penalty` and `--chunk-seconds`** were
  silently ignored by Cohere Transcribe 2 and now work (#672, #674).
- **Hotwords** (#659, #660): hotwords starting with a single letter ("GGUF",
  "Tailscale") no longer capitalise ordinary words. Thanks to TypeWhisper.
- **Memory** (#664, #665): decoder buffers are released after each group of
  chunks. `CRISPASR_COHERE_V2_CHUNK_SECONDS` lowers the window and
  `CRISPASR_COHERE_V2_TRIM=1` frees more between calls. The effect on CUDA has
  not been measured yet.

## Fixes

- **Japanese subtitles** (#667, #668, #670, #671): words and punctuation are no
  longer cut inside a character, subtitles follow the model's own timing, and
  the CLI warns when the automatic punctuation model does not support the
  language.
- **Whisper on machines with several GPUs** (#663, #666): the chosen device is
  applied once and the `CUDA` / `Vulkan` visibility settings are left alone.
- **VoxCPM2 voice cloning** (#661, #662) works again on discrete GPUs.
