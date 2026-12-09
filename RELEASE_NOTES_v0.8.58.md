## Cohere Transcribe 2: faster on Metal, hotwords, silence fix

- **Faster decoding on Apple Metal.** The next block of decoder steps is queued
  on the GPU while the CPU checks the current one (#638), and the decoder reads
  its key/value cache in place (#640): decoding is about 20–30% faster than in
  v0.8.57, with identical output. `CRISPASR_COHERE_V2_KSTEP_PIPE=0` and
  `CRISPASR_COHERE_V2_VIEW_KV=0` turn them off.
- **Hotwords** (#642): `--hotwords`, `--hotwords-file`, `--hotwords-boost` and
  `crispasr_session_set_hotwords()` now bias greedy decoding toward the listed
  words and phrases. On a 74-minute French meeting with 29 domain terms, 113 →
  126 written correctly at the default boost. Thanks to Gheop.
- **Digital silence returns nothing** (#643, #644). An all-zero recording, such
  as a muted microphone, used to be transcribed as one invented sentence repeated
  for the whole clip. The front end now adds the reference's dither, and the VAD
  no longer falls back to full-clip chunks on a silent clip.
- An optional [fast-decoder Nano file](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF)
  (encoder Q8_0, decoder Q4_K) for speed over accuracy; Q8_0 stays recommended.

## Sessions

- **Live utterance streams for offline recognizers** (#636): stream kind 4 runs
  an energy VAD over live audio and transcribes each utterance with any offline
  model as soon as it ends.
- **Transcript mode and word-timestamp switch** (#637):
  `set_transcript_mode("clean")` and `set_word_timestamps(False)`, which skips
  the timestamp heads when only text is needed (about 15% faster on Cohere
  Transcribe 2).

## Qwen3-ASR

- `-l auto` lets the model detect the language instead of forcing English,
  which made several checkpoints translate non-English speech (#445).
- A new sub-6-bit quantization recipe (LLM `attn_v`/`ffn_down` at Q6_K, audio
  front at F16) ends the empty transcripts of plain Q4_K. The registry now
  points at re-quantized Q4_K files for qwen3-asr-0.6b, qwen3-asr-1.7b,
  confucius4-r2t2, rumble-2-flash, oruk-fourier-2b, mega-asr and musci-asr.
