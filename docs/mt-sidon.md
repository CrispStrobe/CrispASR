# MT-Sidon (`mtsidon`, #675)

[MT-Sidon](https://huggingface.co/sarulab-speech/MT-Sidon) (SaruLab) separates
a conversation into one restored 24 kHz track per speaker. CrispASR runs it
natively in ggml through `--separate`; the Python package is not needed.

**License:** the weights are CC-BY-NC-4.0, non-commercial use only. The upstream
code is MIT. The diarizer it needs, NVIDIA Nemotron-3-Diarization, is a separate
GGUF under OpenMDW-1.1.

## Usage

```bash
# writes meeting_speaker1.wav, meeting_speaker2.wav, ... (mono, 24 kHz, 16-bit)
crispasr --separate --backend mtsidon -m auto --auto-download \
  --accept-license cc-by-nc-4.0 -f meeting.wav

# a local GGUF, a known number of speakers, the second GPU
crispasr --separate -m mt-sidon-q8_0.gguf -f meeting.wav --diarize-num-speakers 2 -dev 1

# server: one WAV part per speaker, `speakers` is optional
crispasr --server -m asr.gguf --separate-model mt-sidon-q8_0.gguf
curl -F file=@meeting.wav -F speakers=2 http://localhost:8080/v1/audio/separation
```

- Speakers are numbered in order of arrival. By default everyone with more than
  one second of speech is restored, at most four. `--diarize-num-speakers N`
  restores the N most active ones instead, at most eight.
- `--mtsidon-match-input-level` (alias `--match-input-level`, env
  `CRISPASR_MTSIDON_MATCH_INPUT_LEVEL=1`) scales all restored tracks of a
  recording by one shared gain so, summed, they have the raw input mixture's
  RMS level (upstream Sidon PR #26). Relative speaker balance is preserved;
  the default leaves the model's output level unchanged.
- `--mtsidon-no-refresh-cache` (alias `--no-refresh-cache`, env
  `CRISPASR_MTSIDON_REFRESH_CACHE=0`) restores the previous speaker-cache
  ranking for long recordings. The default follows upstream Sidon PR #27:
  once an already-compressed cache is full, clear recent speech gets extra
  ranking weight and strong older examples are retained for active channels.
- Long recordings use the speaker-cache ranking once the cache is compressed;
  recordings handled in one pass are unchanged. The 30 s restoration windows
  are also unchanged.
- The diarizer GGUF is taken from `--diarize-model`, else from the model's
  folder, else downloaded once.
- The Session API (`separate()` in the bindings) takes 24 kHz audio, returns the
  tracks as `speaker1`, `speaker2`, ... with L = R, and needs the diarizer GGUF
  next to the model or in `CRISPASR_MTSIDON_DIARIZER`.
- `--no-gpu` runs on the CPU. CUDA, Metal and Vulkan builds use the GPU.

## How it works

1. The input is mixed to mono, scaled to a peak of 0.9 and resampled to 24 kHz.
2. Nemotron-3-Diarization gives each speaker's activity every 10 ms.
3. For every speaker, a 24-layer w2v-BERT 2.0 encoder runs once. Two small
   networks at its input add that speaker's activity and everybody else's.
4. A readout predicts 32 latent values per 20 ms, and a DAC decoder renders them
   at 24 kHz. There is no sampling: the same input gives the same output.

Up to 120 s run in one pass, the way upstream evaluated the model. Longer input
is cut into 30 s windows. The diarizer keeps the speakers apart over the whole
recording, and each speaker's latents are joined before decoding. This is
upstream's `separate_recording`.

## Differences from upstream

- One pass needs memory that grows with the square of the duration. Above the
  cap (`CRISPASR_SIDON_MEM_BUDGET_MB`, default 4096, about 80 s) the 30 s windows
  are used already below 120 s. CrispASR says so when it happens.
- Upstream accepts a speaker count only up to 120 s. Here it also limits longer
  recordings to the N most active speakers.
- `--enrollment` (extract one known speaker) is not implemented.

## Conversion and checks

```bash
python models/convert-mt-sidon-to-gguf.py --model MT-Sidon/ --sidon-src Sidon/src --output mt-sidon-f16.gguf
crispasr-quantize mt-sidon-f16.gguf mt-sidon-q8_0.gguf q8_0
crispasr-diff mtsidon mt-sidon-q8_0.gguf mtsidon-ref-talk.gguf -
```

`tools/ci-heavy/mt_sidon_port.py` runs all of this and compares the tracks with
upstream's own Python code.

## Validation

Run on an NVIDIA L4 (CUDA 13.0) and on its CPU, against upstream's Python code
at the same revision. There are three test recordings: two speakers taking turns,
two speakers overlapping, and three speakers over 147 s.

| GGUF | Size | Stage diff | SI-SDR vs upstream | Whisper transcripts |
|---|---|---|---|---|
| F16 | 1.26 GB | all stages pass, cosine ≥ 0.99997 | 28–47 dB | identical |
| Q8_0 | 782 MB | all stages pass, predictor latents cosine ≥ 0.996 | 14–18 dB | identical, mel within 0.2–0.5 dB |
| Q4_K | 526 MB | predictor latents fail (cosine 0.971) | −10 to 6 dB | mostly identical, mel 1–3.7 dB off |

- CUDA and CPU give the same numbers. 147 s took about 120 s on the L4 and
  11 minutes on 12 CPU cores.
- Q8_0 is the default download. Q4_K is not published.
- The waveform decoder matched at every precision. The loss is in the predictor.
- One speaker in the turn-taking recording is nearly silent even upstream. Its
  track reaches only 12 dB at any precision.
