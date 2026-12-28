# Haas-ja Japanese transcription

Haas-ja is a Japanese speech recognition model from
[third-intelligence](https://huggingface.co/third-intelligence/Haas-ja-v1.5).
CrispASR runs its FastConformer encoder, Kimi Delta Attention predictor and
TDT decoder through the Parakeet implementation. The registry default is
**Haas-ja-v1.5** (#744); v1.0 support shipped in v0.8.50.

## Transcribe audio

```sh
crispasr --backend haas -m auto -f japanese.wav
CRISPASR_HAAS_MODE=intended crispasr --backend haas -m auto -f japanese.wav
```

On first use, `-m auto` resolves the registered default and downloads it to the
CrispASR model cache. `haas-ja` and `haas-asr` are also accepted as explicit
backend aliases. The model is Japanese-only, so `-l auto` resolves to `ja`
without a language-identification pass. To use a downloaded file, pass its path:

```sh
crispasr --backend haas -m /path/to/haas-ja-v1.5-q8_0.gguf -f japanese.wav
```

The [Haas-ja-v1.5 GGUF repository](https://huggingface.co/cstr/Haas-ja-v1.5-GGUF)
provides F16 (~1.23 GB), Q8_0 (~656 MB, the registry default) and Q4_K
(~386 MB). The v1.0 files remain at
[cstr/Haas-ja-v1.0-GGUF](https://huggingface.co/cstr/Haas-ja-v1.0-GGUF) and still
load with an explicit `-m` path. Both models are Apache-2.0; see the upstream
model cards for their intended use. The GGUFs third-intelligence publish for
their own `haas-gguf` runtime use a different tensor layout and do not load in
CrispASR.

### Output style (v1.5)

v1.5 writes `verbatim` (what was said, fillers and restarts included; the
default) or `intended` (what the speaker meant). Select it with
`CRISPASR_HAAS_MODE=verbatim|intended`, or `parakeet_set_output_mode()` in the C
API. The intended style adds a learned vector to the prediction network's input
at every decoding step; verbatim adds nothing, so it is the v1.0 decoder graph.
v1.5's focus mode (speaker enrollment) and its buffered streaming are not
supported yet.

### v1.5 validation

`tools/ci-heavy/haas_ja_v15_publish.py` (Kaggle CPU kernel
`tools/kaggle/haas-ja-v15-744`) diffs every stage against the upstream
`haas_asr`/NeMo float32 reference in both modes on `reazon_baseball_14s`:
F16 and Q8_0 pass every stage (mel, 24 encoder blocks, projections, the mode
vector at the predictor's start step, the joint) with identical token ids and
byte-identical transcripts. Q4_K inserts one 、 (6対3、3点; strict CER 0.0196,
0 without punctuation). That clip has no fillers, so both modes give the same
text there; it shows the intended path matches the original, not how it
differs.

## Speed: the decoder on ggml graphs

Haas's prediction network is a 2-layer Kimi Delta Attention stack. It used to
run as scalar C++ loops on non-Apple builds (BLAS only with Accelerate or
`CRISPASR_PARAKEET_CPU_BLAS=1`), together with the joint network, while the
encoder ran on ggml. It now runs on persistent ggml graphs: the KDA step (its
gated delta-rule update is `ggml_gated_delta_net`), the joint and the encoder
projection. Measured with `tools/ci-heavy/haas_bench.py` on Kaggle (Haas-ja-v1.5
Q8_0, median of 3):

| | clip | decode before → after | wall before → after |
|---|---|---|---|
| CPU, 4-thread Xeon | 140 s | 6.40 s → 0.40 s | 44.5 s → 38.7 s |
| Tesla T4 | 14 s | 0.45 s → 0.12 s | 1.52 s → 1.27 s |
| Tesla T4 | 140 s | 4.33 s → 0.39 s | 6.13 s → 2.07 s |

Every arm keeps the token ids of the NeMo reference in both output modes, and
the transcripts are identical to the previous decoder.

Until #800 the KDA step itself did not run on CUDA: ggml's CUDA `SSM_CONV` took
only multiples of 128 channels, and Haas's convolution has 320, so the step
fell back to the CPU loops while the joint and the projection used the GPU.
The earlier T4 figures (140 s: decode 0.81 s, wall 2.42 s) measured that mix;
the rows above are with the whole decoder on the GPU (Kaggle T4, 2026-12-28).
With `CRISPASR_PARAKEET_DECODE_TIMING=1` the timing line names where each part
ran, e.g. `tdt_decode … (kda ggml, joint ggml, …, enc_proj=… backend)`. On CPU the encoder is now
~98 % of the time. Default on CPU and CUDA; `CRISPASR_HAAS_GGML_DECODE=0`
restores the CPU loops (`=1` forces the graphs on other backends, which fall
back to the loops if an op is missing). `CRISPASR_HAAS_KDA_FUSED=0` runs the six
input projections as separate (quantised) matmuls instead of one stacked F32
matrix; that variant flipped a near-tie at a long-form slice start on CPU Q8_0.

## Accuracy (v1.0)

The original model's published scores reproduce, and CrispASR matches them.
`tools/kaggle/haas-ja-bench-verify` rebuilt two subsets of
[asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
with its own `rebuild.py` and scored them with upstream's evaluation script
(jacer v1.2). CER strict / flex / kana, lower is better:

| | FLEURS (650 utterances) | JSUT basic5000 (5,000) |
|---|---|---|
| Model card | 3.67 / 2.98 / 2.34 % | 5.32 / 2.43 / 1.36 % |
| Original model, NeMo bf16 (T4, batch 16) | 3.67 / 2.98 / 2.35 % | 5.33 / 2.44 / 1.37 % |
| CrispASR, Q8_0 (M1 Metal) | 3.69 / 3.02 / 2.36 % | not measured |

On FLEURS, 605 of 650 CrispASR transcripts are byte-identical to the original
model's; the rest differ by Q8_0 rounding. Before the byte-fallback fix of
2026-11-21 (#605), CrispASR dropped kanji outside the model's 3,072-piece
vocabulary (骨董品 came out as 骨品) and scored 3.77 %.

These are clean, human-transcribed recordings. Noisy audio is a different
matter: on a 3-minute game stream with music and sound effects (#605), even two
whisper models agree with each other on only 72 % of the content, so no score
against them can show 95 % there.

## Long audio

Haas-ja follows its own upstream long-form recipe
(`haas_asr.transcribe_longform` in
[Haas-ASR](https://github.com/third-intelligence/Haas-ASR)), not the one
CrispASR uses for parakeet-ja. Audio longer than 30 s is cut into 30 s chunks,
each cut moved to the quietest 0.1 s within 2 s of its target, and every chunk
is decoded in one pass. No VAD is applied unless you pass `--vad`; then VAD
slices are capped at 30 s, the longest utterance the model was trained on.

Each chunk is decoded as a whole, but its transcript is split into output
segments (subtitle cues) at pauses of 0.6 s or more between words, and before
a segment would run past 12 s. On the #605 recording that gives 27 cues with
a median of 1.4 s and none longer than 9.7 s.

parakeet-ja's workarounds (VAD forced on, 12 s slices, the gap-fill second
pass) were built for an encoder defect Haas-ja does not have (#89). On a noisy
3-minute game stream (#605) they cost about 5 points of content recall, because
VAD discarded speech the model decodes, and gap-fill turned pauses and sound
effects into short, wrong subtitles. With the upstream recipe, CrispASR's
output matches the original NeMo model run on the same chunks, apart from
single characters.

| Setting | Effect |
|---|---|
| `CRISPASR_HAAS_LONGFORM=0` | Use the parakeet-ja path again (VAD, 12 s slices), for comparison. |
| `--chunk-seconds N` | Chunk length instead of 30 s. |
| `CRISPASR_GAP_FILL=1` | Run the gap-fill pass anyway; it keeps only recoveries above `CRISPASR_GAP_FILL_MIN_CONF` (default 0.85). |
