# TinyASR speed and accuracy

RTFx is audio seconds divided by elapsed processing seconds. Report model
load separately and record the processor, threads, precision, decoding
settings and audio panel. For streaming, first partial and finalization
latency need their own measurements.

## Published results

| Study and setting | TinyASR | Comparison |
|---|---|---|
| Speko English panel, one server CPU thread | 24.0× and 14.18% WER | Parakeet v3 7.2× and 11.10% WER. Whisper Small 2.6× and 12.35% WER. |
| Independent Linux FLEURS English test, four CPU threads | 52× and 9.01% WER | faster-whisper Tiny INT8 19× and 14.17% WER. Base INT8 10× and 10.93% WER. |
| Independent Linux LibriSpeech test-clean, four CPU threads | 37× and 5.55% WER | faster-whisper Tiny INT8 16× and 6.84% WER. Base INT8 8× and 5.10% WER. |
| sherpa-onnx Korean example, one CPU thread with greedy search | About 58× for a 3.526 s clip, using the INT8 export | The example publishes one transcript and its timing. |

Sources for the table in order are the [Speko English benchmark](https://speko.com/benchmarks/on-device-stt),
the [Linux CPU comparison](https://computingforgeeks.com/telegram-tinyasr-linux/),
and the [sherpa-onnx TinyASR examples](https://k2-fsa.github.io/sherpa/onnx/tiny-asr/index.html).
In the [upstream TinyASR benchmark](https://dkaraush.github.io/tinyasr/benchmark.html),
the English FLEURS WER was 7.77% for TinyASR, 6.69% for Whisper Small and
4.09% for Whisper Large v3.

An independent RTX 3060 experiment reports 0.11 s for one minute of Russian
audio using its own TinyASR GPU implementation. The stock INT4 CPU runtime
took 1.70 s. Its GPU arm used FP32 weights, greedy decoding and different
segmentation. Changing the segmentation in that implementation reduced missed
words in a joined-clip experiment. Recheck search and audio boundaries when
porting to CUDA. [RTX 3060 experiment](https://habr.com/ru/articles/1125866/)

## CrispASR measurements

The deployed TinyASR adapter uses the pinned Rust provider for decoding.
Compare its file path with the direct C API at the same provider revision,
model, audio, thread count and beam width. Require identical transcripts,
ordered words and centisecond timings.

The native ggml encoder experiment starts from the same frozen inputs as the
existing Zipformer and Zapformer comparisons. The diagnostic defaults to the
SSM depthwise operation used by xASR and a single CPU backend scheduler.
Explicit `--depthwise=taps --allocator=arena` selects the former path. `--benchmark` reports model load and graph construction,
then executes the same graph four times with one work plan. The first compute
is a cold sample and the other three are hot samples. The probe still compares
all encoder layers and final output against the packed Rust references.

Build and run the paired probes on the pinned fixtures using the
[reproduction guide](../../tools/validation/tinyasr/BENCHMARK.md).

The paired graph timing below covers the encoder from recorded activations. File
transcription timing includes the provider's feature extraction, audio
segmentation, encoder and decoder. The native WAV trial covers one
utterance per language. File-mode segmentation and timestamp remapping
remain separate qualification steps.

### Paired CPU results

Kaggle CPU version 9 used two distinct pinned cores on a 2.2 GHz Xeon. Each
native encoder ran four measured process pairs in alternating order after one
warmup pair. The table shows medians across measured processes. Both arms
passed every finite, shape-matched comparison at the 0.999 minimum per-row
cosine floor, across 16 English and 24 Korean checkpoints per process.
[Machine-readable receipt](../../tools/validation/tinyasr/cpu-pairs-20270101.json)

| Pack | First compute, taps → SSM | Warm compute, taps → SSM | Measured peak RSS, taps → SSM | Minimum cosine, both arms |
|---|---:|---:|---:|---:|
| English, Zipformer | 1,536.89 → 1,269.61 ms | 913.08 → 899.28 ms | 1,435,776 → 952,100 KiB | 0.99975592 |
| Korean, Zapformer | 475.86 → 429.60 ms | 339.14 → 338.13 ms | 545,984 → 460,404 KiB | 0.99910283 |

Used graph-arena bytes fell 41% on English and 31% on Korean, and peak RSS
fell 34% and 16%. First compute fell 17% and 10%. The median of paired warm speed ratios was
1.015× and 1.006×. The released adapter uses the upstream provider and is
independent of this encoder graph.

The file probe used one cold and eight measured pairs per clip, two threads,
beam four and the same pinned upstream INT4 library and VAD. Both paths
produced identical ordered segments, 22 English or 15 Korean words, and
centisecond word timings in every pair.

| Pack | Direct C API | CrispASR adapter |
|---|---:|---:|
| English | 13.22× | 13.50× |
| Korean | 5.79× | 5.84× |

Both ranges of paired ratios straddled 1. These samples indicate comparable
wrapper overhead on this CPU. Each clip contributes one transcript, so this
run adds no corpus WER estimate. CUDA and native full-file recognition remain
unmeasured.

### CPU scheduler and longer input

Kaggle CPU version 10 paired the fixed SSM arena with a single CPU backend
scheduler. Both arms used the same loaded weight buffers and graph operators.
The scheduler reused activation storage, retained every marked layer and
repopulated inputs before each execution.

All 2,240 stage checks passed across 120 executions, with identical printed
metrics per fixture. Peak measured RSS fell 71% on the 11-second English clip,
41% on the 3.255-second Korean clip and 77% on a new 15-second English speech
prefix. On the prefix, first compute fell from 1,529.93 to 1,067.72 ms, and
paired warm speedup was 1.041×.
[Results and reproduction](../../tools/validation/tinyasr/SCHEDULER.md)

### Zapformer flash attention

On the frozen Korean clip, Kaggle CPU version 11 compared scheduled SSM with
materialized attention and the same graph with flash attention. The flash path
preserves the query-dependent relative scores in an F16 additive mask for each
head. Both arms passed all 960 checks, and each arm's printed metrics agreed
across executions. Paired warm speedup was 1.044×, with similar peak RSS and
first compute. The flash arm remains opt-in.
[Results and reproduction](../../tools/validation/tinyasr/ATTENTION.md)

### Default selection and fused relative softmax

Kaggle CPU version 12 verified the unflagged SSM and scheduler defaults
against their explicit settings and the retained stage metrics on all three
clips. The explicit per-tap arena and Korean flash overrides reproduced
their earlier stage metrics.

The F32 fused relative softmax candidate removed one graph node per layer
and produced the same printed metrics. All 2,416 stage checks passed.
The four paired warm timing ratios for each fixture crossed 1.0, and peak
RSS was essentially unchanged. Materialized attention remains the default.
[Results and reproduction](../../tools/validation/tinyasr/DEFAULTS.md)

### Channel-major SIMD depthwise convolution

Kaggle CPU version 13 compared the default SSM kernel with the shared
Conformer CPU kernel using its AVX2/FMA implementation. The candidate kept
the activation layout and applied zero-padding in the kernel. All 2,240
stage checks passed and minimum cosines matched at printed precision.

Warm speed ratios were 1.045× for English, 1.014× for Korean and 1.037×
for the 15-second prefix. Peak RSS changed by less than 0.1%. The
English timing range included a slower pair and its first compute was
slightly slower. The CPU kernel is opt-in. The SSM default has coverage
across the existing diagnostic paths.
[Results and reproduction](../../tools/validation/tinyasr/CPU_DEPTHWISE.md)

### Native WAV frontend, encoder and decoder

Kaggle CPU version 3 built the standalone native probes from `ca576a465`.
Each encoder used two threads and a scheduled graph that included the
frontend. The warm times use the median of three executions. Each decoder
search time is one single-thread measurement after encoder projection.
[Hashes, scores and timings](tinyasr-native-wav-20270102.json).

| Clip | Warm frontend and encoder graph | Decoder | Greedy search | Beam-4 search | Final IDs and encoder frames, greedy / beam 4 |
|---|---:|---|---:|---:|---:|
| English, 11.0 s | 1,236.88 ms | F32 | 42.25 ms | 419.46 ms | 33/33 and 34/34 |
| English, 11.0 s | 1,236.88 ms | Q8_0 matrices | 26.81 ms | 273.90 ms | 33/33 and 34/34 |
| Korean, 3.255 s | 429.23 ms | F32 | 15.26 ms | 169.50 ms | 12/12 and 12/12 |

Ignoring punctuation and case, all arms had zero word or character edits
against the retained provider text for their clip. The English comparison
covers 22 words and 83 characters. Korean covers five space-delimited words
and 15 characters. Word and character counts measure these two clips.
All encoder checkpoints cleared the 0.999 cosine floor in each execution.
Peak encoder process RSS was 309,028 KiB for English and 282,748 KiB for Korean.
The graph timing excludes fbank extraction. The decoder timing excludes
model loading and encoder projection.

English beam 4 first differed at transition six against the packed Rust
decoder, with the same difference already present on frozen encoder
inputs. Korean beam 4 first differed at transition 138 against the frozen
Rust F32 trace. With the exported native encoder frames fed into both
decoders, Rust and ggml matched all 1,188 Korean beam transitions. At frame
16, Rust's duration class 2 minus class 1 margin changed from +0.00644 on the
frozen frame to −0.01403 on the WAV-derived frame, reversing the earlier
choice. Final token IDs and encoder frames stayed matched.

English Q8_0 matrix storage was 4,755,104 bytes versus 17,901,568 bytes for
F32. The diagnostic keeps its F32 inputs while testing Q8_0, so its process
RSS includes both. Shipping full-file accuracy and resource comparisons
still need matched VAD, segmentation and timestamp remapping.

## Reusable runtime optimizations

- **xASR** uses a single depthwise ggml operation per convolution. This is
  the first TinyASR trial because the per-tap graph materializes an activation
  for each product and addition.
- **GigaAM** uses flash attention. TinyASR Zapformer has one value attention
  pass per layer, making it the first candidate for an attention trial.
  Zipformer shares its attention weights across the nonlinear branch and two
  value projections. Keep that sharing in the baseline.
- **Parakeet and the RNN-T backends** make decoder steps cheap by keeping
  weights and state on the compute backend. Apply that to TinyASR after
  qualifying TDT search. Keep the existing fresh encoder graph policy and
  measure allocation reuse independently.
- **Packed weights** are central to upstream TinyASR's footprint and CPU
  speed. Port the native matmul path against intermediate references before
  selecting a storage precision. The Korean frontend test has already
  identified `encoder_embed.conv.0.weight` as a tensor to retain in F32.
