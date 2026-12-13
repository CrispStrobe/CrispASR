# Issue #667: Japanese song subtitle segmentation

Updated 2026-12-13. This is a bounded real-audio check of
[issue #667](https://github.com/CrispStrobe/CrispASR/issues/667), using the
reporter's public audio attachment. It contains no lyrics or transcript
excerpts. The native producer and subtitle formatter have separate source
identities below; the same native result is used for both formatter arms.

## Report and configuration

The full issue and its
[sole command comment](https://github.com/CrispStrobe/CrispASR/issues/667#issuecomment-7645352835)
were read again on 2026-12-13. The reporter uses Windows/CUDA, the Cohere v2
F16 model, Japanese, four threads, SRT output, FireRed VAD,
`--split-on-punct`, `--punc-model punctuate-all`, and a Qwen3 forced-aligner
model supplied through `-am`. No beam width or `--force-aligner` is specified.

The [attached v2 SRT](https://github.com/user-attachments/files/36252015/Ave.Mujica13.choerev2.srt.txt)
contains 177 cues, including seven longer than 30 seconds.
Its longest cue spans **12:28.640–13:34.040**: 65.40 seconds and 336 characters
including whitespace, without sentence-ending punctuation. The v1 comparison
has 229 cues and a longest duration of 25.06 seconds.

Two configuration details are independent of the formatter defect:

- `-am` alone does not override Cohere v2's native timestamps. An intentional
  Qwen3 override requires `--force-aligner`; this requirement remains unchanged.
- The [punctuate-all model card](https://huggingface.co/kredor/punctuate-all)
  lists twelve European training languages, without Japanese. The controlled
  native runs below omit that postprocessor. The new managed-model diagnostic
  warns about this mismatch; it neither skips the requested model nor changes
  the aligner-selection policy.

## Input and source identities

The [source MP3](https://github.com/user-attachments/files/36252001/Ave.Mujica13.mp3)
is 25,921,662 bytes, stereo 44.1 kHz, with container duration 1,620.088163 s.
The check uses **745–818 seconds** of that recording, decoded to mono 16 kHz
float PCM: 1,168,000 samples / 73 seconds. This includes the longest reported
cue and surrounding context.

| Input | SHA-256 |
| --- | --- |
| Original MP3 | `17a2483eb0c35d1af40f3c1b1f54bd56812eb9a5b7e49df06e224b0870cf2e46` |
| 73-second PCM crop | `6bb545a76aa4b6b949c16a1de88708937f235baeb797c8f1d3641d59dc92ef9e` |
| `cohere-transcribe-2-q8_0.gguf` | `4f9e7fa9b5af1f4f993d6984f2218ffa38502a8578dc821f99aecefbea561820` |

The Cohere file comes from
[`cstr/cohere-transcribe-2.0-GGUF`](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF/tree/22225efed010d41d55c7b6e188111088fab07be4),
revision `22225efed010d41d55c7b6e188111088fab07be4`.
The exact crop command used FFmpeg `7.1.6-0+deb13u1`:

```sh
ffmpeg -nostdin -hide_banner -loglevel error -i Ave.Mujica13.mp3 \
  -ss 745 -t 73 -map 0:a:0 -ac 1 -ar 16000 \
  -c:a pcm_f32le -f f32le song-745-818.f32
```

The native producer is
[PR #665](https://github.com/CrispStrobe/CrispASR/pull/665) head
`07eb0693e195aed0f4cd75b7508ffa6741f618ba`; its `src/cohere_v2.cpp` SHA-256 is
`620143a5e1bad5189369d82bf94cf4bcbe2556a3a3e3345eb8c70683dca48122`.
The probe calls the public transcription entry point and uses internal
inspection only for native chunk boundaries and memory-ownership checks.

The old formatter is the exact `examples/cli/crispasr_output.cpp` from
`a3dafab` (SHA-256
`23f9a28ebb9213ba130806750e43616e5bfcbb20175f034080d409c3320bbe8f`).
The repaired formatter was rebuilt from the file merged by
[PR #670](https://github.com/CrispStrobe/CrispASR/pull/670), commit
`2497f9d613f76c561cb49fb02fad5ca101b303d5` (file SHA-256
`14ec724868a2a4a788ab30b285c586b817a188cff81fcad8bd1d73fb31844abc`).
No additional formatter change was needed for this check.

## Fresh native beam-5 result

The first control uses CPU Q8_0, four threads, Japanese, verbatim mode,
beam 5, native word timestamps, no punctuation postprocessor, and no VAD.
The backend's own energy-based chunks are 0–31.5, 31.5–62, and 62–73 seconds
relative to the crop. This deliberately isolates subtitle formatting from
external VAD and punctuation decisions.

Inference completed successfully. It produced 235 decoder tokens, 195 native
timing units, and 303 nonwhitespace transcript characters. All native units
have positive duration and do not overlap; there is no native alignment
error, replacement character, or consecutive repeated-token run.
The original-text projection matches **284/284 speech characters**, with zero
unmapped words. There are only two sentence-ending marks in the transcript.

The following comparison runs **the same fresh text and native timings**
through the two actual C++ formatter implementations. Character counts are
Unicode codepoints, including whitespace.

| Formatter | Cues | Longest cue | Maximum characters | Cues over 8 s |
| --- | ---: | ---: | ---: | ---: |
| Before PR #670 | 2 | 39.26 s | 193 | 2 |
| Merged PR #670 | 13 | 8.00 s | 45 | 0 |

The repaired result retains the complete decoder text, ignoring whitespace,
and has seven inter-cue gaps, no zero-duration cues, and no overlaps.
The two lines exceeding the default 42-character target have 45 and 43
characters, last 3.12 and 2.48 seconds, and preserve short Latin words at the
line boundary. This is intentional default word-boundary behavior; explicit
`--max-len` retains its separate limit.

The fresh native JSON SHA-256 is
`adc71844f0f3effd1bea947052d3b21efba10cf90342ad6e6a2d814429e289f6`.
This identifies the measured output; its song text is deliberately not
committed with this receipt.

## FireRed VAD and default-beam control

The second control keeps the same crop, native producer, Q8_0 model, CPU,
four threads, Japanese, and verbatim mode. It uses the reporter's default
beam width of 1 and adds FireRed VAD, still without the punctuation
postprocessor. The VAD file is `firered-vad.gguf` from
[`cstr/firered-vad-GGUF`](https://huggingface.co/cstr/firered-vad-GGUF/tree/f965baa5daf11f6dbad5fd10068455666980c717),
revision `f965baa5daf11f6dbad5fd10068455666980c717`, SHA-256
`72d37db1a5d2a9db386d1452b3f54d13f97bea79710105fc65acd050ea7db600`
(2,357,952 bytes). VAD source is also from `07eb0693e195aed0f4cd75b7508ffa6741f618ba`;
its `src/firered_vad.cpp` SHA-256 is
`6083f7a0a6d402c1cd50fc19f91ee35a0921bc5f6fc3a39c4637c2c0b132407c`.

The control uses threshold 0.5, minimum speech 250 ms, minimum silence 100 ms,
the CLI's offline merge, and a final slice chunk length of 0. VAD ran using
the scalar CPU linear path. Its ten raw regions become two final slices:

| Slice | Crop-relative PCM interval | Sample range | Decoder tokens | Native units | Nonwhitespace characters |
| --- | --- | --- | ---: | ---: | ---: |
| Main | 0–69.13 s | `[0, 1106080)` | 221 | 196 | 281 |
| Tail | 71.50–71.93 s | `[1144000, 1150880)` | 2 | 1 | 3 |

The first PCM slice is exactly 69.13 seconds. The VAD adapter's truncated
floating-point centisecond endpoint is 69.12 seconds; inference used the
exact sample range in the table. The two slices were transcribed serially in
separate model processes using the same native binary and parameters. This
is bounded component validation, rather than a full CLI run with a reused
model context. The formatter replay applies the CLI adapter's float
multiplication and `lround` to word times, then adds the slice and original
crop offsets.

Both native calls succeeded without alignment errors or retry recovery. All
197 native timing units have positive duration and do not overlap. The text
projection matches **278/278 speech characters** across the two slices, with
zero unmapped words. The main slice contains no sentence-ending marks.

| Formatter | Cues | Longest cue | Maximum characters | Cues over 8 s |
| --- | ---: | ---: | ---: | ---: |
| Before PR #670 | 2 | 65.43 s | 317 | 1 |
| Merged PR #670 | 13 | 8.00 s | 46 | 0 |

The old formatter's long cue spans **12:28.600–13:34.030**, closely matching
the supplied **12:28.640–13:34.040** cue. The repaired output retains all of
this control's decoder text, ignoring whitespace, and has eight inter-cue
gaps, no zero-duration cues, and no overlaps. Its two lines above
42 characters contain 46 and 44 characters and last 3.76 and 6.24 seconds;
both preserve a short Latin word crossing the target boundary. No additional
formatter change is indicated by this control.

The native result bundle SHA-256 is
`bd8ba0592f90ee3b7080c2a635b4b71843c0adbe2cef0079167266641c4092ce`.
The two individual native result SHA-256 values are
`e0cd36281ce79edbfa966fdafdf2c488a088f9ffa2fe10210d2b6af080ac827f`
and `78ebaf1bbd86602afd8ac8c8b41800d7ca9926f3cf02cbdfb70be0b2c73d2a86`.
These are receipts for the measured outputs; their song text is deliberately
not committed.

Coverage means preservation of each control's own decoder text. The 303
nonwhitespace characters without VAD and 284 with VAD/default beam are not
an accuracy or VAD-loss comparison: both the beam setting and retained PCM
differ. Speech-character counts exclude whitespace and punctuation according
to the anchor projector; complete output preservation is checked separately.

## Interpretation and limits

The controlled comparison reproduces long song cues with the old formatter
and removes them with the already-merged repair while holding recognition and
native alignment constant. It therefore demonstrates a formatting defect;
the reported symptom does not by itself establish a model limitation.

Earlier replays using only the supplied SRT text and coarse cue intervals
improved segmentation but could not test native timing. They are not acoustic
acceptance evidence and cannot recover decoder characters already absent from
an SRT export. The fresh native comparison above supplies the missing timing
anchors.

This check does not establish phonetic transcription accuracy or perceptual
alignment accuracy: no verified lyric transcript, listening annotation, CER,
or manual word-boundary ground truth was supplied. It covers one 73-second
music passage with Q8_0 on CPU, not the complete recording or the reporter's
F16 Windows/CUDA configuration. The input is decoded from the attached MP3;
the WAV named in the reporter's command was not supplied. No fresh Cohere v1
inference was run. Sparse or unusable timing anchors can still
exceed the formatter's ordinary duration/length targets; it preserves text
rather than inventing measured timing. These results do not qualify a Qwen3
override or the Japanese quality of the punctuation postprocessor.
