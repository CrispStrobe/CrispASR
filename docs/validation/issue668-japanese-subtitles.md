# Issue #668: Japanese Cohere v2 text, subtitles and alignment

Updated 2026-12-13. Baseline source:
`a3dafab7cebd51a34309610ace538211f6b825c3`.

The repair preserves Japanese decoder text in subtitles, restores byte-fallback
characters and punctuation to native CTC alignment, and retries extreme
low-beam decoder loops once. Long external Qwen3 alignment now requires
known text/audio windows, and collapsed alignment is rejected before replacing
the native result. Export replay, focused native CPU comparisons and a fresh
complete-file CPU run are recorded separately below. Windows/CUDA, the wider
beam/VAD matrix and real Qwen-model acceptance remain open.

## Report and reproducible inputs

Read both the [full issue](https://github.com/CrispStrobe/CrispASR/issues/668)
and the [VAD/Haas follow-up](https://github.com/CrispStrobe/CrispASR/issues/668#issuecomment-7667160100).
The original report used Windows CUDA 13, v0.8.59, Japanese Cohere Transcribe 2
Q8_0, `--output-srt --print-progress -ojf --split-on-punct`, and beam widths
1 through 5. The follow-up added FireRedVAD and Haas Japanese comparisons.

| Input | SHA-256 |
|---|---|
| [Original `test.zip`](https://github.com/user-attachments/files/36265841/test.zip) | `6073c4301c35a526a01e2a7ad639ee4bb3ada53ca4122b71b7b541e4ddca4f50` |
| [Follow-up `Newfolder.zip`](https://github.com/user-attachments/files/36277181/Newfolder.zip) | `77d8bd969eca45cd38198b56d72065bf48b2f9c45ecbaefc09313f0dd70ce448` |
| `cohere-transcribe-2-q8_0.gguf` used for native CPU checks | `4f9e7fa9b5af1f4f993d6984f2218ffa38502a8578dc821f99aecefbea561820` |

The model is pinned to revision
[`22225efed010d41d55c7b6e188111088fab07be4`](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF/tree/22225efed010d41d55c7b6e188111088fab07be4)
of `cstr/cohere-transcribe-2.0-GGUF`.
The shared WAV is mono PCM16, 16 kHz, 11,337,728 samples, or 708.608 seconds.
The attachments are input evidence; their audio and full transcripts are not
copied into this repository.

## Repairs and their limits

### Native text and timestamps

The Japanese/Chinese CTC path previously treated each SentencePiece token as
one alignment unit. A byte-fallback character such as `寿` comprises three
tokens. Decoding those bytes separately created replacement characters, whose
normalized CTC labels were empty; the timed word stream consequently lost the
kanji. Grouping now keeps each complete Unicode scalar together before
normalization. Consecutive fallback characters remain separate complete units,
including four-byte characters.

Punctuation without CTC labels stays on a neighboring timed unit. It no longer
vanishes when native words are exported. The assembled transcript is also
sanitized using the shared UTF-8 policy, so malformed decoder byte sequences
become replacement characters. Valid byte-fallback characters remain unchanged.
This makes damaged output readable; it does not reconstruct missing speech.

### Decoder repetition

A chunk with at least 32 consecutive repetitions of a token cycle of length
1–4 triggers one beam-5 retry when the requested beam width is below 5.
The check examines the whole decoded sequence, covering loops which stop
before EOS. The retry reuses the encoder output and works after both serial
and batched greedy decoding.

The candidate replaces the original only if decoding succeeds, returns visible
text and no longer meets the loop criterion. Otherwise the original tokens and
probabilities remain intact, with a diagnostic. The user's beam width and
generation limit are restored. Natural short repeats, including the reporter's
9–10 consecutive `来た` occurrences, do not trigger recovery. Beam widths of 5
or greater are not silently increased. This is a conservative recovery policy;
it is not a general recognition-accuracy guarantee.

### Subtitle text and local timing

Japanese/Chinese subtitle formatting takes its text from the decoder and
projects measured word times onto that text. An incidental timed `...` can no
longer select an incomplete word stream as the transcript for the entire file.
Missing characters and punctuation stay visible, numbers are not rebuilt with
spaces between token pieces, and silence gaps between measured anchors survive.

With `--split-on-punct`, the formatter also splits sparsely punctuated passages
using a default 42-character target, an 8-second measured-duration target and
gaps of at least one second. Closing punctuation stays attached; ordinary
ASCII runs may exceed the default character target. An explicit `--max-len`
is respected for long ASCII runs as well. Text without usable timing anchors
still requires interpolation. Zero-duration text is retained with a neighboring
timed cue instead of being dropped. These targets cannot repair timing already
collapsed in a saved alignment; see the two historical Qwen rows below.

SRT and VTT writers also sanitize caller-supplied display text, covering paths
which bypass the display builder. The original default-beam Qwen SRT attachment
contains 207 invalid UTF-8 bytes; the strict-UTF-8 regression covers the same
class of malformed byte output.

### Qwen3 forced alignment

The old long-file wrapper allocated transcript units to fixed 120-second audio
chunks by proportional unit count. Uneven speech density made that partition
incorrect before alignment started. The unanchored API now rejects audio over
120 seconds rather than making that assignment.

For long CLI input, complete native text/audio anchors permit bounded windows
of up to 60 seconds, split at native word boundaries with limited context.
Already bounded ASR segments may be aligned directly. Missing anchors, invalid
word spans, changed unit counts or unusable window results leave the original
native words in place. All windows are planned before inference and replacement
is transactional. A positive overall span is insufficient: backward and
out-of-range speech units or substantial zero-duration runs are rejected.
Qwen's timestamp head uses an 80 ms grid. One or two tied units may join an
adjacent positive measured span; no new timestamps are invented. Longer runs
and isolated ties reject the complete result. Coalesced spans retain their
input-unit counts so punctuation restoration and original cue boundaries stay
correct. The C ABI remains unchanged. The new anchored planning is specific
to the CLI; other callers of the shared API must supply bounded intervals.

The existing override contract remains explicit: `-am MODEL` alone does not
replace Cohere v2's native timestamps; use `--force-aligner` when replacement is
intended. No real Qwen model inference was performed for this repair's current
acceptance record.

## Model-free regression checks

- Formatter/output regression set: **25 test cases, 463 assertions passed**,
  including existing subtitle behavior and the issue-specific Japanese cases.
- Native Cohere text and recovery policy: **11 tests passed** in
  [`tests/test_cohere_v2_text_integrity.py`](../../tests/test_cohere_v2_text_integrity.py).
  Tests compile the production mapping, normalization, detokenization and retry
  functions. The controlled decoder tests cover replacement policy and context
  restoration, not neural accuracy.
- Compiling literal baseline mapping/detokenization in the same harness makes
  all four selected integrity cases fail: missing kanji, adjacent fallback
  characters, punctuation retention and malformed transcript bytes. Repaired
  production functions pass these cases.
- Qwen acceptance and CLI integration: **11 UBSan-backed tests passed** in
  [`tests/test_issue668_qwen_alignment.py`](../../tests/test_issue668_qwen_alignment.py).
  These exercise actual production functions with injected timestamp results:
  raw timestamp validation, sparse ties, collapsed runs, uneven speech density,
  complete anchor coverage, text restoration, cue mapping and transactional
  rollback. They do not measure neural alignment accuracy.
- Existing CTC window and alignment-profile controls: **9 and 6 tests passed**.

Run the native text controls with:

```sh
python3 -m unittest discover -s tests -p test_cohere_v2_text_integrity.py -v
```

The focused formatter cases are in
[`tests/test-issue-668-subtitles.cpp`](../../tests/test-issue-668-subtitles.cpp).
The source passed selective clang-format 18 and `git diff --check`.

## Replay of every supplied JSON export

The baseline and repaired production formatter were compiled into the same
small replay driver. Each driver reads the original JSON decoder `text`, segment
offsets and `words`, then calls `crispasr_make_disp_segments(segments, 0, true)`
and the SRT writer. This rerenders saved inference results; it does not rerun
Cohere, VAD, Haas or Qwen inference. Consequently it can repair export text and
segmentation while retaining the limitations of historical timing evidence.

“Full text” compares concatenated cue text with the supplied JSON decoder text
after removing whitespace. Durations are seconds. Arrows mean baseline → repair.

| Saved run | Cue count | Longest cue (s) | Zero-duration cues | Full text |
|---|---:|---:|---:|---|
| Native default beam | 4 → 199 | 458.74 → 8.00 | 0 → 0 | No → Yes |
| Native beam 2 | 3 → 195 | 466.66 → 8.00 | 0 → 0 | No → Yes |
| Native beam 3 | 2 → 195 | 476.58 → 8.00 | 0 → 0 | No → Yes |
| Native beam 4 | 2 → 194 | 476.58 → 8.00 | 0 → 0 | No → Yes |
| Native beam 5 | 86 → 187 | 120.24 → 8.00 | 0 → 0 | Yes → Yes |
| Qwen override, default beam | 116 → 194 | 151.76 → 102.96 | 28 → 0 | No → Yes |
| Qwen override, beam 3 | 126 → 208 | 68.40 → 20.64 | 13 → 0 | Yes → Yes |
| FireRedVAD, beam 3 | 188 → 227 | 10.72 → 8.00 | 0 → 0 | No → Yes |
| FireRedVAD, beam 4 | 186 → 225 | 11.97 → 8.00 | 0 → 0 | No → Yes |
| FireRedVAD, beam 5 | 176 → 215 | 12.03 → 8.00 | 0 → 0 | No → Yes |
| Haas Japanese | 163 → 179 | 12.00 → 8.00 | 0 → 0 | Yes → Yes |

All 11 repaired SRT outputs pass strict UTF-8 decoding. The two Qwen rows
intentionally retain all text despite their unreliable saved timestamps. Their
remaining 20.64/102.96-second spans are not claimed fixed by reformatting.
Fresh invalid Qwen results are now rejected by the alignment path instead.

The native beam-5 replay also removes the reported whole-file interpolation
drift at two identifiable passages. The cue beginning
`相変わらず注文の多い男だな` moves from 322.03 s to its native anchor at
286.18 s. `あ、誰?` begins at its native anchor of 568.66 s instead of being
placed in the original combined cue at 528.31 s; `女から電話。` follows at
569.22 s. These checks establish agreement with the saved native anchors,
not an independent human assessment of phonetic timing.

## Native CPU inference on the reporter's exact chunks

The actual native Cohere implementation and pinned ggml submodule were built
for CPU. Baseline and repaired probes use the same Q8_0 model, Japanese
`verbatim` mode, beam 1, four CPU threads and native word timestamps.
No decoder model is mocked in these checks.

The production energy-based chunker was run on the original WAV. It produces
22 chunks. The three pathological regions are bounded as follows; preserving
these exact contexts matters when reproducing decoder behavior:

| Native chunk | Original interval (s) | Sample interval |
|---|---:|---|
| 9 | 262.5–295.0 | `[4200000, 4720000)` |
| 12 | 360.3–391.9 | `[5764800, 6270400)` |
| 13 | 391.9–425.0 | `[6270400, 6800000)` |

### Completed: chunk 9

The baseline independently reproduces **183 consecutive `あ` tokens**. It emits
288 tokens and no timed words, reporting
`CTC alignment failed (407 frames for 276 labels)`.

The repaired probe logs one beam-5 retry, then emits **116 tokens and 107 timed
words**, with no alignment error. The largest identical-token run is two, and
the timed words concatenate to the complete decoder text after whitespace
removal. The transcript now continues with `うんああ料理ができるまで待って`
instead of the long `あ` loop. Every exported word has positive duration.

One measured invocation took 19.256 s for the failed baseline and 51.798 s for
the repaired decode including its retry. These single-run times demonstrate
the recovery cost, not a general throughput benchmark.

### Completed: chunk 12

Chunk 12's baseline has independently reproduced 505 consecutive `ハ` tokens,
506 generated tokens, no words and
`CTC alignment failed (395 frames for 505 labels)`.

The repaired probe emits 68 tokens and 61 positive-duration timed words, with
no alignment error and complete text preserved in the words. It retains nine
consecutive `来た` occurrences and other short repetitions; it does not strip
repeats indiscriminately. The largest identical-token run is four (`まあ`).
Single-run inference times were 21.781 s before and 24.621 s after repair.

### Completed: chunk 13

The chunk-13 baseline independently emits 506 tokens, including a final run of
177 `<0xE5>` tokens. It returns 79 timed units and no alignment error despite
losing much of the decoder text in those units.

The repaired probe emits 89 tokens and 70 positive-duration timed units, with
no alignment error. The timed text equals the complete decoder text, including
`しなくていいな`, and the longest identical-token run is four (`はい`).
Short `寿司` repetitions remain. Single-run inference took 30.070 s before and
59.978 s after repair, including the bounded retry.

### Completed: batched recovery

The original contiguous 360.3–425.0 s interval was also passed as one call to
the repaired runtime, exercising its two-chunk batched greedy path. Both
pathological chunks triggered their own bounded retry. The result contains
157 tokens and 131 positive-duration timed units, preserves the complete text,
and reports no alignment error. Its chunk transcripts match the independently
run repaired chunks 12 and 13 above. This verifies recovery after batched
decoding as well as after single-chunk decoding. One invocation took 39.340 s.

## Complete recording: fresh native CPU inference and subtitles

The repaired native runtime also processed the entire original 708.608-second
WAV in one call, using the same pinned Q8_0 model, Japanese `verbatim` mode,
requested beam 1 and four CPU threads. All 22 production energy chunks
completed. Exactly the three previously identified chunks triggered a single
beam-5 retry each; the other 19 chunks retained the requested decoding path.

The result contains 2,469 tokens and 2,186 positive-duration timed units,
reports no alignment error, and preserves the complete decoder text in those
units after whitespace removal. The decoded text contains no replacement
characters and is valid UTF-8. One invocation took 300.576 seconds; this is a
single CPU measurement rather than a platform performance benchmark.

The native result was then converted using the CLI backend's centisecond
rounding and segment bounds and passed to the production subtitle formatter
and SRT writer with `max_len = 0` and `split_on_punct = true`:

| Fresh full-recording export | Result |
|---|---:|
| Cues | 190 |
| Longest cue | 8.00 s |
| Maximum characters in a cue | 42 |
| Zero-duration cues | 0 |
| Overlapping cues | 0 |
| Gaps between cues | 169 |
| Full decoder text after whitespace removal | Preserved |
| Invalid UTF-8 / replacement characters | 0 / 0 |

This verifies the combined decoder, native alignment and subtitle behavior
on fresh complete-file inference. It is not a full CLI executable run, a
Windows/CUDA check or an independent assessment of recognition and phonetic
timing accuracy. The `相変わらず` passage starts at 286.18 s, `あ、誰?` at
568.66 s and `女から電話。` at 569.22 s, matching the native anchors used in
the historical beam-5 export comparison above.

The production anchored-window planner also accepts this fresh native result:
all 2,681 speech characters are matched with zero unmapped words, producing
12 non-overlapping windows whose maximum duration is 59.78 seconds. Their
concatenated transcripts preserve all 8,376 UTF-8 bytes exactly and retain all
2,670 alignment units without splitting a unit at a boundary. This UBSan-backed
check verifies planning and text coverage; it does not run the Qwen model.

## Practical use and remaining acceptance

For Japanese subtitle work, the reporter's follow-up supports trying a wider
beam with FireRedVAD:

```sh
crispasr --backend cohere_v2 -l ja -m cohere-transcribe-2-q8_0.gguf \
  -f origin.wav -bs 5 --vad -vm firered --split-on-punct --output-srt -ojf \
  -of origin-reviewed
```

VAD changes the recognition context. The reporter judged beam-5 recognition
without VAD best on this particular recording, while VAD and Haas produced
better subtitles in the supplied comparisons. The export replay above does
not establish a new accuracy ranking or a universal best beam setting.

Still outstanding: Windows/CUDA execution of the repaired code; the broader
complete-file beam/VAD inference matrix; real Qwen
inference through the new anchored windows; and independent listening-based
assessment of alignment accuracy. The completed checks substantiate the
specified text/segmentation repairs, bounded native recovery and the fresh
complete-file CPU result.
