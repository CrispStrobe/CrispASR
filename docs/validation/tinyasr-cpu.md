# TinyASR CPU backend

CrispASR loads Telegram TinyASR's upstream C API version 10 at runtime. It reads the published uncompressed TZF packs through the same provider for both Zipformer and Zapformer. It uses TinyASR's recorded-audio decoder, live session decoder, Silero VAD and optional paragraph model. The adapter exposes the original word timings in CrispASR's centisecond units. Use a single pack language code for each recognition. A single-language pack can resolve `auto` to its language. A multilingual pack needs an explicit code.

This integration uses the upstream INT4 CPU runtime. Registry GGUFs package
the original recognizer and Silero VAD for that provider. The F32 tensor
exports from the same packs are for the isolated ggml graph probes. TinyLID
selection, translation and a separate end-of-turn API are outside the
adapter. [Upstream source and API](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) · [Telegram model packs and credits](https://huggingface.co/TelegramMessenger/TinyASR/tree/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239)

## Build the provider and run a pack

Use Rust with edition 2024 support. In a checkout of the upstream revision above:

```sh
cargo rustc --release --offline --lib --features c-api --crate-type cdylib
```

Set `CRISPASR_TINYASR_LIBRARY` to the absolute path of the resulting shared library. Depending on the target, the library is named `libtinyasr.so`, `libtinyasr.dylib` or `tinyasr.dll`. The output directory is `target/release` on native builds.

```sh
crispasr --backend tinyasr -m auto --auto-download -l en -f speech.wav -ojf
crispasr --backend tinyasr -m tinyasr-ko --auto-download -l ko -f korean.wav -ojf
```

`tinyasr-en-ru-uk` is an explicit alias for the default pack. Python
`Session` can auto-detect a provider bundle through `general.architecture`.
The registry bundles have fixed precision. Use the same provider shared
library with either GGUF or TZF. The [model card](https://huggingface.co/cstr/TinyASR-GGUF)
lists the hashes and scope of each export.

The [publication receipt](tinyasr-gguf-20270102.json) records public artifact
hashes and the recorded parity check against the original TZFs. The focused
Linux CPU smoke linked the updated loader, architecture table and registry
into the archived CLI and C ABI for testing. Both packs matched on
transcripts, segment boundaries and every timed word. A fresh stock build
was interrupted before runtime tests.

To load an upstream TZF directly:

```sh
hf download TelegramMessenger/TinyASR --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239 \
  models/en-ru-uk.tzf.gz models/silero_vad.onnx.gz --local-dir tinyasr-assets
gzip -dk tinyasr-assets/models/en-ru-uk.tzf.gz tinyasr-assets/models/silero_vad.onnx.gz
crispasr --backend tinyasr -m tinyasr-assets/models/en-ru-uk.tzf -l en -f speech.wav -ojf
```

CrispASR also recognizes an uncompressed TZF pack by its header. Place the uncompressed `silero_vad.onnx` next to the pack, or set `CRISPASR_TINYASR_VAD` to its path. To enable TinyASR paragraph formatting, decompress the pinned `models/tinypar.tpar.gz` and set `CRISPASR_TINYASR_PARAGRAPHS` to the resulting file. TinyASR owns VAD and the decoder's internal chunking. Avoid adding external VAD unless the application needs a separate preprocessing step.

Use `-bs N` to set beam width. The upstream default is four. The CLI prompt supplies text context to TinyASR. The model accepts mono float PCM at 16 kHz. CrispASR's CLI and HTTP audio decoder handle file input and resampling.

## Session and HTTP

A Session can open a TZF path through the existing automatic or explicit backend calls, transcribe PCM with a pack language and read results through the normal segment and word getters. The Session stream opens a TinyASR live decoder and publishes cumulative text with the standard stream feed and flush calls. The provider handles partial replacement and final text.

Use the same model and runtime environment for `crispasr --server`. Send a pack language using the `language` form field in transcription requests, or pass a default language when the server starts. Recorded transcription goes through the same adapter as the CLI. Recorded streaming responses use the upstream live session. Normal SSE chunks append `delta`. A chunk with `"replace":true` supplies the complete revised `text`, including an empty string when the hypothesis is cleared. `[DONE]` ends the stream.

## Qualification

The focused CPU probe builds the upstream library from the pinned source and compares the CrispASR wrapper against direct calls to the TinyASR file API. It checks word timing bounds, live partials and final text, reset behavior and rejection of an unsupported language. The test uses three packs and the existing CrispASR English, Arabic and Korean WAV fixtures. It covers the shared runtime code separately from full CLI, Session or HTTP integration.

The first offline attempt stopped before inference because the staged Rust sysroot lacked its bundled linker. The runner now calls the system C linker. The second probe required identical live partial counts after reset. TinyASR adjusts its partial cadence using measured decode time, so the final probe requires stable final text, one finish and valid partials on each run.

Kaggle CPU version 15 completed the adapter probe. All three packs matched the direct upstream API for recorded transcript and word timings.

| Pack | Encoder | Timed words | Nonempty live partials, first and repeated |
|---|---|---:|---|
| en-ru-uk | Zipformer | 22 | 20, 23 |
| ar | Zipformer | 14 | 13, 14 |
| ko | Zapformer | 15 | 8, 8 |

Each pack produced the same live final text after reset and rejected an unavailable language. The script SHA-256 was `e442c969fce1b8dbe5a0fbb5cf64d70547a9b8c13cb46601d47a8fc57aa22095`. The two recognition modes can produce different text. These are three clips on one CPU host. [Adapter receipt](tinyasr-cpu-20261231.json)

## Full CLI, Session and HTTP build

Version 16 reproduced the three adapter controls and stopped at configuration. The archive included both pinned submodules, but the normal tar reader stopped before the final C2PA archive. Version 17 unpacked all sections and reached the full C++ build. C++20 returned `std::u8string` from filesystem paths and rejected its use at the C API boundary. Convert paths to explicit UTF-8 bytes before passing them to TinyASR. The repaired translation unit passes C++17 and C++20 syntax checks with deprecated calls treated as errors.

The full integration worker reuses the recorded adapter evidence, builds the stock CrispASR binary and library, and runs an English pack through CLI transcription, Session transcription and streaming, and HTTP transcription with language validation. That is a separate check from the three-pack adapter probe.


Version 18 completed a Linux CPU build of the stock CLI and shared library. With `en-ru-uk.tzf` and language `en`, the CLI and Python Session returned the direct upstream transcript. Session returned word timings and 19 live partials before the final transcript. The OpenAI-compatible HTTP endpoint returned the same recorded text and responded with HTTP 400 for an unsupported language. This run used the three-pack adapter results from version 15. The paragraph companion and execution on macOS, Windows and mobile remain to be qualified.

The submitted script SHA-256 was `84fbb5d88aeaa53063056f094a83483e0385f6c18e0a6b43ecf78092b39db98d`. The [full build receipt](tinyasr-surfaces-20261231.json) pins the source archive and each overlay. All four overlay hashes matched the files at draft PR #824 head `6ce0e20c95`. The Linux build used CPU-only Release configuration with optimization disabled for bounded functional validation. [Integration PR](https://github.com/CrispStrobe/CrispASR/pull/824)


Version 19 ran the Linux CPU build from `518b0f0567dd7623c13e8b6096194584cba576dc`
using the pinned submodules without source overlays. The five SSE unit cases
and native capability-roster comparison passed. The English HTTP stream
emitted 18 chunks and a single `[DONE]`. Its reconstructed text matched the
Session stream, which emitted 17 partials. The recorded CLI, Session and
HTTP checks and the HTTP 400 language rejection also passed. The three-pack
adapter evidence is reused from version 15. [Version 19 receipt](tinyasr-http-20270101.json)

## Matched-beam English and Hindi subtitle check

Kaggle CPU version 14 built the pinned Rust provider and the CLI/shared
library at `988f11ce67e33c673b18d8544b554aa839306d16`. The CLI, Session
and HTTP checks used beam width four and two threads. The [terminal receipt](tinyasr-subtitles-20270101.json)
retains the input, source and output digests and the Hindi fixture attribution.

The 10.26-second Hindi FLEURS clip passed the `hi-mr-ur` provider comparison,
including 26 ordered timed words in CLI and Session, both subtitle exports,
and the recorded and live HTTP checks. SRT and WebVTT each contained one cue
from 0 to 9,440 ms. Session emitted 17 live partials and HTTP sent 18 chunks.
This measures agreement with TinyASR on one Hindi clip. Marathi, Urdu and
corpus accuracy remain outside this check.

The English direct file decoder produced 22 timed words. The CLI and Session
word comparison, subtitle comparison and recorded HTTP checks passed before
the live comparison failed. The two independent live recognitions disagreed
on one word at the start of the final sentence. The worker stopped before the
English invalid-language check and retained no English subtitle files. The
full job result remains ERROR and Subtitle Edit is untested.

A separate [direct C API clock probe](tinyasr-clock-20270101.json) used the
same Rust binary bytes, English PCM, feed sizes, beam and thread count as
version 14. Two controlled clocks and the native clock all retained the
English word that Session omitted. Commit timing differed by clock. The
probe did not isolate the cause of the Session mismatch.

The validator now keeps the two final texts and SSE events when the live
comparison fails. The Kaggle worker copies the completed CLI files and live
mismatch record even when the surface subprocess fails. A model-free check
covers the saved mismatch payload, including a replacement event.

### Provider trace for the English live comparison

The Linux interposer in `tools/validation/tinyasr/live_trace.cpp` uses the
unmodified CrispASR binary and pinned Rust provider. It records the actual
provider inputs, exact returned event strings and call timing for each live
session. It leaves the provider clock argument intact and writes the buffered
trace when the session is freed. The capture adds work between provider
calls, so a traced comparison cannot establish that the earlier failure is
gone.

Build the interposer with the pinned provider's headers and shared library
on the hosted validation worker. Here `upstream` is the pinned TinyASR
source tree, `src` is the CrispASR source tree, and `work` is an absolute
directory containing `libtinyasr.so`.

```sh
c++ -std=c++17 -O1 -fPIC -shared -pthread \
  -I"$upstream/include" -I"$src/examples" \
  "$src/tools/validation/tinyasr/live_trace.cpp" -L"$work" \
  -Wl,--no-as-needed -ltinyasr '-Wl,-rpath,$ORIGIN' -ldl \
  -o "$work/libtinyasr_trace.so"
mkdir "$work/trace"
export CRISPASR_TINYASR_LIBRARY="$work/libtinyasr_trace.so"
export CRISPASR_TINYASR_TRACE_DIR="$work/trace"
```

Run the existing `surfaces.py` validator with the same English WAV, beam and
thread count. Use a fresh trace directory per invocation. The validator
reserves `surfaces.json` as incomplete before live capture and refuses to reuse
existing provider or surface files. Keep the validator status, both JSON and
PCM pairs and the completed `surfaces.json`, especially on the first failure.
The live comparison still fails on differing final text. Run
`python tools/validation/tinyasr/compare_live_trace.py "$work/trace"` offline
to locate the first differing call or event, check the exact PCM bytes and
compare each reconstructed provider final with its surface final.

A difference in commit timing can disappear by the final call. Check
`first_surface_final_difference` for the first differing Unicode character
between Session and HTTP. `first_surface_provider_difference` checks each
surface against its own provider. When the two provider finals differ,
`first_provider_final_difference` identifies the character offset and the
surviving commit or replace call, event and word on each side. All indices
start at zero. Equal texts yield `null`, as does a word past the shorter
text's end.

The [hosted CPU trace](tinyasr-live-trace-20270102.json) built stock CrispASR
at `05c199925a`. The two streams passed identical 176,000-sample PCM buffers
to the byte-matched version 14 provider, with 110 pushes of 1,600 samples
then one finish call. Both used English, beam 4, two threads and the native
provider clock. The first different event array came on push 15. HTTP had
committed the second sentence by push 105. Session committed it on push 110.
Both provider finals and both surface finals retained “Ask.” The CLI matched
all 22 reference word timings and both subtitle formats, and HTTP rejected
the unsupported language with status 400.

This run establishes a difference in intermediate provider events under
matched inputs. The earlier missing-word result did not recur, its cause
remains open, and the release gate still holds. The receipt pins the raw
traces, logs and retained Linux replay archive so the next targeted check
can reuse the build.

### Inside the English live decoder

A second [hosted CPU trace](tinyasr-live-decode-20270102.json) reused the
verified CLI, CrispASR library, PCM fixture and C++ interposer. A scratch
overlay on the pinned Rust provider captured speech probabilities,
end-of-utterance scores, the exact compressed audio for each decode,
encoder outputs, TDT hypotheses and ranked token/duration candidates.
Both surfaces passed all recorded checks and retained the final “Ask.”

The two streams agreed bit for bit on all 343 VAD rows, six end-of-utterance
scores and two freeze boundaries. The fifth full decode ended at 1.84 s
in Session and 1.80 s in HTTP. Session made 23 full decodes and HTTP made
22. Across 11 common compressed-audio inputs, the encoder output and all
output tokens, frame positions, probabilities and retained words agreed
bit for bit. All 538 common TDT hypothesis rows around the last sentence
agreed, including 568,128 token logits and 2,690 duration logits.

The final common decode emitted these scores on the winning prefixes.
Original frames map back to the input timeline in 40 ms units.

| Piece | ID | Compressed frame | Original frame | Winning token logit | Runner-up logit |
|---|---:|---:|---:|---:|---:|
| `▁As` | 784 | 151 | 217 | 23.728870 | 17.018759 |
| `k` | 1013 | 155 | 221 | 18.698322 | 16.479685 |
| `▁what` | 174 | 163 | 229 | 24.145782 | 13.219122 |

The trace localizes the observed intermediate divergence to the timing
of decoder invocations with the native clock. The final omission from
version 14 remains unresolved. Instrumentation affects timing, and the
earlier failing path has no internal trace to compare.
