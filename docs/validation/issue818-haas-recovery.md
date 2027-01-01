# Haas boundary recovery: issue #818

Feature branch based on `086d283aed6eae2243272a99430c99ecd3207498` (30 December 2026).
This candidate addresses a subset of the reported omissions.

## Implementation

- Haas retains its quiet-point first pass and default-off gap-fill policy from #605.
- Opting in uses one shared repair implementation for the CLI backend, HTTP backend and default unified C Session. The CLI/server post-pass is suppressed for this route, avoiding recursive/double repair.
- Coverage comes from timed lexical tokens, including zero-duration pieces. Unicode punctuation and symbols do not extend coverage; byte-fallback characters are assembled before classification. Incomplete timings conservatively fall back to words/segments.
- Largest uncovered intervals are considered first. One orchestrator call has a total budget of six source windows, each at most 12 seconds plus 200 ms of real context on either side. Each gets two decodes with 240 ms total silence distributed 55/185 and 65/175 ms. There is no recursive recovery or repeated full-file pass. Explicit external VAD slicing creates separate orchestrator calls and therefore separate budgets.
- Additions need contiguous, one-to-one agreement within 240 ms, at least four letters (bare numeric agreement is insufficient), and mean lexical token confidence at least 0.85 in both attempts. Missing/nonfinite scores fail closed for Haas. The existing normalized 500 ms seam guard remains.
- Already recognized lexical token text/times survive. Repacked word bounds and punctuation times follow lexical bounds so delayed punctuation cannot overlap newly inserted text. Word/token ownership uses native token ranges, including tied timestamps.
- Haas's conservative minimum gap is 2 seconds; `CRISPASR_GAP_FILL_MIN_CS` still overrides it with the existing 300 ms floor. `CRISPASR_GAP_FILL_MIN_CONF` and explicit off spellings remain supported.
- The legacy `CRISPASR_SESSION_UNIFIED_DISPATCH=0` path and `CRISPASR_HAAS_LONGFORM=0` diagnostic route are not the shared Haas route. No new default VAD or quantizer/kernel change is introduced.

## Scope and licenses

New code uses the repository MIT license. No new dependency or hosted CI workflow was added. One small model-free CTest target and additions to existing #605/#356 tests cover the policy.

Models: [cstr/Haas-ja-v1.5-GGUF](https://huggingface.co/cstr/Haas-ja-v1.5-GGUF), Apache-2.0, repository revision `1b39a6ee9d942bb83f61fb3ef2b1a60cc0068005`. Exact file hashes are in [model-sha256.json](issue818/model-sha256.json).

The reporter's archives from [#818](https://github.com/CrispStrobe/CrispASR/issues/818) and [#605](https://github.com/CrispStrobe/CrispASR/issues/605) were used privately for evaluation; no audio or reporter scripts are redistributed. Independent controls use the first three Japanese development recordings from [Google FLEURS](https://huggingface.co/datasets/google/fleurs), CC-BY-4.0: `11946010384058816161.wav`, `8942640175181466228.wav`, and `10411584430488337925.wav` (three recordings, two sentences). They were selected before checking results. Silence and seeded noise are separate negative controls.

## Actual checks

Receipts: [original-header failure](issue818/gap-baseline-tests.txt), [patched gap tests](issue818/gap-tests.txt), [sanitizer checks](issue818/haas-policy-tests.txt), and [metadata/binding checks](issue818/window-metadata-tests.txt).

- The new delayed-punctuation regression fails against the original CLI header (6/7 cases pass; the new recovery assertion fails).
- Patched shared CLI/server header: **22 test cases, 141 assertions pass**, including #605 confidence/seam behavior and #356 overlap ordering. These header tests use Catch2 and the literal production default-parameter functions extracted from the source; they are not full CLI/HTTP executions.
- Native recovery policy: **48 checks pass under ASan/UBSan**. LeakSanitizer cannot operate under this environment's tracing; only leak detection was disabled for the successful sanitizer run.
- Existing native Session metadata/Python boundary suite: **11 tests pass**. This checks metadata plumbing, not end-to-end model inference through Session.
- The final Parakeet library and model-free CMake target built successfully on Linux CPU; CTest `haas-recovery` passed (1/1, 0.05 seconds test time). See [target build](issue818/target-build.txt) and [CTest receipt](issue818/ctest-haas-recovery.txt); paths in these receipts are normalized to `$REPO`. The changed CLI backend adapter passed a strict syntax check.
- Earlier builds hit disk and memory limits. The successful Linux build retained optimized Parakeet and ggml libraries, used temporary memory storage for CLI intermediates and compiled remaining components at `-O0`. Three empty archives left by disk exhaustion were rebuilt and the shared library relinked. Both binaries passed `ldd -r`. These settings were local to this validation run. No repository build options changed.

### Model-free check after reconciliation

The generic gap-fill path could replace a valid recovered word span of
35–55 centiseconds with −1 when its exact-owned token had no timestamps.
The regression failed on the reconciled parent. The fix excludes untimed
pieces from the generic timing payload and uses the reported word interval
when no timed pieces remain. The standalone UBSan gap-fill tests passed all
18 cases and 109 assertions with Catch2 3.7.1. The standalone Haas recovery
policy passed 48 checks under UBSan. Both used model-free inputs. The earlier
60 endpoint requests remain tied to their source commit below.

### F16 versus Q8_0, same CPU implementation

The 15-case focused comparison has 12 exact-text matches. Both precisions recover A and cut_940 with the candidate policy, preserve B and cut_960, and leave C at its existing tail. The three differing diagnostic inputs are:

| Fixed 240 ms padding | Q8_0 | F16 |
|---|---|---|
| 50/190 ms | One instruction repetition plus tail | Both repetitions plus tail |
| 60/180 ms | Empty | Both repetitions plus tail |
| 120/120 ms | Tail only | Empty |

These demonstrate precision sensitivity on a matched CPU backend. They do not establish which numerical operation causes it, nor qualify Windows/CUDA. F16 still fails on A/cut_940 without recovery. Details are in [precision-comparison.json](issue818/precision-comparison.json). These measurements preceded the final global budget and punctuation retiming; those changes do not alter the decoder or these single-window acceptance decisions.

### Final native Q8_0 checks

The final policy completed **24 actual model requests (12 off/on pairs)**. Every pair retains the baseline lexical token multiset and has no invalid token interval. The results are in [native-final-results.json](issue818/native-final-results.json); hashes of the private raw logs/results are in [native-run-sha256.json](issue818/native-run-sha256.json).

| Input | Observed outcome |
|---|---|
| A and B cut at 940 ms | Empty baseline → instruction with both repetitions and tail |
| B and B cut at 960 ms | Existing transcript unchanged |
| C | Tail unchanged; earlier omission remains unresolved |
| Original #605 180.72-second fixture | Exact transcript unchanged (374 characters); no added words |
| Three preselected FLEURS recordings | All exact transcripts unchanged |
| 10-second silence and seeded noise | Both empty, off and on |

#605 took 88.01 seconds off and 127.00 seconds on in this run. Raw zero-valued silence skips retry decoding; noise is attempted and rejected. These controls demonstrate no extra text on these inputs, not a population-wide false-positive bound.

### Endpoint qualification on Linux CPU

At commit `c3bd35b3cc4ff671329d840f6f809acbfcd7fd2e`, all **60 actual requests** completed. Each surface processed A, B, C and both cuts with recovery off and on, using both hash-verified models. [Per-case measurements](issue818/endpoint-results.json) include normalized text hashes and individual request times.

| Surface | Execution | Requests passed |
|---|---|---:|
| CLI | Loaded the model per WAV and emitted full JSON and SRT | 20/20 |
| HTTP | Sent multipart WAV uploads to the loopback server at `/inference` | 20/20 |
| C Session | Used the shared library with unified dispatch and PCM16 converted to float | 20/20 |

All 20 three-way comparisons agree after whitespace removal. In the four B comparisons HTTP adds a space between cues. The remaining 16 agree byte-for-byte. The two precisions agree on all ten normalized endpoint cases. CLI and HTTP lexical tokens and start/end times match across all 20 cases after conversion to milliseconds. The Session runner compares text only.

On every surface, A and cut_940 go from empty to the complete cut_960 text. B and cut_960 remain unchanged. C retains only its tail. These checks cover the five short WAVs. Longform, #605 and independent controls were evaluated through the native orchestrator. Windows and CUDA remain untested. Timing values from this mixed-optimization build are unsuitable for release benchmarking.

### Longform measurements

The final Q8_0 native longform run improves time-constrained agreement with the supplied Cohere track from **1,446 to 1,481 of 2,196 normalized characters (+35, zero lost matches)**. A multiset comparison retains every original lexical token with its exact text/start/end, including repetitions. The previously disputed numeric sequence near 35 seconds is not added. The six-window budget is exhausted: partial omissions remain, including the second reported interval.

| Reported interval (seconds) | Baseline matched characters | Recovery matched characters |
|---|---:|---:|
| 234.69–258.36 | 0 | 8 |
| 261.88–268.92 | 0 | 0 |
| 362.47–377.77 | 0 | 25 |

Observed native request times on this shared Linux CPU host were 133.19 seconds off and 149.78 seconds on for the 476.51-second fixture, excluding model load. These are individual observations, not a controlled performance benchmark. Full additions and timings are in [final-long-score.json](issue818/final-long-score.json).

Keep the issue open while C, human review of additions, and untested platforms remain unresolved. Agreement with the supplied Cohere track is a recall proxy, not a human-verified accuracy/precision score. Two agreeing decodes and high confidence cannot guarantee that no false transcription is introduced. No broad precision claim is made from the small control set.

## Reproduction

Build the repository normally with CPU support. Run `test-haas-recovery`, the existing gap-fill tests, and `python tests/test_parakeet_window_metadata.py`.

For actual CLI, HTTP and C Session checks using locally available weights and the same WAVs:

```sh
python tools/check_haas_recovery_surfaces.py \
  --cli BUILD/bin/crispasr --library BUILD/src/libcrispasr.so \
  --model MODELS/haas-ja-v1.5-q8_0.gguf \
  --audio FIXTURES/A.wav FIXTURES/B.wav FIXTURES/C.wav FIXTURES/cut940.wav FIXTURES/cut960.wav \
  --out RESULTS/surfaces-q8
```

The helper binds HTTP only to loopback, performs no download, records raw CLI/HTTP results and timings, and closes the server. Repeat with F16 for a matched surface comparison. CLI timings include startup/model load; Session/HTTP request timings do not. Retain the supplied 940/960 ms cuts and 50/60/120 ms padding cases as diagnostic controls rather than treating B or Cohere text as human gold.

For the isolated native probe (Linux CPU), build `parakeet` and compile the optional tool with repository headers/libraries. The final measurements linked the current orchestrator at `-O2` ahead of the Release Parakeet/ggml archives; the model kernels were unchanged. The subsequent endpoint runs used the rebuilt Release Parakeet archive. This reproduces the measured link arrangement:

```sh
c++ -std=c++17 -O2 -Isrc -c src/parakeet_orchestrate.cpp -o build/haas-orchestrate-probe.o
c++ -std=c++17 -O2 -Isrc -Iexamples tools/haas_recovery_probe.cpp \
  build/haas-orchestrate-probe.o build/src/libparakeet.a build/src/libcrispasr-core.a \
  -Lbuild/ggml/src -lggml -lggml-cpu -lggml-base -fopenmp -pthread \
  -Wl,-rpath,"$PWD/build/ggml/src" -o build/haas-recovery-probe
CRISPASR_GAP_FILL_MIN_CS=200 CRISPASR_GAP_FILL_MIN_CONF=0.85 \
  build/haas-recovery-probe MODELS/haas-ja-v1.5-q8_0.gguf jobs.json > native.jsonl
```

Run from the directory containing the raw PCM paths listed in [native-jobs.json](issue818/native-jobs.json), or make those paths absolute. Each PCM is little-endian float32, mono, 16 kHz. PCM16 WAV conversion divides each sample by 32768; cut_940/cut_960 slice the B sample array at 15,040/15,360 samples. Padding diagnostics add 3,840 zero samples in total around A, with the indicated leading milliseconds. The optional tool has file checks added after measurement; its inference call and output fields are the same as the measured harness. Raw fixture hashes are in [pcm-sha256.json](issue818/pcm-sha256.json).

The 10-second synthetic controls can be reproduced without another package:

```python
import random, struct
from pathlib import Path
Path("silence.f32").write_bytes(bytes(16000 * 10 * 4))
Path("noise.f32").write_bytes(b"".join(
    struct.pack("<f", random.Random(i).uniform(-0.01, 0.01))
    for i in range(16000 * 10)))
```
