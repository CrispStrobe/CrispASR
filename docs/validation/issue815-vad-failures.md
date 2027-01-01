# Issue #815: VAD failure propagation

Date: 2026-12-29. Baseline: `66a7e093a9cf5d85d9809ed03d0e290773bd32fc`.

The complete [issue #815](https://github.com/CrispStrobe/CrispASR/issues/815)
description was read; it had no comments at the time of this investigation.
Euphon VAD-R was already implemented. The confirmed defects were in error
propagation and caller policy, so this repair adds no model, weights or dependency.
The report did not supply a command or recording. The reproductions below
inject detector outcomes into the actual production functions.

## January 1 merge qualification

Reconciled the published PR head `c1abbd9b924fdb23274ee624debc367808c439c4`
with main `2fb0e7cb86327a9e10ed964f7f27a7a3dda7471a`. The dispatcher retains
main's MarbleNet frame-probability path and its 320-sample segmentation hop.
A zero-frame result stays valid silence. Failed inference or failed conversion
from frame probabilities to segments returns a detector error. CLI streaming
keeps main's startup probe and permissive fallback. If VAD is required, the
startup error exits with code 30 and emits an error event in JSON stream mode.

On the reconciled source, 49 fault-injection methods passed under UBSan. The
new controls cover zero-frame MarbleNet results, MarbleNet segmentation failure,
and the strict and permissive startup paths. The 15 Session metadata and four
Session UTF-8 methods passed. `src/crispasr_vad.cpp` and
`examples/cli/crispasr_vad_cli.cpp` passed standalone C++ syntax checks against
ggml headers at `fa1daac09eb206e3d92a34c4c5711f28cd33951c`. These are Linux CPU
checks with injected outcomes. Full CLI and server links, real weights, sockets,
microphones and hosted CI remain outside this qualification.

## Corrected behavior

| Surface | Failure behavior | Successful controls preserved |
| --- | --- | --- |
| Shared VAD dispatcher | Load, inference and segment-construction failures return no slices and set the failure output. They cannot enter the long-audio result-quality heuristic. | Speech boundaries, successful empty detection and the existing heuristic after successful detection. |
| `crispasr_vad_slices` C ABI | Returns `-3` with no output spans when loading or execution fails. | `0` for an empty successful result; positive span counts for speech. |
| Session VAD, both entry points | An explicit detector failure returns `NULL` without an ASR call. A successful empty result returns an allocated empty result without ASR. | A missing model argument retains direct transcription; language and options pass through; multiple slices still stitch and remap. |
| CLI/HTTP slicing | Uses the detector status rather than file readability to select fallback. Required stages fail through the existing exit-30 / HTTP-400 checks. | The documented permissive fallback remains available, including for readable corrupt files. |
| CLI streaming | Required resolution, incremental and full-scan failures stop before ASR consumes the failed batch and before EOF finalization. JSON events report the VAD error. | Successful speech and unsupported-incremental-to-full-scan operation. |
| Realtime WebSocket | Required ordinary or semantic VAD errors clear pending audio and the open turn, release native state, report failure and close that connection. Later appends/commits cannot resume it. | Permissive client-commit fallback, valid silence, speech and ordinary successful incremental buffering. |

The dispatcher now checks FireRed, MarbleNet, Whisper VAD EncDec, WebRTC and
Silero statuses as well as Euphon and its Silero ensemble. Temporary backend
segment allocations are freed on failure, and partial output from a failed
call is discarded.

The incremental helper has an overload that distinguishes an unsupported
incremental detector from an actual load/execution failure. The original C++
signature remains as a forwarding wrapper. Strict callers reject actual
failures before attempting a full-window retry.

Strict realtime commits and mode changes also check batches too short to have
reached the regular 100 ms evaluation interval. This includes an 80-sample
append while the ASR turn is still empty. A forced silence check produces only
one completed event. A successful incremental or semantic call may normally
buffer an incomplete model frame; this change does not require every accepted
sample to have been scored immediately.

Early realtime VAD resolution retains its resolved path, while the other
realtime parameters are refreshed after ASR/backend/aligner/punctuation setup.
This preserves the previous startup configuration behavior.

The one-slice Session path also lacked the original-audio timestamp offset.
It now shifts segment, word and token times with the existing shared helper,
preserving untimed `-1` values. Threshold defaults remain unchanged.

## Before and after

| Check | Baseline | Fixed source |
| --- | --- | --- |
| Dispatcher, CLI shim, low-level ABI and incremental VAD: 14 methods / 199 native probes | 89 failing subcases | All pass under UBSan |
| Session VAD: 11 native methods | 5 behavioral failures; 6 controls pass | 11/11 pass under UBSan |
| Strict streaming/realtime: 22 native methods | 14 behavioral failures; 7 controls pass; 1 skipped | 22/22 pass under UBSan |
| Session metadata and Python error/empty-result handling | Adjacent suite, with two new binding cases | 15/15 pass |
| Session UTF-8 | Adjacent suite | 4/4 pass |

The skipped baseline streaming case extracts a newly introduced startup helper
that did not exist in the baseline. Its absence is not counted as behavioral
failure evidence.

A concrete baseline failure: injected Silero inference failure produces C ABI
success with zero spans on a 2-second buffer and **four manufactured spans** on
a 120-second nonzero buffer. The repaired implementation returns `-3` and no
spans in both cases. Long-buffer controls prove that errors cannot be turned
into chunks even when the caller omits the optional failure pointer.

After final formatting, a consolidated run passed all **47 new methods** in
24.334 seconds, followed by the **19 adjacent methods**. The production
functions are compiled and executed; model loading/inference, ASR output and
the socket sink are the injected boundaries. The tests do not copy the VAD
decision logic into their fixtures.

The full changed translation units also passed `c++ -fsyntax-only` with the
project's existing include paths and definitions:

- `src/crispasr_vad.cpp`
- `src/crispasr_c_api.cpp`
- `examples/cli/crispasr_vad_cli.cpp`
- `examples/cli/crispasr_run.cpp`
- `examples/cli/crispasr_server.cpp`
- `examples/server/realtime_server.cpp`

Changed native ranges and fixtures were formatted with clang-format 18.1.8;
`git diff --check` passes. The three new tests are registered in the existing
CTest suite for Unix GNU/Clang hosts, with the configured compiler and UBSan.
No additional workflow was introduced.

## Reproduce

With the project's ggml headers available:

```bash
python3 -m unittest discover -s tests -p 'test_issue815*.py' -v
python3 tests/test_session_metadata.py -v
python3 tests/test_session_utf8.py -v
```

An isolated source checkout can point `CRISPASR_GGML_INCLUDE` at its existing
ggml include directory for the streaming fixture. No weights or downloads are
required by these tests.

To reproduce the baseline failures while retaining the new test harness:

```bash
CRISPASR_TEST_SOURCE_REF=66a7e093a9cf5d85d9809ed03d0e290773bd32fc \
  python3 tests/test_issue815_vad_failures.py -v
CRISPASR_TEST_SOURCE_REF=66a7e093a9cf5d85d9809ed03d0e290773bd32fc \
  python3 tests/test_issue815_session_vad.py -v
CRISPASR_TEST_REF=66a7e093a9cf5d85d9809ed03d0e290773bd32fc \
  python3 tests/test_issue815_stream_vad_failures.py -v
```

Those baseline runs are expected to exit nonzero.

## Qualification scope

This is Linux CPU evidence for failure propagation, caller policy and output
integrity. It is not a full application link/build, acoustic accuracy benchmark,
pretrained-model inference run, real socket/microphone test, GPU qualification,
or Windows/macOS runtime result. The public C ABI error codes are unchanged;
the corrected Session failure and silence behavior is intentionally observable
by the bindings. CLI/HTTP fallback defaults and model thresholds are preserved.
