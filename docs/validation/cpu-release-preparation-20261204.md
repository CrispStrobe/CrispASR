# CPU acceptance and release preparation — December4

Prepared source: `c0f125b7b7fa05d2af2cc65b81c02a1d5da7ac38`, 117 commits
after v0.8.55. VERSION stays0.8.55; v0.8.56 remains a draft. No bump, tag,
release, model, wheel or registry publication. New model ports deferred.

## Actual terminal results and corrected acceptance

| Purpose | Existing run/source | Actual result |
|---|---|---|
| First CPU #615/#617 attempt | [47284854658](https://github.com/CrispStrobe/CrispASR/actions/runs/47284854658), c0f125b7b | Build PASS; actual #617 CTest1/1 PASS; wrapper then FAIL on new CTest summary format. HTTP/model UNRUN |
| Linux CPU package, empty tag | [47284943826](https://github.com/CrispStrobe/CrispASR/actions/runs/47284943826), c0f125b7b | SUCCESS; artifact15816454815; release attach/create/notes skipped |
| Corrected CPU acceptance | [47345251383](https://github.com/CrispStrobe/CrispASR/actions/runs/47345251383), f0b18d9f1 | Submitted once, QUEUED; HTTP acceptance UNRUN |

The [method/failure/repair](server-cancellation-cpu-20261204.md) retains the
actual first failure. CTest now prints `100% tests passed out of 1`; the repair
accepts both that and the older zero-failure wording without admitting zero,
missing, failed or truncated summaries. Checked CTest exit code is unchanged.
Final pure controls11/11 PASS, privacy5/5 PASS, syntax/diff PASS. Relevant native
source hashes match the first build. No production/backend/model-pin change,
new model port, tolerance change or package rebuild.

The HTTP method still requires actual Parakeet entry, cancellation at the
expected boundary, skipped diarization, idle state and successful follow-up
Sortformer requests on one server worker. It does not claim instantaneous
internal decode abort, returned RSS, throughput, WER or the reporter's private
two-hour/two-worker reproduction. Local native builds/models remain UNRUN.

## Actual Linux candidate inspection

Artifact15816454815 is45027784 bytes (GitHub zip SHA256 metadata
`652b77f8e4459972f108b798505fc313c62d57cec99af79fb29f5d9083e17edc`).
The downloaded contained archive is45449576 bytes, SHA256
`c5c31ab3ef05fba9414821d03c8b65e5202959e4af0e3f6e8a078a1c858733cf`;
unpacked regular bytes127420254. Exact per-member hashes are in the machine
receipt. No claim is made of independently hashing the outer GitHub zip.

Actual archived-file checks passed:

- Dependency closure:7 ELF files, `$ORIGIN` RUNPATHs, no unbundled non-system
  dependencies; highest GLIBC2.35, GLIBCXX3.4.30. OpenBLAS/libgomp and their
  required runtime closure are bundled.
- LICENSE and THIRD_PARTY_NOTICES match the exact c0f source byte-for-byte.
- CLI `--version` and `--help` return0 with isolated loader environment. It
  reports version0.8.55/gitc0f125b7; help advertises `--no-speaker-labels`.
- Quantizer no-argument startup reaches the current GGUF usage path with its
  documented exit1; no model is loaded or quantized. The first audit assertion
  expected the obsolete `examples/quantize` usage text; its output is retained
  alongside the corrected actual-target check. No loader failure demonstrated.

These bounded loader/metadata checks ran under fresh cgroup admission and a
512MiB process limit with at least1GiB projected reserve. No local model,
conversion, quantization or native build. No ASR inference of this archive or
full platform/release qualification is inferred from startup.

## Release content and scope

The draft release notes retain the other owner's Fourier/Whisper additions
from `e7b3c43dee958a32830c0f6805633b17ee91bdb8`. The Whisper padding repair
is merged as `e361fa2b7b1087ad2ee6ca2f995a156c4c5bfa71`: CPU producer
[47101165606](https://github.com/CrispStrobe/CrispASR/actions/runs/47101165606),
consumer[47102800791](https://github.com/CrispStrobe/CrispASR/actions/runs/47102800791)
and operator[47118018328](https://github.com/CrispStrobe/CrispASR/actions/runs/47118018328)
provide the retained scope; both original-reference clips' logits/CLI/Session
passed and operator tests2/2 passed. Exact PR head CI47151858375 and
lint47151880698 passed before merge. These are retained runs, not new checks
of this documentation tip or an uncreated release target.

Kaggle provider version2 remains pending at its prior queued snapshot; no
second GPU submission/cancellation in this phase. CUDA/Metal Whisper, #610
GPU memory behavior and #613 corrected-model CUDA/session behavior remain
explicitly unproven. Do not extend CPU acceptance into those scopes.

## Package inspection and publication gates

The dispatched dry run uses main, not a tag. All native attach steps require
a nonempty tag/tag push, and downstream wheel setup requires a tag-shaped
trigger ref; main does not satisfy it. Rust/Dart publication remains tag-only
or a separate explicit dispatch. None was requested.

The Linux archive inspection above is complete for sourcec0f. Other
platform/wheel/binding candidate assets are UNRUN; no complete release
inventory or final-tag-target acceptance is claimed. Preserve the actual
package check and this artifact; no rebuild was dispatched.

Before a future publication, freeze the selected candidate, run normal
exact-target CI and required acceptance, choose the final version and use
`scripts/bump-version.sh` to synchronize version files and create its annotated
tag. Verify checks on that actual bump/tag target, all intended platform
assets/notices and downstream native/wheel/wrapper readbacks. Publication is
a separate action after these gates, not performed by this preparation.

Current concrete blocker: corrected CPU HTTP run47345251383 awaits execution;
its five model-backed cases remain unproven. Kaggle version2 has no CUDA proof
at its last QUEUED readback. No duplicate package/GPU dispatch, unchanged
controls, new model port or publication. Continue the existing corrected run
and retain all first-attempt failure evidence.
