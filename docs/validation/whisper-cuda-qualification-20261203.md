# NOW — merged Whisper CUDA qualification

User requested testing under the sibling Kaggle usage guide after PR625 merged.
The prepared [single-file worker](../../tools/kaggle/whisper-padding-cuda/qualify.py)
tests the actual merged runtime `e361fa2b7b1087ad2ee6ca2f995a156c4c5bfa71`.
It is a new native-model hardware qualification, separate from the existing
queued audit of earlier CPU-produced arrays. That older kernel is preserved.

## Fixed scope

Reuse the exact F16 model and two original-reference fixtures from successful
producer47101165606, artifact15716706516. Full archive, model, input and runtime
hashes are checked on the worker; no full model is downloaded or run locally.
No conversion, quantization, additional model, benchmark matrix, registry or
publication is part of this test. Original cosine>=0.999 and relativeL2<=0.02
plus nonempty normalized exact CLI/Session transcripts remain required.

Each process must request CUDA and FA, show critical CUDA compute assignments
inside actual successful inference, and pass outputs. Initialization/VRAM alone
cannot pass. Runtime source is unmodified; SHA-guarded probe/Session copies add
device requests and phase markers. A diagnostic logging build exposes scheduler
assignments; it is not performance evidence. See [full worker method](../../tools/kaggle/whisper-padding-cuda/README.md).

Actual GPU, driver, supported nvcc architecture, memory and disk are recorded.
P100 is not rejected for Torch's ISA limit: this worker uses native ggml F16,
not Torch inference. Unsupported compiler/hardware or missing CUDA work fails
closed; no CPU/noFA substitution or device-fishing retry is permitted.

## Actual checks versus unrun work

- Final frozen-source pure synthetic witness/source-transform/local-guard suite:
  **12/12 PASS**, zero failures/errors; no model/network/GPU execution.
- Source review found no demonstrated measurement/transport blocker. The
  nominal one-hour stage budget is not a strict quota charge cap; helper/read
  timeouts can add latency, and actual elapsed time will be recorded.
- Python syntax checks pass. No local native/model/GPU execution occurred.
- CUDA configure/build, both GPU logit comparisons, CLI and Session: **UNRUN**.
- CTest registration, normal CI for this validation-tool commit: **UNRUN**.

## Admission / next action

Only the configured account and existing token dataset are used. Its quota is
read numerically; inconsistent serialized/typed responses are preserved privately
without inventing a queue cause. API list GPU booleans were not reliable enough
for capacity classification. A bounded session snapshot had transport failures,
so unknown sessions were not treated as free GPU slots. Reusing one bounded
official client resolved the transport problem: the final20-session snapshot
had zero running/unknown sessions and numeric quota admitted the planned test.
These observations are point-in-time admission, not a queue-cause claim. No new
kernel was submitted at this source checkpoint.

Finish final offline/privacy checks, commit/push the reviewed worker, then submit
exactly once with kpush only after quota and the two-session cap admit it. Verify
the uploaded source hash. Save terminal logs/output before any later revision;
no background watcher or unchanged re-push. Hardware proof requires the actual
native run, never these source/synthetic checks.

Frozen source bindings:

- `worker_sha256`: `242a8f2ea2ebc8c343e125919212bc622e046ae3dac4ae4dfe40e9cba2256ca8`.
- `test_sha256`: `4e74afed50709cbc445c9ad7cb12c805a00ab81762794fbb70cd5c6b021f994a`.
- `metadata_sha256`: `444654fa7a61ecfb27f92a5986e86f7b5a2f1bb1380f134e8004d69ca5d6b411`.

## Submitted v1 — source verified, runtime pending

The reviewed worker was committed/pushed as
`79ae2f02ce3fb9d68988473a7fc9c478c18ab623`, then submitted exactly once through
kpush as private `crispasr-whisper-padding-cuda-v1`, version1. A source pull
returned exactly one matching Python file, SHA256
`242a8f2ea2ebc8c343e125919212bc622e046ae3dac4ae4dfe40e9cba2256ca8`.
Initial official status: **QUEUED**, failure message null. No hardware/device,
build, CUDA model output or numerical/transcript result is available yet.

Final offline controls12/12 and privacy5/5 PASS; no normal CI or local native
compile was run for this new validation-tool checkpoint. The existing older
array-audit kernel was not replaced. No watcher or accelerator-selection loop
was started, and no model, registry or release was published.

Next: one actual status read of this submitted v1. On terminal state, preserve
full private stdout/stderr and small output files before any revision; inspect
actual source/device/compiled architecture and per-process CUDA work alongside
the unchanged gates. A queued status is not execution proof or a failure cause.

## December4 terminal checkpoint — cancellation cause unknown

The bounded official status read returned **CANCEL_ACKNOWLEDGED**, failure
message null. This owner did not request cancellation. Version1 logs and file
listing were preserved privately before any revision: at
`2026-12-04T03:22:01.933001+00:00`, log length was **0 bytes**, output files
**0**, next-page token null, and neither capture returned an error. Empty
evidence cannot establish whether the worker started or why it was cancelled.

No actual device, CUDA build, model logits, CLI/Session transcripts or CUDA
compute witness is available. All runtime qualification remains **UNPROVEN**.
The frozen worker/source/runtime hashes and retained12/12 pure controls above
are unchanged; no controls, builds, models, benchmarks or CI were rerun. No
second submission, watcher, source repair or publication was made.

Concrete next proof: provider-side cancellation reason/actor or newly available
execution evidence for version1. Without that evidence there is no demonstrated
source defect to repair. Preserve this failed-to-obtain-runtime-proof attempt;
do not repush unchanged or infer quota, hardware, source or numerical failure.
PR625 remains merged; the model candidate remains private and held.

## December4 resumed request — one bounded version2 attempt

User requested checking current Kaggle capacity/work after reporting a long
running task had blocked other work. A fresh official snapshot at
`2026-12-04T06:11:38.146713+00:00` found30 most-recent sessions terminal, no
running/queued/unknown sessions and about15h2m quota remaining, reserved0.
This admits one resumed native CUDA qualification; it does not prove the
reported task caused the earlier cancellation. No other owner's job is changed.

Version2 uses the same provider slug, pinned runtime/model/two clips/gates. Only
the script VERSION and output namespace change to `whisper-padding-cuda-v2`;
worker SHA256 `b2453b9993197c21828fa5fe856d1c7b04d6683a385604efef8ca3b0c3fd14c3`. This is a user-resumed attempt after
the cancellation checkpoint, not a source-defect fix or automatic retry loop.
Version1 terminal evidence is retained. No expanded model/performance scope.
Submission/actual runtime results must be recorded separately after push.

### Version2 accepted — exact uploaded source verified

Source checkpoint `aae4d3c82cc21272f2d9f0d230c5ad79d2f488f8` was pushed
normally to main before the single resumed kpush. Kaggle accepted provider
version2 at `2026-12-04T06:13:22.339765+00:00`. Readback at
`2026-12-04T06:13:38.426651+00:00`: **QUEUED**, failure message null. A source
pull returned one Python file matching the new worker SHA above exactly.

After the VERSION-only change, pure controls **12/12 PASS** and privacy
**5/5 PASS**, no skips; diff check PASS. No local native/model/performance or
normal CI execution. GPU hardware/build/model evidence remains pending and
actual CUDA acceptance false. Version1 empty logs/files were captured again
before push and remain private. No other job was cancelled or replaced; no
watcher/automatic retry or model publication. Next bounded read targets this
version2; save terminal evidence before any revision.

## Explicit user retry — version3 preparation

User requested "once more try a kaggle gpu kernel". At
`2026-12-04T14:01:33.945862+00:00`, version2 stillQUEUED/failureMessage null
after almost8h. A bounded30-session account snapshot had0running,1queued,
0unknown and about15GPUh remaining/0reserved. Previous log0bytes/output0files
were saved again before any push; they do not prove execution or a cause.

The cancellation endpoint requires an execution-session ID not supplied by
public kernel metadata. The web metadata endpoint returned403, so no cancel
request was sent using an unverified identifier. Version2 cancellation is
**unconfirmed**. This explicitly requested single v3 retry stays within the
two-session cap; no automatic retry/device-selection loop or account change.

Only VERSION/output namespace changes to `whisper-padding-cuda-v3`, worker
SHA256 `8da3f8565751f3fb47e06b02073fa92c33c3392d453a63f1a22bec6dad982fe0`. Same provider slug, pinned runtime/model,
two original clips, CUDA-compute witnesses and unchanged acceptance gates.
No new model, benchmark, local native build, publication or CPU dispatch.
Submission/actual per-version readbacks must be recorded separately.

### Version3 accepted — both version states explicit

Source `2e1009d4f8fa67b6358e7669b656a17137e853f9` was pushed normally
to main and frozen on `validate/whisper-cuda-retry-v3-20261204` before the
single kpush. Final admission at2026-12-04T14:08:04.698825+00:00 still had
one live/queued prior attempt and quota sufficient for the two-session cap.
Provider version3 was accepted at2026-12-04T14:08:24.793929+00:00.

Official version-specific readback at2026-12-04T14:08:55.703162+00:00:
**version2 QUEUED/null failure; version3 QUEUED/null failure**. A version3
source pull returned one Python file matching SHA256
`8da3f8565751f3fb47e06b02073fa92c33c3392d453a63f1a22bec6dad982fe0`.
No actual hardware, configure/build, numerical/transcript or CUDA-compute
evidence is available. Model acceptance remains false. Version2 was not
confirmed cancelled; no unsupported cancellation identity was used.

Final version3 pure controls12/12 PASS, privacy5/5 PASS (no skips), diff PASS.
No local native/model/GPU execution or additional CI job. Only this explicitly
requested retry was submitted; no automatic retry, accelerator-selection loop,
account change, release/model publication or existing CPU-run duplication.
Next: existing version3 result/evidence only, with version2's state recorded
separately. Further submissions are not part of this one-retry authorization.


## December 5 terminal readback

The existing versions both reached a Kaggle GPU worker and ended with provider
status `ERROR`. Their version-specific logs show the expected script version
and runtime checkout `e361fa2`. The workers produced hardware and `nvcc` logs
and reached the credential step after checking out the ggml submodule.

| Kaggle version | Readback | First failed stage |
| --- | --- | --- |
| 2 | [Actions status and logs](https://github.com/CrispStrobe/CrispASR/actions/runs/47484049663) | GitHub credential acquisition |
| 3 | [Actions status and logs](https://github.com/CrispStrobe/CrispASR/actions/runs/47483786951) | GitHub credential acquisition |

On both versions, all three Kaggle Secrets calls for `GH_TOKEN` raised
`ConnectionError`. The fallback scanned the mounted input layout and found no
usable `gh_token.txt`. Both logs ended at the worker's failure handler before
fixture download, CUDA configure/build, logits or transcription. The available
readbacks support worker admission and source checkout. CUDA model acceptance
remains unproven.

GitHub still lists producer artifact `15716706516` with the pinned SHA-256 and
size. Its current expiration is December 17 at 12:06 UTC. Restore authorized
read access to that exact archive from the GPU worker before testing again.
Local Kaggle status authentication returned HTTP 401. The read-only status
workflow supplied both version results. No new GPU session was submitted.


## December 5 temporary credential and v4 readback

The owner authorized a separate private Kaggle dataset containing the GitHub
credential for the pinned producer artifact. The existing dataset stays at
version 7. The temporary dataset was verified private, and its sole file
matched the tested local credential. Mac cleanup is scheduled for December 6
at 08:00 CET, or the next launch-agent run when the Mac is available.

V4 executed on a Tesla T4 and verified artifact `15716706516`, its full archive
SHA-256, and the pinned model and fixtures. CMake then stopped because the
worker had initialized only ggml. The CLI needs the pinned `c2pa-audio` SHA-256
header even with native signing disabled. V5 initializes both gitlinks from
the same source checkout. The model, clips, and CUDA acceptance gates are
unchanged. V4 produced no CUDA logits or transcripts.

V5 was submitted once from worker commit `31fdd8034c1cede6c45b0ab34534149b040a6a7e`.
Kaggle confirmed the private dataset attachment and the uploaded source SHA-256
`5fa63779a518f2c2a8c11d0d0422a68cfce50e439055805fac643b3dc0dee5ab`.
The initial status was `QUEUED`. CUDA qualification requires the terminal
logit, CLI, and Session receipts.

## December 5 Colab T4 pass

One Colab Tesla T4 (SM 7.5, driver 580.82.07, CUDA 13.0.88) ran the same pinned
runtime `e361fa2b`, archive `15716706516`, F16 model, and JFK and Korean369
references. The Mac authenticated the artifact metadata and supplied a
short-lived download URL. The VM verified the archive and model hashes.

| Clip | Logit cosine | Relative L2 | CLI and Session normalized CER |
| --- | ---: | ---: | ---: |
| JFK | 0.99999810 | 0.00527054 | 0 |
| Korean369 | 0.99998672 | 0.00533981 | 0 |

Both logit phases, CLI decoding, and Python Session transcription recorded
CUDA0 flash-attention and matrix-multiply compute assignments in successful
inference for each clip. The existing cosine and relative L2 limits passed.
The final replay verified its CLI and library SHA-256 against the prior build.

The initial cold build inherited a 45-minute worker limit and stopped after
146 Ninja steps. Resuming the same tree completed the remaining 674 steps.
The initial Python Session attempt stopped at its Kaggle-specific hosted
execution guard. The Colab adapter updated that guard and replayed all six
checks with the same binaries. The final adapter SHA-256 was
`6398334f78d1bb5aa5315d5077cf07c28e95285dbbd4163c5c13a9710dcaf1d4`.

The raw evidence, partial and completed Ninja trees, and compiler cache
were retained privately. The completed cache and build archives passed
SHA-256 and gzip verification. Colab reported zero active assignments and
zero burn rate after stopping the runtime. Kaggle v5 was still queued at
this readback.
