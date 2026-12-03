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
