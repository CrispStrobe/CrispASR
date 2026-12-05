# Whisper audio-padding CUDA qualification

One private native CUDA worker, version1. This is the remaining hardware check
for merged PR625; it is not the earlier GPU audit of CPU-produced arrays.

## Fixed inputs and runtime

- Runtime: `e361fa2b7b1087ad2ee6ca2f995a156c4c5bfa71`, cloned by exact SHA.
- Original CPU producer47101165606, source d74094353, artifact15716706516.
- Archive1494404328bytes, SHA256
  `fcfaf1d9d8374ed3c78d70c8728d8cf93a3a354ad1268a5bfe6dcdd499765ef9`.
- Manifest SHA256 `358ce74c6bde38e3b9ef87340a1b93d17aea8357c0d57393b58c7151c2d0d473`.
- F16 model SHA256 `8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3`.
- Exactly JFK and Korean369, using existing audio/mel/prefill/eager references.
  No new conversion, reference inference, quantization or publication.

Owned GitHub run/artifact metadata, full archive SHA, safe extraction, COMPLETE,
all file hashes, full model SHA and runtime/ggml identities must pass before any
model execution. Authentication goes only to the fixed CrispStrobe API; the
signed archive request has no Authorization header. Secrets stay in memory.

## Actual CUDA evidence and acceptance

Each clip runs a CUDA-requested logit probe, CLI and public Python Session.
The probe and Session are SHA-guarded copies of the existing CPU helpers with
explicit CUDA selection/FA and phase markers. Model graph code is unmodified.
The build uses `CRISPASR_DEBUG` and `GGML_SCHED_DEBUG=2` for logging, so this is
not a performance measurement. Frozen helper copies in `fixtures/` are test
data copied verbatim from e361; they are not separately uploaded to Kaggle or
executed by the worker. They keep offline controls independent of future edits
to the live CPU helpers.

GPU allocation or initialization alone is insufficient. Inside actual encode/
decode/transcribe boundaries, require compute-flagged FA and matmul nodes whose
own backend is CUDA0, successful native completion, and accepted output. The
CLI witness begins at actual decoder strategy; it does not claim every encoder
node is on GPU. CPU fallback, copy-only nodes, initialization-only assignments,
or CUDA appearing only on source tensors cannot satisfy the witness.

Keep cosine>=0.999 **and** relativeL2<=0.02, and the original nonempty normalized
exact CLI/Session transcripts. Both fixtures must complete. Preserve all failed
raw vectors/logs; no gate relaxation, no-FA substitution or device-fishing retry.

## Worker and admission

Only `qualify.py` is uploaded. It bootstraps the pinned repo and imports its
canonical `kaggle_harness`; sibling files are not a fallback. Metadata uses the
configured-account placeholder. The normal credential dataset stays attached.
The temporary private dataset supplies the GitHub credential for artifact
readback. The worker initializes both pinned build submodules and publishes
no model or progress artifacts to Hugging Face.

Detect actual GPU, free VRAM and nvcc-supported architecture before large input
download. Native F16 ggml may work on P100 even when installed Torch does not;
do not reinstall Torch or copy the old Torch sm70 gate. Use the required harness
toolchain/cache/CUDA flags, one detected architecture and at most two compile
jobs. Require at least12GiB scratch and projected6GiB compile memory plus1GiB
reserve. Model/archive/build/cache stay in ephemeral scratch, small proof in
worker output. The nominal one-hour stage budget is not a strict quota charge
cap: helper/HTTP timeouts may add latency. Actual elapsed time is recorded.

Before a push, verify live quota using numeric typed durations and session
capacity on the single configured account; max2 GPU sessions. Retain inconsistent
API snapshots rather than infer a queue cause. Keep the existing array-audit
kernel unchanged and archive its terminal logs before any replacement.

Run the12 pure offline controls and all5 unskipped privacy guards, commit/push
the reviewed source, then use `tools/kaggle/kpush.py` once. A push immediately
starts execution; it is not staging. Pull the uploaded source and verify SHA.
No watcher, accelerator lottery, benchmark matrix or unchanged re-push.

Submission: private native CUDA v1 was pushed once; initial statusQUEUED,
uploaded source hash verified. Hardware execution and acceptance remain
**UNRUN** until the actual worker supplies its proof. See
[launch receipt](../../../docs/validation/whisper-cuda-qualification-20261203.md).

December4: v1 ended CANCEL_ACKNOWLEDGED with null failure message, log0bytes
and no output; reason/execution unknown. A renewed user request and fresh
capacity/quota snapshot admit one version2 attempt on the same slug. Only the
VERSION/output namespace changes; runtime and all acceptance gates stay pinned.
Preserve v1 evidence; no automatic retry loop or device selection.

Explicit December4 user retry: v3 changes only VERSION/output namespace.
V2 was still queued and its empty logs/files were saved; cancellation could
not be confirmed with available API identity. One new requested attempt,
within the two-session cap; report per-version actual state separately.
