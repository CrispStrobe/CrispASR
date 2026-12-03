# Retained TheWhisper CUDA logit audit

The user explicitly requested one GPU kernel with network access. This replaces
an unpublished offline CPU preparation; no duplicate CPU kernel or evidence
dataset is created. The only attached dataset is the existing private credential
dataset, rendered by `kpush.py` from the account placeholder.

The single uploaded script contains its bounded downloader and audit. It checks
CUDA capability before downloads, clones the frozen CrispASR source solely for
its credential harness, and retrieves exact owned GitHub evidence. Credentials
are never forwarded to artifact storage. It downloads the small native artifact
and only selected reference members from the large producer artifact, excluding
model payload. The worker runs no model, compiler, conversion or native backend.

It independently computes float64 dot/norm metrics on CUDA and in Python,
requires agreement with retained run46974908702, and preserves the original
gates (cosine>=0.999 and relativeL2<=0.02). English passed logits/CLI/Session;
Korean failed logits and its CLI/Session were unrun. Successful data acquisition
or CUDA audit completion does not make that model gate pass. The final script
therefore exits nonzero after retaining its report when the Korean gate fails.

P100/preinstalled-torch incompatibility exits with an explicit blocker before
downloads. No hardware-fishing or re-push loop. Before any later kernel push,
save the current terminal logs/output and actual version/source hash.

Publish only through `tools/kaggle/kpush.py`, after staged-file privacy checks
(all five, unskipped). Actual source syntax/mock/publication/runtime results are
recorded in the linked qualification receipt, not inferred from this README.
See [qualification](../../../docs/validation/thewhisper-623-cpu-qualification.md)
and [receipt](../../../docs/validation/thewhisper-623-cpu-20261202.json).
