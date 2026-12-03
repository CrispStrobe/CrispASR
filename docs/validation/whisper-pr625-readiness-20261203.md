# PR625 merged owner checkpoint

[PR625](https://github.com/CrispStrobe/CrispASR/pull/625) was undrafted and
normally squash-merged at2026-12-03T18:09:56Z, matching tested head
`fa89619f15f57b7b01e05aa85151b67cf6987def`. Actual merge/main readback is
[`e361fa2b7b1087ad2ee6ca2f995a156c4c5bfa71`](https://github.com/CrispStrobe/CrispASR/commit/e361fa2b7b1087ad2ee6ca2f995a156c4c5bfa71).
Source branch `fix/whisper-audio-padding-20261203` and all frozen evidence refs
are retained. No force/admin bypass or issue-state change was performed.

## Actual exact-head results

| Workflow | Run | Result |
|---|---|---|
| Normal CI | [47151858375](https://github.com/CrispStrobe/CrispASR/actions/runs/47151858375) | 14/14 jobs PASS |
| Normal lint | [47151880698](https://github.com/CrispStrobe/CrispASR/actions/runs/47151880698) | 11/11 jobs PASS |
| Cppcheck | [47123925038](https://github.com/CrispStrobe/CrispASR/actions/runs/47123925038) | PASS; schedule-only helper SKIP |

The [terminal receipt](whisper-pr625-readiness-20261203.json) binds direct
workflow/job metadata to that exact head. GitHub's PR aggregate readback was
empty; it is not used as green evidence. All 26 executed workflow jobs passed.
No pin, assertion, test or failure gate was waived. The user explicitly allowed
the normal dependency/metadata reads and Windows model path check beforehand.

The Windows artifact verifies both ASCII and Unicode Session C ABI paths at
the same head with the pinned Parakeet-JA Q8_0 model and CPU execution. Both
produce identical text and segments. This is path equivalence, not language
quality. Machine paths remain in private raw evidence only.

The retained two-fixture Whisper F16 CPU qualification at d74094353 passed
logits/CLI/Session with FA enabled, and operator run47118018328 passed2/2 tests
with source identity guards. The minimal integration preserves those runtime
file hashes, ggml pin and operator source, and its normal exact-head CI is now
green. Earlier failed controls and the runner configuration failure remain
retained on the status branch and in the PR evidence links.

## Final action and limits

The user explicitly approved this newer PR's final owner action after the green
checkpoint. Normal squash merge used an expected-head check and retained
`[skip ci]` in the merge commit as approved. Only Pages deployment was reported
on the merge SHA at readback; no model/performance run was reported. No new
watcher or duplicate validation job was started.

The merge parent is b0f7adde4. Relevant runtime files, ggml pin and operator C++
source are byte-identical between tested headfa89619f1 and mergee361fa2b7. The
26 passing jobs above ran on the pre-merge PR head, not on the new squash SHA;
post-merge tests were not rerun. This distinction is preserved in the receipt.

CUDA/Metal FA runtime and performance remain unproven. No upstream full CI,
extended regression, performance sweep or new GPU job was launched. No model,
registry, release, tag or issue closure follows from the merge. The private
model delivery packet remains DRAFT/publicationHELD. Future work needs the
actual hardware/publication scope; do not promote the CPU proof into GPU parity.
