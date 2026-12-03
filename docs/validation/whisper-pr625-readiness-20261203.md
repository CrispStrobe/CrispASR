# PR625 final owner checkpoint

Draft [PR625](https://github.com/CrispStrobe/CrispASR/pull/625), branch
`fix/whisper-audio-padding-20261203`, has fixed head
`fa89619f15f57b7b01e05aa85151b67cf6987def`. GitHub reports draft/CLEAN;
no merge or issue-state change has occurred. This status-branch receipt does
not change the tested PR head.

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

The next action is an owner undraft and normal merge of PR625 with a matched
head check. No force/admin bypass or supervisor self-merge is proposed. The
earlier explicit named merge instructions concerned PR590/PR599; final merge
confirmation for this newer PR625 is being requested after this checkpoint.

CUDA/Metal FA runtime and performance remain unproven. No upstream full CI,
extended regression, performance sweep or new GPU job was launched. No model,
registry, release, tag or issue closure is authorized by this receipt. Any merge
must retain those scope limits rather than describe the fix as full GPU parity.
