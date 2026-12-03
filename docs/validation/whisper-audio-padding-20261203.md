# Whisper Flash Attention audio padding

For a 1,500-position audio context, the encoder and decoder cross-attention
previously exposed all 1,536 padded K/V rows to unmasked Flash Attention.
Only real positions are copied into the zero-cleared cache. Zero K/V rows
still add exp(0) to the softmax denominator; they are not masked positions.
The non-FA graph uses only the real positions.

The repair uses `n_ctx` / `n_audio_ctx` as the four logical K/V view lengths.
Padded allocations, cross-layer offsets, self-attention, KV precision and FA
defaults are preserved. No numerical gate or performance baseline is changed.

## Actual evidence

The [matched CPU diagnostic](thewhisper-attention-diagnostic-20261203.json)
used identical binaries/model/Korean inputs for both arms. Default FA reproduced
the retained failure byte-for-byte; explicit noFA passed. This isolated
attention-path sensitivity without claiming an operator cause from that alone.

After the padding correction, [producer47101165606](https://github.com/CrispStrobe/CrispASR/actions/runs/47101165606)
and [consumer47102800791](https://github.com/CrispStrobe/CrispASR/actions/runs/47102800791)
both passed at exact source `d74094353cb83fe64d75fe5586f1097daee737cb`.
The [producer audit](thewhisper-padding-producer-20261203.json) and
[independent raw native audit](thewhisper-padding-native-20261203.json) bind
references, artifacts, source/model/binary hashes, raw vectors and transcripts.
All six native probe/CLI/Session logs confirm CPU execution with FA enabled.

| Case | Cosine | Relative L2 | CLI | Session |
|---|---:|---:|---|---|
| Earlier default-FA Korean control | 0.9927898238244294 | 0.13512478926789895 | UNRUN after logit failure | UNRUN |
| Earlier matched noFA diagnostic | 0.9999849918864222 | 0.005991120094535218 | UNRUN | UNRUN |
| Patched FA, JFK | 0.9999982179099416 | 0.0038663622362053824 | PASS | PASS |
| Patched FA, Korean | 0.9999851609355004 | 0.00592689227610707 | PASS | PASS |

The fixed logit gates are cosine>=0.999 **and** relativeL2<=0.02. Both patched
CLI and Session outputs match their own original reference after the existing
normalization. References are bound separately to each run; the later producer
has small floating-point differences from the earlier reference arrays.

The standard checkpoint is TheStageAI/thewhisper-large-v3-turbo at revision
`27cace36991425c1836e6c5bc7ed1010a313c74e`, converted F16 model SHA256
`8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3`.
No Elastic SDK, additional model or quantization recipe was evaluated.

## Operator control and integration

[Operator run47118018328](https://github.com/CrispStrobe/CrispASR/actions/runs/47118018328)
passed **2/2 CTest tests** at method
`081795e1360494525aee4f31a5621f6f5aa416fb`, with protected runtime/test source
identity checked against d74094353. The [artifact audit](thewhisper-padding-unit-pass-20261203.json)
checks source/log hashes and exactly both registered tests. Actual Catch2v3.7.1
compiled; no model, GPU or benchmark ran in this job.

The new test uses token-major F16 cache storage, two heads, a nonzero padded
layer offset and partial17/aligned32 context lengths. Zero Q/K and constant
valid V provide an independent exact-mean oracle. A logical view preserves V;
the old padded view returns V*17/32. This is an operator semantic control, not
an invocation of the static Whisper graph builders; the full-model proof above
is separate. The existing offset-view regression also passes.

The first operator attempt [47115598622](https://github.com/CrispStrobe/CrispASR/actions/runs/47115598622)
failed before compilation because its wrapper disabled examples while other
registered tests referenced crispasr-cli. The corrected wrapper enables that
target during configuration, builds only the operator target and runs only
its two tests. The failed artifact remains retained; no failure was waived.

The minimal review branch starts from main892936099. Its four qualified runtime
file hashes, ggml pin and operator C++ source match the audited candidates.
Other recent main changes and test registrations are preserved. This identity
check is not exact-head CI for the new integration commit.

## Remaining scope

Draft [PR625](https://github.com/CrispStrobe/CrispASR/pull/625) contains this
minimal integration. Initial GitHub readback reports draft/CLEAN with no normal
CI checks reported. Mergeability is not a test result; do not undraft or merge
until required exact-head checks and the intended device scope are satisfied.

Normal PR CI on the final integration head is unrun. The draft PR commit uses
`[skip ci]` to avoid starting the prohibited broad model/performance matrix;
skipped workflows are not green proof. GPU/Metal runtime and performance remain
unproven: logical lengths can change kernel dispatch. Source review of backend
tail handling is not hardware evidence. No model/registry publication, release,
tag or issue closure follows from these bounded CPU results.

Frozen qualification/diagnostic refs and the broader historical receipts remain
on `review/status-20261202` (checkpoint ada4082b4). Do not repeat their unchanged
model runs, relax gates or disable FA globally.
