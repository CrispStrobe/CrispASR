# Korean attention-path diagnosis — padding repair passes bounded CPU qualification

The repaired qualification is a retained **failure**, not an accepted model:
English logits/CLI/Session pass, Korean logits fail cosine0.9927898238244293 /
relativeL2 0.13512478926789895, and Korean CLI/Session are unrun. See the
[independent terminal audit](thewhisper-repaired-native-20261203.json).

## Observed difference to isolate

The actual Korean native log contains `use gpu = 0` and `flash attn = 1`.
The pinned original reference used eager attention. Public context defaults
enable Flash Attention; the existing probe changed only `use_gpu=false`.
Encoder/self/cross attention branch on that flag even on CPU. KV storage
defaults to F16 internally and is **not** changed by this diagnostic.

These are source/runtime facts, not proof that Flash Attention causes the gap.
No production graph/default, ISA behavior or performance baseline is changed.

## One matched comparison

The [hosted runner](../../tools/ci-heavy/thewhisper_attention_diag.py) uses:

- The already verified producer47048610521 at runtime source
  `6486d6f8090b832e142e5d25205fc897137dcc1c`.
- The same F16 model SHA
  `8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3`,
  manifest SHA`9b853787ad8b9f50881641933efcd307de2bca93c410dabf308e939238f15ae3`,
  and Korean mel/prefill/reference. No reconversion or new reference inference.
- One CPU library and probe build, with the original portable CPU flags.
  Runtime source hashes, ggml pin and protected source-tree diff must match648.
  The diagnostic method commit is recorded separately from candidate provenance;
  the original qualification's exact-head checks are not weakened.
- Two processes using identical binaries and inputs: public-context-default
  Flash Attention, then the explicit `no-flash-attn` probe argument. Default
  argument behavior is preserved. Runtime logs and probe JSON must confirm flags.
- No activation/imatrix capture: existing capture callbacks can segment graph
  execution, which would add a confounding change. No CLI/Session or other clip.

Both raw vectors, binary/input hashes, commands and logs are retained. The
same cosine>=0.999 **and** relativeL2<=0.02 gates are recorded for each arm.
Real process errors or invalid vectors stop immediately. A numerical failure
is retained while the paired measurement completes; it is not accepted or
silently omitted.

If the default control does not reproduce the failing gate, the comparison is
inconclusive. A no-flash-only pass would be attention-path sensitivity evidence
requiring raw-control review, not a production fix. If neither passes, the cause
remains open. A completed diagnostic workflow is not model acceptance:
`model_accepted=false` is unconditional. Full qualification remains failed.

## Actual preparation checks

- Six pure synthetic classification/path/hosted-launch controls PASS.
- Python AST and source review PASS.
- C++ syntax-only check PASS under fresh original memory/disk admission and
  a192MiB process address-space cap; no object, link or model execution.
- clang-format18 dry-run PASS; original eight-argument probe behavior retained.
- Hosted CPU build and both matched native measurements: **completed**.
- CTest, GPU, performance and a repaired full qualification: **UNRUN**.

## Admission and command

The user explicitly authorized this one additional matched diagnostic after
the busy-queue exception question. Submitted run [47065418186](https://github.com/CrispStrobe/CrispASR/actions/runs/47065418186),
job144111057130, reports exact source
`dbdcaa9cf965778489c5a708902523eb82a301d8` on the frozen
`diagnose/623-cpu-attention-20261203` ref. Initial status was queued. The run completed successfully at2026-12-03T09:03:30Z.
Both raw measurements are now independently audited; model acceptance remains false. No duplicate
run, new matrix or unrestricted queue exception is authorized by this dispatch.

```sh
gh workflow run heavy-cpu.yml --repo CrispStrobe/CrispASR \
  --ref diagnose/623-cpu-attention-20261203 \
  -f script=tools/ci-heavy/thewhisper_attention_diag.py \
  -f timeout_minutes=120
```

This is one Korean matched diagnostic, not another model/quantization/hardware
matrix or an unchanged retry. No registry/model publication or issue closure
follows from it; native acceptance must still be established by the original
two-clip CLI/Session protocol without changing its gates.

## Frozen source/check binding

- `tools/ci-heavy/thewhisper_attention_diag.py` SHA256 `a9ac85c3ba89ac9c62a9ce1bc101fb933d4e4589fd530627d79fa693c7187d65`.
- `tests/fixtures/thewhisper-logit-probe.cpp` SHA256 `eafbcaea3b255397863397dc5d0c8ae35899787d45240c616d63ef8c00a6eaf8`.
- `tests/test_thewhisper_attention_diag.py` SHA256 `1eed3291db4febf1318ecbc511436d016f5d32b4e78c3e46232840538c9168d4`.

The runner/probe hashes match the retained six-control/syntax-check receipts.
A final admission read found queued Actions runs (including47064522930); no
diagnostic had been submitted at that check. The subsequent specific user
exception and actual dispatch are recorded above.

## Actual result and next boundary

[Independent raw-vector audit](thewhisper-attention-diagnostic-20261203.json):

| Korean arm | Cosine | Relative L2 | Fixed gates |
|---|---:|---:|---|
| Default Flash Attention | 0.9927898238244294 | 0.13512478926789895 | FAIL |
| Explicit no-flash | 0.9999849918864222 | 0.005991120094535218 | PASS |

The default vector matches the previous failed qualification SHA byte-for-byte.
Both arms used identical binary/input hashes, verified producer lineage and
actual CPU runtime flag logs. The method is at dbdcaa9cf; runtime source is6486d6f8.
This establishes attention-path sensitivity for this fixture. It does not
localize encoder versus decoder, prove a graph repair, complete Korean CLI/Session
or qualify GPU execution. Do not disable Flash Attention globally or waive gates.

Source audit found an additional concrete semantic discrepancy: the encoder and
cross-attention FA views expose1536 rows for1500 real audio positions and pass no
mask; cache allocation is zero-cleared and only1500 rows are copied. The CPU
kernel iterates every exposed K row. A zero K/V row still adds exp(0) to the
softmax denominator; zero padding is not an attention mask. The non-FA path uses
only1500 positions. This fact supports a targeted valid-length repair, but its
contribution to the observed full-model error remains to be measured. Preserve
padded physical allocations and cross-layer offsets, and test the valid logical
length with FA still enabled. No further hosted run is authorized by the prior
one-diagnostic exception.

## Prepared valid-length source correction — native checks unrun

The candidate changes the encoder K/V logical length from `n_ctx_pad` to `n_ctx`
and decoder cross-attention K/V logical length from `n_audio_ctx_pad` to
`n_audio_ctx`. It removes the now-unused encoder local only. Physical cache
allocation and padded cross-layer offsets are retained; self-attention, defaults,
KV precision and numerical/performance gates are unchanged.

Local source review confirms CPU uses the logical length, CUDA has unpadded-KV
and guarded-tail paths, and Metal reserves partial-tail scratch. These source
facts are not GPU runtime or performance evidence; kernel dispatch may change.

The new `test-whisper-attention-padding.cpp` adds a CPU operator regression to
the existing `test-flash-attn-kv-view` target. It uses token-major F16 K/V, two
heads, nonzero padded layer offset, and partial17/aligned32 context lengths.
Zero Q/K and constant valid V give an independent exact-mean oracle: logical
views must preserve V, whereas the old zero-padded view returns V*17/32.
Neighboring layers contain different sentinel values. This test remains **UNRUN**.

Actual new checks: independent raw-array audit PASS, clang-format18 on the new
test and changed source ranges PASS, whitespace check PASS, source-only review.
No new local compile/inference was attempted: fresh user.slice was
4094832640bytes (above3.8GiB admission); no heavy operation is admitted here.
Earlier six synthetic controls and probe syntax PASS belong to the unchanged
diagnostic method and do not validate this production graph change.

Next proof: run the operator target, then measure the corrected default-FA path
on the pinned Korean inputs and preserve the original failed vector/control.
Full two-clip logits/CLI/Session qualification must follow on exact reviewed
source before model acceptance. CUDA/Metal and performance remain separate
actual-hardware checks; do not infer them from CPU/source review. A new hosted
run requires normal admission or a separate explicit busy-queue exception.

Candidate source bindings:

- `src/crispasr.cpp` SHA256 `e6f0d1646f525add1317e2a39ef35672edd67e59913cb2857f9eccf84d6089aa`.
- `tests/test-whisper-attention-padding.cpp` SHA256 `050d8ac79715a91cd031d751b57b58af7f0ed64606eaf918c7bad8c5ad44d0f8`.
- `tests/CMakeLists.txt` SHA256 `d3012e788074aac7cf93691b001140594bd33197b9a38e3270d9e4da277b6108`.

## Patched-source requalification submission

The user approved one further two-phase CPU requalification after the busy-queue
question. Frozen ref `qualify/623-padding-20261203` is at
`d74094353cb83fe64d75fe5586f1097daee737cb`. Producer
[47101165606](https://github.com/CrispStrobe/CrispASR/actions/runs/47101165606),
job144235021524, was submitted and reports that exact head; initial status queued.
The consumer remains unsubmitted and is authorized only after this exact-head
producer completes successfully with its complete artifact. It will retain the
original two-clip logits/CLI/Session gates and enabled Flash Attention.
No actual patched model result is available yet; the added operator control is
also still unrun. Earlier failed controls and the matched on/off result remain
retained. This exception is not authorization for a sweep or duplicate run.

### Producer success and same-head consumer

Producer47101165606 completed **success** at2026-12-03T12:07:42Z.
[Bounded independent audit](thewhisper-padding-producer-20261203.json) verified
COMPLETE/manifest/source/ggml/reference hashes, both finite51866-value vectors,
nonempty original transcripts and EOS. Only376724 archive-body bytes were read;
no complete model was downloaded or rehashed locally. The model SHA remains
`8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3`.

The approved consumer [47102800791](https://github.com/CrispStrobe/CrispASR/actions/runs/47102800791),
job144240648629, was then submitted and reports exact source
`d74094353cb83fe64d75fe5586f1097daee737cb`. Initial status queued. It must
verify all prepared files/full model SHA before native execution. No patched
logit/CLI/Session result is available yet. Model acceptance remains false;
operator regression and GPU/performance runtime remain unrun.

## Patched default-FA CPU qualification — PASS

Consumer47102800791 completed success at2026-12-03T12:37:09Z, exact d74094353.
[Independent retained-output audit](thewhisper-padding-native-20261203.json)
verified both51866-value raw arrays and CLI/Session transcripts. All six runtime
logs report CPU/use_gpu0 and Flash Attention1. Prepared/source/model hashes are
bound to the successful same-head producer; its full-file/model checks execute
before configure/build. No model was executed locally.

| Clip | Cosine | Relative L2 | CLI | Session |
|---|---:|---:|---|---|
| JFK | 0.9999982179099416 | 0.0038663622362053824 | PASS | PASS |
| Korean | 0.9999851609355004 | 0.00592689227610707 | PASS | PASS |

The corrected default-FA path clears the unchanged gates on both fixtures. This
supports the padding correction for the demonstrated CPU failure; it is not an
attribution of every numerical difference to padding. Prior failed/default and
noFA controls remain retained. This is bounded standard-checkpoint F16 CPU
acceptance only. Operator CTest, GPU/Metal, performance, other languages/quant
and normal PR checks remain unproven; publication is still held.

## Remaining operator control — prepared, not submitted

`tools/ci-heavy/thewhisper_padding_unit.py` performs a hosted-only build of the
existing CPU operator target, requires exactly both registered tests, and runs
only them. It checks runtime/test sources against d74094353. Method head is
recorded separately; no reference/model/GPU/performance run occurs. The runner
AST and local hosted-launch guard PASS (no subprocess/output before rejection);
hosted configure/build/CTest is UNRUN.

The queue was empty when checked, but `tests/CMakeLists.txt:11` configures
`https://github.com/catchorg/Catch2.git` at the unchanged pin `v3.7.1`. This is
outside the retained CrispStrobe-only GitHub-read restriction. No fetch/job was
attempted. An explicit allowance for that existing dependency fetch is required
before launch. The original memory limit also blocks local compilation.

Proposed one-job command, only after the external dependency allowance and
normal queue admission:

```sh
gh workflow run heavy-cpu.yml --repo CrispStrobe/CrispASR \
  --ref validate/623-padding-unit-20261203 \
  -f script=tools/ci-heavy/thewhisper_padding_unit.py \
  -f timeout_minutes=60
```

Unit runner SHA256 `f9799dbd842950343be7c260ece5084160920cc25a0b51848da4064175c03e7e`.

### Operator dispatch — approved dependency fetch, normal admission

The user explicitly allowed the existing pinned Catch2v3.7.1 fetch and this one
CPU operator job. The Actions queued-run query returned an empty list before
dispatch, so no additional busy-queue exception was used.

[47115598622](https://github.com/CrispStrobe/CrispASR/actions/runs/47115598622),
job144285633854, reports method head
`a943b0236903fb3f73be03adcca7d5535d54f60d` on
`validate/623-padding-unit-20261203`; initial status queued. Runtime/test source
identity is guarded against the CPU-qualified d74094353 candidate. No actual
operator result exists yet. The already audited two-clip CPU qualification
remains passed; GPU/performance/normal PR checks and publication remain open.

### Operator configuration failure and minimal runner repair

Run47115598622 completed failure at2026-12-03T13:28:47Z, before compilation.
[Retained failure receipt](thewhisper-padding-unit-20261203.json) binds its
artifact/raw-log hashes. Candidate/worktree source guards passed. CMake failed
because the wrapper set `CRISPASR_BUILD_EXAMPLES=OFF` while registered tests use
`$<TARGET_FILE:crispasr-cli>`. Bounded extraction found only that missing-target
name. Neither operator test ran; this does not overturn the earlier CPU model
qualification, whose runtime source is unchanged.

The wrapper now configures `CRISPASR_BUILD_EXAMPLES=ON`. It still builds only
`test-flash-attn-kv-view` and requires exactly the same two operator tests. It
does not build/run CLI or model tests. Runner AST and whitespace checks PASS;
corrected configure/build/CTest remain UNRUN. No unchanged retry was submitted.

Corrected method ref: `validate/623-padding-unit-cli-20261203`. Existing pinned
Catch2 fetch allowance continues to apply. Normal queue admission found another
queued job47117673718, so the corrected run was not dispatched. Wait for normal
empty-queue admission; do not cancel another owner's job or add a watcher.

Corrected runner SHA256 `74571639f48644575539a22a4d0d832ca5964cdab946e46402266ab221166c5c`.

### Corrected operator run submitted after empty-queue admission

After the repaired method was frozen at
`081795e1360494525aee4f31a5621f6f5aa416fb`, a fresh normal admission query
returned no queued runs. Corrected run
[47118018328](https://github.com/CrispStrobe/CrispASR/actions/runs/47118018328),
job144294199610, was submitted on `validate/623-padding-unit-cli-20261203`
and reports that exact method head; initial status queued. No operator result
yet. Original failed run47115598622 remains retained. Production graph/test
sources and the successful two-clip CPU qualification are unchanged.

### Corrected operator result — 2/2 PASS

Run47118018328 completed success at2026-12-03T13:44:34Z.
[Independent artifact audit](thewhisper-padding-unit-pass-20261203.json) verifies
phase-log/source hashes, candidate/worktree guards, actual Catch2v3.7.1 build,
exactly both registered tests and2/2 CTest PASS. Native model proof remains the
separate d74094353 two-fixture qualification; no model was run by this unit job.
Old configure failure47115598622 remains retained. GPU/Metal/performance and
normal PR checks remain unproven; publication remains held.
