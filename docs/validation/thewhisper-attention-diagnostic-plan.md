# Korean attention-path diagnostic — submitted, runtime pending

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
- Hosted build, matched native measurements, CTest and exact-head CI: **UNRUN**.

## Admission and command

The user explicitly authorized this one additional matched diagnostic after
the busy-queue exception question. Submitted run [47065418186](https://github.com/CrispStrobe/CrispASR/actions/runs/47065418186),
job144111057130, reports exact source
`dbdcaa9cf965778489c5a708902523eb82a301d8` on the frozen
`diagnose/623-cpu-attention-20261203` ref. Initial status: queued.
No runtime measurement or acceptance result is available yet. No duplicate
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
