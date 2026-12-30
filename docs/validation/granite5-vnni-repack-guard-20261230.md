# Granite Speech VNNI/CPU_REPACK guard (2026-12-30)

The [actual full-loader receipt](granite5-vnni-loader-20261229.md)
established that unforced VNNI, with 0 packed Q4_K decoder matrices,
passed both original fixed-input and pipeline numeric gates; forced
CPU_REPACK on VNNI reproduced the archived norm 1.012655539, beyond the
1.01 ceiling. The experimental Q8 fallback did not qualify both gates.
Do not enable it or relax the original acceptance criteria.

A second issue was found in the direct CPU feature shim: the registry
variant recognizes feature names AVX512_VNNI and AVX_VNNI, but the
directly linked shim lacks those entries. A native build may therefore
miss the VNNI layout safeguard without the runtime-dispatch variant macro.

The new per-backend `PreferPlainCpuRepack` policy is selected only by
Granite Speech's CPU weight loader. It checks the selected extra buffer
type and actual VNNI runtime/linked kernels (no direct CPU symbols under
dynamic backend loading). If CPU_REPACK would be selected on VNNI, retain
plain matrices, including developer-forced CPU_REPACK or native builds
without AMX. Keep Q5-to-Q8 conversion, the normal AVX2/AMX/other-backend
policy, default public API and experimental Q8 hint unchanged. When the
new safeguard changes a packing decision, it emits a clear marker.

## Local actual synthetic native loader control

Intel Xeon Platinum 8573C, ggml
`e91e3ae7eceba8c5f85fe59c43d708e8fae56c92`, native CPU Release library
(GGML_NATIVE ON, LLAMAFILE ON, BLAS OFF, OpenMP ON), linked against the
previously built core archive with the newly compiled loader object.
The actual Granite Speech translation unit also compiled. Local build
used GCC Release flags, O1 for the bounded changed-object diagnostic;
1 GiB address-space cap, no separate full model resident, no rebuild of
existing Cohere probe. Both ordinary direct-link and GGML_BACKEND_DL
loader objects compiled; the latter has no unresolved direct VNNI CPU
feature symbols. clang-format 18.1.8 on all changed C++ files passed.

Actual generated synthetic Q4_K GGUF with one 256×64 matrix:

| Arm | CPU_REPACK accepts Q4_K | Repacked tensors |
|---|---:|---:|
| Original generic policy, forced CPU_REPACK | yes | 1 |
| New Granite policy, forced CPU_REPACK | yes | 0 |

Guard marker observed only in protected arm, tensor type preserved.
The protected arm and an independent repack-disabled loader also preserve
the exact serialized Q4_K weight bytes and produce **8,256/8,256 bit-exact
F32 outputs** for a 129-row synthetic matmul.
AMX override and normal-other layout controls pass. The small test is
registered under existing unit CI; no new job definition. Native
fully linked test SHA-256:
`fc550035f5b9ae9841c245a4b1e590a5cd227b7d92b90d6a9b361ed63daa924b`.
The original 2B model is not resident in this checkout, and the 5 GiB
full-stage guard is not met. The synthetic result proves routing, not
full-model numeric qualification, CLI/Session success, or speed.

The pinned manual runner now separately supports
`--layout vnni-protected-cpu-repack --arms avx2-off vnni-off --require protected-pair`.
It requires exactly the actual AVX2/VNNI off arms, 200/0 packed decoder
matrices and the expected marker, both original numerical/token/text
gates (plus actual CLI/Session acceptance unless stages-only is
explicitly selected). Old forced-path reproduction remains a distinct
diagnostic and will reject the repaired layout; the previously retained
failed receipt remains valid historical evidence. Two model-free stage
and layout checker tests passed, including bad-count and bad-marker
rejection. No new hosted job requested, no model files redistributed.
