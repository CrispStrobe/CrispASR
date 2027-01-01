# Windows CUDA development CPU portability — 29 December 2026

The AVX-512 requirement reported in [#767](https://github.com/CrispStrobe/CrispASR/issues/767#issuecomment-8168576723)
is confirmed in the matching downloaded artifact. Both original MOSS requests
are already satisfied; this patch changes build and validation tooling only.

## Artifact and cause

| Item | Verified value |
| --- | --- |
| Source | `bf9259947297b4964d9cb4d8e1ea45e4e00cc451` |
| ggml at that source | `293a0c60235f0addfaa08aea2975a733c5c6f668` |
| Workflow | `.github/workflows/build.yml`, scheduled development build |
| Run | [52075061379](https://github.com/CrispStrobe/CrispASR/actions/runs/52075061379) |
| Successful CUDA job | [161056288645](https://github.com/CrispStrobe/CrispASR/actions/runs/52075061379/job/161056288645), Windows CUDA 12.4.0 |
| Artifact | [17970780710](https://github.com/CrispStrobe/CrispASR/actions/runs/52075061379/artifacts/17970780710), `crispasr-cublas-12.4.0-bin-x64.zip`, created 27 December 10:32:43 UTC |
| Downloaded archive SHA-256 | `8d013589ce2918dbeb294dca1eb3294f1034a1f88974866c71333d21aac9746a` — matches GitHub metadata and upload log |
| Inner DLL | `Release/ggml-cpu.dll`, 1,246,208 bytes |
| DLL SHA-256 | `b605b58f13ee51742a5856a24252fcd72f35f50185c0d0ee2015650e4a7b6d4c` |

The overall scheduled run was cancelled, but this CUDA job succeeded and its
artifact remains downloadable. The issue did not name an artifact ID; the
source, toolkit, filename and build evidence identify this matching artifact.
The reporter's replacement from 24 December was not supplied or byte-identified,
so no ABI compatibility claim about that mixed installation is made.

The development configure command omitted a CPU baseline. With `GGML_NATIVE`
enabled, ggml's MSVC `FindSIMD.cmake` enabled AVX-512. The job log explicitly says:

```text
-- Performing Test HAS_AVX512_1 - Success
-- Adding CPU backend variant ggml-cpu: /arch:AVX512 GGML_AVX512
```

This is `/arch:AVX512` on MSVC, not GCC's `-march=native`. The DLL independently
confirms it: exported `ggml_cpu_has_avx512` contains `b8 01 00 00 00 c3`
(`mov eax,1; ret`). Disassembly also contains 8,295 lines using ZMM registers.
The byte check never loads or executes the affected DLL.

## Why the existing guard missed it

The audited current main is `aabd3aa3b0b40a48034de91737e7ec0c6f25cdbf`.
`release.yml` and `tools/check-release-portable-cpu.py` are unchanged between
`bf925994` and that main. The old checker passes all 23 release jobs, correctly
recognizing their explicit native-off or generic settings. It never examines
the development workflow. The Windows CPU, BLAS and CUDA development recipes
all still lack the setting on current main.

The old checker also accepts a baseline string anywhere in a job, including a
comment or an unrelated configure command. The new checker examines actual
configure commands in four workflows, respects typed and repeated `-D` options,
and handles bash, cmd, PowerShell and YAML-folded continuations. Running it on
the affected historical workflow rejects all three development recipes.

## Patch

- `cmake/redistributable-avx2.cmake` centralizes the fixed AVX2 distribution
  floor, including FMA/F16C/BMI2. It clears stale native, AVX-VNNI, AVX-512 and
  AMX options in reused build directories. Relevant development and existing
  fixed-AVX2 release recipes use it.
- Generic legacy packages, explicitly named AVX-512 packages, Linux dynamic
  all-variant packages and ordinary local native builds retain their contracts.
  The current ggml's runtime-dispatched repack, tiled and llamafile VNNI kernels
  remain compiled. CPU portability here means the existing AVX2 floor for the
  normal Windows package, not compatibility with every x86 CPU.
- `tools/check-cpu-binary.py` checks the effective cache and the actual Windows
  DLL's exported compile-time feature probes before packaging/upload. It uses
  only Python's standard library and runs on Linux or Windows. Missing DLLs,
  missing/forwarded exports, malformed files, unexpected probe encodings and
  mismatched ISA values fail closed. No blanket AVX-512 opcode ban is used.
- Fifteen existing Windows jobs receive gates: thirteen check cache plus DLL;
  the two statically linked CPU CLI recipes check the cache. Static executables
  are not claimed to have received a PE feature-probe audit.
- Cheap PE/configuration regressions run inside the existing lint job;
  four configure-only integration tests run in the existing Linux unit job.
  No jobs, schedules or matrix legs are added. CUDA 12.4.0 becomes an available
  input of the existing two-kernel Windows smoke job.

The binary guard attests the ggml CPU translation unit's compiled feature
contract; it is not a whole-program ISA proof. In particular it does not prove
that every optimized dispatch path or third-party dependency is portable.

## Verified locally

| Check | Result |
| --- | --- |
| Download integrity and original DLL | Exact archive digest match; new checker rejects `avx512=1` |
| Original release checker | 23 jobs PASS, demonstrating the development coverage gap |
| New checker on historical development workflow | CPU, BLAS and CUDA configurations rejected |
| New checker on patched workflows | 29 configure commands PASS |
| PE byte/configuration regressions | 16 tests PASS, including PE32/PE32+, wrong/missing probes, malformed PE, override ordering and artifact gate placement |
| Actual CMake configuration regressions | 4 PASS: stale-cache repair, retained VNNI compilation, generic legacy, explicit AVX-512/all-variants, unchanged local native default |
| Existing release tests | 11 PASS |
| Workflow shell syntax | 607 bash blocks PASS |
| Existing CUDA split-package guard | 3 jobs PASS |
| Pinned ggml build with fixed AVX2 profile | PASS; six optimized VNNI source variants still built |
| Built Linux library probes/init | AVX2/FMA/F16C=1, AVX-512/AVX-VNNI baseline=0; CPU initialization succeeds |
| Model-free F32 matrix multiplication | 512 outputs against independent scalar reference, max absolute error 0; PASS with normal dispatch and with `GGML_REPACK_X86_LEVEL=0` |

Reproduce the fast checks:

```sh
python tools/check-release-portable-cpu.py
python tests/test_cpu_portability.py
python tests/test_cpu_portability_config.py
python tests/test_release_workflow.py
python tools/check-workflow-run-blocks.py
python tools/check-cuda-split-packaging.py
```

For the native probe, build pinned ggml standalone with the preload file and
`GGML_LLAMAFILE=ON`, then compile `tests/cpu-portability-smoke.cpp` against the
result as described in its header. `GGML_REPACK_X86_LEVEL=0` exercises the
fallback; it does not mask the CPU's hardware capabilities.

**Unverified:** a rebuilt Windows package, execution on a non-AVX-512 Windows
CPU, CUDA inference, model-level ASR/TTS output and TTS ASR readback. The local
host supports AVX-512. No broad platform or speech-quality qualification is
claimed. The initial local investigation used no hosted jobs; the subsequently
authorized Windows check is recorded below.
The machine-readable [receipt](windows-cuda-cpu-portability-20261229.json)
contains exact provenance and selected build-log evidence.

## Authorized Windows smoke — passed

[Draft PR #814](https://github.com/CrispStrobe/CrispASR/pull/814) contains the
patch. The existing Windows smoke job passed on its first attempt with
`toolkit=12.4.0`, `arch=75-real`, `package_mmq_pair=false`:
[run 52462768652, job 162295415394](https://github.com/CrispStrobe/CrispASR/actions/runs/52462768652/job/162295415394).
Exactly one hosted job executed; both packaging jobs were skipped. Automatic
PR matrices were suppressed with `[skip ci]`.

The available GitHub connector cannot dispatch workflows. A temporary,
branch-specific push trigger ran the existing smoke job on verification commit
`3a722fa6004afcf06ac5d0d001fdfd08ef879057`, based on PR code commit
`7b2c11b6add9151765c2e5480af05f2ed97621fc`. Only the smoke workflow differs:
the trigger, explicit fallback inputs and evidence upload. Application sources,
ggml, preload profile and validation scripts are identical. The temporary
trigger is outside the PR and was removed in
`c3614108a7e63df93882eaecf125301907395472` with `[skip ci]`.

The job compiled `ggml-cpu.dll`, `acc.cu.obj` and `add-id.cu.obj`. Its log reports
`/arch:AVX2 GGML_AVX2;GGML_FMA;GGML_F16C;__BMI2__;GGML_BMI2` and confirms all
six guarded AVX-VNNI/AVX-512-VNNI repack, tiled and llamafile source variants
remain built. The cache and DLL gate passed on Windows. The downloaded evidence
was then checked independently on Linux without executing the DLL:

| Check | Result |
| --- | --- |
| Artifact | `18119759242`, `cpu-portability-cuda124`, 571,074 bytes |
| Archive SHA-256 | `313e86b01f9268acf1bd3ab70ae8fb2319c5e687badac13b781581ad73d7a29c`, matches GitHub metadata |
| DLL SHA-256 | `797d3a34f1c1160f00f88deb9e5f9a745b2f55b4fe021e1b9b7f8962aeb6374b`, matches hosted gate |
| Compiled baseline probes | AVX/AVX2/FMA/F16C/BMI2 = 1; AVX-VNNI/AVX-512 family/AMX-INT8 = 0 |
| Effective cache | Fixed AVX2 profile PASS; native and higher baseline options OFF |

No build failure or retry was needed. This smoke does not produce a replacement
full package or execute CUDA inference. A complete package and execution on a
non-AVX-512 Windows machine remain separate acceptance steps before calling the
reporter's problem resolved. The issue response below remains unposted.

### Current branch comparison

The successful smoke used ggml `abbef799`. The reconciled PR source
`5f685d467ac6fc44386fae82f412e0be20a8c62b` uses ggml `fa1daac0`. The
intervening CPU translation-unit change affects the futex spin-wait path,
which is guarded by Linux and `SYS_futex`. The Windows AVX2 preload and
compiled-feature checks retain the policy exercised by the prior smoke.
[Platform guards](https://github.com/CrispStrobe/ggml/blob/fa1daac09eb206e3d92a34c4c5711f28cd33951c/src/ggml-cpu/ggml-cpu.c#L195-L203)

For exact-head qualification, run the existing `win-cuda-smoke.yml` on
the current PR with toolkit `12.4.0`, architecture `75-real` and
`package_mmq_pair=false`. The replacement artifact then needs a startup
and CPU matmul check on Windows with AVX2 and without AVX-512. Include
CUDA inference when qualifying the CUDA package.

## English issue response draft — not posted

Thank you for confirming that both original MOSS requests are solved, and for
reporting the CPU DLL problem.

I traced the matching CUDA 12.4 development artifact at `bf925994`. Its build
log and the downloaded `ggml-cpu.dll` both confirm an AVX-512 baseline. The
cause is in the development packaging workflow: it left ggml's native CPU
detection enabled, while our existing portability check only covered the
release workflow.

I have opened draft PR #814 with a fix that pins these development builds to the existing
AVX2 release baseline and adds checks of both the configuration and the
compiled DLL. It preserves the guarded optimized CPU kernels. The new check
rejects the affected DLL, and local regression tests pass. A single Windows
CUDA 12.4 smoke job has now rebuilt the CPU DLL and two CUDA kernels successfully.
Both the hosted check and an independent check of the downloaded DLL confirm
the AVX2 baseline, with the guarded optimized kernels retained. A full rebuilt
Windows package and a test on a CPU without AVX-512 are still pending; I am not
yet claiming the replacement package is verified.
