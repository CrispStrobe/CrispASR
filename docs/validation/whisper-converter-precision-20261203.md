# Whisper converter precision repair — 2026-12-03

Source inspection found a deterministic defect in `convert-h5-to-ggml.py`:
every source tensor passed through `astype(float16)` before the output-type
decision. A subsequent F32 cast could not recover the lost precision. This
affected the requested F32 model and F32-designated normalization, positional
embedding and convolution-bias tensors inside default F16 output.

The repair moves the half cast into the actual F16-output branch. It preserves
original F32 values where F32 is requested and preserves intentional F16 matrix
output. Existing F16 source values remain unchanged under both output modes.
Reconverted F32 checkpoints can therefore produce different binary bytes;
existing published artifacts, registry hashes and source pins are unchanged.

## Actual checks

`tests/test_whisper_converter_precision.py` executes the converter's actual AST
tensor loop with tiny cast/shape/file mocks. It checks serialized output against
independent IEEE binary16/binary32 expectations from Python's `struct` module.
Its default mode imports neither Torch nor NumPy. An explicit
`CRISPASR_TEST_REAL_NUMPY=1` mode exercises the same loop using actual NumPy
arrays and file writes. Neither mode executes Torch, a model or the native backend.

| Control | Original source | Repaired source |
|---|---|---|
| Requested F32 preserves small/matrix source values | FAIL | PASS |
| Default F16 preserves designated F32 norm/position/conv-bias values | FAIL | PASS |
| Default matrix intentionally emits F16 | PASS | PASS |
| Existing F16 input retains the same values in both output modes | PASS | PASS |

The failed baseline is retained. Final result: **4/4 PASS in each mode**;
these are the same four controls, not eight distinct cases. With real NumPy1.26.4,
the original source also reproduces2FAIL/2PASS and the repair passes4/4.
Converter/test AST checks and whitespace checks pass. The test is registered as
`whisper-converter-precision` with unit/CI labels. CMake configuration, CTest,
normal exact-head CI and full Torch/model conversion are **UNRUN** for this
repair. Source review found no branch/preservation blocker.

## Pinned NumPy component check

The follow-up used the producer's existing NumPy1.26.4 pin with Python3.12,
extracted into an isolated task directory. The official PyPI wheel was verified:

- File: `numpy-1.26.4-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`.
- Size:17,950,613bytes.
- SHA256:`675d61ffbfa78604709862923189bad94014bef562cc35cf61d3a07bba02a7ed`.
- Provenance: [official pinned release metadata](https://pypi.org/pypi/numpy/1.26.4/json).

No shared environment was modified and no package was compiled. NumPy was
restricted to one BLAS/OpenMP thread, the process had a192MiB virtual-address
cap, and tensor fixtures were at most2x2. The old/new actual NumPy loops ran
in0.117s/0.127s respectively; those timings describe tiny controls, not model
performance. Raw logs and wheel provenance are retained with task evidence.

In an environment supplying that NumPy version, opt in with:

```sh
CRISPASR_TEST_REAL_NUMPY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -B tests/test_whisper_converter_precision.py -v
```

Set `TMPDIR` to task scratch for this mode's temporary file. The ordinary unit
test still needs only the Python standard library. The check covers NumPy
casting/serialization in the actual loop, not Torch loading or full conversion.

## Scope and next proof

This establishes a serialization-precision defect and its source/control repair.
It does **not** establish that the Korean model gate is fixed. The retained
[qualification receipt](thewhisper-623-cpu-20261202.json) still shows English
logits/CLI/Session passing and Korean logits failing; Korean CLI/Session are unrun.

The existing queued GPU job audits those **old retained arrays**, with their
original source identities. It cannot certify this new converter output.
After the existing job's terminal evidence is saved, a separately authorized
targeted qualification would need newly converted bytes, immutable provenance,
the same original-reference inputs and unchanged numerical/transcript gates.
Do not promote the old artifact as a repaired model or retry it unchanged.

A read-only provider quota query did not indicate weekly GPU quota exhaustion;
its account-resource details are retained privately. The audit remains queued
without a supplied failure reason. No new session or duplicate heavy run was
started. That external queue still prevents collection of CUDA runtime evidence.
