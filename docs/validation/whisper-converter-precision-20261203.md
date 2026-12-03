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
normal exact-head CI and CTest remain **UNRUN**. Full Torch conversion has now
succeeded in repaired producer47048610521; its native consumer has now failed
the unchanged Korean gate. Source review found no branch/preservation blocker.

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

## Actual checkpoint byte audit

A bounded [tensor probe](../../tools/validation/thewhisper_tensor_probe.py)
subsequently checked the retained candidate, rather than only synthetic fixtures.
Its [exact result](thewhisper-tensor-prefix-20261203.json) binds the producer
artifact/run/manifest, immutable HF revision and linked source SHA/size, sample
hashes, converter hashes and probe-source hash.

- Source `model.encoder.conv1.bias`:1,280 F32 values.
- Retained GGML `encoder.conv1.bias`:F32 with shape[1,1280].
- All1,280 stored values differ from source F32 and exactly equal
  F32(F16(source)); maximum absolute difference is0.00010478496551513672.
- The repaired actual converter loop with NumPy1.26.4 writes the original
  source bytes exactly for this real tensor.

The probe read4,200,039 archive-body bytes and74,208 source-body bytes. Model
inflate output and compressed prefix were each capped at4MiB; parsing reached
the target after1,619,130 uncompressed bytes. No full model was downloaded or
executed. Full-model ZIP CRC/SHA were **not** independently recomputed by this
sample; the report explicitly distinguishes declared identities from sample
verification. Three pure parser/comparison controls and source review pass.

This establishes that the precision defect affected the actual candidate, not
just hypothetical F32 input. It still does not establish its contribution to
the Korean forward-pass mismatch. A repaired full-model qualification is needed.

The probe obtains `GH_TOKEN` privately from its caller before its192MiB address-
space cap; the Go credential CLI cannot reserve its arena under that cap
(the failed launch evidence is retained). It sends credentials only to the
owned GitHub API and uses unauthenticated signed-storage/HF range requests.
With that environment and pinned NumPy module supplied, run:

```sh
python3 -B tools/validation/thewhisper_tensor_probe.py \
  --check-converter --output "$QUALIFICATION_EVIDENCE/tensor-prefix.json"
```

## Scope and next proof

This establishes a serialization-precision defect and its source/control repair.
It does **not** establish that the Korean model gate is fixed. The retained
[qualification receipt](thewhisper-623-cpu-20261202.json) still shows English
logits/CLI/Session passing and Korean logits failing; Korean CLI/Session are unrun.

The existing queued GPU job audits **old retained arrays**, with their original
source identities. It cannot certify this new converter output. The targeted
new producer and native consumer were separately authorized under a queue
exception and are described below. Keep all original numerical/transcript gates;
do not promote the old artifact as a repaired model or retry it unchanged.

A read-only provider quota query did not indicate weekly GPU quota exhaustion;
its account-resource details are retained privately. The separate old-array GPU
audit has no runtime report. No duplicate GPU session was created.

## Repaired full artifact

Producer47048610521 atsource6486d6f8 has now performed full Torch conversion
and both original CPU-reference cases successfully. The repaired model SHA is
`8f2db0786bdf237c7f69039ddf56ca49fe7383e550e9393a5eca1e87c13383d3`,
with declared artifact-member size1,624,575,106bytes (file size, not peak RAM/VRAM).
The [repaired artifact sample](thewhisper-repaired-tensor-prefix-20261203.json)
contains exactly the original F32 conv1-bias bytes:0/1280 changed, max error0.
The same capped probe now supports `--repaired` with immutable expected producer
IDs/source/manifest/digests; original-profile identities remain separate.

Native consumer47057549713 failed the unchanged Korean gate: cosine
0.9927898238244293, relativeL2 0.13512478926789895. English logits/CLI/Session
pass; Korean CLI/Session are unrun. The [independent terminal audit](thewhisper-repaired-native-20261203.json)
confirms those actual raw results. New-versus-old native vector relativeL2 is
only0.0002899 English/0.0004515 Korean, while the Korean reference gap remains
about0.135. This serialization repair is real but does not close that gap.
No runtime cause, model acceptance, publication or registry change is inferred.
