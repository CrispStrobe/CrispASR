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
It imports neither Torch nor NumPy and executes no model or native backend.

| Control | Original source | Repaired source |
|---|---|---|
| Requested F32 preserves small/matrix source values | FAIL | PASS |
| Default F16 preserves designated F32 norm/position/conv-bias values | FAIL | PASS |
| Default matrix intentionally emits F16 | PASS | PASS |
| Existing F16 input retains the same values in both output modes | PASS | PASS |

The failed baseline is retained. Final result: **4/4 PASS**; converter/test AST
checks and whitespace checks pass. The test is registered as
`whisper-converter-precision` with unit/CI labels. CMake configuration, CTest,
normal exact-head CI and actual framework/model conversion are **UNRUN** for
this repair. No dependency was installed; NumPy was not available in the checked
lightweight client environment. Source review found no branch/preservation blocker.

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
