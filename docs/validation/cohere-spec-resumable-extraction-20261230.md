# SPEC-10: resumable native teacher extraction, 2026-12-30

Base diagnostic branch: `52072abcac603b11a91a04dafe41cafbeba8f16f`.
The [previous receipt](cohere-spec-compact-validation-20261230.md) prepared
284 English and 220 German CC BY 4.0 clips, with disjoint held-out readers,
and recovered the Apache-2.0 Nano Q8_0 teacher. The interrupted unjournaled
German extraction left 47 NPZ files and no usable manifest. These are retained
as diagnostic artifacts only, not imported into training.

## Qualification tooling

`cohere_spec_extract.py extract --resume` opts into a per-row durable journal.
Optional `--max-new-rows N` permits bounded local runs without pretending
partial data are complete. Each record binds the exact input row metadata
and PCM digest (for accepted clips), feature hash, native identity and
extractor source. The tool revalidates the input manifest and WAVs, seals
each row after the feature archive has been synchronized, and validates
the accepted arrays on entry/resume. Failed/omitted rows have explicit
reasons; no target or required split is silently dropped. A lock prevents
concurrent writers in the same journal. A crash before sealing an NPZ
requires recomputing that row; no prior unsealed archive is trusted.
The full manifest has the original schema and is installed only after every
input has a result, all required splits survive and the input pins pass.
No change to the teacher, runtime decode, CTC model format, or production
routing. Linux/macOS-only tool; actual qualification here is Linux CPU.

Tests: 19/19 extractor mock-native tests passed, including a real worker
SIGKILL between sealed rows, bounded continuation, equivalence to the
uninterrupted manifest, orphan feature/temporary-file recovery, malformed
and noncontiguous receipts, exact manifest and option mismatches, tampered
feature SHA, rejection of unjournaled prior output, output lock, exclusion
of an entire held-out split, and completed-manifest overwrite protection.
The full local Cohere SPEC Python suite, including the retained native head
probe, ran 71 tests: 70 passing, one optional skip.

## Actual Nano Q8_0 CPU progress

The teacher SHA-256 is
`190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037`.
The actual loaded Nano tokenizer SHA-256 is
`30488ad02516167af1eca5ddd73dd261407de2e77c3fa81d223756c22d45ee33`.
The input manifests and attribution remain those of the previous receipt.
Journal extractor SHA-256:
`777ff15a4759d5b5e8214bb39726735e705a35eaa3513932b83f240bc0fc4138`.
Native probe library SHA-256:
`ee17a7d004df7382cce91844bf1634f52006eb276e2212333e825e6060828729`.
Python 3.12.16 and NumPy 2.3.5.
Native CPU probe from the retained build; four CPU threads, scalar
stage/greedy teacher with verified EOS, 512-token cap, explicit EN or DE,
no speculative flags. Both languages use the same teacher bytes, no weight
or corpus distribution and no new hosted CI.

The native German run paused after its first four inputs, then successfully
resumed for 24 more (28/220). English completed its first bounded 20/284
inputs and resumed from the exact journal identity. After starting both
remaining extractions, a verified journal snapshot was:

| Language | Sealed / total inputs | Accepted | Explicit exclusions | Distinct training target IDs | Training target occurrences |
|---|---:|---:|---:|---:|---:|
| DE | 44 / 220 | 41 | 3 | 794 | 2,191 |
| EN | 38 / 284 | 38 | 0 | 799 | 1,778 |

All 41 overlapping accepted German clips freshly recomputed at this
snapshot had bit-identical features and exact teacher target IDs versus
the earlier unsealed archives (max absolute feature difference 0).
This is a diagnostic cross-check across the earlier 2-thread and new
4-thread configurations, not permission to adopt unsealed outputs.
The original audio data, exact manifests, journal identities, audio/feature
hashes and local logs remain in the private work directory. On worker
restart use the same `--resume` invocation, unchanged extractor and
native build/runtime, and do not install a feature manifest from a partial
journal.

No fresh trained head, held-out acceptance, WER, end-to-end speedup or
production readiness is asserted. Both extractions must finish, then train
using only training rows and select on validation; measure the separately
reserved test with exact native output/EOS/logprob gates and total
inference time against tuned greedy. Keep SPEC-11 automation off until
there is an independently measured win.
