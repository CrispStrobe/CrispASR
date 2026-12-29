# SPEC-09 native Whisper fixed-window CPU replay — 2026-12-29

**Outcome:** selected-token, EOS and fixed-window boundary replay passed all
480 cases. This is a bounded qualification of real native decoder rows, not
a production ASR acceptance or an independent-draft performance claim.

[Executable and exact-pin runner](../../tools/spec-whisper/README.md) ·
[Full per-case receipt](spec-whisper-replay-20261229.json).
Built Release on Intel Xeon Platinum 8573C, four threads, AVX2 baseline with
runtime repack variants, actual CPUID/XGETBV level and variant symbols checked.
The F16 Whisper models need not execute a VNNI repack kernel; this is a
dispatch-ceiling comparison, not proof of AVX512-VNNI kernel parity.

| Model / language | AVX2 ceiling | AVX512-VNNI ceiling |
|---|---:|---:|
| Whisper Tiny.en / EN (JFK) | 80/80 | 80/80 |
| Whisper Tiny / EN (JFK) | 80/80 | 80/80 |
| Whisper Tiny / DE (FLEURS 1738) | 80/80 | 80/80 |

Each unit has four modes (text, timestamps, both with/without an explicit
ordinary prior prompt), K=2/4/8/16/32, and four draft variants (oracle, early
wrong token, late wrong token, premature EOS). Every corrupted draft
exercises a real rejection. All selected token IDs, termination, seek delta,
and committed window length match their respective scalar native oracle;
the three oracle sequences and prompts also agree across ISA ceilings.
Max absolute selected-token log-probability delta 0.000852585; max probability
delta 0.000516355. At K=32, perfect replay reduces 23–33 sequential decoder
passes to 1–2. Timing is single-run diagnostic decoder time excluding encoder
and prefill (recorded separately), not an end-to-end speedup.

## Important timestamp limitation

**Follow-up:** [Actual legacy token timestamp postprocessing](spec-whisper-timestamps-20261229.md) passed 240/240 default comparisons; zero-threshold stress exposed 40 German differences (up to 30 ms). Full multi-window/word/DTW qualification remains open. The original auxiliary observations below are retained.

40/480 cases (20 per ISA ceiling, all German, timestamps without prior prompt)
differ in **auxiliary** timestamp ID at token index 7, selected text ID 390.
Scalar tid 50554, replay tid 50548; timestamp mass is below 0.0008 on both,
less than the standard 0.01 token timestamp mass threshold. This does not
change selected timestamp tokens or segment seek boundaries in the probe.
It does not establish token/word-timestamp parity: alternate thresholds,
initial segment anchor behavior and complete timestamp postprocessing must
be checked on full native greedy decoding before enabling production replay.
The identical discrepancy on both ISA ceilings suggests a scalar/batched
numeric difference, not evidence that Granite Speech 2B VNNI is repaired.

## Remaining gate

Complete native multi-window decode and retry parity, actual token timestamps,
prompt carryover/language autodetection, suppression/grammar/callback
coverage and normal-path fallback (including beam and nonzero temperature).
Run independently proposed drafts and include encoder/prefill costs in
end-to-end timing. Keep runtime speculative Whisper disabled; no production
or release claim, no new GH Actions jobs. Code MIT, model pins and original
audio attribution in the runner README; weights/audio not redistributed.
