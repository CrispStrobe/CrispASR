# SPEC-09 — independent Tiny -> Base native CPU replay

2026-12-29. Qualification-only single-window native decode, not production.
The earlier [oracle replay](spec-whisper-timestamps-20261229.md) established
fixed-window correctness using reference tokens. Here the actual independent
multilingual Whisper Tiny F16 or Q5_1 generates proposals for Whisper Base F16
before the target scalar reference is decoded. Target decode takes no reference
IDs, length, EOS or boundary as input. It applies the real prefix-dependent
native filters, writes its own causal KV rows, and stops on its own EOS or
window boundary, with a 128-token diagnostic limit. It uses the shared draft
cursor/realignment policy. Both vocab maps (51,865 entries), special IDs,
language and timestamp ranges must agree exactly. If first-token mismatch
occurs, existing cursor policy starts with no draft; target always decides.

## Provenance and evidence

CrispASR parent `9eb7b5a16fdd6419b2a9c6b59915267d11bfcce4`, ggml
`e91e3ae7eceba8c5f85fe59c43d708e8fae56c92`; exact changed source/binary hashes
in the receipts. The published MIT model card and full model hashes for
immutable revision `5359861c739e955e79d9a303bcbc70fb988958b1` were verified.
Whisper Base SHA-256 `60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe`;
Tiny F16 and Q5_1 hashes in receipts. JFK and German FLEURS 1738 (CC BY 4.0)
match existing audio pins. No redistribution of model or audio.
Intel Xeon Platinum 8573C, four threads, native AVX2 and VNNI dispatch ceilings;
not a claim that particular quantized kernels used VNNI. Each arm uses two
languages × two ceilings × four prompt/timestamp modes × five K (2/4/8/16/32).
Seven original parser tests and six independent parser tests pass.

| Draft | Native selected IDs/EOS/bounds | Default token times | Zero-threshold stress | Accepted / submitted proposals |
|---|---:|---:|---:|---:|
| [Tiny F16](spec-whisper-independent-f16-20261229.json) | 80/80 | 40/40 | 40/40 | 1530 / 4852 (31.5%) |
| [Tiny Q5_1](spec-whisper-independent-q5-20261229.json) | 80/80 | 40/40 | 40/40 | 1546 / 4758 (32.5%) |

Both models have real disagreements with the scalar target and real
acceptances/corrections. Native legacy timestamp postprocessing uses actual
signal energy and VAD; no token-time difference at either threshold on
these Base-target cases. Do not extrapolate to other targets or undo the
negative German Tiny-target stress result from the earlier receipt.

## Screening latency (no go for full second encoder)

Measured component wall sums charge both encoders plus the complete draft and
target prefill/decode, and compare with target encoder + scalar prefill/decode.
Model load, full public loop and postprocessing costs excluded. One observed
value per case, shared host, no controlled paired repetitions. Ratios above 1
would mean improvement; no measured case reached break-even.

| Draft | Min / median / max scalar-to-draft elapsed ratio | Modes with optimistic upper bound below 1 |
|---|---|---:|
| Tiny F16 | 0.576 / 0.674 / 0.876 | 16/16 |
| Tiny Q5_1 | 0.441 / 0.760 / 0.881 | 16/16 |

The optimistic upper bound charges target encoder + draft encoder + full
proposal generation but assumes zero target verification cost. On these
measurements even that bound remains below 1 in every mode; optimizing K
alone cannot compensate. Keep production off. Prefer target-resident draft
heads/shared encoder or a cheaper independent draft encoder. The [next local experiment](spec-whisper-bounded-context-20261229.md) reduced
the draft context only; all 240 replay comparisons passed across three runs,
but no case median total speed ratio exceeded 1. Keep production off.
Separate full multi-window/retry/prompt carryover, independent longer
recordings/speakers, fallback, word/DTW timestamps and controlled end-to-end
measurements remain mandatory. No hosted CI or production changes.
