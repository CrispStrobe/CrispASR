# Expanded English Nano: extraction, training and qualification (2026-12-30)

Completion of the [resumable extraction lane](cohere-spec-resumable-extraction-20261230.md)
and the [German expanded head](cohere-spec-nano-de-expanded-20261230.md).
All 284 EN input rows are sealed: 283 usable, one excluded under the unchanged
forbidden-teacher-target policy. All 12 reserved test clips survived. The
complete feature manifest was validated against the original pinned extraction
inputs. No test-based checkpoint selection or model publication.

| Metric | Value |
|---|---:|
| Train / validation / reserved test clips | 255 / 16 / 12 |
| Feature frames / frozen teacher IDs | 44,552 / 13,822 |
| Compact classes including blank | 2,601 |
| Completed / selected epoch | 14 / 10 |
| Selected val ID error | 254 / 613 (41.4356%) |
| Selected val unseen target IDs | 81 |
| Native head parity | 3,473,620 logits, 0 outside tolerance |
| Native collapsed val IDs | 31 / 31 exact |
| Native head max abs / scaled error | 1.9073486e-05 / 4.8612269e-06 |
| Independent draft ID error | 250 / 558 (44.8029%) |
| Independent prefix IDs | 34 / 558 |
| Independent exact / empty / forbidden | 0 / 0 / 0 |
| Human WER reference clips bound | 12 / 12 |

Training used the predeclared Apache-2.0 head contract and the same fixed
CPU recipe as DE: hidden 128, two layers, kernel 7, learning rate 0.001,
weight decay 0.01, seed 20261224, one thread, compact vocab and validation;
14 epochs, best validation ID error at epoch 10. Training ID errors are
not ASR WER. The head is a draft and still has imperfect independent IDs.

## Validation-only real-cursor replay

16 English validation clips, 613 frozen teacher IDs. All eight widths
reproduce the exact teacher sequence and EOS; no empty or forbidden drafts.
The C++ verifier cursor uses an oracle instead of teacher execution, so
these counts are diagnostic, not measured speed. No test arrays are read
by the replay.

| K | Forwards | Proposed | Accepted | Forwards saved | Submitted rows |
|---:|---:|---:|---:|---:|---:|
| 1 | 613 | 0 | 0 | 0.00% | 613 |
| 2 | 432 | 414 | 181 | 29.53% | 846 |
| 3 | 379 | 707 | 234 | 38.17% | 1086 |
| 4 | 350 | 964 | 263 | 42.90% | 1314 |
| 6 | 330 | 1449 | 283 | 46.17% | 1779 |
| 8 | 323 | 1894 | 290 | 47.31% | 2217 |
| 16 | 318 | 3392 | 295 | 48.12% | 3710 |
| 32 | 318 | 5452 | 295 | 48.12% | 5770 |

K3/4 are predeclared for real three-arm independent EN correctness,
not selected as release widths. On DE, a separate explicit development
validation mode binds the trained head, source audio manifest, val feature
and PCM hashes, and exact frozen IDs; it never opens test WAVs or arrays.
Correctness-only development runs require all three arms, exact text, EOS
and bounded log probability error, single resident context, no human test
references or timing aggregates. Normal development timing still requires
three measured pairs, one warmup, two resident contexts and explicit defaults.
The original held-out correctness mode still requires its pinned reference
receipt; no existing gate relaxed. No new GH job definition.

## Exact provenance

| SHA-256 pin | Value |
|---|---|
| Teacher GGUF | `190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037` |
| Ordered tokenizer | `30488ad02516167af1eca5ddd73dd261407de2e77c3fa81d223756c22d45ee33` |
| Audio manifest | `116469c7fc860d2ed7f7601423974958eb6cf85ffdab856c2243d31b7600479b` |
| Feature manifest | `b245a76d04e9a36ab2e2301ba9bb32d53fccfae353cb75e573b3962cbeae5558` |
| Training report | `4761f7c028c0a1c775cf5d7be5c07e8a20b49b0b395f5b6359b113a79c2f8a85` |
| Head GGUF | `e85fb67b05d062ac8b287869c909c103e1abc66b82ff00a19f1244c7856d5bfb` |
| Numeric NPZ | `d9af545a8c28411579a3132bda0fc9cac825c99f84f40836d34df0f0f848243e` |
| Head parity receipt | `ed1edec1b9d6489700aaa14acf05a9416b9439718c59ed4b7a5575173cc0e068` |
| Independent ID receipt | `f7e7ada9ae8397a370e1cd143b5c3f97cb3081474e83c75067c34c01e5b7216c` |
| Validation replay receipt | `a0ae99dad52359a1c509d29e451e545108eefcd20e0dbae06fff628dc018b3f4` |
| Human reference receipt | `bea94706d40bb2c31077721d898a5e057cfddcfb2dcc87dfc793590f4a5ed758` |
| Human reference map | `81bf8e49d627537e6d4f4b0d0f8d302eb943ec714b778196ead91b9b03aef0ee` |
| LibriSpeech test-clean source | `39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23` |

Teacher Nano Q8_0 revision `9a191d6b52e9f34aeb69411cb801c0ec4931f857`,
Apache-2.0. Private trained head Apache-2.0/operator-attested derivative rights.
LibriSpeech OpenSLR SLR12, Vassil Panayotov et al., derived from LibriVox
audiobooks, CC BY 4.0, [license](https://creativecommons.org/licenses/by/4.0/).
Only aggregates/digests in Git; no audio, source text, features, weights or IDs.
Python 3.12.16; PyTorch 2.7.1+cpu; NumPy 2.3.5. Native library SHA256
`ee17a7d004df7382cce91844bf1634f52006eb276e2212333e825e6060828729`,
source `f4938480ef0d225c2b5abfa4c8adf95c92f6792e`. All pre-existing
extraction/training/native correctness memory guards retained.


## Independent native English K3/K4 correctness

On the frozen 12-clip EN holdout both predefined widths completed the
full three-arm single-resident audit (72 actual transcribe calls total).
Untouched CPU defaults observed batch=8; the strict arm batch=1. All
clips match exact frozen IDs, text, EOS, SPEC accounting and logprobs,
with no teacher drift, missing clips or recovery. Both native greedy
baselines and SPEC have identical human WER (3 errors/377 words).

| Metric | K=3 | K=4 |
|---|---:|---:|
| Exact clips | 12/12 | 12/12 |
| Teacher IDs | 558 | 558 |
| Decoder forwards | 344 | 323 |
| Accepted / submitted guesses | 214 / 666 | 235 / 927 |
| Corrections | 257 | 270 |
| Empty-draft fallback | 0 | 0 |
| Forward reduction | 38.35% | 42.11% |
| Human WER (all arms) | 0.7958% | 0.7958% |
| Maximum logprob error vs both baselines | 0.0 | 0.0 |

Exact private report SHA-256 pins:
- K=3: `f4009524539763f1fe3ade39e4c7cf7a1296e36cee0a337bbfb51c5fa93f9655`
- K=4: `b85a670b5a83869b40ee27deb7e0ce9dddeb8f11fe4da0671881ee9d48705186`


Source of native benchmark: `7c7214058170c7fec471dca0a18e8c6e55222cf95aabcff67cf8ebec4767b217`.
These are correctness-only forward-count savings, not runtime speedup.
Do not optimize a release width or head against this reserved cohort.
Future validation-only timing must compare actual costs against tuned
default decoding on quiet hardware, then freeze a policy for new
independent qualification. No production enablement.


## German development-validation K3/K4

The new validation-only native mode completed both predefined widths
on all nine eligible DE validation clips (three excluded val inputs
remain excluded under the existing extraction policy). All 54 actual
three-arm calls match the complete frozen teacher IDs, text, EOS and
logprobs. No independent test WAV, feature array or reference opened by
these development runs.

| Metric | K=3 | K=4 |
|---|---:|---:|
| Exact clips | 9/9 | 9/9 |
| Teacher IDs | 528 | 528 |
| Decoder forwards | 321 | 298 |
| Accepted / submitted guesses | 207 / 609 | 230 / 837 |
| Corrections | 226 | 242 |
| Forward reduction | 39.20% | 43.56% |
| Maximum logprob error vs both baselines | 0.0 | 0.0 |

Exact private report SHA-256 pins:
- K=3: `97123b72f784438d852344907ef57af8aaac15408214bada7f75a1643102c43a`
- K=4: `82cc26b174ad7e649752def15fe7c911d17c2a50ff6daa0d9a6784880a76909d`


The earlier validation oracle forecast 322/298 forwards and 610/833
proposals at K3/K4; actual native counts are 321/298 and 609/837.
Thus even on matching validation clips the oracle accounting is an
approximation to actual proposals, not a latency or exact acceptance
claim. Both actual modes are correctness-only; no WER from the
validation split, no runtime timing aggregates, no production routing.
Model-free native mock suite 10/10 passed (including no test reads,
one resident context, mismatched digest and incompatible flags).
