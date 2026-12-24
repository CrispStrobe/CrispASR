# Cohere Transcribe 2 CPU pilot, 24 December 2026

**Keep the independent heads experimental and greedy decoding on by default.**
The English heads saved about 13% of decoder passes at K=8, but verifying
bad guesses consumed the savings. German Nano never found a usable prefix.
The German 2B head saved one pass in 182. These nine short audiobook
recordings are too few to establish general ASR quality or speed.

The [machine-readable results](cohere-spec-pilot-20261224.json) include
training histories, pins, excluded rows, independent validation checks,
per-call measurements, draft statistics and the earlier failed run.
No audio, transcripts, features, label arrays or weights are distributed.
The existing alignment head has a [separate negative result](cohere-spec-alignment-20261224.md).

## Real decoding at K=8

Each call returns the result of the selected decoder. The greedy and
verified arms shared one resident teacher and started from fresh request
state. Each recording had one warmup pair and three measured pairs in
alternating order. Times sum measured transcribe calls, including the
encoder, draft, verification and any fallback. Model loading is excluded.
Ratio is greedy time divided by verified time. A ratio above one favors the
verified path. The baseline uses plain CPU greedy, with BLAS, decoder flash
attention and graph/step caches off. It does not claim the fastest tuned baseline.

| Teacher | Pairs incl. warmup | Accepted / submitted | Passes / greedy | Greedy s | Verified s | Ratio | Median draft ms | Both arms, word errors / words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EN Nano | 24 | 24/143 | 162/186 | 18.54 | 19.75 | 0.939× | 4.73 | 1/124 (0.81%) |
| EN 2B | 24 | 25/130 | 165/190 | 46.74 | 47.35 | 0.987× | 3.32 | 3/124 (2.42%) |
| DE Nano | 12 | 0/0 | 186/186 | 18.06 | 18.57 | 0.972× | 5.84 | 6/103 (5.83%) |
| DE 2B | 12 | 1/45 | 181/182 | 37.16 | 36.70 | 1.013× | 3.89 | 5/103 (4.85%) |

Proposal and pass counts cover one pass through the corpus without
repeated trials. A pass starts with one committed input and verifies up to
K−1 guesses. Counts include discarded guesses beyond the first correction.
A nonempty draft can produce no proposals if suffix realignment fails.
The 1.3% apparent advantage on German 2B coincided with just one saved
pass and a median decoder ratio below one. This falls within the noise
of a shared CPU and does not justify enabling speculation.

All 72 pairs at K=8 and the 48 exploratory pairs below matched greedy
text, teacher IDs, EOS and token log probabilities exactly. There were
no empty-head fallbacks. For German Nano the draft contained IDs, but
the verifier used only scalar steps. The other three heads submitted
proposals on every clip.

WER counts each reference once. Scoring uses NFKC, Unicode case folding,
curly-to-straight apostrophes and alphanumeric words with internal apostrophes.
There is no number or abbreviation expansion. English text came from
the matching test-clean chapter files. German used the pinned
[MLS test transcripts](https://huggingface.co/datasets/facebook/multilingual_librispeech/blob/2e83e61823b4c47dcbcb1980bb88601274127609/data/mls_german/test/transcripts.txt).
Human text was used only for scoring.

## How many guesses are useful?

This diagnostic replays each saved teacher sequence against its
NumPy-collapsed draft using the same C++ suffix search and rejection logic.
Each cell gives accepted / submitted guesses over the test clips once.
Only the explicitly timed widths in this report ran live. The other
columns estimate counts and say nothing about latency.

| Teacher | K=2 | K=3 | K=4 | K=8 | K=16 | K=32 |
|---|---:|---:|---:|---:|---:|---:|
| EN Nano | 17/30 | 22/50 | 24/67 | 24/143 | 24/248 | 24/345 |
| EN 2B | 16/28 | 20/48 | 23/67 | 25/130 | 25/237 | 25/334 |
| DE Nano | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| DE 2B | 1/7 | 1/14 | 1/21 | 1/45 | 1/93 | 1/150 |

To reproduce, load the checkpoint with `verified_test_checkpoint`, read
each test sample and collapse `reference(c, weights, x).argmax(-1)` with
blank ID `c.vocab_size`. No draft contained a forbidden ID. Call
`core_spec_decode::run` with the first teacher ID, EOS sentinel −1, prompt
length zero and limit `gold.size() + 1 + K`. For each input row j, return
`gold[past+j+1]` or the EOS sentinel if past the sequence end. Only rows
through the first mismatch are consumed. For blocks with proposals,
histogram bin i counts blocks accepting i consecutive guesses before the
correction, bonus or EOS. Omitted trailing bins are zero. The test verified
exact final IDs and EOS. Per-clip pass, acceptance, correction, submitted
and draft length counts also had to agree with every corresponding live run.

### Exploratory follow-up at K=2

After seeing the width replay, we repeated English at K=2 with the same
weights and test clips. This measures the cost of smaller verification
blocks on the pilot. Use new speakers to qualify any width selection rule.

| Teacher | Pairs incl. warmup | Accepted / submitted | Passes / greedy | Greedy s | Verified s | Ratio | Median draft ms | Both arms, word errors / words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EN Nano | 24 | 17/30 | 169/186 | 19.21 | 22.44 | 0.856× | 5.99 | 1/124 (0.81%) |
| EN 2B | 24 | 16/28 | 174/190 | 43.68 | 41.62 | 1.049× | 4.19 | 3/124 (2.42%) |

English 2B reached a 1.049× aggregate ratio in this exploratory
run, while Nano was slower. These timings share the host with other jobs.
Repeat against the fastest tuned baseline in isolation on fresh clips
before treating the 2B difference as a speedup.

## Data and training

We trained four original, separate heads. Each is bound to the exact
Q8_0 GGUF, tokenizer, language and verbatim mode. The official
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
cards and the pinned [cstr 2B](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF/tree/2965d8452a2b9f951439f66bc287ec469a4118af)
and [cstr Nano](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF/tree/9a191d6b52e9f34aeb69411cb801c0ec4931f857)
conversions declare Apache-2.0. Teacher bytes match the registered
[manifest](../../tools/cohere_v2_parity_manifest.json). The third-party
draft checkpoint on [qualification hold](cohere-v2-dedicated-ctc-qualification.md)
was never used. Retain the source notices and review any proposed weight
distribution separately.

- **English** uses [Mini LibriSpeech](https://openslr.org/31/) train-clean-5
  and dev-clean-2, and [LibriSpeech](https://openslr.org/12/) test-clean,
  prepared by Vassil Panayotov with assistance from Daniel Povey, derived
  from LibriVox audiobooks. Before exclusions the three splits had
  128/12/6 clips, 28/12/6 speakers and 1,599.3/106.4/50.4 seconds.
- **German** uses [Multilingual LibriSpeech](https://openslr.org/94/)
  (Pratap, Xu, Sriram, Synnaeve and Collobert, 2020), copyright Facebook,
  Inc. and its affiliates, derived from LibriVox audiobooks. The bounded
  sample from 15 pinned archives had 64/4/3 clips, 8/4/3 speakers and
  913.7/59.9/44.5 seconds, with disjoint speakers and books.
- Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  We selected speaker-disjoint splits before extraction, converted FLAC to
  mono 16 kHz PCM16 WAV and used frozen teacher IDs as labels. Each teacher
  excluded one training clip per language for a forbidden target. German
  Nano also excluded one validation clip. No test recordings were dropped.

| Teacher | Train / val / test | Best epoch | Train IDs | Unseen test IDs / total | Draft edit errors / total | Draft token error |
|---|---:|---:|---:|---:|---:|---:|
| EN Nano | 127/12/6 | 14 | 1,777 | 40/186 | 97/186 | 52.15% |
| EN 2B | 127/12/6 | 14 | 1,772 | 40/190 | 101/190 | 53.16% |
| DE Nano | 63/3/3 | 10 | 1,013 | 27/186 | 161/186 | 86.56% |
| DE 2B | 63/4/3 | 13 | 1,010 | 28/182 | 132/182 | 72.53% |

Train IDs count distinct training targets excluding blank. Unseen counts
are occurrences in the test targets. Every test utterance contained at
least one token absent from training. The small heads had an inherent
coverage limit. The final target decoder can still emit every token.
Broader supervised coverage is the next experiment before additional
device optimization.

Use the [English preparation guide](../cohere-spec-minilibrispeech.md)
with the test partition and `--max-train 128 --max-val 12 --max-test 6`.
For [German preparation](../cohere-spec-corpus.md) use
`--per-train-speaker 8`. Follow the [training recipe](../cohere-spec-draft-training.md)
with PyTorch 2.7.1+cpu, NumPy 2.2.6, one thread, seed 20261224, 14 epochs,
hidden dimension 128, two layers, kernel 7, learning rate 0.001, weight
decay 0.01 and `--compact-vocab`. Training rows and blank determined
the output mapping. Unseen IDs stayed in the validation and test
denominators. Validation token error selected the epoch, with validation CTC loss
breaking ties. The test split stayed out of fitting and checkpoint selection. It was subsequently
used to debug the runtime and explore K, so confirmation requires fresh data.

## Numerical checks and build

The exported full-vocabulary v1 head uses zero weights and a bias of −1024
for classes outside training. The CPU loader verifies each such row before
skipping it and preserves the first constant row to retain ties. The
[first-validation-clip check](../../tools/check_cohere_spec_head.py) compared
all 18,547,820 output logits with NumPy, including those constant rows.
No difference exceeded `5e-5 × (1 + abs(reference))`. The largest absolute
difference was 0.00002289. All 32/31/12/9 collapsed IDs matched in table order.

The initial EN Nano run at `dca07639` returned matching text and IDs but
failed 12/24 comparisons across three clips, with a maximum absolute
token log-probability difference of 0.00201529. We retained the original
0.0001 gate. The repaired CPU graph uses at most three rows per projection
tile to avoid switching the quantized matrix kernel. It evaluates self
attention over the scalar prefix and cross attention one query at a time
to preserve reduction order. A full-width fixture forces five acceptances
and a correction across tiles at K=32. Both teachers also passed K=8/16
correction, silence, blank, wrong-language and invalid-width controls.

The extractor used the #756 probe at `93540b05`, with two threads for
Nano and four/three threads for English/German 2B. Training tools were at
`dca07639`. The [actual CPU benchmark](../cohere-spec-benchmark.md#real-cpu-verification)
used `9578b100` with two threads for Nano and four for 2B, GCC 14.2.0
Release, ggml `78f79429`, native CPU instructions and no BLAS. The host was
a virtualized Linux x86-64 AMD EPYC 9V74. Some jobs ran concurrently on
separate logical CPUs and shared memory bandwidth. Small timing differences
are inconclusive. The pilot measures neither peak memory nor long audio,
GPU performance, batching or production throughput.
