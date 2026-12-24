# Larger draft-head corpora, 24 December 2026

**With larger training corpora, verified speculation is faster than plain greedy
on Nano for unseen speakers: 1.087× total time in English and 1.046× in German,
with every output identical.** Keep greedy as the default. The baseline is
plain CPU greedy with the tuning features off, as in the
[first pilot](cohere-spec-pilot-20261224.md), on one shared virtual machine.

The 2B teachers are not covered yet. The machine-readable results for
[English](cohere-spec-corpus-en-nano-20261224.json) and
[German](cohere-spec-corpus-de-nano-20261224.json) hold every epoch, exclusion
and measured pair. No audio, transcripts, features or weights
are distributed.

## English Nano

The test split was opened once, after the head and width were fixed.
Each of 68 clips had one warmup and three measured pairs, four threads.

| | First pilot | This run |
|---|---:|---:|
| Training clips | 127 | 3,979 from 251 readers |
| Test clips | 6 | 68 from 34 new readers |
| Width | K=8 | K=3 |
| Accepted / submitted | 24/143 | 1,248/1,459 |
| Passes / greedy | 162/186 | 1,198/2,446 |
| Total time ratio | 0.939× | 1.087× |
| Draft token error | 52.15% | 11.94% |
| Both arms, word errors / words | 1/124 | 32/1,663 (1.92%) |

Resampling clips gives a 95% interval of 1.075 to 1.098 for the total ratio.
64 of 68 clips were faster. The median decoder ratio was 1.265×. All 272 pairs
matched greedy text, IDs, EOS and log probabilities exactly. The decoder took
34% of greedy time, so even a free decoder would give about 1.5×.

Learning curve on 80 validation clips from 40 readers, replayed at K=3:

| Head | Training clips | Token error | Unseen / total IDs | Passes | Accepted |
|---|---:|---:|---:|---:|---:|
| 128 wide, 2 layers | 128 | 54.42% | 537/2,804 | 2,517/2,804 | 35% |
| 128 wide, 2 layers | 500 | 32.38% | 182/2,804 | 1,996/2,804 | 64% |
| 128 wide, 2 layers | 1,500 | 19.04% | 57/2,804 | 1,616/2,804 | 77% |
| 128 wide, 2 layers | 3,979 | 11.38% | 22/2,804 | 1,373/2,804 | 85% |
| 256 wide, 4 layers | 3,979 | 10.70% | 22/2,804 | 1,338/2,804 | 86% |

Head and width were chosen on 20 validation clips. The rule was written down
before any English timing: best total time over both heads and K=3, 4, 6 or 8,
with results within 0.005 going to the cheaper head, then the smaller width.

| Head | K=3 | K=4 | K=6 | K=8 |
|---|---:|---:|---:|---:|
| 128 wide, 2 layers | 1.030× | 0.996× | 1.008× | 0.991× |
| 256 wide, 4 layers | 1.049× | 1.015× | 1.029× | 1.002× |

Wider drafts save passes but not time: whole three-row tiles (K=3 and K=6) beat
their neighbours, and K=3 won for both heads.

### Against tuned greedy

Greedy's CPU options, each against the chosen head at K=3 on the same 14
validation clips, three interleaved runs. IDs matched plain greedy throughout.

| Configuration | Total time ratio | Largest log-probability change |
|---|---:|---:|
| Plain greedy | 1.000× | 0 |
| Step cache | 1.001× | 0.018 |
| Graph cache | 1.013× | 0.018 |
| Views and GQA broadcast | 1.021× | 0 |
| Flash attention | 1.003× | 0.029 |
| `KSTEP=4` | 0.979× | 0.018 |
| Step cache, graph cache, views and GQA broadcast | 1.031× | 0.018 |
| Verified speculation, untuned | 1.078× | 0 |

Speculation was about 4.6% faster than the best greedy setup here. That is a
validation result on few clips, not a test result. It covers single-chunk clips
only: on long audio greedy decodes eight chunks at once by default, while
speculation is limited to one chunk, so this says nothing about long audio.
BLAS was not built.

English is [LibriSpeech](https://openslr.org/12/) (Panayotov et al., 2015),
CC BY 4.0: train-clean-100, with validation from dev-clean and test readers
that exclude the pilot's. The splits hold 14.2 hours, 11.9 minutes and 10.7
minutes. 21 of 4,148 clips were excluded, all from training, because the
teacher emitted a token that drafts may not contain.

## German Nano test result

The test split was opened once, after the head and width were fixed.
Each of 70 clips had one warmup and three measured pairs, four threads.

| | First pilot | This run |
|---|---:|---:|
| Training clips / readers | 63 / 8 | 1,351 / 48 |
| Test clips / readers | 3 / 3 | 70 / 18, all new |
| Width | K=8 | K=3 |
| Accepted / submitted | 0/0 | 1,715/2,285 |
| Passes / greedy | 186/186 | 2,405/4,120 |
| Total time ratio | 0.972× | 1.046× |
| Draft token error | 86.56% | 20.51% |
| Both arms, word errors / words | 6/103 | 101/2,254 (4.48%) |

Resampling clips gives a 95% interval of 1.034 to 1.058 for the total ratio.
57 of 70 clips were faster. The median decoder ratio was 1.196×. All 280 pairs
matched greedy text, IDs, EOS and log probabilities exactly. The encoder takes
about two thirds of Nano's time, which bounds any gain from faster decoding.

## German learning curve

Nested subsets of one extraction, scored on 40 validation clips from 11
readers. The first four rows use the pilot's head and recipe.

| Head | Training clips | Token error | Unseen / total IDs | Passes at K=3 | Accepted at K=3 |
|---|---:|---:|---:|---:|---:|
| 128 wide, 2 layers | 64 | 64.81% | 377/2,478 | 2,330/2,478 | 29% |
| 128 wide, 2 layers | 256 | 36.72% | 74/2,478 | 1,888/2,478 | 56% |
| 128 wide, 2 layers | 700 | 25.54% | 29/2,478 | 1,543/2,478 | 69% |
| 128 wide, 2 layers | 1,351 | 19.13% | 20/2,478 | 1,368/2,478 | 77% |
| 256 wide, 2 layers | 1,351 | 17.92% | 20/2,478 | 1,373/2,478 | 77% |
| 256 wide, 4 layers | 1,351 | 16.22% | 20/2,478 | 1,330/2,478 | 79% |

Error was still falling at the largest corpus. The passes come from a replay of
saved teacher IDs through `core_spec_decode::run`. The 4-layer head used
learning rate 0.0005 and weight decay 0.05, the others 0.001 and 0.01.

## German head and width selection

The rule, fixed beforehand, was the best total time on 14 validation clips
over two heads and K=3 or 4. K=3 fills one three-row projection tile of the CPU
verifier. K=4 needs a second tile and lost most of the gain.

| Head | K=3 | K=4 |
|---|---:|---:|
| 128 wide, 2 layers | 1.036× | 0.994× |
| 256 wide, 4 layers | 1.036× | 1.011× |

The heads tied at K=3 and the script's name ordering broke the tie. The smaller
head drafts in 6.3 ms instead of 10.3 ms and may do as well.

## German data

German is [Multilingual LibriSpeech](https://openslr.org/94/) (Pratap et al.,
2020), CC BY 4.0, from the pinned
[selection](../../tools/cohere_mls_de_shards.json): no reader or book appears in
two archives and the first pilot's test readers are excluded. The splits hold
5.6 hours, 10.3 minutes and 17.0 minutes after exclusions. The teacher emitted
a token that drafts may not contain on 95 of 1,556 clips, which were excluded:
89 train, 4 validation and 2 test. The result therefore does not cover such
speech.

## Host

Both tests ran on a 4-core Intel Xeon at 2.30 GHz with AVX-512, GCC Release and
no BLAS, from runtime source `59ccab79`. Each exported head matched NumPy on
every logit of the first validation clip (884,790 English, 5,275,970 German).

## Open

- Long audio against batched greedy, BLAS builds and other devices.
- Speculation combined with views and GQA broadcast.
- 2B, where the decoder may take a larger share of the time.
- Audiobook speech only. Conversational and noisy speech are untested.
