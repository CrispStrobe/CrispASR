# Larger draft-head corpora, 24 December 2026

**A larger corpus turns the German Nano head from no usable guesses into a
small, repeatable gain: 1.046× total time on 18 unseen speakers, with every
output identical to greedy.** Keep greedy as the default. The baseline is
plain CPU greedy with the tuning features off, as in the
[first pilot](cohere-spec-pilot-20261224.md), on one shared virtual machine.

English Nano and both 2B teachers are not covered yet. The
[machine-readable results](cohere-spec-corpus-de-nano-20261224.json) hold every
epoch, exclusion and measured pair. No audio, transcripts, features or weights
are distributed.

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

## Does more data help?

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

## Head and width selection

The rule, fixed beforehand, was the best total time on 14 validation clips
over two heads and K=3 or 4. K=3 fills one three-row projection tile of the CPU
verifier. K=4 needs a second tile and lost most of the gain.

| Head | K=3 | K=4 |
|---|---:|---:|
| 128 wide, 2 layers | 1.036× | 0.994× |
| 256 wide, 4 layers | 1.036× | 1.011× |

The heads tied at K=3 and the script's name ordering broke the tie. The smaller
head drafts in 6.3 ms instead of 10.3 ms and may do as well.

## Data

German is [Multilingual LibriSpeech](https://openslr.org/94/) (Pratap et al.,
2020), CC BY 4.0, from the pinned
[selection](../../tools/cohere_mls_de_shards.json): no reader or book appears in
two archives and the first pilot's test readers are excluded. The splits hold
5.6 hours, 10.3 minutes and 17.0 minutes after exclusions. The teacher emitted
a token that drafts may not contain on 95 of 1,556 clips, which were excluded:
89 train, 4 validation and 2 test. The result therefore does not cover such
speech.

The test ran on a 4-core Intel Xeon at 2.30 GHz with AVX-512, GCC Release and
no BLAS, from runtime source `59ccab79`. The exported head matched NumPy on all
5,275,970 logits of the first validation clip.

## Open

- Compare with the fastest tuned greedy configuration and on other devices.
- English Nano, then 2B, where the decoder may take a larger share of the time.
- Audiobook speech only. Conversational and noisy speech are untested.
