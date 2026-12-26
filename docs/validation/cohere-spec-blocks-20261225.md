# Faster exact speculation on CPU, 25 December 2026

**Speculation is now 7 to 11% faster than greedy, up from 2 to 9%, and every
output still matches greedy bit for bit.** Total time ratios
on the test sets: 1.10× and 1.11× on English Nano, 1.07× and 1.09× on German
Nano, 1.08× on English 2B. Greedy itself also got about 1.35× (Nano) and 1.6×
(2B) faster on this host from new ggml kernels. The heads are the ones from
[24 December](cohere-spec-corpus-20261224.md), unchanged.

[Machine-readable summaries](cohere-spec-blocks-20261225.json) hold no audio,
transcripts, features or weights.

> **Later the same day** plain decoding got faster again, and the
> [last section](#update-faster-greedy-same-day) has the current figures:
> speculation is 1.07x to 1.11x faster than a greedy that is itself about 1.9x to 2x
> faster than before this work. The pinned ggml now has the kernels.
> On 26 December a faster encoder raised that to
> [1.06x to 1.14x](#update-26-december-faster-encoder), and a better
> [German head](#update-26-december-a-better-german-head) the lowest of these to 1.12x.

## What changed

1. **Realignment.** After a rejection the verifier resumed the draft only at a
   unique longest match and otherwise waited for one. It now takes the nearest
   match, then the last token within three places, then the expected position.
   A wrong guess wastes proposals and never changes output.
2. **Whole blocks per pass.** ggml's packed Q8_0 GEMM rounded differently from
   its GEMV, so drafts were checked at most three rows at a time. The runtime
   now tests the loaded weights once (`src/core/cpu_exact_rows.h`) and uses up to
   16 rows if a block has the same bits as single rows, else three, else one.
   (The last step, one row, was missing until `c6fc70a96`. Without it unpacked
   F16 and F32 weights could have verified three rows with other bits. The
   results here use Q8_0 weights, which were not affected.)
3. **ggml kernels.** The AVX2 GEMM now fuses like GEMV, and AVX-512 VNNI versions
   of both keep the same rounding. This was a separate patch when these runs were
   made; the pinned ggml has it since `92e7167b0`.
4. **K/V cache read in place** on x86. Tokens and log probabilities are
   bit-identical to before.

Target passes on validation, replayed from saved teacher and draft IDs:

| Set | Greedy | K=4 before | K=4 now | K=8 before | K=8 now |
|---|---:|---:|---:|---:|---:|
| English Nano | 2,804 | 1,145 | 928 | 885 | 623 |
| German Nano | 2,478 | 1,189 | 920 | 990 | 685 |
| English 2B | 2,806 | 1,371 | 1,050 | 1,144 | 777 |

## Test results

K=4 was chosen on validation clips for all three sets. Four threads, one warmup
and three measured pairs per clip, with the ggml patch.

| Set | Run | Clips faster | Total time ratio | 95% interval over clips | Decoder ratio |
|---|---:|---:|---:|---:|---:|
| English Nano | 1 | 59/68 | 1.108× | 1.071 to 1.156 | 1.34× |
| English Nano | 2 | 63/68 | 1.103× | 1.085 to 1.119 | 1.40× |
| German Nano | 1 | 62/70 | 1.094× | 1.078 to 1.110 | 1.31× |
| German Nano | 2 | 63/70 | 1.071× | 1.056 to 1.086 | 1.27× |
| English 2B | 1 | 60/68 | 1.081× | 1.065 to 1.097 | 1.57× |

These clips had been used by earlier published runs, so this is not a first look
at them. The realignment rule and K were set on validation only. Intervals cover
clips, not host load. English 2B was timed once.

All 1,376 pairs, warmups included, matched live greedy in text, IDs, EOS and
log probabilities, with no difference in any bit. Word errors are the same as
before: 32 of 1,663 in English for Nano and for 2B, 101 of 2,254 in German.

With the ggml pinned before that, 12 English Nano validation clips gave 1.117× at K=3, 1.074×
at K=4 and 1.026× at K=6, also exact. Use K=3 there.

## The new kernels change greedy slightly

The encoder now rounds differently. Old against new kernels, plain greedy:

| Set | Clips | Clips with a changed token | Clips with a changed word | Test word errors | Time ratio |
|---|---:|---:|---:|---:|---:|
| English Nano | 148 | 3 | 1 | 32 → 32 | 1.36× |
| German Nano | 116 | 0 | 0 | 101 → 101 | 1.35× |
| English 2B | 68 | 2 | 0 | 32 → 32 | 1.60× |

The changed word is a proper name on a validation clip. The other changes are
punctuation or a hyphen. Two English test clips per model therefore left the
frozen teacher tokens, and the benchmark compared with live greedy instead
(`--allow-teacher-drift`, which counts such clips).

Other checks: the unit test `cpu-exact-rows` passes on AVX-512 and on AVX2
builds, and with the pinned ggml, where it finds the difference. Qwen3-ASR 1.7B
had 0 differing rows, including with a cache past 512 positions, and matched
greedy on all 16 external-draft clips, as did Cohere 2B.

## Why two other projects report 2.3× to 4.1×

Their published figures are for a different situation. This is our reading of
their repositories; we did not reproduce their runs.

| | [cohere-transcribe-ctc-spec](https://github.com/hitmannoob/cohere-transcribe-ctc-spec) | [SpecSpeech](https://github.com/yaya-sy/specspeech) | Here |
|---|---|---|---|
| Speedup | 3.4× to 4.1× (H100), 2.8× to 3.0× (L4) | 2.29× (A40) | 1.07× to 1.11× |
| Device | GPU, vLLM, 128 clips at once | GPU, vLLM, continuous batching | 4 CPU cores, one clip |
| Draft width | 16 | 32 | 4 |
| Head training data | 91.8 hours, 7 domains | external Parakeet drafter | 14.2 hours, audiobooks |
| Output against greedy | about 99.6% of normalised texts equal on LibriSpeech | not compared here | every bit equal |

- **A GPU checks 17 tokens for about the price of one.** A CPU pays for each row.
  Four rows now cost 1.2 to 1.55 times one, and before the patch about twice.
- **Decoding is most of their time.** Their L4 figures imply about 83%. Here it is
  31 to 34% for Nano and 21% for 2B, so an infinitely fast decoder could give at
  most about 1.5× and 1.27×.
- **Batching multiplies it.** With one clip at a time on the same H100, their
  median gain is 1.31×.
- **Their head is better.** It was trained on 6.5 times as much and more varied
  speech and has about 5% token error, against 12% for ours.

So on CPU the encoder is the next target. For the decoder: more varied training
data. Gains of 2× or more need a GPU backend with a batched verifier, which
nobody here has built or measured.

## Open

- Long audio against batched greedy, other CPUs, and conversational speech.
- Arm keeps the K/V copies, because it was not measured.
- Greedy stays the default.

## Update: faster greedy, same day

These changes speed up ordinary CPU decoding, with or without a draft head:

| Change | Effect on x86 | Output |
|---|---|---|
| AMX instead of AVX-512 for packed weights | total 1.2x (Nano), 1.07x (2B) | same bits, 332 clips |
| Packed copy of the tied LM head | decoding 1.10x to 1.11x (Nano), 1.06x (2B) | same tokens, 332 clips |
| Encoder convolutions channels-first | total 1.12x to 1.21x (Nano), 1.01x to 1.07x (2B) | 7 of 332 clips change a token |
| One V copy per verification block | decoding with drafts 1.04x to 1.05x | same bits |

The channels-first layout also helps with AVX2 alone (Nano 1.08x). Test word errors
with all of it: 32 of 1,663 for English Nano and 2B, as before, and 100 of 2,254
in German, one fewer.

Old against new, plain greedy, alternating processes on validation clips (three
rounds, best of two runs per clip; "old" is the ggml pinned before, with the
options above off):

| Model | Clips | Old | Now | Ratio per round |
|---|---:|---:|---:|---:|
| Nano | 12 | 5.8 to 5.9 s | 2.9 to 3.3 s | 1.75x to 1.99x |
| 2B | 6 | 8.6 to 9.3 s | 4.1 to 4.5 s | 1.89x to 2.11x |

One pass over all 332 clips, old and new hours apart, gave 1.76x, 1.69x and 1.77x.
With the ggml kernels merged from `cpu-vocoder-kernels` afterwards the same pass took
43.3 s instead of 87.1 (English Nano), 57.6 instead of 111.2 (German Nano) and 75.2
instead of 140.7 (2B): 2.0x, 1.9x and 1.9x. Word errors stayed at 32, 100 and 32.
The tables here were measured before that merge.

Memory grows by about 5% from AMX, plus one more copy of the embedding.

The draft head got faster too. Its argmax over the vocabulary is vectorised and
threaded, and its output layer uses packed Q8_0 weights: median draft time fell
from about 11 to 3 ms per clip. Drafts can differ slightly, transcripts cannot.

Speculation with K=4 on the same test clips, one run each, final code:

| Set | Clips faster | Total time ratio | 95% interval over clips | Decoder ratio |
|---|---:|---:|---:|---:|
| English Nano | 59/68 | 1.107x | 1.083 to 1.132 | 1.33x |
| German Nano | 59/70 | 1.065x | 1.044 to 1.087 | 1.18x |
| English 2B | 57/68 | 1.077x | 1.047 to 1.106 | 1.61x |

All 824 pairs, warmups included, matched live greedy in every bit. Two earlier runs
without the faster head gave 1.027x and 1.068x on English Nano, 1.077x and 1.047x on
German Nano, and 1.088x and 1.085x on English 2B. Only English Nano clearly gained
from it. Read differences of 0.03 as noise.

**Qwen3-ASR 1.7B, Q4_K.** `CRISPASR_QWEN3_ASR_REPACK=1` packs its CPU weights.
Verifying Granite drafts at K=16 then beats greedy, 1.18x in total on 8 clips,
where plain weights lose (0.76x). Greedy itself is no faster and peak memory rises from 1.85 to
3.26 GB, so it is off by default. It passed the exactness check: 0 differing rows
and 32 of 32 clips.

## Update, 26 December: faster encoder

ggml's AMX products, attention and GLU got faster, with the same bits. Decoding is now
a larger part of greedy's time, so the same drafts save more of it. K=4, the same heads
and test clips, one run each:

| Set | Clips faster | Total time ratio | 95% interval over clips | Decoder ratio | Decoding in greedy, before → now |
|---|---:|---:|---:|---:|---:|
| English Nano | 62/68 | 1.141x | 1.112 to 1.171 | 1.38x | 33% → 43% |
| German Nano | 50/70 | 1.062x | 1.028 to 1.097 | 1.17x | 35% → 45% |
| English 2B | 64/68 | 1.133x | 1.112 to 1.154 | 1.61x | 24% → 30% |

All 824 pairs, warmups included, matched live greedy in every bit. English gained 0.03 to
0.06, German nothing. The German head has 51% of its proposals accepted, English Nano 69%
and 2B 59%, so German gains depend on a better head. With one run per set, 0.03 is
within the noise named above; the 2B gain is larger than that.

## Update, 26 December: a better German head

**With three times the training data and a wider head, German gains 1.12x instead of 1.07x.**
Every output still matches greedy.

| | Old head | New head |
|---|---:|---:|
| Training clips / hours | 1,351 / 5.6 | 4,179 / about 17 |
| Training readers | 48 | 90 |
| Hidden size, layers | 256, 4 | 384, 4 |
| Token errors, validation / test | 16.2% / 20.5% | 9.9% / 11.8% |
| Width, chosen on validation | K=4 | K=6 |
| Test, passes / tokens | 5,034 / 12,363 | 3,336 / 12,363 |
| Test, clips faster | 51/70 | 60/70 |
| Test, total time ratio | 1.074x (1.048 to 1.101) | 1.124x (1.093 to 1.155) |
| Test, decoder ratio | 1.18x | 1.36x |

Both heads ran on the same 70 test clips one after the other, 280 pairs each with warmups,
all with the same bits as live greedy. The head and K were fixed on validation before the test
was run once. The clips themselves had been used by earlier runs.

What made the difference, on 40 validation clips (passes for 2,496 tokens; total time ratio of
three runs for the new heads, one for the old):

| Head | K=4 | K=6 | K=8 | Ratio at K=6 |
|---|---:|---:|---:|---:|
| Old, 256 wide | 954 | 792 | | 1.11x |
| New data, 256 wide | 860 | 680 | 603 | 1.14x to 1.15x |
| New data, 384 wide | 816 | 635 | 545 | 1.12x to 1.16x |

In total time the two new heads are equal within the noise. The wider one was taken because its
decoder ratio was better, 1.40x to 1.46x against 1.37x to 1.43x. Its best epoch was the last of
14, so longer training may help. All training data are read audiobooks; conversational speech
was not tested.

## Update, 26 December: a better English head

**The same recipe helps English less: 1.12x, against 1.10x for the old head in the same session.**
On the test clips that difference is within the noise. Every output still matches greedy.

| | Old head | New head |
|---|---:|---:|
| Training clips / hours | 3,979 / 14.2 | 9,955 / 35.4 |
| Training readers | 251 | 251, the same |
| Hidden size, layers | 256, 4 | 384, 4 |
| Token errors, validation / test | 10.7% / 11.9% | 7.9% / 8.6% |
| Width, chosen on validation | K=4 | K=6 |
| Test, passes / tokens | 2,538 / 7,338 | 1,821 / 7,338 |
| Test, clips faster | 58/68 | 63/68 |
| Test, total time ratio | 1.096x (1.066 to 1.124) | 1.119x (1.097 to 1.142) |
| Test, decoder ratio | 1.31x | 1.38x |

Both heads ran on the same 68 test clips one after the other, 272 pairs each with warmups, all
with the same bits as live greedy. The new head against the old one is 1.020x (0.988 to 1.057, 95%
over clips). The head and K were fixed on validation before the test was run once; earlier runs had
used the clips. The old head had 1.141x earlier the same day, so sessions differ by more than the
two heads do.

On validation, 25 clips (1,938 tokens), two runs each in alternating order:

| Head | K=4 | K=6 | K=8 |
|---|---:|---:|---:|
| Old, 256 wide: total time ratio | 1.06x, 1.06x | 1.07x, 1.07x | |
| New, 384 wide: total time ratio | 1.14x, 1.13x | 1.18x, 1.10x | 1.17x, 1.10x |
| Old: passes | 676 | 546 | |
| New: passes | 634 | 490 | 424 |

On all 80 validation clips the new head has 1.142x, 1.171x and 1.161x. A quarter fewer passes than
the old head at its K save little time, because a pass over seven positions costs about 2.5
greedy steps. That cost is the next thing to lower, before more training data. The best epoch was
the eighth of 14, so longer training would not have helped here.

## Update, 26 December: cheaper verification passes

**One pass over seven positions now takes 4 to 11% less time; over whole clips no gain could be
shown.** All bits are unchanged.

For equal bits, attention was computed one position after the other, in separate graph nodes. The
cross-attention now takes all positions in one node, with the positions in the outermost dimension:
ggml then still computes one product per head and position, with the kernel a lone query gets
(`core_attn::attend_rows`). The softmax also divides the heads between the threads now; it had run on one.

Median of 60 calls, Nano Q8_0, 4 threads, AVX-512, last of several builds:

| Clip | One greedy step, old / new | Pass over 7, old / new | Less time |
|---|---:|---:|---:|
| 4.0 s | 1.15 / 1.16 ms | 3.03 / 2.91 ms | 4% |
| 10.8 s | 1.18 / 1.15 ms | 3.15 / 2.83 ms | 10% |
| 23.1 s | 1.29 / 1.21 ms | 3.65 / 3.24 ms | 11% |

All logits of every greedy step have the same checksum in both builds, and all 6,083 checked rows of
the passes equal the greedy rows.

Whole clips: 40 validation clips, K=6, new English head, both builds in one process taking turns,
three counted runs per clip and arm (95% over clips), no token differs:

| | Total time | Decoder |
|---|---:|---:|
| Greedy, old / new | 1.011x (0.981 to 1.044) | 1.013x (0.968 to 1.062) |
| Speculative, old / new | 0.998x (0.954 to 1.037) | 1.037x (0.988 to 1.095) |

The rest of the clip hides it. For the 10.8 s clip the encoder takes about 100 ms, the cross keys and
values and the prompt about 6 ms, and the 40 tokens about 47 ms with greedy decoding. Over 20
validation clips the greedy decoder is 39% of the total time (2,121 of 5,457 ms), so even free decoding
would give no more than 1.64x. Neither cheaper passes nor a better head can bring 2x for Nano on this CPU.
