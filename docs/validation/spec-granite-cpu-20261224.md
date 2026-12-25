# SPEC-08 and SPEC-06 · native Granite on CPU, 24 December 2026

**Keep the draft disabled in production.** Repacking reduced median draft time
from 1,686 to 907 ms across the 24 measured calls in each run. Even with this
improvement, every measured cell lost time against scalar greedy. At K=16,
Qwen would need the draft to finish in about 663 ms on JFK and 691 ms on the
German clip to break even. Cohere would need roughly 112 and 143 ms.

[Raw reports](spec-granite-cpu-20261224.json) ·
[Build and measurement procedure](../../tools/spec-granite-ggml/README.md) ·
[Previous four-way comparison](spec-external-cpu-20261224.md)

## Local same-host comparison

> **Correction, 24 December 2026.** The Qwen verifier used here could round
> differently from greedy, and on another clip that changed the output. With the
> [exact verifier](spec-qwen-exact-rows-20261224.md), Granite → Qwen is slower
> than greedy. Do not use the Qwen speed ratios below. Cohere is unaffected.

Four threads on a virtualized AMD EPYC 9V74, Linux x86-64, GCC 14.2.0,
Release, native CPU kernels, no BLAS. The probe comes from #748 at
`61bd511112c87024c244f39537bc07d059f96943` with ggml
`78f79429f4ed1a4051ca880b0c01a543f1e7ebff`. The two sequential runs use the
same target library, models and input hashes. The first uses the initial
[plain ggml draft](https://github.com/CrispStrobe/CrispASR/commit/9c98e5466ee536506fd0a6998cdf8de13f765620).
The second uses [CrispASR's shared weight loader](https://github.com/CrispStrobe/CrispASR/commit/0a32a0fe9299550091013e327d75e33500fde3b8),
which repacked 147 Q8_0 linear weights. The previous cross-host Transformers timings came from
different runs and cannot quantify the native change.

Both runs matched every target ID and EOS in 32/32 comparisons each,
including 8 warmups each. Each cell has three measured pairs. The
first two columns of results give the median of the paired greedy
stage time divided by speculative stage time. The other columns show
the packed run. The budget is the median of greedy decode time minus
verification and tokenization, leaving out the common encoder and
prefill. Times are rounded independently.

| Target | Clip | K | Plain | Packed | Draft ms | Budget ms | Accepted / proposed |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen 1.7B Q4_K | JFK | 8 | 0.776 | 0.891 | 896 | 500 | 60 / 60 |
| Qwen | JFK | 16 | 0.775 | 0.932 | 901 | 663 | 63 / 63 |
| Qwen | DE | 8 | 0.739 | 0.900 | 984 | 550 | 69 / 75 |
| Qwen | DE | 16 | 0.774 | 0.937 | 900 | 691 | 72 / 96 |
| Cohere 2B Q8_0 | JFK | 8 | 0.626 | 0.774 | 909 | 89 | 60 / 60 |
| Cohere | JFK | 16 | 0.621 | 0.782 | 905 | 112 | 63 / 63 |
| Cohere | DE | 8 | 0.627 | 0.779 | 949 | 126 | 84 / 99 |
| Cohere | DE | 16 | 0.635 | 0.782 | 866 | 143 | 90 / 105 |

Acceptance counts were unchanged between runs. Both encoders are charged
in the speculative estimate. The second Qwen prefill used to reset the
shadow comparison is excluded. These short sequential tests cannot
establish production latency, tuned speedup, or WER.

## Intermediate results

The [#754 reference build](https://github.com/CrispStrobe/CrispASR/commit/ba9e624d5c69228d720cf6f4e3212377b2fdc1a4)
linked the external runtime at `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`.
The native reference agreed with IBM Transformers 5.16.0 and CPU PyTorch
and torchaudio 2.7.1 on three repeats per clip after trimming outer
whitespace. The recorded reference used locally cached copies of pinned
Hub files, checked against LFS digests. A second run through the normal
download path reproduced the six matches. The JSON includes both runs
and revision and weight hashes for both checkpoints.

Both versions of the CrispASR graph passed 21 stage comparisons on each
clip against the isolated Q8 reference. The packed build had maximum
absolute feature errors of 0.000033 EN and 0.000021 DE. Its largest
intermediate relative RMS difference was 4.48% at block 13 on EN.
Final logits differed by 0.44% EN and 0.35% DE relative RMS. The
argmax matched on all 132 EN and 139 DE frames. The collapsed CTC IDs
and transcripts matched. These are numerical regression checks on the two
fixed inputs, with thresholds described in the procedure.

## Additional speech

On eight more short test recordings per language, the packed draft matched
IBM on 15/16 and the separate Q8 runtime on 14/16. The two references
agreed on 13/16. The plain loader in the final build gave the same totals
with a different set of disagreements. Specifically, changing the packing
altered one word in EN 1950 and DE 1739. On EN 1675 both versions agreed
with IBM. The JSON retains the three disagreements for inspection. This
measures agreement between implementations, independently of WER.

We replayed all 16 inputs through both targets at K=16. With the original
#748 probe, every run matched the target IDs and EOS. Only 31 of 32 used
real proposals. On German ID 1990 the space before “ändert” encoded as
the normal SentencePiece space (ID 13764), also the decoder start ID.
The adapter correctly rejected that ID and fell back to 82 scalar passes.
The JSON retains this failed coverage check under `additional_targets_before`.

The updated probe encodes that space as the verified byte piece `<0x20>`
(ID 287 on this model). It still rejects start, control and unknown IDs
and requires an exact text round trip. Only this wider test uses the new
target probe. The timing comparisons above share the original one.

On the rerun, **32/32** used proposals with exact target IDs and EOS.
For ID 1990 the verifier accepted 67 of 89 proposals and took 15 passes
to produce the same 82 tokens. The other 31 records had unchanged
counts. These are single runs per input, without a timing claim.

| Target | Usable | Exact IDs and EOS | Accepted / proposed | Corrections |
|---|---:|---:|---:|---:|
| Qwen | 16/16 | 16/16 | 441 / 574 | 15 |
| Cohere | 16/16 | 16/16 | 544 / 722 | 18 |

## Sources and scope

The audio uses [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), converted to
mono 16 kHz PCM16. Comparison inputs are en_us/test row 0, ID 1904,
and de_de/test row 1, ID 1738. The wider diagnostic records the selected
row indexes, IDs, SHA-256 values, and machine-generated transcript
differences. The target benchmark uses the repository's `samples/jfk.wav`
for English. See the procedure for model attribution. No audio, activation
dumps, upstream implementation or weights are distributed here.
