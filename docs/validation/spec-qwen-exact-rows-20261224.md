# Exact Qwen verification rows on CPU, 24 December 2026

**Qwen's CPU verifier now returns the same logits as one-row greedy, bit for bit.
Speculation with a native Granite draft is slower than greedy as a result.**
Normal Qwen transcription does not use this path and is unchanged.

## The failure

The [Granite CI run](https://github.com/CrispStrobe/CrispASR/actions/runs/51594572933)
on #756 replayed 32 clips at K=16. On English FLEURS ID 1846 the Qwen output did
not match greedy, although all 29 proposals were accepted. The same check failed
the same way on a 4-core Xeon with AVX-512.

Two ggml CPU choices depend on how many rows run together:

1. Repacked weights switch from GEMV to GEMM at four activation rows. The two
   round differently, by up to 1.55 in a logit after 28 layers.
2. Attention splits a lone query across threads once the cache holds 512 keys,
   but never splits a block of queries. Past that point even two rows differ.

## The fix

`qwen3_asr_run_llm_kv_rows` runs at most three rows per graph on CPU and gives
each row its own maskless attention query, the shape greedy uses. GPU backends
keep the single block. `check_targets.py` now also requires 96 fixed rows around
position 512 to match one-row greedy exactly:

| Verifier | Rows that differ |
|---|---:|
| Before | 85/96 |
| Three-row limit only | 63/96 |
| Three-row limit and one query per row | 0/96 |

Every logit also matched on the 16 FLEURS clips at K=2, 3, 5 and 16, on a
48-second clip with one to four threads, and on three clips in an AVX2 build.
All 32 target replays passed with real proposals. Arm was not tested. There, or with other quantizations, matrix kernels
may group two or three rows differently.

## Cost

Granite → Qwen 1.7B Q4_K, four threads, same process, medians of three
interleaved pairs per cell. Ratios follow the
[existing definition](../spec-external.md) and charge the whole draft. The last
column leaves out the draft, as a bound for any cheaper one.

| Clip | K | Before | Exact | Exact, free draft |
|---|---:|---:|---:|---:|
| JFK | 3 | 0.953× | 0.900× | 1.099× |
| JFK | 8 | 1.066× | 0.921× | 1.136× |
| JFK | 16 | 1.105× | 0.903× | 1.101× |
| DE 1738 | 3 | 0.986× | 0.926× | 1.123× |
| DE 1738 | 8 | 1.053× | 0.940× | 1.127× |
| DE 1738 | 16 | 1.128× | 0.857× | 1.023× |

Two clips on one shared virtual machine cannot establish production speed. They
do show that the earlier gains came from the inexact kernels. Larger widths no
longer help, because every three rows cost a graph. Qwen would need a much
cheaper draft, or batched projections with separate attention queries.
