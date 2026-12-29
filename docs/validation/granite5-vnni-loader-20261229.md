# Granite Speech 5.0 2B Q4_K: real native loader isolates the layout interaction

2026-12-29 · full model, real mel/encoder/projector, teacher and pipeline
prefill and both native greedy decoder paths. **Not public CLI/Session
qualification, not a production fix, no new hosted job.**

The previous [streamed decoder diagnosis](granite5-vnni-q8-sgemm-20261229.md)
tested packed Q4_K decoder weights. The *current product* loader selectively
packs them on AVX2 but not on VNNI, through
`load_weights_repack_if_faster` / `packed_is_faster`. Consequently the
initial experiment's parity does not extrapolate to the default full graph.

## Exact provenance

Actual checkout CrispASR `469333ec949d7700eabc06ea824da8292309169b`,
ggml `e91e3ae7eceba8c5f85fe59c43d708e8fae56c92`; both direct clones
verified over TLS with the environment's correct CA bundle. GCC 14.2,
Intel Xeon Platinum 8573C, baseline AVX2 Release, shared CPU library,
linked VNNI dispatch variants, `GGML_NATIVE=OFF`, `GGML_BLAS=OFF`,
`GGML_LLAMAFILE=ON`, OpenMP enabled, four threads.

Downloaded the complete published Apache-2.0 Q4_K file at revision
`e1df7d2cabb0ddba9863d7fc90cb6e78e8f19a6d` (4,074,560,192 bytes).
All 61 content ranges verified before assembling the file and independently
checking its SHA-256:
`63324167e3a85a67539a44712aef1a4624882561a939597cc20e1a31e864674d`.
The original reference SHA
`ec91b6de806a1919d41edeb604e0aba8b636f3eadc7a4be487c8bd2ff57d5d84`
and pinned published card were verified. All 40 layer range/tensor hashes
and the entire output-head range receipts also match the complete local
file exactly. No input model, fixture, intermediate array or audio is
committed or redistributed.

The [manual runner](../../tools/ci-heavy/granite5_q8_policy_ab.py) uses the
actual exported `llamafile_sgemm_uses_avx512vnni` from the linked library
in a fresh process, checks flags and variant symbols, the model-load
policy marker, and observed decoder repack counts. It reuses the unchanged
native regression stage executable and original numerical, token and
text criteria. The initial default run lacked the later explicit layout
argument and per-arm count; these counts were independently read from
retained logs. [Default receipt](granite5-vnni-default-loader-20261229.json),
[forced CPU_REPACK receipt](granite5-vnni-forced-packed-loader-20261229.json)
and [summary with exact hashes](granite5-vnni-loader-summary-20261229.json)
retain both successes and failures.

## Results: never promote a passing teacher-only diagnostic

| Actual layout / ISA / hint | Packed decoder Q4_K matrices | Original-input norm | Pipeline norm | Stage + token gate |
|---|---:|---:|---:|---|
| Default AVX2, off | 200 | 1.005751686 | 0.997332691 | Pass |
| Default VNNI, off | 0 | 1.004558497 | 1.004562361 | Pass |
| Default VNNI, on | 0 | **1.016623777** | 0.995838108 | **Fail** |
| Forced packed VNNI, off | 200 | **1.012655539** | 1.004783595 | **Fail** |
| Forced packed VNNI, on | 200 | 1.005751686 | **1.011874408** | **Fail** |

All five executed arms match the original 129 prompt IDs, 27 generated
IDs including EOS in both bucketed and dynamic decoding, and stripped
native text. Each still fails if any stage norm is outside 0.99–1.01 or
cosine below 0.99. The remaining AVX2-on arm was not run: original
execution RAM guard rejected the attempt. No numeric gate or RAM guard
was loosened. The failed off/forced output SHA-256
`7e7d4dccdd217744d8226d405263036d25c267c6abc1943c31e4dcad505e5680`
is exactly the archived failure digest, with the actual full loader.
With the hint on, forced packed original-input logits match AVX2
bit-for-bit, but the live pipeline gate now fails. Also the encoder,
projector and pipeline embeddings are identical across each same-layout
VNNI off/on pair; the change is limited to the decoder as intended.
This proves an interaction of the packed Q4_K and Q8 SGEMM arithmetic,
not an unconditional ISA-wide defect. No single hint configuration
tested so far qualifies both original-input and pipeline logits in the
forced-packed path.

The **unforced** current VNNI loader is the preferred candidate on this
worker: no fallback, both original stage thresholds and exact native
IDs passed. Exploratory whole-stage call times (including loading and
three prefills/two decodes, shared host, one run per case) were 23.24 s
AVX2 default, 19.04 s VNNI default, 40.25 s VNNI with hint, 25.13 s
forced packed VNNI and 25.93 s forced packed with hint. These are not
controlled warm end-to-end benchmark medians or a throughput claim.

## Recommendation

Do **not** enable `CRISPASR_GRANITE_LLM_Q8_SGEMM_FALLBACK=1` in production.
The opt-in test branch remains diagnostic only, and the original main
regression acceptance thresholds remain untouched. Continue to qualify
the current unforced layout on both ISA ceilings with the actual CLI and
renamed-model Session C ABI, on independent EN/DE inputs and another
worker. Avoid reintroducing a global packed-layout default for VNNI
based on isolated benchmarks. Benchmark controlled prefill/decode
separately before evaluating any alternate accumulation scheme.

The explicit local full-file option in the decoder and head diagnostic
runners can now avoid redundant downloads. The new runner's
`--require default-pair` requires both unforced off arms to complete
the requested original tests; `--require policy` requires all
four arms and their positive controls. Diagnostic-only mode cannot
claim production acceptance. The original automated regression and
its strict gate remain unchanged.

## Public build follow-up (same date)

Full Release `crispasr-cli` and `crispasr-lib` targets now built locally;
CLI version 0.8.61, embedded runtime source `469333ec949d7700eabc06ea824da8292309169b`,
shared C ABI library dynamically loaded. The source tree's subsequent
changes are diagnostic tools/docs only. [Build and resource receipt](granite5-public-build-20261229.json).
The full default-pair runner was invoked against both actual ISA ceilings,
with the model/reference SHA checks intact. Both arms failed the unchanged
5 GiB available-RAM preflight **before** stage computation, after their
bounded wait. No CLI/Session model execution or public qualification.
Repeat only on a worker with sufficient headroom; do not lower the guard.
