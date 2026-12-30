# SPEC-10/11: validation-only width replay (2026-12-30)

Development diagnostic only. This replays the **real shared C++ cursor/commit**
logic with each frozen validation teacher sequence as a causal oracle. The
trained compact-vocabulary head runs on validation features; the replay
consumes teacher predictions only up to the first rejection, and asserts
exact tokens, EOS and proposal/forward accounting at every width. It does
not run the teacher model or measure latency. Reserved test arrays are
not opened, and no release width is chosen from the held-out results.

German expanded Nano: 9 validation clips, 528 teacher IDs, zero empty or
forbidden drafts. All widths reproduced the complete frozen sequences.

| K | Verifier forwards | Guesses | Accepted | Forwards saved | Submitted rows | Hypothetical fixed/row break-even |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 528 | 0 | 0 | 0.00% | 528 | – |
| 2 | 371 | 355 | 157 | 29.73% | 726 | 1.26 |
| 3 | 322 | 610 | 206 | 39.02% | 932 | 1.96 |
| 4 | 298 | 833 | 230 | 43.56% | 1131 | 2.62 |
| 6 | 286 | 1295 | 242 | 45.83% | 1581 | 4.35 |
| 8 | 277 | 1709 | 251 | 47.54% | 1986 | 5.81 |
| 16 | 276 | 3352 | 252 | 47.73% | 3628 | 12.30 |
| 32 | 276 | 5817 | 252 | 47.73% | 6093 | 22.08 |

The linear diagnostic assumes cost = forwards × fixed cost + submitted
rows × per-row cost. Relative to K=1, saving A forwards with Q submitted
guesses needs fixed/row > (Q−A)/A. This is **not** an estimate of GPU/CPU
latency; real batch kernels, cache effects, draft inference and initialization
costs are not represented. K=16 and K=32 save only one additional forward
versus K=8, at substantially more submitted rows. Prioritize K=2/3/4/8 for
future native development timing on validation clips before freezing a
policy for a fresh independent test. No production changes.

Use the fully validated private extraction/training receipts:

```sh
python tools/cohere_spec_validation_replay.py --manifest FEATURES/manifest.json \
  --training-dir TRAINED --output validation-replay.json
```

| Exact pin | SHA-256 |
|---|---|
| manifest_sha256 | `b07693f53be9af7b00763e840632990d17c5ce7ee9af738d2e14eba5f3be3d77` |
| teacher_sha256 | `190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037` |
| tokenizer_sha256 | `30488ad02516167af1eca5ddd73dd261407de2e77c3fa81d223756c22d45ee33` |
| training_report_sha256 | `a930ddcc803613b755827614078a9e7dcd1fde2147f9db6b6364fbbcc5ca7702` |
| head_sha256 | `bc5f3c149722ec8db77bc92daa40306c51b5e4ff6b21d9dffa961124bab6cb17` |
| weights_sha256 | `5e71de88c84473aab945e5ab58d8a17de47d4b26ec55e2511ebbf85f88cd2014` |
| benchmark_source_sha256 | `a04f0085656dcb717152703e7c4a97c762bd4049ad7bbfcb2d68836d2923581a` |
| cursor_header_sha256 | `5337044aa56fe98d61759134d474ad5621fdfb3026dd14f3e47c441b5c92c508` |
| helper_sha256 | `7e7ae6e2146438515845b4969b1d3c014e8bee90cacc80cb7fa2e5d594822a9e` |
| Aggregate report | `2a8449a4755fb343762fb3516772c6c6a756403a072a06709171e01fb50eee04` |

Compiled helper: Debian C++ 14.2.0; NumPy 2.3.5. Local regression suite
`tests/test_cohere_spec_holdout.py` passed 3/3 tests, including no reserved
test-array reads and correct replay accounting with synthetic exact, wrong
and empty proposals. Code MIT. Teacher Apache-2.0, private derivative head
Apache-2.0/operator-attested rights; German corpus source and attribution
as in the [expanded German audit](cohere-spec-nano-de-expanded-20261230.md).
No weights, audio, tokens or text are published. English extraction reached
272/284 sealed rows; completion is waiting on the same 3 GiB RAM guard.
No additional hosted CI jobs requested.
