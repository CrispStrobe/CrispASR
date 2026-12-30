# SPEC-10: compact CPU validation and expanded Nano corpus preparation

Qualification-only training tooling, not a production decoding change.
Base source: `f4938480ef0d225c2b5abfa4c8adf95c92f6792e`.
The original [pilot](cohere-spec-pilot-20261224.md) was limited by training
vocabulary coverage and insufficient measured speculative throughput. Do
not relax the gates or promote those checkpoints.

## Validation component

The dense baseline expands (V+1) logits per frame. With compact training
the unused rows are all constant −1024. The opt-in CPU path computes the
log partition including every omitted class, then constructs only the
learned classes, distinct unseen reference classes, and blank. CTC's forward
recurrence only reads reference labels and blank, so no reference label is
dropped or merged; repeated unseen IDs still need a blank. Argmax independently
compares the first omitted teacher ID, preserving full-vocabulary tie ordering.
The existing dense validator remains the default. Floating-point reduction
order differs in general. Checkpoint identity and training receipts record
the opt-in mode; no changed training gradients, native head ABI or test policy.

Reproduce the model-free component run:

```sh
OPENBLAS_NUM_THREADS=1 python tools/benchmark_cohere_spec_compact_validation.py
```

Python 3.12, PyTorch 2.7.1+cpu, NumPy, Intel Xeon Platinum 8573C, one
PyTorch thread, seed 20261230. Two warmup pairs and ten alternating measured
pairs per shape. Each target has 60 IDs including 9 unseen classes.
Initial exploratory timing (other local builds and audio conversions were
running concurrently; not a controlled end-to-end speed claim):

| Full AR vocabulary | Frames | Learned incl. blank | Dense logprob MiB | Compact logprob MiB | Dense median ms | Compact median ms | Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32,000 | 320 | 2,049 | 39.06 | 2.51 | 129.49 | 5.99 | 21.62× |
| 65,536 | 448 | 4,097 | 112.00 | 7.02 | 4,076.12 | 166.93 | 24.42× |
| 65,536 | 480 | 8,193 | 120.00 | 15.02 | 5,074.23 | 458.40 | 11.07× |
| 16,384 (Nano) | 320 | 2,049 | 20.00 | 2.51 | 242.47 | 41.31 | 5.87× |

All 40 timed pairs preserve the full greedy frame IDs and measured CTC
losses (maximum observed absolute loss difference 0 in these shapes).
Tensor sizes are calculated from FP32 shape, not peak memory. This isolates
normalization, CTC and argmax, not the model forward, trainer epoch, inference,
or WER. Repeat on a quiet host before treating timing ratios as stable.

Local Python suite: 65 tests, 61 pass, 4 skipped (native/live gates not
configured for this invocation). Compact fixtures cover unseen and repeated
reference IDs, extreme logit offsets, ties at −1024, full and partial
coverage, and identical best checkpoint and full GGUF on the three-epoch
synthetic case. Repeated all five compact tests after adding the
checkpoint-resume and mode-mismatch control, with the native head test
executable enabled: 5/5 passing. Focused native CMake targets built and
CTest passed 4/4: spec-decode, spec-ctc, cohere-spec-head,
cohere-spec-fingerprint. ggml e91e3ae7eceba8c5f85fe59c43d708e8fae56c92.
No new hosted job.

## Enlarged independent data (preparation only)

The pinned Nano Q8_0 teacher was recovered and verified against the registered
manifest and [Apache-2.0 conversion](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF/tree/9a191d6b52e9f34aeb69411cb801c0ec4931f857):
`190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037`.
The 504,498,240-byte GGUF and corpus sources remain local. Retain all notices
and review derivative rights before distributing weights.

English: publisher CC BY 4.0 [SLR31](https://www.openslr.org/31/) Mini
LibriSpeech and [SLR12](https://www.openslr.org/12/) LibriSpeech test-clean.
All three archives matched publisher MD5 values before unpacking. SHA-256:

- train-clean-5: `47805806c8b15f7549f3c51bd6b7da72ec0128a34d32830c8014a88658c0292d`
- dev-clean-2: `176ec501490eced2d6c1f89f4f0ddc7dfe799e649e5322f8ba49fe3ff50c8012`
- test-clean: `39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23`

Prepare 256/16/12 clip attempt caps, exclude earlier test speakers
61,121,237,260,672,908. This tests a broader training budget than the old
128/12/6 pilot; the training source overlaps the prior pilot intentionally,
not the reserved test readers. Vassil Panayotov/Daniel Povey, LibriVox
attribution and source CC BY 4.0 license retained.

German: pinned [MLS](https://www.openslr.org/94/) CC BY 4.0 repository
revision `2e83e61823b4c47dcbcb1980bb88601274127609`. Select the first
24 train, 6 dev and 8 test pins per split from
[the expanded selection](../../tools/cohere_mls_de_shards.json), before
any teacher inference. All 38 archive sizes and hashes and pinned LICENSE
and README were verified. The source selection excludes the old test
readers and is disjoint by reader and book. Attempt 8 clips per train
reader and 2 per dev/test reader. MLS attribution: Pratap, Xu, Sriram,
Synnaeve and Collobert (2020), copyright Facebook, Inc. and affiliates,
LibriVox audiobooks.

Both prepared audio manifests completed without exclusions; speaker groups
are disjoint in each corpus:

| Language | Train / val / test clips | Train / val / test speakers | Total minutes |
|---|---:|---:|---:|
| EN | 256 / 16 / 12 | 28 / 16 / 12 | 59.48 |
| DE | 192 / 12 / 16 | 24 / 6 / 8 | 52.44 |

Private manifest SHA-256: EN
`116469c7fc860d2ed7f7601423974958eb6cf85ffdab856c2243d31b7600479b`,
DE `6b89eac99c6a794d1ff11cdf6ad5d9ed6b040ed151e70c25a6e306a8d27babf4`.
The actual loaded Nano native CPU identity is 768 encoder features,
16,384 decoder IDs, tokenizer
`30488ad02516167af1eca5ddd73dd261407de2e77c3fa81d223756c22d45ee33`.
DE extraction began and wrote actual frozen-teacher feature archives; the
complete extraction manifest was not yet available at receipt time.
No expanded Nano head trained or held-out quality, native acceptance, WER
or full latency measured by the component experiment. Finish both local
extractions, train with pinned seeds and validation-only selection, compare
against dense validation, and run independent real native decode verification
before any acceleration claim. Do not mix the English and German targets
or activate automatic draft selection yet.
