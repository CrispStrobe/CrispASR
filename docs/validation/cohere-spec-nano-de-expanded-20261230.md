# Expanded German Nano head: complete extraction and training, 2026-12-30

Qualification-only work, no production routing or model publication. This
continues the [expanded corpus preparation](cohere-spec-compact-validation-20261230.md),
[exact resumable extraction](cohere-spec-resumable-extraction-20261230.md)
and [default-baseline comparison](cohere-spec-default-baseline-20261230.md).

## Completed German extraction and train

One local native worker resumed from DE row 209 with the unchanged
extractor, model and library identity. All 220 source rows are now sealed;
203 accepted and 17 forbidden-teacher-target exclusions. Full ordinary
feature-manifest validation succeeded (not a subset of the journal).
All 16 reserved test clips survived. The training splits are independent
of the EN journal, so the complete DE split can be trained first without
waiting for EN extraction. EN remains 133/284 at this snapshot (132 accepted,
one forbidden-target exclusion). One worker at a time; original extraction
3 GiB and training 3.5 GiB available-memory guards remain in place.

| Item | DE value |
|---|---:|
| Training clips | 178 |
| Validation clips | 9 |
| Reserved test clips | 16 |
| Total feature frames | 36,359 |
| Total frozen teacher tokens | 11,132 |
| Learned compact classes incl. blank | 1,580 |
| Full teacher vocabulary | 16,384 |
| Epochs completed / selected | 14 / 14 |
| Validation edit operations / target IDs | 230 / 528 |
| Validation ID error rate | 43.5606% |
| Matching prefix IDs / target IDs | 4 / 528 |
| Unseen validation target IDs (occurrences) | 28 |
| Exact validation sequences | 0 / 9 |

The training recipe was fixed before opening the holdout: hidden width
128, two layers, kernel 7, learning rate 0.001, weight decay 0.01, seed
20261224, one CPU thread, compact vocab and compact validation, epoch
checkpoints, PyTorch 2.7.1+cpu, NumPy 2.3.5, Python 3.12.16.
The best validation ID error rate is from epoch 14 (the same predeclared
selection rule as the pilot). Epoch 1 was 523/528 edit operations (99.05%);
this is within-run draft-head validation, not an ASR WER comparison and not
an independent test result. In particular very short matching prefixes
are still a concern for speculative acceptance. No release recommendation.

| Exact SHA-256 pin | Value |
|---|---|
| Teacher GGUF (Apache-2.0) | `190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037` |
| Ordered tokenizer | `30488ad02516167af1eca5ddd73dd261407de2e77c3fa81d223756c22d45ee33` |
| Audio manifest | `6b89eac99c6a794d1ff11cdf6ad5d9ed6b040ed151e70c25a6e306a8d27babf4` |
| Complete features manifest | `b07693f53be9af7b00763e840632990d17c5ce7ee9af738d2e14eba5f3be3d77` |
| Training report | `a930ddcc803613b755827614078a9e7dcd1fde2147f9db6b6364fbbcc5ca7702` |
| Trained head GGUF | `bc5f3c149722ec8db77bc92daa40306c51b5e4ff6b21d9dffa961124bab6cb17` |
| Numeric NPZ | `5e71de88c84473aab945e5ab58d8a17de47d4b26ec55e2511ebbf85f88cd2014` |
| Native probe library | `ee17a7d004df7382cce91844bf1634f52006eb276e2212333e825e6060828729` |

Teacher repository revision `9a191d6b52e9f34aeb69411cb801c0ec4931f857`.
Corpus CC BY 4.0 with pinned MLS source and attribution from the preceding
reference receipt. Head contract Apache-2.0/operator-attested derivative
rights, code MIT. Private head size 9,385,216 bytes. Only aggregated metrics
and digests published here, never audio, transcripts, weights or feature data.

## Completed native head parity, independent ID metrics and WER references

Only the small trained head (not the full teacher) is needed in these
three existing validation tools. Ran each in a separate subprocess with a
1 GiB virtual-address-space limit, one BLAS/OpenMP thread, 180 s timeout and
at least 1.5 GiB available memory before starting. Actual maximum child
RSS across the three tools was 124,608 KiB (122 MiB); native parity alone
87,916 KiB. No full teacher allocation, no relaxed numerical gates and no
change to the extraction/training/real-decoding memory guards. All three
commands completed successfully; publish the exact same private receipts to
the local continuation paths, not the public weights or sample contents.

* Native GGUF head vs NumPy reference, first validation clip: 161 input
  frames, 5,275,970 logits, **0 outside the existing 5e-5 scaled tolerance**;
  maximum absolute error 2.28882e-5, maximum scaled error 5.41891e-6;
  32/32 collapsed IDs exact, nonblank. Probe SHA-256
  `e1c5ba0f3dc7c188e16dc5469d8e4298b22c97b0e4f0542a10401a200930da60`;
  private parity receipt SHA-256
  `d3bdaaea91705034556bbf4496d86c29dd7b2da1f0cb9b0807eeda2970e52106`.
* Independent 16-clip test: 420 edits / 886 frozen teacher IDs (**47.40% ID
  error**), 825 draft tokens, one matching prefix ID, 0 exact sequences,
  zero empty and forbidden drafts. Receipt SHA-256
  `6f5ff0e87ea02f96108b63f9e53add2b81f052a31187901787daa10721d29f23`.
  This is a useful negative result: the expanded head is not yet a strong
  draft despite tensor/ID implementation parity. It does not measure real
  native proposal acceptance, ASR WER, or speed.
* All 16/16 matched MLS human transcripts are now eligible after the full
  manifest verification (no test exclusions). Map SHA-256
  `6b20a803b9b8019ba03a078c48f7d6288dbaceae247dc5212954df8baf12bbf8`;
  exact source/feature/audio/teacher-bound reference receipt SHA-256
  `a3157692cf7d174f9230a4664727cf8bfe4d9e37a6704d4d4fe25a7da3c7d5b6`.
  Actual human WER still requires live three-arm decoding.

## Bounded correctness-only real-decode audit

The existing timing benchmark needs two simultaneously resident contexts
for valid three-arm interleaving. The new `--correctness-only` mode uses
**one context at a time**: run untouched CPU defaults on every eligible
reserved clip, close that native context, then initialize the strict context
and compare ordinary greedy/speculation against the retained default results.
All three actual calls per clip must pass the same frozen token/text,
logprob, EOS, no-recovery and SPEC accounting criteria. Require an exact
pinned independent human reference receipt; no teacher drift, missing clips,
or incomplete WER summary. No repetitions or warmups accepted in this mode;
raw call logs are retained for diagnosis but speed aggregates are omitted,
`evaluation_mode=correctness-only`, `timing_sample=false`, and one resident
context are explicit. Therefore no result from this mode qualifies speed.
The standard timing invocation still requires >=3 pairs plus a warmup and
retains real two-context interleaving and unchanged acceptance criteria.

Use the previous [three-arm command](cohere-spec-default-baseline-20261230.md)
with `--correctness-only` in place of `--warmups 1 --runs 3`. Predeclared
K=2 and K=8, all eligible reserved samples; do not use test results to select
weights or tune a width for release. Local 25/25 focused tests passed
(9 live benchmark controls including compiled mock C ABI with single-context
limit, 4 reference tests, 12 benchmark controls). No new CI jobs or runtime
defaults. Native trained-head parity, held-out ID metrics and the eligible reference
map are complete as above. Actual live WER/correctness are pending; the
full-model memory guard remains enforced.
Full native timing on quiet hardware, further independent languages/modes,
compatibility and explicit enable/opt-out are still SPEC-11 release gates.

## Live German native correctness follow-up (K=2 and K=8)

Completed both predeclared one-resident three-arm audits on all **16/16**
eligible German reserved test clips at each width (96 actual transcribe calls). Untouched native CPU
default startup observed `batch=8`; the strict arm observed `batch=1`.
Same pinned Nano, head, features, references and 4 CPU threads. All returned
frozen IDs, exact text, EOS-accounted SPEC traces and log probabilities
matched both real greedy baselines (maximum absolute logprob error 0).

| Metric | K=2 | K=8 |
|---|---:|---:|
| Eligible clips with exact outcomes | 16 / 16 | 16 / 16 |
| Clips with accepted guesses | 16 / 16 | 16 / 16 |
| Target IDs | 886 | 886 |
| Decoder forwards | 642 | 507 |
| Accepted / submitted guesses | 244 / 612 | 379 / 3,159 |
| Corrections | 368 | 464 |
| Empty-draft fallbacks | 0 | 0 |
| Decoder forwards reduced | 27.54% | 42.78% |
| Word errors / human reference words | 7 / 496 | 7 / 496 |
| WER (all three arms) | 1.4113% | 1.4113% |

Per-clip forward savings at K=2 range 17.82–35.71% (median 28.87%),
at K=8 23.76–64.71% (median 44.53%); every clip at both widths
had actual accepted proposals. This is a more useful draft than the earlier
small German pilot's zero proposals, but distinct test cohorts prevent a
controlled head-to-head generalization. The poor initial-prefix metric does
not imply zero acceptance: actual native suffix realignment is effective.
The private exact report SHA-256 pins are K=2
`3911e178f52ad3221cd1da0c3ae5226ac17d914ea8433469c7dbedf4f1a1f061`
and K=8 `d16be0c021bf9eb7fb01e009a0a22eef734c9aae1fba98e613ed101e4b386262`;
benchmark source SHA-256
`0100c8dcf373bbf6887f0e86b8b86f67fee3cb43f3e0d37915d98d1e631e8f14`.
No timing aggregates: the shared-host K=2 load averages ranged from 5.17
to 8.22 at call start, and the correctness design intentionally runs
sequential contexts. Forward savings are not latency/throughput speedup.
K=2 accepts 39.87% of submitted guesses vs K=8 12.00%; K=8 saves more
forwards but submits over five times as many guesses. Do not select or tune a
release width on this test set; repeated quiet-host default-relative timing
and other release gates remain required. Both correctness audits completed;
English extraction resumed automatically from 133/284 after the reserved
local worker lock was released. No hosted job, weights or inputs published.
