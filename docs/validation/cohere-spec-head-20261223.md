# Independent CTC draft head validation — 2026-12-23

- [GitHub Actions 51396318134](https://github.com/CrispStrobe/CrispASR/actions/runs/51396318134),
  source branch commit `2711ad08509e8a5de6efa71cdebb621068628e53`, all three jobs
  succeeded. This is the **preceding** revision to the numeric-bound and
  corpus/probe follow-up, not a CI claim for that follow-up.
- Nano and 2B pinned Q8_0 teacher, CPU, samples/jfk.wav: the native independent
  synthetic head was generated from each actual teacher identity. All 4 pairs
  (1 warmup, 3 measured) at K=8 passed exact returned token/logprob/text/EOS
  gates on both models, with zero draft IDs and zero accepted proposals.
  Both jobs passed the C++ fixture and independent NumPy logits/ID parity,
  oracle and alignment CTC regression, and fingerprint tests.
- Synthetic head SHA256 Nano: `22719a1a5dbf66384f222b5f89ca7d4547c7ab257a3e51562f3ae2e2fd3e242c`;
  2B: `51d95efa938f4cdcbafaee8d92ca1d323c04bf76c92b8ad0bbf15638e73d908d`.
  These are all-blank **untrained** models, not reusable quality weights.
- The separate hosted PyTorch 2.7.1 CPU job ran all 14 tests, including a
  real single-epoch CTC train/export on synthetic data and NumPy/PyTorch
  inference comparison; no skip.
- Follow-up local linked tests (manual generic CPU static build of pinned GGML
  `78f79429f4ed1a4051ca880b0c01a543f1e7ebff`): passed self-written scalar
  and independent Python reference fixture plus malformed checkpoint
  rejection. An extreme finite-weight test exposed an RMS overflow assertion
  at generic -O0; native and Python code now reject excessive magnitudes.
  The fixed native test also passed with our translation units instrumented
  by ASan/UBSan; GGML itself was not sanitizer-instrumented and leak detection
  was disabled because LeakSanitizer cannot run under the local sandbox.
- Follow-up local Python tests: benchmarking 11 passed, extraction/probe 10,
  training/reference 13 passed + PyTorch test skipped locally (see hosted
  smoke above), local Mini LibriSpeech preparation 6 passed (synthetic WAV/
  FLAC fixtures only). No corpus, external draft weights, or commercial-rights
  claims inferred from fixtures.

The new workflow additionally verifies the actual native stage API without
producing any training dataset. It still must qualify the latest revision.
None of these smokes measures the quality or speed of a trained head, WER
parity on a corpus, or production speculative decoding. No such claim is made.
