# SPEC-04 dedicated head qualification (2026-12-23)

**Hold external checkpoint acquisition, conversion, registry and distribution.**
The proposed `conv_2x_l4` path is technically promising but the checkpoint's
commercial/permissive provenance has not been established. This is a gate under
CrispASR's existing licensing policy, not an assertion of infringement.

## Evidence checked

- The upstream [README at `1c86b6e`](https://github.com/hitmannoob/cohere-transcribe-ctc-spec/blob/1c86b6e833a41bdaa6616ff996e61313e7f56a98/README.md#license)
  expressly applies Apache-2.0 to the repository's code and distinguishes the
  Cohere base weights. It does not explicitly grant the same rights for the
  released draft checkpoint. A metadata-only live inspection of the pinned
  [Hugging Face tree](https://huggingface.co/d-s-b/cohere-transcribe-ctc-spec/tree/cc0a8cd81ddbe62cac21aa79defd80fd6aa8ab57)
  found no explicit licence in the card or separate LICENSE file. The file
  `conv_2x_l4_best.pt` (87.5 MB) is advertised with SHA-256
  `2ae23d14fd99e4ed3d397545a9a1439ad12afe2e8d262ece795974e5ca8cf382`;
  upload revision `37d47b56d7808e1673095c53f7a4b0224b045c89`. This is metadata,
  not an independently verified file digest. No checkpoint was downloaded.
- The upstream [training report](https://github.com/hitmannoob/cohere-transcribe-ctc-spec/blob/1c86b6e833a41bdaa6616ff996e61313e7f56a98/REPORT.md)
  reports use of 500 noises from `ashraq/esc50`. That dataset's
  [card](https://huggingface.co/datasets/ashraq/esc50/blob/main/README.md)
  states a non-commercial licence. The original
  [ESC-50 terms](https://github.com/karolpiczak/ESC-50#license) distinguish
  ESC-10's attribution-only subset. The exact augmentation samples and clearance
  are unverified. These facts do not on their own establish the legal status of
  trained weights; obtain explicit provenance and redistribution/commercial use
  confirmation before adopting them.
- Reported architecture: frozen 48-block 2B teacher, normalized 1280-dimensional
  final encoder states before the 1280-to-1024 projection; four 768-wide
  depthwise-separable convolutional blocks with kernel 7 and 2x temporal
  upsampling, approximately 21.9M parameters, AR vocabulary 16,384 plus CTC
  blank 16,384. EN verbatim only; do not assume Nano compatibility. Exact
  tensor names, padding/upsampling and residual/normalization parameter mapping
  still need a cleared, pinned source/reference contract. The pinned
  [config](https://huggingface.co/d-s-b/cohere-transcribe-ctc-spec/blob/cc0a8cd81ddbe62cac21aa79defd80fd6aa8ab57/config.json)
  specifies 21,912,577 parameters and the final normalized encoder tap before
  the decoder projection; matching this tap is a native parity gate.

## Next implementation gates

1. Obtain explicit checkpoint licence, pinned model revision/file SHA-256,
   teacher model permission and augmentation/training data provenance. If
   unavailable, select the independently trained head route below; do not add
   this checkpoint to downloads or the model registry.
2. Define a native optional-head GGUF contract with teacher and tokenizer
   fingerprints, feature stage and dimensions, layer descriptors, blank index,
   mask/upsample rules, finite values and shape checks; test using synthetic
   weights only until an approved checkpoint exists. Keep the existing CTC
   alignment head and normal greedy decode independent.
3. Implement an offline training/reference recipe for an original head with
   teacher-generated IDs from explicitly cleared EN data, initially without
   external noise or using attributable commercial-clear/CC0 or original
   procedural augmentation. Keep dataset provenance, exact splits/dedup,
   checkpoint hashes and reference logits/lengths. Qualify DE and Nano
   independently. No Python runtime is required in the application.
4. Verify native GGUF stage parity (features, lengths/padding, logits, collapse)
   against the reference on real speech and synthetic forms. For an approved
   PyTorch checkpoint, convert offline with safe weights-only loading. Reuse the paired
   shadow benchmark. Proceed to SPEC-05 only if target token/EOS and output
   parity gates pass and draft acceptance plus actual total cost beats tuned
   greedy. Do not equate oracle loop ratios with end-to-end speedup.
