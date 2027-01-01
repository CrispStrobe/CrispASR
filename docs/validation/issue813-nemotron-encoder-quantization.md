# #813 encoder-only Q8_0 / Q4_K candidates

**Status:** implementation and controls; hosted qualification pending. This is
not a release model, registry entry, ground-truth accuracy measurement, or
public quantized dispatch.

## Reproducible recipe

Use the verified lossless plain-text GGUF from
`models/convert-nemotron-fa-reference-to-gguf.py`, pin revision
`9c07ef0d53d33916f9ad57ce6765c9c20f4bf8e1`, then build the existing
`crispasr-quantize` target:

```sh
crispasr-quantize reference.gguf encoder-q8_0.gguf q8_0 --threads 4
crispasr-quantize reference.gguf encoder-q4_k.gguf q4_k --threads 4
```

Only `enc.layers.0..31.{attn.w_qkv,attn.out_proj,ffn.net.0,ffn.net.3}.weight`
change type, exactly 128 matrices. Their input widths are multiples of 256.
All other tensors are copied at their original precision and byte contents,
including frontend, pre-encode projection, norms, adapter, CTC, START/END,
tokenizer and the unused perception projection. The Dense/Fusion companion
must remain F32 and is rejected by this quantizer. There are no per-tensor
overrides, importance matrices, row fallbacks or re-quantization for this
recipe. The output metadata records `nemotron-fa-reference.encoder_quantization`
as `encoder-q8_0-v1` or `encoder-q4_k-v1`.

The GGML CPU acoustic loader requires the declared uniform encoder type
and exact eligible matrix shapes. Its ordinary path remains F32-only. The
Original diagnostic executable can explicitly opt in with
`--encoder-candidate`; it checks normal F32-only loading rejects the candidate.
No existing CLI flag, C ABI, or registry entry changes behavior.

## Predeclared test gate

- Check identical logical tensor inventory and shapes, protected raw bytes,
  provenance, count and exact type of 128 matrices; record finite dequantized
  weight differences and file sizes.
- Report serialized rank changes for protected tensors. GGML's writer omits
  trailing singleton extents, so `frontend.fb` can serialize as `[257,128]`
  from `[257,128,1]` while retaining the same GGML extents. Audit the exact
  canonical rank, dtype and bytes. Reject other extent changes.
- Run the same English and Japanese mono 16 kHz PCM and original units through
  native F32 and each candidate, recording end-to-end single-run elapsed time,
  exact IDs/cuts/text/CTC frame count, changed token spans and repairs, coarse,
  refined and final interval differences (MAE, p95, max).
- Require identical text, IDs, cuts, frame count and positive ordered bounded
  intervals; final boundaries must have Q8_0 MAE <= 10 ms and max <= 40 ms,
  Q4_K MAE <= 20 ms and max <= 80 ms versus F32. These are engineering
  tolerances (one/two nominal CTC frames), not ground-truth accuracy. Changes
  to the CTC path are measured, not hidden or required to be zero.
- Retain the report even when a candidate fails. Do not silently relax the
  gate or use a failed candidate in a public dispatch path.

Hosted workflow `issue813 Nemotron reference` runs the full F32 parity gate
first and the additional candidate gate on this branch (or explicit manual
capture flags). No GPU or publication is required. Any further quantized
Hybrid/CLI/ABI enablement needs separate qualification.

The [first hosted run](https://github.com/CrispStrobe/CrispASR/actions/runs/53114602171)
at `901da63729bfa08beb9d29b7e7e6e377ae798598` generated both candidates and
rejected each in the protected-tensor audit at `frontend.fb`. The rank-only
difference stopped the audit before the candidate timing and alignment
checks. The corrected audit has model-free controls and still requires
hosted candidate qualification at the repaired head.
