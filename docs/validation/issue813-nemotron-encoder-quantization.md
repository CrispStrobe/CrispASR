# #813 encoder-only Q8_0 / Q4_K candidates

Both encoder candidates passed the Colab CPU gate on the two
pinned English and Japanese fixtures at `7f9ff142eb3dda9770b8e273a8768e5f309152a8`.
The candidates remain opt-in for the Original diagnostic executable.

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
checks.

## Colab CPU result

The [numeric receipt](issue813-encoder-quantization-colab.json) records 47/47
passing stages at `7f9ff142eb3dda9770b8e273a8768e5f309152a8`, before the
final formatter repair in #841. Both recipes quantized exactly 128
matrices and preserved the dtype and payload bytes of all 454 protected
tensors. The only serialized rank changes were `frontend.fb`
`[257,128,1] → [257,128]` and `end.score.3.weight` `[128,1] → [128]`.
Both F32 GGUFs matched the retained whole-file hashes and per-tensor records.

| Candidate | Fixture | Final endpoint MAE | Maximum | Changed CTC token spans |
|---|---|---:|---:|---:|
| Q8_0 | JFK English | 0.617 ms | 9.222 ms | 1 |
| Q8_0 | FLEURS Japanese | 0.086 ms | 0.242 ms | 0 |
| Q4_K | JFK English | 2.184 ms | 27.420 ms | 3 |
| Q4_K | FLEURS Japanese | 0.822 ms | 7.164 ms | 0 |

Final endpoint MAE and maximum limits were 10 and 40 ms for Q8_0, and 20 and
80 ms for Q4_K. All four comparisons preserved exact text, IDs, cuts and
frame counts, produced positive bounded nonoverlapping intervals, and kept
the same repair flags.

The first Colab attempt ended when the virtual environment's `ensurepip`
subprocess failed. The second built the native targets, then the CTest
`-L unit` filter selected zero alignment cases. Both ended before checkpoint
execution. The final CTest inventory showed the 12 unit cases and three
live cases all labeled `live`. Direct Catch2 selection with `[unit][align]`
registered the 12 expected names and passed all 12. The receipt preserves
both unsuccessful attempt hashes.

Both Original and Hybrid F32 CLI/C ABI checks passed in the #841 build on
both fixtures. The build includes the exact #839 binding source at
`a8301a7f1de095a5bdb304172f494926835c8750`. The Python wrapper mock passed
and all 323 public header exports resolved in the compiled library.
The numerical evidence covers the pinned CPU fixtures and native executable.

## Final hosted result

The [exact-head hosted reference](https://github.com/CrispStrobe/CrispASR/actions/runs/53179709876/job/164680393057)
passed at `c274f30477207e522b00929faef0e1485a82855b`. Each candidate changed
128 encoder matrices and preserved all 454 protected payloads. Maximum interval
drift from native F32 on English and Japanese was 1.964 and 0.623 ms for Q8_0,
and 26.466 and 1.796 ms for Q4_K.

Twelve [platform jobs](https://github.com/CrispStrobe/CrispASR/actions/runs/53179709848/attempts/2)
passed. The [replacement macOS ARM64 Metal build and backend smoke](https://github.com/CrispStrobe/CrispASR/actions/runs/53185777913/job/164699577556)
passed with the same source and commands after GitHub cancelled the queued job
before runner assignment. [PR #841](https://github.com/CrispStrobe/CrispASR/pull/841)
merged as `73abb19868172d0134ad4f5ab604d31fcc2384b1`. The quantized candidates
remain CPU diagnostics. GPU inference and release deployment are unverified.
