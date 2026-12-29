# SPEC-09 — native Whisper legacy token-timestamp qualification

2026-12-29. Qualification-only; no runtime speculation or hosted job enabled.
The [earlier replay](spec-whisper-replay-20261229.md) established selected IDs,
EOS and window-boundary parity, but reported 40 auxiliary timestamp-ID
mismatches. This follow-up tests their downstream effect instead of assuming
that low probability is sufficient to ignore them.

## Method and provenance

Rebuilt the isolated actual ggml/Whisper decoder probe on Intel Xeon Platinum
8573C, baseline AVX2 with native runtime repack variants, actual ceiling 0/2
verified, four threads. The source parent is `bc7701c5d7032f7505a8256ae9846a185110afe6`,
ggml `e91e3ae7eceba8c5f85fe59c43d708e8fae56c92`; updated probe and runner SHA-256
are retained in the [per-case receipt](spec-whisper-timestamps-20261229.json).
Actual F16 models Tiny.en and Tiny are MIT, downloaded at the same immutable
conversion revision; both entire model file hashes verified. Recovered German
FLEURS 1738 from its pinned CC BY 4.0 data archive: the whole 568,734,559-byte
archive hash `e86b42dfcdef749926cd92135045f87c25966c09e50d01c401adb04ee7d8628f`
matches the published LFS digest. Member `test/10009182821551087671.wav`
converted to PCM16 exactly matches the earlier pinned WAV. The JFK fixture
also matches its pin. No model or audio redistributed.

The probe reconstructs ordinary single-window timestamp segments from the
committed scalar/replay decoder rows (including truncation at result_len,
real timestamp pairs, and audio bounds). It invokes the **actual** native
`whisper_exp_compute_token_level_timestamps` with actual
`get_signal_energy` and native VAD adjustment, resetting timestamp state per
comparison. It compares segment text/bounds and token IDs, t0 and t1 exactly
and rejects unresolved/out-of-bounds times. It runs both legacy default
thresholds (0.01, 0.01) and a zero-threshold stress arm. The runner requires
all 480 original replay records plus the complete postprocess matrix and
returns failure if any default timestamp differs; it retains all stress
differences separately. Seven model-free parser tests, including malformed
and genuinely divergent timestamp receipt controls, pass.

## Result

| Model / language | ISA | Selected IDs/EOS/bounds | Default timestamp | Zero-threshold stress |
|---|---|---:|---:|---:|
| Tiny.en / EN | AVX2 | 80/80 | 40/40 | 40/40 |
| Tiny / EN | AVX2 | 80/80 | 40/40 | 40/40 |
| Tiny / DE | AVX2 | 80/80 | 40/40 | 20/40 |
| Tiny.en / EN | VNNI ceiling | 80/80 | 40/40 | 40/40 |
| Tiny / EN | VNNI ceiling | 80/80 | 40/40 | 40/40 |
| Tiny / DE | VNNI ceiling | 80/80 | 40/40 | 20/40 |
| Total | | **480/480** | **240/240** | **200/240** |

All six oracle prompt and generated-ID sets match the earlier receipt exactly.
The 40 stress failures (both ceilings, German without prior prompt; five K
values × four replay variants per ceiling) are actual token-time differences,
four tokens per case, maximum 3 centiseconds (30 ms). The default threshold
rejects the low-mass auxiliary anchor, so all default times are exact. Zero
thresholds are a diagnostic positive control, not a production configuration
recommendation. Do not mask the raw auxiliary discrepancy or interpret this as
unrestricted timestamp parity. Receipt includes per-case counts, deltas and
affected token times; raw log/full receipt digests for reproducibility.
Timings omitted due concurrent compilation/qualification on the shared worker.

## Remaining gates

Full native `whisper_full` multi-window/retry segmentation and prompt
carryover, language autodetection, silence/repeat/long-audio controls,
callback/grammar/suppression, fallback for beam and sampling, word grouping
and DTW, alternative timestamp thresholds, independent draft cost and actual
end-to-end latency. Fixed-window segment reconstruction is a narrow mirror,
not execution of the complete public transcription loop. No production
speculative decoding, native defaults, public ABI or existing gates changed.
