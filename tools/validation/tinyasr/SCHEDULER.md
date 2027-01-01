# TinyASR CPU scheduler comparison

Both arms use the same ggml CPU weight loader, SSM depthwise convolution,
thread count and full encoder inputs. The arena arm uses a fixed context
and a graph plan. The scheduler arm allocates storage through
`ggml_backend_sched`. The comparison times encoder execution only.

## Reproduce

Follow the [CPU benchmark setup](BENCHMARK.md#reproduce) for the pinned
TinyASR source, Rust compiler flags, converted weights, two packed
references and CMake targets. Keep the two original reference archives.
The third run writes a fresh packed Rust trace and requires a new output
path for it. If you have the archived 15-second reference, omit `--tzf`
to verify and reuse its exact digest. Run from the repository root with `TINYASR_SOURCE` and
`RUSTFLAGS` set as in the setup.

```sh
set -eu
d="$PWD/build/tinyasr"
z=build/tinyasr-graph/tinyasr-zipformer-encoder-diff
k=build/tinyasr-graph/tinyasr-zapformer-encoder-diff
runner=tools/validation/tinyasr/scheduler_bench.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tests/test_tinyasr_scheduler_bench.py -v
python3 "$runner" en-ru-uk --probe "$z" --model "$d/en-ru-uk.gguf" \
    --reference "$d/en-ru-uk-packed-ref.gguf" --output "$d/en-ru-uk.json"
python3 "$runner" ko --probe "$k" --model "$d/ko.gguf" \
    --reference "$d/ko-packed-ref.gguf" --output "$d/ko.json"
python3 "$runner" multispeaker-15s --probe "$z" --model "$d/en-ru-uk.gguf" \
    --tzf "$d/en-ru-uk.tzf" --reference "$d/multispeaker-15s-packed-ref.gguf" \
    --output "$d/multispeaker-15s.json"
```

The longer input is the first 240,000 samples of `samples/multispeaker.wav`
at 16 kHz. The harness verifies the original recording and the prefix
digests before invoking the Rust encoder. It keeps all 746 input rows
and checks 15 layers and the 373-row output. The full 31.5-second
recording exceeds the probe's 750-row input limit.

## Measurement

Each clip starts one warm-up pair and then four measured pairs in
alternating order. Each arm uses a fresh process pinned to the same two
logical CPUs. Both use `--depthwise=ssm --benchmark --verify-repeats`.
Both pin `--attention=materialized` and explicitly select
`--allocator=arena` or `--allocator=sched`.

- Model loading and graph construction have separate timers. Input
  assignment precedes each compute interval. After each of four executions
  the probe compares all layers and the final output to the same frozen
  packed Rust reference. The checks run outside the compute timer.
- A missing stage, incorrect element count or nonfinite metric invalidates
  the comparison. A minimum row cosine below 0.999 or a change in printed
  metrics across executions suppresses paired timing ratios.
- Warm time for one process is the median of executions 1–3. Paired speedup
  is the median of the four arena/scheduler warm time ratios. The receipt
  stores repeated reports by zero-based index in `repeat_indices`.
- Graph bytes include used context bytes plus the scheduler allocation.
  The scheduler's internal backend scratch space contributes to measured
  process peak RSS. The table uses the highest measured RSS per arm.

## Results on 2027-01-01

[Kaggle CPU version 10](cpu-scheduler-20270101.json) completed 120 encoder
executions on a 2.20 GHz Intel Xeon. All 2,240 stage checks passed.
Each clip had one distinct set of printed comparison metrics across both
allocation paths and all repeats. The worker reported no cgroup throttling
during these processes.

| Clip | Allocator | Graph MiB | Peak RSS KiB | Build ms | First ms | Warm ms |
|---|---|---:|---:|---:|---:|---:|
| English, 11 s | Arena | 672.7 | 925,748 | 12.85 | 1,033.92 | 781.02 |
| English, 11 s | Scheduler | 24.4 | 264,596 | 9.58 | 741.50 | 724.36 |
| Korean, 3.255 s | Arena | 188.0 | 441,492 | 10.98 | 350.54 | 268.85 |
| Korean, 3.255 s | Scheduler | 7.8 | 258,828 | 9.56 | 266.38 | 257.75 |
| Multispeaker, 15 s | Arena | 963.8 | 1,227,256 | 13.45 | 1,529.93 | 1,075.93 |
| Multispeaker, 15 s | Scheduler | 41.6 | 286,040 | 9.78 | 1,067.72 | 1,034.04 |

| Clip | Paired speedup | Range over four pairs | Peak RSS reduction | Minimum row cosine |
|---|---:|---:|---:|---:|
| English | 1.080× | 1.029–1.127× | 71.4% | 0.99975592 |
| Korean | 1.044× | 1.038–1.049× | 41.4% | 0.99910283 |
| Multispeaker | 1.041× | 1.035–1.059× | 76.7% | 0.99948770 |

The 11-second English clip had the widest timing spread. Each measured
pair favored the scheduler. These measurements cover the diagnostic
encoder with all outputs retained. They exclude the frontend, decoder
and end-to-end transcription.
