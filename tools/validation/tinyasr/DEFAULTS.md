# TinyASR CPU encoder defaults and fused softmax

The encoder diagnostic defaults to SSM depthwise convolution, the CPU
scheduler and materialized relative attention. The candidate adds the
F32 relative bias inside `ggml_soft_max_ext`. This comparison uses the
same expanded weights, encoder inputs, precision and threads in both arms.

## Reproduce

Use the [CPU benchmark setup](BENCHMARK.md#reproduce) for the converted
weights, pinned packed references and CMake targets. Use the existing
[15-second archive](SCHEDULER.md#reproduce) from the scheduler experiment.
The commands below use the three archived references without recapture.

```sh
set -eu
d="$PWD/build/tinyasr"
z=build/tinyasr-graph/tinyasr-zipformer-encoder-diff
k=build/tinyasr-graph/tinyasr-zapformer-encoder-diff
runner=tools/validation/tinyasr/scheduler_bench.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tests/test_tinyasr_bench.py -v
python3 tests/test_tinyasr_scheduler_bench.py -v
python3 "$runner" en-ru-uk --compare-softmax --probe "$z" --model "$d/en-ru-uk.gguf" \
    --reference "$d/en-ru-uk-packed-ref.gguf" --output "$d/defaults-en.json"
python3 "$runner" ko --compare-softmax --probe "$k" --model "$d/ko.gguf" \
    --reference "$d/ko-packed-ref.gguf" --output "$d/defaults-ko.json"
python3 "$runner" multispeaker-15s --compare-softmax --probe "$z" --model "$d/en-ru-uk.gguf" \
    --reference "$d/multispeaker-15s-packed-ref.gguf" --output "$d/defaults-15s.json"
```

## Controls

Each clip first runs the probe without flags and then with
`--depthwise=ssm --allocator=sched --attention=materialized`. All printed
stage metrics must match. The two shorter clips also exercise
`--depthwise=taps --allocator=arena --attention=materialized`. The
per-tap graph can exceed the old 1.5 GiB arena on the longer clip.
The Korean clip checks the independent `--attention=flash` override.

The [paired protocol](SCHEDULER.md#measurement) uses
`--benchmark --verify-repeats` alone for the default and adds
`--attention=fused-softmax` for the candidate. All default executions
must reproduce the unflagged stage metrics. The runner checks every layer
and the encoder output on all four executions of each process. Timing
excludes reference checks, the frontend, decoder and file transcription.

## Results on 2027-01-01

[Kaggle CPU version 12](cpu-defaults-20270101.json) passed all 2,416
stage checks on a 2.20 GHz Intel Xeon. The 120 benchmark executions
accounted for 2,240 checks. Nine single-execution controls added 176.
The worker reported no cgroup throttling in the measured processes.

Every printed stage metric matched across the unflagged command, explicit
SSM and scheduler options, the benchmark default and fused softmax. They
also matched the [version 10 scheduler results](cpu-scheduler-20270101.json).
The legacy override reproduced the [version 9 per-tap results](cpu-pairs-20270101.json)
on both short clips. The Korean flash override matched
[version 11](cpu-attention-20270101.json).

| Clip | Attention | Nodes | Graph bytes | Peak RSS KiB | First ms | Warm ms |
|---|---|---:|---:|---:|---:|---:|
| English, 11 s | Default | 3,070 | 25,603,504 | 264,708 | 838.28 | 817.99 |
| English, 11 s | Fused | 3,055 | 25,597,984 | 264,636 | 841.50 | 812.95 |
| Korean, 3.255 s | Default | 2,704 | 8,138,784 | 259,140 | 308.75 | 297.29 |
| Korean, 3.255 s | Fused | 2,681 | 8,130,320 | 259,064 | 307.51 | 296.63 |
| Multispeaker, 15 s | Default | 3,070 | 43,645,104 | 285,784 | 1,208.38 | 1,180.86 |
| Multispeaker, 15 s | Fused | 3,055 | 43,639,584 | 285,828 | 1,205.41 | 1,182.25 |

| Clip | Default / fused warm time | Range over four pairs | Minimum row cosine |
|---|---:|---:|---:|
| English | 1.0028× | 0.9606–1.0312× | 0.99975592 |
| Korean | 1.0022× | 0.9318–1.0034× | 0.99910283 |
| Multispeaker | 1.0005× | 0.9878–1.0263× | 0.99948770 |

Every timing range crossed 1.0. Fusing the bias removed one graph node
per layer with little effect on peak process memory. The measurements
support retaining materialized attention as the diagnostic default.
