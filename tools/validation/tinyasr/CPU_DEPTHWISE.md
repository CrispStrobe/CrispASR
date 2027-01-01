# TinyASR CPU depthwise convolution

This experiment compares the SSM encoder convolution with the channel-major
CPU operation also used in GigaAM. The SSM path pads and transposes the
input for `ggml_ssm_conv`. The CPU path processes contiguous groups of
64 channels and applies zero padding within the kernel. Both use the same
weights, input, edge scaling and precision.

## Reproduce

Use the [encoder setup and frozen inputs](DEFAULTS.md#reproduce). The
runner checks each SSM stage against the printed metrics recorded in
[version 12](cpu-defaults-20270101.json). This is a strict reproduction
test. A different CPU or compiler can change the printed values.

```sh
set -eu
d="$PWD/build/tinyasr"
z=build/tinyasr-graph/tinyasr-zipformer-encoder-diff
k=build/tinyasr-graph/tinyasr-zapformer-encoder-diff
runner=tools/validation/tinyasr/scheduler_bench.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 "$runner" en-ru-uk --compare-cpu-depthwise --probe "$z" --model "$d/en-ru-uk.gguf" \
    --reference "$d/en-ru-uk-packed-ref.gguf" --output "$d/depthwise-en.json"
python3 "$runner" ko --compare-cpu-depthwise --probe "$k" --model "$d/ko.gguf" \
    --reference "$d/ko-packed-ref.gguf" --output "$d/depthwise-ko.json"
python3 "$runner" multispeaker-15s --compare-cpu-depthwise --probe "$z" --model "$d/en-ru-uk.gguf" \
    --reference "$d/multispeaker-15s-packed-ref.gguf" --output "$d/depthwise-15s.json"
```

The [paired protocol](SCHEDULER.md#measurement) uses
`--allocator=sched --attention=materialized --benchmark --verify-repeats`
in both arms. Only `--depthwise=ssm` versus `--depthwise=cpu` changes.
Each process runs four full encoder executions and checks every layer and
the final output against the packed Rust trace after each execution.

The CPU arm reports the frame kernel selected by
[`best_frame()`](../../../src/core/cpu_depthwise_conv1d.h). On x86 with
GCC or Clang it prefers AVX-512F, then AVX2 with FMA. The fallback is
portable C++. These are encoder-only measurements with the intermediate
outputs retained for verification.

## Results on 2027-01-01

[Kaggle CPU version 13](cpu-depthwise-20270101.json) ran on a 2.20 GHz
Intel Xeon with AVX2 and FMA. The worker did not advertise AVX-512F.
Every candidate process reported `avx2_fma`. The two logical CPUs
corresponded to distinct reported cores and the worker reported no cgroup
throttling during the probes.

All 2,240 stage checks passed across 120 encoder executions. Every printed
SSM metric matched version 12. Both arms produced repeatable results and
the minimum row cosine matched at each layer to the printed precision.
The receipt records small differences in RMS and maximum absolute error.

| Clip | Depthwise | Nodes | Graph bytes | Peak RSS KiB | First ms | Warm ms |
|---|---|---:|---:|---:|---:|---:|
| English, 11 s | SSM | 3,070 | 25,603,504 | 264,740 | 840.09 | 817.63 |
| English, 11 s | CPU | 2,770 | 25,493,104 | 264,552 | 842.55 | 785.81 |
| Korean, 3.255 s | SSM | 2,704 | 8,138,784 | 258,996 | 310.96 | 297.15 |
| Korean, 3.255 s | CPU | 2,649 | 8,118,544 | 259,148 | 302.76 | 292.97 |
| Multispeaker, 15 s | SSM | 3,070 | 43,645,104 | 285,692 | 1,201.69 | 1,172.82 |
| Multispeaker, 15 s | CPU | 2,770 | 43,534,704 | 285,840 | 1,158.25 | 1,131.12 |

| Clip | Paired warm speedup | Range over four pairs | Minimum row cosine |
|---|---:|---:|---:|
| English | 1.0450× | 0.9835–1.1189× | 0.99975592 |
| Korean | 1.0140× | 1.0046–1.0314× | 0.99910283 |
| Multispeaker | 1.0368× | 1.0221–1.1050× | 0.99948770 |

The CPU path was faster in 11 of the 12 measured warm pairs. The
11-second clip had one slower warm pair and a slightly slower first
execution. Peak RSS changed by less than 0.1% in each case. The results
cover the AVX2 with FMA implementation on this worker. Other CPU
dispatch paths and end-to-end transcription speed remain unmeasured.
