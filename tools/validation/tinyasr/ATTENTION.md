# TinyASR Korean attention comparison

The two paths use the same Korean Zapformer weights, frozen encoder input,
SSM depthwise convolution, CPU scheduler and two threads. The baseline
materializes the attention matrix. The flash path supplies the relative
scores as an F16 additive mask for each head. It keeps the original key
scaling. This compares the full diagnostic encoder on one 3.255-second
clip.

## Reproduce

Use the [CPU benchmark setup](BENCHMARK.md#reproduce) to prepare the
converted Korean pack, packed reference and CPU probe. The runner follows
the [same paired protocol](SCHEDULER.md#measurement) with
`--allocator=sched --depthwise=ssm` on both arms. The runner explicitly
selects `--attention=materialized` or `--attention=flash`.

```sh
set -eu
d="$PWD/build/tinyasr"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 tools/validation/tinyasr/scheduler_bench.py ko --compare-attention \
    --probe build/tinyasr-graph/tinyasr-zapformer-encoder-diff \
    --model "$d/ko.gguf" --reference "$d/ko-packed-ref.gguf" \
    --output "$d/ko-attention.json"
```

## Results on 2027-01-01

[Kaggle CPU version 11](cpu-attention-20270101.json) completed all 960
stage checks on a 2.20 GHz Intel Xeon. Each arm produced repeatable
printed metrics through all 40 executions combined. The materialized
baseline matched all 24 comparison reports in the
[scheduler run](cpu-scheduler-20270101.json).

| Attention | Nodes | Graph bytes | Peak RSS KiB | Build ms | First ms | Warm ms |
|---|---:|---:|---:|---:|---:|---:|
| Materialized | 2,704 | 8,138,784 | 259,004 | 11.16 | 323.39 | 309.90 |
| Flash | 2,566 | 8,088,000 | 258,996 | 10.06 | 324.65 | 301.35 |

The median paired warm speedup was 1.0436×. The four ratios ranged
from 1.0006× to 1.0540×. The first execution was slightly slower with
flash attention and peak RSS was essentially unchanged. The four pairs
describe this fixture and worker.

| Attention | Minimum row cosine | Output minimum cosine | Output RMS error |
|---|---:|---:|---:|
| Materialized | 0.99910283 | 0.99927878 | 0.00068119698 |
| Flash | 0.99910647 | 0.99928188 | 0.00068143575 |

Both paths reached their lowest cosine at layer 22. The F16 relative
mask changed numerical results slightly. All comparisons against the
packed Rust reference remained above the 0.999 threshold. This test
does not measure transcript accuracy or end-to-end speed.
