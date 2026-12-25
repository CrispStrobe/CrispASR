# SPEC-03 · Cohere alignment CTC on CPU, 24 December 2026

**Reject the existing alignment head as a K=8 draft source on these
inputs.** Across both model sizes, languages and word timing settings,
no draft tokens reached verification. The verifier still needed one
forward per output token. Each run also paid for CTC collapse and
retokenization.

All 32 paired checks passed, including eight warmups. Every replay
matched greedy IDs and EOS. Returned text, token IDs, word times and
token log probabilities matched exactly across arms.
Both models produced 26 English and 36 German tokens
regardless of the timestamp setting. When requested, each arm returned
22 English and 20 German word intervals. This extends the
[earlier JFK measurement](cohere-v2-spec-cpu-20261223.md) to a second
language and both timestamp settings. It covers two short clips only.

## Measurements

Each row covers one warmup and three measured baseline/shadow pairs
in a resident CPU context. Counts are per call and were identical on
all repeats. Times are medians over the three measured pairs, in ms.
The encoder delta subtracts baseline from shadow within each pair.
Word timing uses the default boundary refinement when enabled.

| Q8_0 | Clip | Word timing | Target IDs | Draft IDs | Forwards | Baseline call | Encoder delta | Draft | Greedy loop | Replay | Adjusted ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2B | EN | off | 26 | 80 | 26 | 4953 | -133 | 4.72 | 203.9 | 184.8 | 0.984 |
| 2B | EN | on | 26 | 80 | 26 | 4872 | +38 | 4.95 | 213.2 | 208.9 | 0.847 |
| 2B | DE | off | 36 | 91 | 36 | 4653 | +117 | 3.56 | 268.3 | 256.3 | 0.696 |
| 2B | DE | on | 36 | 91 | 36 | 5263 | -84 | 3.96 | 288.2 | 307.6 | 0.783 |
| Nano | EN | off | 26 | 2 | 26 | 1751 | -75 | 3.23 | 142.4 | 130.2 | 1.023 |
| Nano | EN | on | 26 | 2 | 26 | 1781 | -11 | 3.18 | 173.2 | 183.6 | 1.007 |
| Nano | DE | off | 36 | 10 | 36 | 2478 | +414 | 8.23 | 525.4 | 330.6 | 1.187 |
| Nano | DE | on | 36 | 10 | 36 | 5180 | +45 | 6.09 | 744.8 | 653.4 | 1.172 |

The adjusted ratio is the median of greedy-loop time divided by
replay time plus collapse and retokenization time plus the positive
part of the encoder delta. Prefill and production confidence extraction
are excluded. The host was shared and the encoder delta was noisy.
Ratios near or above one cannot establish a speedup when no passes
were saved. The [pair data](cohere-spec-alignment-20261224.json)
include both encoder times, word counts, per-pair parity, raw report
digests and the unadjusted loop ratios. Replaying the
[benchmark](../../tools/benchmark_cohere_spec.py) checks against the
original arm logs reproduced every assessment and summary.

## Why the verifier stayed scalar

An independent projection of the same model's intermediate features
already produced unusable labels before target BPE. On JFK, Nano chose
CTC ID 8834 (διαίτε) for every frame. On German it chose that ID for
116 of 140 frames. Both 2B paths began with the same unrelated pieces
`▁defend` and `▁signor`. Ordinary punctuation also differed. Each
greedy transcript had four Unicode punctuation marks and all four
collapsed strings had none. Restoring punctuation alone cannot fix
these lexical differences.

| Model | Clip | Frames | Blank winners | Distinct nonblank winners | Collapsed labels | Retokenized IDs |
|---|---|---:|---:|---:|---:|---:|
| 2B | EN | 138 | 37 | 69 | 79 | 80 |
| 2B | DE | 140 | 35 | 80 | 89 | 91 |
| Nano | EN | 138 | 0 | 1 | 1 | 2 |
| Nano | DE | 140 | 0 | 3 | 9 | 10 |

To repeat this diagnostic outside the benchmark, use the
[stage API](../../src/cohere_v2.h) with the same two-thread CPU
configuration. Feed `cohere_v2_compute_mel` into `cohere_v2_run_encoder`
and capture the block at `dumps[5 + 8]`. Feed that time-major block
to `cohere_v2_ctc_logits`. Take each frame's first maximum over 14,965
labels, collapse adjacent duplicates, drop blank 14,964 and look up
the remaining IDs in `cohere_transcribe_v2.ctc.vocab`. The JSON gives
SHA-256 over little-endian signed 32-bit frame IDs before collapse.
The final normalized encoder output is a different input to this head.

[Forced alignment](../../src/cohere_v2.cpp) can constrain the path
using the known transcript. Free argmax decoding has no such constraint.
These observations locate the failure before retokenization on the
tested Q8_0 models. They do not establish whether the same behavior
occurs on the original full-precision checkpoint. Keep the alignment
head for timestamps and evaluate a separate target-ID head for drafting.

## Reproduction

Use a recursive checkout of [93540b0](https://github.com/CrispStrobe/CrispASR/commit/93540b0572f512f2e2930a6b00358b22dc916d0a)
with ggml `78f79429f4ed1a4051ca880b0c01a543f1e7ebff` on Linux x86-64.
The local build used GCC 14.2.0, Release, native CPU kernels, OpenMP and
no BLAS on a shared virtualized AMD EPYC 9V74. The JSON binds the probe,
linked ggml libraries, benchmark script and both model files by SHA-256.

The [2B](https://huggingface.co/cstr/cohere-transcribe-2.0-GGUF/tree/2965d8452a2b9f951439f66bc287ec469a4118af)
and [Nano](https://huggingface.co/cstr/cohere-transcribe-2.0-nano-GGUF/tree/9a191d6b52e9f34aeb69411cb801c0ec4931f857)
GGUFs declare Apache-2.0. English is the 11.00 s repository JFK sample.
German is 11.16 s from [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), `de_de/test`
row 1, ID 1738. Convert the original float WAV to mono 16 kHz PCM16
as in the [external draft tests](spec-external-cpu-20261224.md).
The following commands create a fresh output directory and use a clean shell
with no inherited `CRISPASR_*` or `GGML_*` overrides.

```bash
set -eu
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DCRISPASR_BUILD_SERVER=OFF \
  -DCRISPASR_BUILD_EXAMPLES=ON -DCRISPASR_BUILD_TESTS=ON \
  -DGGML_NATIVE=ON -DGGML_BLAS=OFF
cmake --build build --target cohere-v2-spec-probe -j 4
mkdir alignment
python3 -m pip install numpy==2.2.6 huggingface_hub==1.33.0 datasets==5.2.0
PYTHONPATH=tools python3 - <<'PY'
from pathlib import Path
from fetch_spec_external_inputs import get_german
pin = get_german(Path("alignment"))
assert pin["revision"] == "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
assert pin["sha256"] == "97d77a9d323b903dcc10c608521fa07fb78766d4b65d016ba620caae442dece9"
PY
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for size in 2b nano; do
  if [[ "$size" == 2b ]]; then
    repo=cohere-transcribe-2.0-GGUF
    rev=2965d8452a2b9f951439f66bc287ec469a4118af
    file=cohere-transcribe-2-q8_0.gguf
  else
    repo=cohere-transcribe-2.0-nano-GGUF
    rev=9a191d6b52e9f34aeb69411cb801c0ec4931f857
    file=cohere-transcribe-2-nano-q8_0.gguf
  fi
  curl -fsSL "https://huggingface.co/cstr/$repo/resolve/$rev/$file" -o "alignment/$file"
  jq -er --arg name "$file" '.targets[] | select(.file == $name) |
    .gguf_sha256 + "  alignment/" + $name' tools/cohere_v2_parity_manifest.json | sha256sum --check
  for lang in en de; do
    wav=samples/jfk.wav
    if [[ "$lang" == de ]]; then wav=alignment/fleurs-de.wav; fi
    for mode in off on; do
      flags=()
      if [[ "$mode" == on ]]; then flags+=(--timestamps); fi
      python3 tools/benchmark_cohere_spec.py --lib build/lib/libcohere-v2-spec-probe.so \
        --model "alignment/$file" --model-revision "$rev" --quant q8_0 \
        --build-revision "$(git rev-parse HEAD)" \
        --build-label "Release GCC $(c++ -dumpfullversion) ggml $(git -C ggml rev-parse HEAD) native CPU OpenMP BLAS off" \
        --device cpu --device-label "$(grep -m1 'model name' /proc/cpuinfo)" \
        --threads 2 --language "$lang" --audio "$wav" --draft ctc --widths 8 \
        --warmups 1 --runs 3 "${flags[@]}" --output "alignment/$size-$lang-$mode"
    done
  done
done
```
